//! Tests for cards filed in `src/emn.rs`, in card order.

use crate::support::{
    game::{clear_summoning_sickness, five_color_setup, protection},
    inspect::observed,
    play::{cast, settle, target_opponent},
};
use managym::state::card::SourceQuality;
use managym::state::{card::CardType, game_object::Target};

#[test]
fn imprisoned_in_the_moon_makes_a_colorless_land_that_taps_for_colorless() {
    let mut s = five_color_setup(&["Imprisoned in the Moon", "Agent of Treachery"]);
    let agent = s.force_permanent_on_battlefield(1, "Agent of Treachery");
    clear_summoning_sickness(&mut s, agent);
    cast(&mut s, "Imprisoned in the Moon");
    assert!(s.choose_target(Target::Permanent(agent)));
    settle(&mut s);
    let view = s.game().characteristics(agent);
    assert!(view.types.types.contains(&CardType::Land));
    assert!(!view.types.types.contains(&CardType::Creature));
    assert!(view.colors.is_empty());
    assert!(view.subtypes.is_empty());
    assert!(view.triggered_abilities.is_empty());
    let row = observed(&s, agent);
    assert_eq!(
        row.creature_types,
        Some(vec![]),
        "its creature types are gone"
    );
    assert!(row.temp_subtypes.is_empty());
    assert_eq!(row.remaining_activated_abilities, ["{T}: Add {C}"]);
    let public = s.game().state.permanents[agent].as_ref().unwrap().id.0;
    let details = s
        .game()
        .permanent_details(managym::state::game_object::PlayerId(0));
    let [listed] = details[&public].remaining_activated_abilities.as_slice() else {
        panic!("one listed ability: {details:?}");
    };
    assert!(listed.granted);
    assert_eq!(listed.source.as_deref(), Some("Imprisoned in the Moon"));
    let [ability] = view.activated_abilities.as_slice() else {
        panic!("one granted ability: {:?}", view.activated_abilities);
    };
    assert_eq!(
        ability.mana_choices(),
        Some(vec![managym::state::mana::Mana::parse("C")])
    );
}

#[test]
fn chittering_host_buffs_the_other_creatures_present_when_the_trigger_resolves() {
    use crate::support::{
        inspect::{card_of, offered_cards, permanent_of},
        play::{play_and_settle, resolve_top, select_card},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        flow::turn::StepKind,
        state::{card::Keyword, player::ManaPayment},
    };

    let mut s = five_color_setup(&[
        "Graf Rats",
        "Midnight Scavengers",
        "Gray Ogre",
        "Spectral Sailor",
        "Llanowar Elves",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "Graf Rats");
    let scavengers = s.force_permanent_on_battlefield(0, "Midnight Scavengers");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    let partner = card_of(&s, scavengers);
    assert_eq!(offered_cards(&s), [partner]);
    select_card(&mut s, partner);
    assert_eq!(
        s.battlefield_permanents_named(0, "Chittering Host").len(),
        1
    );
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
    s.set_player_mana_pool(0, "U");
    let sailor = cast(&mut s, "Spectral Sailor");
    resolve_top(&mut s);
    let sailor = permanent_of(&s, sailor).unwrap();
    assert_eq!(s.game().characteristics(sailor).power, 1);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.set_player_mana_pool(0, "G");
    let late = play_and_settle(&mut s, "Llanowar Elves");
    let late = s.game().state.permanent_of(late).unwrap();
    for (creature, power, menace) in [(ogre, 3, true), (sailor, 2, true), (late, 1, false)] {
        let view = s.game().characteristics(creature);
        assert_eq!(view.power, power);
        assert_eq!(view.keywords.has(Keyword::Menace), menace);
    }
}

#[test]
fn midnight_scavengers_can_return_an_x_creature_at_its_graveyard_mana_value() {
    use crate::support::{
        game::plant_in_graveyard,
        inspect::{now, offered_targets, zone_of},
        play::{enter_until_target, select_card},
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Midnight Scavengers", "Magma Pummeler", "Hill Giant"]);
    let pummeler = plant_in_graveyard(&mut s, 0, "Magma Pummeler");
    let giant = plant_in_graveyard(&mut s, 0, "Hill Giant");
    enter_until_target(&mut s, "Midnight Scavengers");
    let pummeler_now = now(&s, pummeler);
    let target = Target::GraveyardCard(pummeler_now);
    assert_eq!(offered_targets(&s), [target]);
    assert!(s.choose_target(target));
    crate::support::play::resolve_top(&mut s);
    select_card(&mut s, pummeler_now);
    settle(&mut s);
    assert_eq!(zone_of(&s, pummeler), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, giant), Some(ZoneType::Graveyard));
}

/// A basic land keeps its land subtype, which still corresponds to its one
/// card type (CR 205.1a, 205.3d), but loses its intrinsic `{T}: Add {G}`
/// (CR 305.6) with its other abilities: it taps only for `{C}`.
#[test]
fn imprisoned_in_the_moon_keeps_a_forest_a_forest_that_taps_only_for_colorless() {
    let mut s = five_color_setup(&["Imprisoned in the Moon"]);
    let forest = s.force_permanent_on_battlefield(1, "Forest");
    cast(&mut s, "Imprisoned in the Moon");
    assert!(s.choose_target(Target::Permanent(forest)));
    settle(&mut s);
    let view = s.game().characteristics(forest);
    assert_eq!(view.subtypes, vec!["Forest".to_string()]);
    let row = observed(&s, forest);
    assert_eq!(row.creature_types, None, "it had none to replace");
    assert!(row.temp_subtypes.is_empty(), "Forest is printed");
    let choices: Vec<_> = view
        .activated_abilities
        .iter()
        .map(|ability| ability.mana_choices())
        .collect();
    assert_eq!(
        choices,
        vec![Some(vec![managym::state::mana::Mana::parse("C")])],
        "only the granted colorless ability"
    );
}

#[test]
fn imprisoned_in_the_moon_keeps_legendary_and_loyalty_allows_later_mana_grant() {
    use crate::support::{
        game::move_card,
        inspect::{card_of, counters_of, permanent_named, tapped},
        play::{activate, tap_for_mana},
    };
    use managym::state::{permanent::CounterKind, player::ManaPayment, zone::ZoneType};

    let kaito = "Kaito, Cunning Infiltrator";
    let moon = "Imprisoned in the Moon";
    let mut s = five_color_setup(&[kaito, moon, "New Horizons"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    cast(&mut s, kaito);
    settle(&mut s);
    let walker = permanent_named(&s, kaito);
    cast(&mut s, moon);
    assert!(s.choose_target(Target::Permanent(walker)));
    settle(&mut s);
    let land = s.game().characteristics(walker);
    assert!(land.is_legendary);
    assert_eq!(land.activated_abilities.len(), 1);
    assert_eq!(counters_of(&s, walker, CounterKind::Loyalty), 3);

    let grant = cast(&mut s, "New Horizons");
    assert!(s.choose_target(Target::Permanent(walker)));
    settle(&mut s);
    let land = s.game().characteristics(walker);
    assert_eq!(land.activated_abilities.len(), 2);
    assert!(land.activated_abilities[1].mana_choices().is_some());
    move_card(&mut s, grant, ZoneType::Graveyard);
    s.allow_priority_floats();
    s.game_mut().scenario_refresh_priority().unwrap();
    tap_for_mana(&mut s, walker);
    assert!(tapped(&s, walker));

    let aura = permanent_named(&s, moon);
    let aura = card_of(&s, aura);
    move_card(&mut s, aura, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, walker, 1);
    settle(&mut s);
    assert!(tapped(&s, walker));
    assert_eq!(counters_of(&s, walker, CounterKind::Loyalty), 1);
    assert_eq!(s.battlefield_permanents_named(0, "Ninja Token").len(), 1);
}

#[test]
fn imprisoned_in_the_moon_drops_creature_attachments_without_losing_counters() {
    use crate::support::{
        game::set_counters,
        inspect::{counters_of, permanent, permanent_named, zone_of},
        play::activate,
    };
    use managym::state::{permanent::CounterKind, player::ManaPayment, zone::ZoneType};

    let mut s = five_color_setup(&[
        "Imprisoned in the Moon",
        "Gray Ogre",
        "Pacifism",
        "Goldvein Pick",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 2);
    cast(&mut s, "Goldvein Pick");
    settle(&mut s);
    let equipment = permanent_named(&s, "Goldvein Pick");
    activate(&mut s, equipment, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(permanent(&s, equipment).attached_object().is_some());
    let pacifism = cast(&mut s, "Pacifism");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, pacifism), Some(ZoneType::Battlefield));

    cast(&mut s, "Imprisoned in the Moon");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, pacifism), Some(ZoneType::Graveyard));
    assert!(permanent(&s, equipment).attached_object().is_none());
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 2);
}

/// A spell aimed only at the Dragon is copied onto each other creature its
/// caster controls; the Dragon's controller's other creatures are spared,
/// and a spell aimed at a player is not copied.
#[test]
fn mirrorwing_dragon_redirects_copies_onto_the_casters_creatures() {
    let mut s = five_color_setup(&["Mirrorwing Dragon", "Lightning Bolt", "Gray Ogre"]);
    let dragon = s.force_permanent_on_battlefield(1, "Mirrorwing Dragon");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let bolt = cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(dragon)));
    crate::support::play::resolve_top(&mut s);
    let stack = &s.game().state.stack_objects;
    assert_eq!(stack.len(), 2);
    assert_eq!(
        stack[0].source_object(),
        Some(crate::support::inspect::now(&s, bolt))
    );
    assert_eq!(
        crate::support::inspect::top_spell(&s).controller,
        managym::state::game_object::PlayerId(0)
    );
    settle(&mut s);
    assert!(s.game().state.permanents[mine].is_none());
    assert!(s.game().state.permanents[theirs].is_some());
    assert_eq!(
        s.game().state.permanents[dragon].as_ref().unwrap().damage,
        3
    );

    cast(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    settle(&mut s);
    s.assert_life(1, 17);
}

/// CR 707.10d. The caster orders the copies of a departed spell even though
/// the opponent controls the Dragon. No copy joins the stack before the order
/// is complete.
#[test]
fn mirrorwing_dragon_copies_resolve_in_the_casters_chosen_order() {
    use crate::support::{
        game::move_card,
        inspect::{card_of, offered_cards, zone_of},
        play::{resolve_top, selection_command},
    };
    use managym::{
        agent::action::Action,
        cards::tokens::{name_value, TokenKind},
        decision::SemanticError,
        flow::event::GameEvent,
        search_state::witness,
        state::{game_object::PlayerId, stack_object::StackObject, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Mirrorwing Dragon", "Lightning Bolt", "Gray Ogre"]);
    let dragon = s.force_permanent_on_battlefield(1, "Mirrorwing Dragon");
    let mine = [
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
    ];
    let bolt = cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(dragon)));
    move_card(&mut s, bolt, ZoneType::Graveyard);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Graveyard));
    s.game_mut().scenario_refresh_priority().unwrap();
    resolve_top(&mut s); // Mirrorwing trigger resolves until it needs the order.
    let frame = s.game().semantic_decision_frame().unwrap();
    assert_eq!(frame.actor, 0);
    let stack = &s.game().state.stack_objects;
    assert!(matches!(
        stack.as_slice(),
        [StackObject::TriggeredAbility(trigger)] if trigger.departed.is_some()
    ));
    assert_eq!(
        s.game().decision_context(PlayerId(0)).unwrap().stage,
        "order_spell_copies"
    );
    let kicker = (TokenKind::Text as u16, name_value("last known kicker"));
    assert_eq!(
        s.game()
            .continuation_frames(PlayerId(0))
            .iter()
            .filter(|frame| frame.effect_execution.contains(&kicker))
            .count(),
        2,
        "both the stacked trigger and its suspended frame show the departed copy choices"
    );
    assert!(frame
        .offers
        .iter()
        .all(|offer| { offer.label == "Resolve the copy targeting Gray Ogre next" }));
    assert_eq!(
        frame.offers.len(),
        2,
        "identical recipients have distinct offers"
    );
    let prior_events = s.game().state.events.len();
    for first in [0, 1] {
        let mut line = s.clone();
        let first_object = card_of(&line, mine[first]);
        let last_object = card_of(&line, mine[1 - first]);
        let offered_subjects = line.game().decision_offer_subjects(PlayerId(0));
        let chosen = offered_subjects
            .iter()
            .flatten()
            .find(|offer| {
                offer.object.display_id
                    == line.game().state.permanents[mine[first]]
                        .as_ref()
                        .unwrap()
                        .id
                        .0
            })
            .unwrap()
            .object
            .subject
            .clone();
        let first_choice = selection_command(&line, first_object);
        line.game_mut()
            .execute_semantic_command(&first_choice)
            .unwrap();
        assert_eq!(offered_cards(&line), [last_object]);
        let ordered = line
            .game()
            .decision_context(PlayerId(0))
            .unwrap()
            .copy_order;
        assert_eq!(ordered.len(), 1);
        assert_eq!(ordered[0].subject, chosen);
        assert!(line
            .game()
            .decision_context(PlayerId(1))
            .unwrap()
            .copy_order
            .is_empty());
        assert_eq!(line.game().state.events.len(), prior_events);
        assert_eq!(
            &line.game().state.stack_objects,
            stack,
            "no copy published yet"
        );
        let before = witness(line.game());
        assert!(matches!(
            line.game_mut().execute_semantic_command(&first_choice),
            Err(SemanticError::StaleRevision { .. })
        ));
        assert_eq!(witness(line.game()), before);

        let mut forged = line.clone();
        let index = forged.action_space().actions.len();
        forged
            .game_mut()
            .action_space_mut()
            .unwrap()
            .actions
            .push(Action::SelectCard {
                player: PlayerId(0),
                object: first_object,
            });
        let before = witness(forged.game());
        assert!(forged
            .game_mut()
            .step(index)
            .unwrap_err()
            .0
            .contains("remaining copy recipient"));
        assert_eq!(witness(forged.game()), before);

        let last_choice = selection_command(&line, last_object);
        let partial = line.snapshot();
        let mut fork = line.clone();
        fork.restore(&partial);
        assert_eq!(
            fork.game()
                .decision_context(PlayerId(0))
                .unwrap()
                .copy_order[0]
                .subject,
            chosen
        );
        for branch in [&mut line, &mut fork] {
            branch
                .game_mut()
                .execute_semantic_command(&last_choice)
                .unwrap();
            assert_eq!(branch.game().state.stack_objects.len(), 2);
            let stack = &branch.game().state.stack_objects;
            assert_eq!(stack[1].targets(), [Target::Permanent(mine[first])]);
            assert_eq!(stack[0].targets(), [Target::Permanent(mine[1 - first])]);
            let targeted: Vec<_> = branch
                .game()
                .state
                .events
                .iter()
                .skip(prior_events)
                .filter_map(|event| match event {
                    GameEvent::PermanentTargeted {
                        permanent,
                        by_controller: PlayerId(0),
                        ..
                    } => Some(*permanent),
                    _ => None,
                })
                .collect();
            assert_eq!(targeted, [mine[1 - first], mine[first]]);
            resolve_top(branch);
            assert!(branch.game().state.permanents[mine[first]].is_none());
            assert!(branch.game().state.permanents[mine[1 - first]].is_some());
        }
        assert_eq!(witness(line.game()), witness(fork.game()));
    }
}

/// Cemetery Recruitment returns a creature card and draws only when the
/// card it returned to the hand is a Zombie.
#[test]
fn cemetery_recruitment_draws_only_for_a_zombie() {
    use crate::support::game::plant_in_graveyard;
    use managym::state::{game_object::PlayerId, zone::ZoneType};
    for (returned, drawn) in [("Gray Ogre", 0), ("Crypt Feaster", 1)] {
        let mut s = five_color_setup(&["Cemetery Recruitment", "Gray Ogre", "Crypt Feaster"]);
        let card = plant_in_graveyard(&mut s, 0, returned);
        cast(&mut s, "Cemetery Recruitment");
        assert!(s.choose_target(Target::GraveyardCard(card)));
        let mut removed = s.clone();
        crate::support::game::move_card(&mut removed, card, ZoneType::Exile);
        settle(&mut removed);
        assert_eq!(removed.zone_size(0, ZoneType::Hand), 0);
        settle(&mut s);
        let hand = s
            .game()
            .state
            .zones
            .zone_objects(ZoneType::Hand, PlayerId(0));
        assert_eq!(hand.len(), 1 + drawn, "{returned}");
        assert!(hand
            .iter()
            .any(|object| s.game().state[*object].name == returned));
    }
}

#[test]
fn harmless_offering_requires_both_targets_to_remain_legal() {
    use crate::support::{
        game::move_card,
        inspect::{card_of, offered_targets, permanent},
        play::spend_colorless,
    };
    use managym::state::{
        effect::{Affected, EffectDuration},
        game_object::PlayerId,
        zone::ZoneType,
    };
    let mut s = five_color_setup(&["Harmless Offering", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let land = s.force_permanent_on_battlefield(0, "Island");
    s.force_permanent_on_battlefield(1, "Forest");
    cast(&mut s, "Harmless Offering");
    assert_eq!(offered_targets(&s), [Target::Player(PlayerId(1))]);
    target_opponent(&mut s);
    assert_eq!(
        offered_targets(&s),
        [Target::Permanent(ogre), Target::Permanent(land)]
    );
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    let mut gone = s.clone();
    let card = card_of(&gone, ogre);
    move_card(&mut gone, card, ZoneType::Graveyard);
    settle(&mut gone);
    assert_eq!(permanent(&gone, land).controller, PlayerId(0));

    let mut protected = s.clone();
    protected.game_mut().apply_continuous(
        None,
        PlayerId(1),
        [Affected::Player(PlayerId(1))],
        protection(SourceQuality::Everything),
        EffectDuration::EndOfTurn,
    );
    settle(&mut protected);
    assert_eq!(permanent(&protected, ogre).controller, PlayerId(0));
    settle(&mut s);
    assert_eq!(permanent(&s, ogre).controller, PlayerId(1));
    assert_eq!(permanent(&s, land).controller, PlayerId(0));
}

#[test]
fn cr_701_42c_graf_rats_token_cannot_meld() {
    use crate::support::{
        inspect::{card_of, zone_of},
        play::spend_colorless,
    };
    use managym::{flow::turn::StepKind, state::zone::ZoneType};

    let mut s = five_color_setup(&["Graf Rats", "Midnight Scavengers", "Rite of Replication"]);
    let rats = s.force_permanent_on_battlefield(1, "Graf Rats");
    let scavengers = s.force_permanent_on_battlefield(0, "Midnight Scavengers");
    let scavengers = card_of(&s, scavengers);
    s.set_player_mana_pool(0, "2UU");
    cast(&mut s, "Rite of Replication");
    assert!(s.choose_target(Target::Permanent(rats)));
    spend_colorless(&mut s);
    settle(&mut s);
    let token = s.battlefield_permanents_named(0, "Graf Rats")[0];
    assert!(!s.game().state[card_of(&s, token)].is_card());
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Chittering Host")
        .is_empty());
    assert!(s.game().state.permanents[token].is_none());
    assert_eq!(zone_of(&s, scavengers), Some(ZoneType::Exile));
    assert_eq!(s.zone_size(0, ZoneType::Exile), 1);
}

#[test]
fn cr_713_8_chittering_host_dies_once_and_puts_two_cards_in_graveyard() {
    use crate::support::{
        cards::meld_chittering_host,
        game::inject_ability,
        inspect::{card_of, zone_of},
        play::enter_until_target,
    };
    use managym::{
        flow::{event::GameEvent, turn::StepKind},
        state::{
            ability::{Ability, Actor, Effect, ObjectSelector, TriggerCondition, TriggerSubject},
            predicate::CardPredicate,
            zone::ZoneType,
        },
    };

    let mut s = five_color_setup(&["Graf Rats", "Midnight Scavengers", "Meteor Golem"]);
    let (host, cards) = meld_chittering_host(&mut s, 1);
    s.advance_to_active_step(0, StepKind::Main);
    let witnesses = ["Forest", "Island"].map(|name| s.force_permanent_on_battlefield(0, name));
    for (id, (condition, effect)) in witnesses.into_iter().zip([
        (
            TriggerCondition::dies(TriggerSubject::any(CardPredicate::creature())),
            Effect::gain_life(1),
        ),
        (
            TriggerCondition::PutIntoGraveyard {
                whose: Actor::AnyPlayer,
                predicate: CardPredicate::default(),
                except_from: None,
                per: managym_state::ability::Per::Object,
            },
            Effect::return_to_hand(ObjectSelector::Triggering),
        ),
    ]) {
        let card = card_of(&s, id);
        inject_ability(
            &mut s,
            card,
            Ability::Triggered {
                condition,
                intervening_if: None,
                program: vec![effect].into(),
            },
        );
    }
    s.drain_events();
    enter_until_target(&mut s, "Meteor Golem");
    assert!(s.choose_target(Target::Permanent(host)));
    let in_zone = |s: &crate::support::game::Scenario, zone| {
        cards
            .iter()
            .filter(|&&card| zone_of(s, card) == Some(zone))
            .count()
    };
    s.advance_until(
        |s| in_zone(s, ZoneType::Graveyard) == 2,
        "both cards reach the graveyard".into(),
    );
    s.advance_until(
        |s| in_zone(s, ZoneType::Hand) > 0,
        "one graveyard trigger returns its card".into(),
    );
    assert_eq!(in_zone(&s, ZoneType::Hand), 1);
    settle(&mut s);
    assert_eq!(in_zone(&s, ZoneType::Hand), 2);
    let events = s.drain_events();
    for (id, count) in witnesses.into_iter().zip([1, 2]) {
        let card = card_of(&s, id);
        let fired = events.iter().filter(|event| {
            matches!(event, GameEvent::AbilityTriggered { source_object, .. } if *source_object == Some(card))
        });
        assert_eq!(fired.count(), count);
    }
}

/// Splendid Reclamation returns every land card from its caster's graveyard
/// tapped, and nothing else.
#[test]
fn splendid_reclamation_returns_all_your_lands_tapped() {
    use crate::support::game::plant_in_graveyard;
    use crate::support::inspect::{permanent_of, tapped, zone_of};
    let mut s = crate::support::game::five_color_setup(&[
        "Splendid Reclamation",
        "Gray Ogre",
        "Deathcap Glade",
    ]);
    for basic in ["Swamp", "Forest"] {
        s.force_permanent_on_battlefield(0, basic);
    }
    let lands = [
        plant_in_graveyard(&mut s, 0, "Forest"),
        plant_in_graveyard(&mut s, 0, "Forest"),
        // The two preexisting lands normally let Deathcap Glade enter untapped.
        plant_in_graveyard(&mut s, 0, "Deathcap Glade"),
    ];
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let theirs = plant_in_graveyard(&mut s, 1, "Island");
    crate::support::play::cast(&mut s, "Splendid Reclamation");
    crate::support::play::spend_colorless(&mut s);
    crate::support::play::resolve_top(&mut s);
    crate::support::play::settle(&mut s);
    for card in lands {
        let land = permanent_of(&s, card).expect("returned");
        assert!(tapped(&s, land));
    }
    assert_eq!(
        zone_of(&s, ogre),
        Some(managym::state::zone::ZoneType::Graveyard)
    );
    assert_eq!(
        zone_of(&s, theirs),
        Some(managym::state::zone::ZoneType::Graveyard)
    );
}

#[test]
fn mirrorwing_dragon_copies_repeated_targets_only_to_creatures_legal_for_every_slot() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{card_of, top_spell, zone_of},
        play::{cast_card, choose, choose_mode, resolve_top},
    };
    use managym::{
        agent::action::Action,
        flow::event::GameEvent,
        state::{game_object::PlayerId, player::ManaPayment, zone::ZoneType},
    };

    for same_target in [false, true] {
        let mut s = five_color_setup(&[
            "Mirrorwing Dragon",
            "Sublime Epiphany",
            "Gray Ogre",
            "Dryad Arbor",
        ]);
        s.game_mut().mana_payment = [ManaPayment::Auto; 2];
        let dragon = s.force_permanent_on_battlefield(0, "Mirrorwing Dragon");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let arbor = s.force_permanent_on_battlefield(0, "Dryad Arbor");
        let spell = force_new_card_in_hand(&mut s, 0, "Sublime Epiphany");
        cast_card(&mut s, spell);
        choose_mode(&mut s, 2);
        choose_mode(&mut s, 3);
        choose(&mut s, |action| matches!(action, Action::Decline { .. }));
        assert!(s.choose_target(Target::Permanent(dragon)));
        assert!(s.choose_target(Target::Permanent(if same_target { dragon } else { arbor })));
        assert_eq!(
            s.game().state.stack_objects.len(),
            if same_target { 2 } else { 1 }
        );
        if same_target {
            let casts = s
                .game()
                .state
                .events
                .iter()
                .filter(|event| matches!(event, GameEvent::SpellCast { .. }))
                .count();
            resolve_top(&mut s);
            assert_eq!(
                s.game().state.stack_objects.len(),
                2,
                "only the Ogre is legal in both slots"
            );
            assert_eq!(top_spell(&s).controller, PlayerId(0));
            assert_eq!(
                s.game()
                    .state
                    .events
                    .iter()
                    .filter(|event| matches!(event, GameEvent::SpellCast { .. }))
                    .count(),
                casts
            );
            let ogre = card_of(&s, ogre);
            resolve_top(&mut s);
            assert_eq!(zone_of(&s, ogre), Some(ZoneType::Hand));
            assert_eq!(zone_of(&s, spell), Some(ZoneType::Stack));
        }
    }
}
