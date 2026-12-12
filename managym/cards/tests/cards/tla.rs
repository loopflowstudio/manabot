//! Tests for cards filed in `src/tla.rs`, in the card order of that
//! file's `cards()`; card-specific setups sit just before their card's tests.
//! Tests that exercise one mechanic or contract across many cards follow at the
//! end.

use crate::support::cards::cant_block_sources;
use crate::support::game::move_card;
use crate::support::inspect::{
    current_object, now, object_public_id, offer_labels, permanent_of, tap_pays_choice,
};
use crate::support::{
    game::{
        animate, clear_hand, clear_summoning_sickness, combat_priority_setup, deck,
        enter_battlefield, enters_battlefield_with_triggers, five_color_setup,
        five_color_unfunded_setup, force_lands, force_new_card_in_hand, move_from_library,
        move_to_hand, pin_top, plant_in_graveyard, put_onto_battlefield, ready, set_counters,
        until_end_of_turn, ur_lessons_deck, ur_lessons_setup, Scenario,
    },
    inspect::{
        assert_choice_contract, can_activate, can_activate_card, can_cast, card_of, counters,
        counters_of, find_owned_card, find_owned_card_off_battlefield, hand, has_action, keywords,
        library, library_card, library_top, observed, offered_cards, offered_targets, permanent,
        permanent_named, pt_modifications, stack_spell_card, tapped, top_activation, top_spell,
        zone_of,
    },
    play::{
        activate, activate_card, activate_first, activate_named, attack_with, cast,
        cast_and_resolve, cast_card, cast_only, cast_owned, castable, choose, choose_mode,
        enter_and_settle, offers_ability, pass_until, pay_rest, play_and_settle, play_land,
        resolve_everything, resolve_top, resolve_until_priority, select_card, settle,
        settle_targeting_opponent, spend_colorless, spend_named, target_opponent,
    },
};
use managym::flow::zones::TransformCause;
use managym::state::ability::DamageKind;
use managym::state::card::TextSwap;
use managym::state::game_object::ObjectKind;
use managym::{
    agent::{
        action::{Action, ActionSpaceKind, ActionType},
        decision_surface::{AtomicCommand, DecisionSubmission, DecisionSurfaceError},
        observation::{EventEntityKind, KeywordData, Observation},
        observation_encoder::ObservationEncoderConfig,
        observation_layout::relation,
        observation_rows::InputRows,
        policy_history::HistoryReference,
        record_vocabulary::missing_program_tokens,
    },
    cards::setups::authored_setup,
    cards::tokens::{name_value, TokenKind},
    decision::Command,
    experience::{PresentationKind, PresentationRule},
    flow::{event::GameEvent, turn::StepKind},
    possible_worlds::{viewer_observation, PossibleWorldSpace},
    search_state::witness,
    state::{
        ability::{AbilitySet, Effect, ObjectSelector},
        card::{
            ActivatedAbilityDefinition, CardType, Keyword, Keywords, SpellProfile, StaticAbility,
        },
        effect::{CopyEffect, CopyException, EffectDuration, Modification},
        game_object::{ObjectId, PermanentId, PlayerId, Target},
        mana::{Color, Mana, ManaCost, ManaExpiry, ManaRestriction, SpendingContext},
        payment::{Contribution, How, Toward},
        permanent::CounterKind,
        player::ManaPayment,
        stack_object::StackObject,
        zone::ZoneType,
    },
    Game,
};
use std::collections::BTreeMap;

/// Aang's Iceberg exiles another nonland permanent until it leaves. Its
/// waterbend ability sacrifices it on resolution — the exiled card returns —
/// and scries 2 only if that sacrifice happened.
#[test]
fn aangs_iceberg_exiles_until_it_leaves_and_scries_only_if_sacrificed() {
    let mut s = five_color_setup(&["Aang's Iceberg", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    cast(&mut s, "Aang's Iceberg");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let iceberg = s.battlefield_permanents_named(0, "Aang's Iceberg")[0];
    assert!(!offered_targets(&s).contains(&Target::Permanent(iceberg)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Exile));

    // Two activations on the stack: the first sacrifices and scries, the
    // second finds no Iceberg and does nothing.
    activate(&mut s, iceberg, 0);
    if s.action_space().kind != ActionSpaceKind::Priority {
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    }
    spend_colorless(&mut s);
    activate(&mut s, iceberg, 0);
    if s.action_space().kind != ActionSpaceKind::Priority {
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    }
    spend_colorless(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 2);
    let mut scries = 0;
    for _ in 0..40 {
        if s.action_space().kind == ActionSpaceKind::Priority
            && s.game().state.stack_objects.is_empty()
        {
            break;
        }
        if s.action_space().kind == ActionSpaceKind::Scry {
            scries += 1;
            while s.action_space().kind == ActionSpaceKind::Scry {
                s.step_action(0);
            }
            continue;
        }
        s.pass_priority();
    }
    assert_eq!(scries, 1);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Battlefield));
    assert!(s
        .battlefield_permanents_named(0, "Aang's Iceberg")
        .is_empty());
}

/// Exiling a creature takes its Aura to the graveyard, and the creature comes
/// back as a new, untapped object.
#[test]
fn aangs_iceberg_exiling_a_creature_sends_its_aura_to_the_graveyard() {
    let mut s = five_color_unfunded_setup(&[
        "Aang's Iceberg",
        "Watery Grasp",
        "Gray Ogre",
        "Colossus Hammer",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let hammer = s.force_permanent_on_battlefield(0, "Colossus Hammer");
    crate::support::play::equip_hammer(&mut s, hammer, ogre);
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 2);
    let other = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    let grasp = enchant(&mut s, "Watery Grasp", "U", ogre);
    let grasp_card = card_of(&s, grasp);
    let ogre_card = card_of(&s, ogre);
    assert_eq!(permanent(&s, hammer).attached_object(), Some(ogre_card));
    let other_card = card_of(&s, other);

    s.set_player_mana_pool(0, "2W");
    cast(&mut s, "Aang's Iceberg");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, grasp_card), Some(ZoneType::Graveyard));
    assert!(s.game().state.permanents[hammer].is_some());
    assert_eq!(permanent(&s, hammer).attached_object(), None);
    let iceberg = s.battlefield_permanents_named(0, "Aang's Iceberg")[0];
    s.set_player_mana_pool(0, "6");
    activate(&mut s, iceberg, 0);
    if s.action_space().kind != ActionSpaceKind::Priority {
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    }
    spend_colorless(&mut s);
    settle(&mut s);
    let back = permanent_of(&s, ogre_card).expect("Ogre returns");
    assert!(!permanent(&s, back).tapped, "a new object, untapped");
    assert!(permanent_of(&s, other_card).is_some());
    assert_eq!(counters(&s, back), 0);
    assert_ne!(card_of(&s, back), ogre_card);
}

/// A returning Aura doesn't target, but still needs a legal host.
#[test]
fn aangs_iceberg_exiled_aura_returns_attached_to_a_chosen_host() {
    for keyword in [Some(Keyword::Hexproof), Some(Keyword::Shroud), None] {
        let mut s = five_color_unfunded_setup(&[
            "Aang's Iceberg",
            "Watery Grasp",
            "Gray Ogre",
            "Hill Giant",
            "Hero's Downfall",
        ]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let land = s.force_permanent_on_battlefield(1, "Plains");
        let grasp = enchant(&mut s, "Watery Grasp", "U", ogre);
        let grasp_card = card_of(&s, grasp);
        s.set_player_mana_pool(0, "2W");
        cast(&mut s, "Aang's Iceberg");
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(grasp)));
        settle(&mut s);
        assert_eq!(zone_of(&s, grasp_card), Some(ZoneType::Exile));

        let other = if let Some(keyword) = keyword {
            until_end_of_turn(
                &mut s,
                ogre,
                Modification::AddKeywords(Keywords::of(&[keyword])),
            );
            Some(s.force_permanent_on_battlefield(1, "Hill Giant"))
        } else {
            s.set_player_mana_pool(0, "1BB");
            cast(&mut s, "Hero's Downfall");
            assert!(s.choose_target(Target::Permanent(ogre)));
            settle(&mut s);
            None
        };

        let iceberg = s.battlefield_permanents_named(0, "Aang's Iceberg")[0];
        s.set_player_mana_pool(0, "6");
        activate(&mut s, iceberg, 0);
        if s.action_space().kind != ActionSpaceKind::Priority {
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        }
        spend_colorless(&mut s);

        if let Some(other) = other {
            pass_until(&mut s, ActionSpaceKind::ChooseTarget);
            assert_eq!(s.action_space().player, Some(PlayerId(0)));
            let hosts = offered_targets(&s);
            assert!(hosts.contains(&Target::Permanent(other)));
            assert!(!hosts.contains(&Target::Permanent(land)));
            assert!(
                s.choose_target(Target::Permanent(ogre)),
                "can choose a host with {keyword:?}"
            );
            settle(&mut s);
            let back = permanent_of(&s, grasp_card).expect("Aura returns");
            assert_eq!(
                permanent(&s, back).attached_object(),
                s.game().permanent_object(ogre)
            );
        } else {
            settle(&mut s);
            assert_eq!(
                zone_of(&s, grasp_card),
                Some(ZoneType::Exile),
                "no legal host"
            );
        }
    }
}

/// Aang's Journey finds only a basic land, reveals it into hand and gains 2
/// life; kicked, it also searches for a Shrine card (none in this library, so
/// that search fails to find).
#[test]
fn aangs_journey_finds_a_basic_land_and_kicked_also_a_shrine() {
    for kicked in [false, true] {
        let mut s = five_color_setup(&["Aang's Journey", "Gray Ogre"]);
        cast(&mut s, "Aang's Journey");
        assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
        if kicked {
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        spend_colorless(&mut s);
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        let offered = offered_cards(&s);
        assert_eq!(offered.len(), 80, "every basic land, no Gray Ogre");
        assert!(offered.iter().all(|c| s.game().state[*c].types.is_land()));
        choose(
            &mut s,
            |a| matches!(a, Action::SelectCard { object, .. } if *object == offered[0]),
        );
        if kicked {
            // No Shrine matches, so the second search asks nothing.
            assert_ne!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
            assert!(offered_cards(&s).is_empty());
        }
        settle(&mut s);
        assert_eq!(zone_of(&s, offered[0]), Some(ZoneType::Hand));
        s.assert_life(0, 22);
    }
}

/// Aang's entry airbends up to one other nonland permanent; casting a Lesson
/// gives Aang lifelink until end of turn.
#[test]
fn aang_airbends_another_permanent_and_gains_lifelink_from_lessons() {
    let mut s = five_color_setup(&["Aang, the Last Airbender", "Airbending Lesson", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let land = s.force_permanent_on_battlefield(1, "Plains");
    let ogre_card = card_of(&s, ogre);
    cast(&mut s, "Aang, the Last Airbender");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let aang = s.battlefield_permanents_named(0, "Aang, the Last Airbender")[0];
    let targets = offered_targets(&s);
    assert!(targets.contains(&Target::Permanent(ogre)));
    assert!(!targets.contains(&Target::Permanent(aang)));
    assert!(!targets.contains(&Target::Permanent(land)));
    assert!(s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::Decline { .. })));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Exile));

    assert!(!keywords(&s, aang).has(Keyword::Lifelink));
    let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Airbending Lesson");
    assert!(s.choose_target(Target::Permanent(blocker)));
    // The cast trigger resolves above the Lesson.
    settle(&mut s);
    assert!(keywords(&s, aang).has(Keyword::Lifelink));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!keywords(&s, aang).has(Keyword::Lifelink));
}
#[test]
fn hybrid_discard_is_optional_at_resolution_and_draws_exactly_two() {
    for discard in [false, true] {
        let mut s = five_color_setup(&["Abandon Attachments"]);
        let fodder = library_card(&s, 0, "Plains");
        let fodder = move_card(&mut s, fodder, ZoneType::Hand);
        s.set_player_mana_pool(0, "1R");
        cast(&mut s, "Abandon Attachments");
        s.pass_priority();
        s.pass_priority();
        assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
        let owner = Observation::for_player(s.game(), PlayerId(0));
        let other = Observation::for_player(s.game(), PlayerId(1));
        assert!(owner.agent_cards.iter().any(|c| c.name == "Plains"));
        assert!(!other
            .opponent_cards
            .iter()
            .any(|c| c.name == "Plains" && c.zone == ZoneType::Hand));
        let index = s
            .action_space()
            .actions
            .iter()
            .position(|a| {
                if discard {
                    matches!(a,Action::SelectCard {object,..} if *object==fodder)
                } else {
                    matches!(a, Action::Decline { .. })
                }
            })
            .unwrap();
        s.step_action(index);
        settle(&mut s);
        assert_eq!(s.zone_size(0, ZoneType::Hand), if discard { 2 } else { 1 });
        assert_eq!(
            zone_of(&s, fodder),
            Some(if discard {
                ZoneType::Graveyard
            } else {
                ZoneType::Hand
            })
        );
    }
}

#[test]
fn accumulate_wisdom_look_three_pick_one_rest_to_bottom() {
    let mut s = Scenario::new(
        deck(&[("Island", 24), ("Accumulate Wisdom", 16)]),
        deck(&[("Plains", 40)]),
        71,
    );
    force_lands(&mut s, 0, "Island", 2);
    clear_hand(&mut s, 0);
    s.force_card_in_hand(0, "Accumulate Wisdom");
    s.advance_to_active_step(0, StepKind::Main);
    let top3: Vec<ObjectId> = library(&s, 0).iter().rev().take(3).copied().collect();
    cast_and_resolve(&mut s);

    let space = s.action_space().clone();
    assert_eq!(space.kind, ActionSpaceKind::LookAndSelect);
    // Mandatory pick: three selectable cards, no decline.
    assert_eq!(space.actions.len(), 3);
    assert!(space
        .actions
        .iter()
        .all(|action| action.action_type() == ActionType::SelectCard));

    // Pick the middle looked card.
    let picked = top3[1];
    let index = space
        .actions
        .iter()
        .position(|action| matches!(action, Action::SelectCard { object, .. } if *object == picked))
        .expect("picked card should be selectable");
    s.step_action(index);

    assert_eq!(zone_of(&s, picked), Some(ZoneType::Hand));
    // The owner must choose both possible remainder orders through Commands.
    assert_eq!(s.action_space().actions.len(), 2);
    assert_choice_contract(&s);
    let other = Observation::for_player(s.game(), PlayerId(1));
    assert!(other
        .opponent_cards
        .iter()
        .all(|c| c.zone != ZoneType::Library));
    let root = s.game().clone();
    for skip_trivial in [false, true] {
        for (first, second) in [(top3[0], top3[2]), (top3[2], top3[0])] {
            *s.game_mut() = root.clone();
            s.game_mut().skip_trivial = skip_trivial;
            select_card(&mut s, first);
            if !skip_trivial {
                select_card(&mut s, second);
            }
            let lib = library(&s, 0);
            assert_eq!(&lib[..2], &[second, first]);
            assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        }
    }
}

#[test]
fn accumulate_wisdom_with_three_lessons_takes_all_three_without_decision() {
    let mut s = Scenario::new(
        deck(&[("Island", 24), ("Accumulate Wisdom", 16)]),
        deck(&[("Plains", 40)]),
        72,
    );
    force_lands(&mut s, 0, "Island", 2);
    clear_hand(&mut s, 0);
    // Three Lesson cards in the graveyard (Accumulate Wisdom is a Lesson).
    for _ in 0..3 {
        let object = s
            .game()
            .state
            .zones
            .zone_objects(ZoneType::Library, PlayerId(0))
            .iter()
            .copied()
            .find(|object| s.game().state[object].name == "Accumulate Wisdom")
            .expect("library should contain Accumulate Wisdom");
        s.game_mut()
            .state
            .place_object(object, PlayerId(0), ZoneType::Graveyard);
    }
    s.force_card_in_hand(0, "Accumulate Wisdom");
    s.advance_to_active_step(0, StepKind::Main);
    let top3: Vec<ObjectId> = library(&s, 0).iter().rev().take(3).copied().collect();
    let hand_before = hand(&s, 0).len();
    cast_and_resolve(&mut s);

    // No decision — all three go to hand ("put all three into your hand").
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(hand(&s, 0).len(), hand_before - 1 + 3);
    for object in top3 {
        assert_eq!(zone_of(&s, object), Some(ZoneType::Hand));
    }
    // The resolving Lesson did not count itself (3 in graveyard, not 4,
    // at check time); it is in the graveyard afterwards.
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 4);
}

/// Mode one destroys only an attacking creature; mode two airbends a creature
/// its caster controls, which can then be recast for {2}.
#[test]
fn airbenders_reversal_destroys_an_attacker_or_airbends_your_creature() {
    let mut s = five_color_setup(&["Airbender's Reversal", "Gray Ogre", "Hill Giant"]);
    let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let idle = s.force_permanent_on_battlefield(0, "Hill Giant");
    clear_summoning_sickness(&mut s, attacker);
    clear_summoning_sickness(&mut s, idle);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        choose(&mut s, |a| {
            matches!(a, Action::DeclareAttacker { permanent, attack, .. }
                if attack.is_some() == (*permanent == attacker))
        });
    }
    pass_until(&mut s, ActionSpaceKind::Priority);
    s.set_player_mana_pool(0, "20WWWW");
    cast(&mut s, "Airbender's Reversal");
    choose_mode(&mut s, 0);
    let targets = offered_targets(&s);
    assert!(targets.contains(&Target::Permanent(attacker)));
    assert!(!targets.contains(&Target::Permanent(idle)));
    assert!(s.choose_target(Target::Permanent(attacker)));
    settle(&mut s);
    assert!(s.game().state.permanents[attacker].is_none());

    s.set_player_mana_pool(0, "20WWWW");
    let idle_card = card_of(&s, idle);
    cast(&mut s, "Airbender's Reversal");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(idle)));
    settle(&mut s);
    assert_eq!(zone_of(&s, idle_card), Some(ZoneType::Exile));
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "2");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, idle_card));
}

/// An earthbent land is a creature, so Airbender's Reversal may airbend it.
/// Airbend grants "you may cast", and a land can't be cast (CR 305.9): while
/// earthbend's return trigger waits, the Mountain in exile carries a
/// cast-only grant that viewers don't list and that never plays a land
/// (`flow::action::identity_tests::an_airbent_land_cannot_be_played`).
// Release notes: tla/airbend #5 (CR 701.65a)
#[test]
fn airbending_an_earthbent_land_grants_no_land_play() {
    let mut s = five_color_setup(&["Airbender's Reversal", "Earthbending Lesson"]);
    let mountain = s.force_permanent_on_battlefield(0, "Mountain");
    let land = card_of(&s, mountain);
    cast(&mut s, "Earthbending Lesson");
    assert!(s.choose_target(Target::Permanent(mountain)));
    settle(&mut s);
    assert!(is_land_creature(&s, mountain));
    s.set_player_mana_pool(0, "20WWWW");
    cast(&mut s, "Airbender's Reversal");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(mountain)));
    // Settle only until the Reversal exiles it.
    for _ in 0..20 {
        if zone_of(&s, land) == Some(ZoneType::Exile) {
            break;
        }
        let index = s
            .action_space()
            .actions
            .iter()
            .position(|a| matches!(a, Action::PassPriority { .. }))
            .unwrap_or(0);
        s.step_action(index);
    }
    assert_eq!(zone_of(&s, land), Some(ZoneType::Exile));
    let exiled = now(&s, land);
    let observation = Observation::for_player(s.game(), PlayerId(0));
    let card = observation
        .agent_cards
        .iter()
        .find(|card| card.id == s.game().state[exiled].id.0 as i32)
        .unwrap();
    // A land can't be cast, so the airbend grant permits nothing to list.
    assert!(card.cast_permissions.is_empty());
    // Earthbend returns it to the battlefield, ending the grant.
    settle(&mut s);
    assert!(tapped(
        &s,
        permanent_of(&s, land).expect("earthbent land returned")
    ));
}

/// Airbend exiles the target and lets its owner, and only its owner, cast
/// that exiled card for {2} instead of its mana cost. Lands are not offered.
// Release notes: tla/airbend #1 (CR 701.65a)
#[test]
fn airbending_lesson_exiles_and_owner_recasts_for_two() {
    let mut s = five_color_setup(&["Airbending Lesson", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let land = s.force_permanent_on_battlefield(1, "Mountain");
    let ogre_card = card_of(&s, ogre);
    let hand = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Hand, PlayerId(0))
        .len();
    let lesson = cast(&mut s, "Airbending Lesson");
    assert!(!offered_targets(&s).contains(&Target::Permanent(land)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Exile));
    assert_eq!(
        s.game()
            .state
            .zones
            .zone_objects(ZoneType::Hand, PlayerId(0))
            .len(),
        hand + 1
    );
    assert_eq!(zone_of(&s, lesson), Some(ZoneType::Graveyard));
    // The airbender's controller cannot cast the opponent's card.
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, ogre_card));

    s.advance_to_active_step(1, StepKind::Main);
    // {2} casts Gray Ogre ({2}{R}) from exile.
    s.set_player_mana_pool(1, "2");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, ogre_card));
    cast_card(&mut s, ogre_card);
    assert_eq!(s.game().state.players[1].mana_pool.total(), 0);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 1);
}

/// The permission belongs to the exact exiled object: once the card leaves
/// exile, a later return to exile does not restore it.
#[test]
fn airbend_permission_ends_when_the_card_leaves_exile() {
    let mut s = five_color_setup(&["Airbending Lesson", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    cast(&mut s, "Airbending Lesson");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    s.set_player_mana_pool(0, "2");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, ogre_card));
    let ogre_card = move_card(&mut s, ogre_card, ZoneType::Graveyard);
    let ogre_card = move_card(&mut s, ogre_card, ZoneType::Exile);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, ogre_card));
}

#[test]
fn kyoshi_village_funds_an_exact_cost_with_priority_floats_off() {
    use managym::state::player::ManaFloats;
    let mut s = five_color_unfunded_setup(&["Kyoshi Village", "Healer's Hawk"]);
    let land = s.force_permanent_on_battlefield(0, "Kyoshi Village");
    for (mode, offered) in [(ManaFloats::All, true), (ManaFloats::Usable, false)] {
        s.game_mut().mana_floats[0] = mode;
        assert_eq!(offers_ability(&mut s, land, 1), offered);
    }
    let hawk = move_to_hand(&mut s, "Healer's Hawk");
    assert!(offers_ability(&mut s, land, 1));
    s.game_mut().mana_floats[0] = ManaFloats::Off;
    assert!(!offers_ability(&mut s, land, 1));
    choose(
        &mut s,
        |a| matches!(a, Action::CastSpell { object, .. } if *object == hawk),
    );
    assert!(s.game().pending_choice.is_none());
    settle(&mut s);
    assert!(tapped(&s, land));
    assert_eq!(s.battlefield_permanents_named(0, "Healer's Hawk").len(), 1);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
}

#[test]
fn kyoshi_payment_and_priority_floats_are_independent() {
    use managym::state::player::{ManaFloats, ManaPayment};
    for payment in [ManaPayment::Manual, ManaPayment::Auto] {
        for floats in [ManaFloats::Off, ManaFloats::Usable, ManaFloats::All] {
            let mut s = five_color_unfunded_setup(&["Kyoshi Village", "Healer's Hawk"]);
            let land = s.force_permanent_on_battlefield(0, "Kyoshi Village");
            let hawk = move_to_hand(&mut s, "Healer's Hawk");
            s.game_mut().mana_payment[0] = payment;
            s.game_mut().mana_floats[0] = floats;
            assert_eq!(offers_ability(&mut s, land, 1), floats != ManaFloats::Off);
            choose(
                &mut s,
                |a| matches!(a, Action::CastSpell { object, .. } if *object == hawk),
            );
            if payment == ManaPayment::Manual && floats != ManaFloats::Off {
                activate(&mut s, land, 1);
            }
            assert!(tapped(&s, land));
            settle(&mut s);
            assert_eq!(s.battlefield_permanents_named(0, "Healer's Hawk").len(), 1);
        }
    }
}

#[test]
fn a_deliberate_kyoshi_float_keeps_both_colors_with_automatic_payment() {
    use managym::state::player::{ManaFloats, ManaPayment};
    for (index, color) in ["G", "W"].into_iter().enumerate() {
        let mut s = five_color_unfunded_setup(&["Kyoshi Village"]);
        let land = s.force_permanent_on_battlefield(0, "Kyoshi Village");
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.game_mut().mana_floats[0] = ManaFloats::All;
        activate(&mut s, land, 1);
        assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
        assert_eq!(s.action_space().actions.len(), 2);
        choose_mode(&mut s, index);
        assert_eq!(s.game().state.players[0].mana_pool, Mana::parse(color));
    }
}

#[test]
fn treasure_float_is_a_usable_sacrifice_even_without_a_mana_spend() {
    use managym::state::player::ManaFloats;
    let mut s = five_color_unfunded_setup(&[]);
    let token = s
        .game_mut()
        .create_token("token.treasure", PlayerId(0))
        .unwrap();
    for (mode, offered) in [
        (ManaFloats::Off, false),
        (ManaFloats::Usable, true),
        (ManaFloats::All, true),
    ] {
        s.game_mut().mana_floats[0] = mode;
        assert_eq!(offers_ability(&mut s, token, 0), offered);
    }
}

#[test]
fn draw_lands_enter_tapped_supply_either_color_and_sacrifice_for_one_card() {
    let lands = [
        ("Airship Engine Room", "UR"),
        ("Boiling Rock Prison", "BR"),
        ("Foggy Bottom Swamp", "BG"),
        ("Kyoshi Village", "GW"),
        ("Meditation Pools", "GU"),
        ("Misty Palms Oasis", "WB"),
        ("North Pole Gates", "WU"),
        ("Omashu City", "RG"),
        ("Serpent's Pass", "UB"),
        ("Sun-Blessed Peak", "RW"),
    ];
    for (name, colors) in lands {
        for color in colors.chars() {
            let spell = match color {
                'W' => "Healer's Hawk",
                'U' => "Wind Drake",
                'B' => "Typhoid Rats",
                'R' => "Raging Goblin",
                'G' => "Llanowar Elves",
                _ => unreachable!(),
            };
            let mut s = five_color_setup(&[name, spell]);
            let land = enter_battlefield(&mut s, name);
            assert!(tapped(&s, land), "{name} enters tapped");
            s.set_player_mana_pool(0, if color == 'U' { "2" } else { "0" });
            let id = library_card(&s, 0, spell);
            let id = move_card(&mut s, id, ZoneType::Hand);
            s.game_mut().scenario_refresh_priority().unwrap();
            assert!(!can_cast(&s, id));
            s.game_mut().state.permanents[land].as_mut().unwrap().tapped = false;
            s.game_mut().scenario_refresh_priority().unwrap();
            choose(
                &mut s,
                |a| matches!(a,Action::CastSpell{object,..} if *object==id),
            );
            settle(&mut s);
            assert!(tapped(&s, land), "{name} pays {color}");
            assert_eq!(
                s.game().state.players[0].mana_pool.total(),
                0,
                "{name} paying {color}"
            );
        }
        let mut s = five_color_setup(&[name]);
        let land = enter_battlefield(&mut s, name);
        s.game_mut().state.permanents[land].as_mut().unwrap().tapped = false;
        s.set_player_mana_pool(0, "4");
        let before = s.zone_size(0, ZoneType::Hand);
        activate(&mut s, land, 0);
        assert!(s.game().state.permanents[land].is_none());
        assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
        settle(&mut s);
        assert_eq!(s.zone_size(0, ZoneType::Hand), before + 1);
    }
}

#[test]
fn allies_at_last_affinity_and_two_attackers() {
    let mut s = Scenario::new(
        deck(&[
            ("Forest", 20),
            ("Allies at Last", 8),
            ("Kyoshi Warriors", 12),
        ]),
        deck(&[("Mountain", 24), ("Gray Ogre", 16)]),
        91,
    );
    let w1 = s.force_permanent_on_battlefield(0, "Kyoshi Warriors");
    let w2 = s.force_permanent_on_battlefield(0, "Kyoshi Warriors");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    // Two Allies -> {2}{G} costs {G}: one forest suffices.
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    clear_hand(&mut s, 0);
    s.force_card_in_hand(0, "Allies at Last");
    let spell = hand(&s, 0)[0];
    s.advance_to_active_step(0, StepKind::Main);

    s.game_mut().state.permanents[forest]
        .as_mut()
        .unwrap()
        .tapped = true;
    s.set_player_mana_pool(0, "3");
    assert!(!castable(&mut s, spell), "affinity cannot pay for green");
    s.game_mut().state.permanents[forest]
        .as_mut()
        .unwrap()
        .tapped = false;
    s.set_player_mana_pool(0, "");
    assert!(castable(&mut s, spell));
    cast_only(&mut s);
    // Requirement 0: up to two creatures you control (+ Decline); two identical warriors fold to one + alias.
    let space = s.action_space().clone();
    assert_eq!(space.kind, ActionSpaceKind::ChooseTarget);
    assert_eq!(space.actions.len(), 2, "folded warrior + decline");
    assert_eq!(
        crate::support::inspect::offered_targets_with_aliases(&s).len(),
        2
    );
    assert!(s.choose_target(Target::Permanent(w1)));
    assert!(s.choose_target(Target::Permanent(w2)));
    // Requirement 1: exactly one creature an opponent controls, no decline.
    let space = s.action_space().clone();
    assert_eq!(space.actions.len(), 1);
    assert!(s.choose_target(Target::Permanent(ogre)));
    // Affinity was applied: the cast succeeded on a single forest.
    assert_eq!(s.game().state.stack_objects.len(), 1);

    s.pass_priority();
    s.pass_priority();
    // Each 3/3 warrior dealt 3 damage to the 2/2 Ogre; it died.
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 0);
    assert_eq!(s.zone_size(1, ZoneType::Graveyard), 1);
    s.assert_life(1, 20);
}

#[test]
fn allies_at_last_up_to_zero_attackers_is_legal() {
    let mut s = Scenario::new(
        deck(&[
            ("Forest", 20),
            ("Allies at Last", 8),
            ("Kyoshi Warriors", 12),
        ]),
        deck(&[("Mountain", 24), ("Gray Ogre", 16)]),
        92,
    );
    let _w1 = s.force_permanent_on_battlefield(0, "Kyoshi Warriors");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    force_lands(&mut s, 0, "Forest", 4);
    clear_hand(&mut s, 0);
    s.force_card_in_hand(0, "Allies at Last");
    s.advance_to_active_step(0, StepKind::Main);

    cast_only(&mut s);
    // Decline immediately: zero attackers chosen.
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    assert!(s.choose_target(Target::Permanent(ogre)));
    s.pass_priority();
    s.pass_priority();
    // Nothing happened; the Ogre survives.
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 1);
}

/// CR 608.2b: a legal source keeps resolution alive, but never licenses damage
/// to an illegal victim. Damage belongs to each remaining legal source.
#[test]
fn allies_at_last_respects_source_and_victim_legality_and_lifelink() {
    for (protect_victim, remove_hawk) in [(false, false), (true, false), (false, true)] {
        let mut s = five_color_setup(&[
            "Allies at Last",
            "Healer's Hawk",
            "Kyoshi Warriors",
            "Wall of Stone",
        ]);
        let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk");
        let warrior = s.force_permanent_on_battlefield(0, "Kyoshi Warriors");
        let victim = s.force_permanent_on_battlefield(1, "Wall of Stone");
        // One Ally reduces {2}{G} to {1}{G}; non-Allies do not reduce it.
        s.set_player_mana_pool(0, "1G");
        let life = s.life(0);
        cast(&mut s, "Allies at Last");
        assert!(s.choose_target(Target::Permanent(hawk)));
        assert!(s.choose_target(Target::Permanent(warrior)));
        assert!(s.choose_target(Target::Permanent(victim)));
        assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
        if protect_victim {
            until_end_of_turn(
                &mut s,
                victim,
                Modification::AddKeywords(Keywords::of(&[Keyword::Hexproof])),
            );
        }
        if remove_hawk {
            let object = s.game().state.permanents[hawk].as_ref().unwrap().object;
            move_card(&mut s, object, ZoneType::Hand);
        }
        settle(&mut s);
        let damage = if protect_victim {
            0
        } else if remove_hawk {
            3
        } else {
            4
        };
        assert_eq!(
            s.game().state.permanents[victim].as_ref().unwrap().damage,
            damage
        );
        assert_eq!(s.life(0), life + i32::from(!protect_victim && !remove_hawk));
        assert!(s.game().state.stack_objects.is_empty());
    }
}

#[test]
fn allies_at_last_can_choose_one_source_and_uses_its_current_power() {
    let mut s = five_color_setup(&["Allies at Last", "Healer's Hawk", "Wall of Stone"]);
    let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk");
    let _unchosen = s.force_permanent_on_battlefield(0, "Healer's Hawk");
    let victim = s.force_permanent_on_battlefield(1, "Wall of Stone");
    s.set_player_mana_pool(0, "2G");
    let life = s.life(0);
    cast(&mut s, "Allies at Last");
    assert!(s.choose_target(Target::Permanent(hawk)));
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    assert!(s.choose_target(Target::Permanent(victim)));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    set_counters(&mut s, hawk, CounterKind::PlusOnePlusOne, 2);
    settle(&mut s);
    assert_eq!(
        s.game().state.permanents[victim].as_ref().unwrap().damage,
        3
    );
    assert_eq!(s.life(0), life + 3);
}

/// The automatic payer spends mana that only this kind of spell can use
/// before ordinary mana that pays the same pip, so the ordinary mana is what
/// stays in the pool.
#[test]
fn automatic_payment_spends_ally_only_mana_before_ordinary_mana() {
    let ally = ManaRestriction::only(["Ally"], ["Ally"]);
    let mut s = five_color_setup(&["Jasmine Dragon Tea Shop", "Rebellious Captives"]);
    s.allow_priority_floats();
    let shop = s.force_permanent_on_battlefield(0, "Jasmine Dragon Tea Shop");
    s.set_player_mana_pool(0, "");
    activate(&mut s, shop, 0);
    choose_mode(&mut s, 4);
    assert_eq!(pool(&s).restricted_of(&ally), [0, 0, 0, 0, 1, 0]);
    // Two ordinary green beside it: {1}{G} needs two of the three units.
    s.game_mut().state.players[0].mana_pool.add(
        &Mana {
            mana: [0, 0, 0, 0, 2, 0],
            ..Default::default()
        },
        None,
    );
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let captives = library_card(&s, 0, "Rebellious Captives");
    let captives = move_card(&mut s, captives, ZoneType::Hand);
    crate::support::play::cast_card(&mut s, captives);
    let spell = crate::support::inspect::top_spell(&s);
    assert_eq!(spell.spent.total(), 2);
    let from_shop = spell
        .spent
        .mana()
        .iter()
        .filter(|unit| {
            unit.source
                .is_some_and(|origin| origin.object == card_of(&s, shop))
        })
        .count();
    assert_eq!(from_shop, 1, "the Ally-only unit paid");
    assert_eq!(pool(&s).restricted_of(&ally), [0; 6]);
    assert_eq!(pool(&s).total(), 1, "one ordinary green is left");
}

/// Restricted mana (CR 106.6) pays for Ally spells and abilities of Ally
/// sources, and nothing else.
#[test]
fn jasmine_dragon_tea_shop_mana_pays_only_ally_spells_and_ally_abilities() {
    let ally = ManaRestriction::only(["Ally"], ["Ally"]);
    let mut s = five_color_setup(&[
        "Jasmine Dragon Tea Shop",
        "Rebellious Captives",
        "Gray Ogre",
    ]);
    s.allow_priority_floats();
    let shop = s.force_permanent_on_battlefield(0, "Jasmine Dragon Tea Shop");
    s.set_player_mana_pool(0, "");
    activate(&mut s, shop, 0);
    choose_mode(&mut s, 4);
    assert_eq!(pool(&s).restricted_of(&ally), [0, 0, 0, 0, 1, 0]);
    s.game_mut().state.players[0].mana_pool.add(
        &Mana {
            mana: [0, 0, 0, 1, 0, 1],
            ..Default::default()
        },
        None,
    );
    let captives = library_card(&s, 0, "Rebellious Captives");
    let ogre = library_card(&s, 0, "Gray Ogre");
    let captives = move_card(&mut s, captives, ZoneType::Hand);
    let ogre = move_card(&mut s, ogre, ZoneType::Hand);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        !can_cast(&s, ogre),
        "{{2}}{{R}} cannot use the restricted green"
    );
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, captives));

    let mut s = five_color_setup(&[
        "Jasmine Dragon Tea Shop",
        "Rebellious Captives",
        "Waterbending Scroll",
    ]);
    s.allow_priority_floats();
    let shop = s.force_permanent_on_battlefield(0, "Jasmine Dragon Tea Shop");
    let captives = s.force_permanent_on_battlefield(0, "Rebellious Captives");
    let scroll = s.force_permanent_on_battlefield(0, "Waterbending Scroll");
    s.set_player_mana_pool(0, "");
    activate(&mut s, shop, 0);
    choose_mode(&mut s, 0);
    s.game_mut().state.players[0].mana_pool.add(
        &Mana {
            mana: [0, 0, 0, 0, 0, 5],
            ..Default::default()
        },
        None,
    );
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        !can_activate(&s, scroll),
        "a non-Ally ability cannot use it"
    );
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_activate(&s, captives));
    activate(&mut s, captives, 0);
    assert!(s.choose_target(Target::Permanent(shop)));
    settle(&mut s);
    assert_eq!(pool(&s).total(), 0, "the Ally ability spent all six");
    assert_eq!(counters(&s, captives), 2);
}

/// Avatar Enthusiasts on player 0's battlefield; both decks hold Allies and a non-Ally.
fn enthusiasts_scenario() -> (Scenario, PermanentId) {
    let list = deck(&[
        ("Plains", 20),
        ("Avatar Enthusiasts", 8),
        ("South Pole Voyager", 8),
        ("Gray Ogre", 4),
    ]);
    let mut s = Scenario::new(list.clone(), list, 11);
    let enthusiasts = s.force_permanent_on_battlefield(0, "Avatar Enthusiasts");
    (s, enthusiasts)
}

/// Avatar Enthusiasts gets a +1/+1 counter when another Ally enters under
/// its controller's control...
#[test]
fn avatar_enthusiasts_counter_when_another_ally_enters() {
    let (mut s, enthusiasts) = enthusiasts_scenario();
    assert_eq!(counters(&s, enthusiasts), 0);

    enters_battlefield_with_triggers(&mut s, 0, "South Pole Voyager");
    resolve_until_priority(&mut s);

    assert_eq!(counters(&s, enthusiasts), 1);
    // Counters contribute to P/T: 2/2 base + 1 counter = 3/3.
    assert_eq!(s.game().characteristics(enthusiasts).power, 3);
    assert_eq!(s.game().characteristics(enthusiasts).toughness, 3);
}

/// ...but NOT when a non-Ally creature enters...
#[test]
fn avatar_enthusiasts_no_counter_for_non_ally() {
    let (mut s, enthusiasts) = enthusiasts_scenario();

    enters_battlefield_with_triggers(&mut s, 0, "Gray Ogre");
    resolve_until_priority(&mut s);

    assert_eq!(counters(&s, enthusiasts), 0);
}

/// Avatar's Wrath spares its optional target, airbends every other creature,
/// exiles itself, and stops opponents casting from outside their hands until
/// its caster's next turn; the caster may recast their own creatures at once.
#[test]
fn avatars_wrath_spares_one_and_restricts_opponents_until_your_next_turn() {
    let mut s = five_color_setup(&["Avatar's Wrath", "Gray Ogre", "Craw Wurm"]);
    let spared = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let own = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let land = s.force_permanent_on_battlefield(1, "Forest");
    let (own_card, wurm_card) = (card_of(&s, own), card_of(&s, wurm));
    let wrath = cast(&mut s, "Avatar's Wrath");
    assert!(s.choose_target(Target::Permanent(spared)));
    settle(&mut s);
    assert!(s.game().state.permanents[spared].is_some());
    assert!(s.game().state.permanents[land].is_some());
    assert_eq!(zone_of(&s, own_card), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, wurm_card), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, wrath), Some(ZoneType::Exile));
    let caster = Observation::for_player(s.game(), PlayerId(0));
    assert_eq!(caster.agent.hand_only_until, None);
    assert_eq!(caster.opponent.hand_only_until, Some(caster.agent.id));

    s.set_player_mana_pool(0, "2");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, own_card));

    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "20GGGG");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, wurm_card));
    let opponent = Observation::for_player(s.game(), PlayerId(1));
    assert_eq!(opponent.agent.hand_only_until, Some(opponent.opponent.id));

    s.advance_to_active_step(0, StepKind::Main);
    let opponent = Observation::for_player(s.game(), PlayerId(1));
    assert_eq!(opponent.agent.hand_only_until, None);
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "2");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, wurm_card));
}

#[test]
fn avatars_wrath_airbends_once_for_a_nonempty_exile_batch() {
    for victims in [0, 2] {
        let mut s = five_color_unfunded_setup(&["Avatar Aang", "Avatar's Wrath", "Gray Ogre"]);
        let aang = s.force_permanent_on_battlefield(0, "Avatar Aang");
        let exiled: Vec<_> = (0..victims)
            .map(|_| {
                let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
                card_of(&s, ogre)
            })
            .collect();
        s.set_player_mana_pool(0, "2WW");
        let wrath = cast(&mut s, "Avatar's Wrath");
        assert!(s.choose_target(Target::Permanent(aang)));
        resolve_top(&mut s);
        assert_eq!(zone_of(&s, wrath), Some(ZoneType::Exile));
        assert!(exiled
            .iter()
            .all(|&card| zone_of(&s, card) == Some(ZoneType::Exile)));
        assert_eq!(s.game().state.stack_objects.len(), usize::from(victims > 0));
        let hand_before = hand(&s, 0).len();
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), hand_before + usize::from(victims > 0));
    }
}

/// Azula's opponent exiles a nontoken creature and then a nonland graveyard
/// card; on your turn you may cast either with any type of mana. Their
/// creature enters under your control (CR 110.2) and, when it dies, goes to
/// its owner's graveyard.
#[test]
fn azula_has_the_opponent_exile_and_casts_with_any_mana() {
    let mut s = five_color_setup(&["Azula, Cunning Usurper", "Lightning Strike", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = s.game().state.permanents[ogre].as_ref().unwrap().object;
    let strike = library_card(&s, 1, "Lightning Strike");
    let strike = move_card(&mut s, strike, ZoneType::Graveyard);
    cast(&mut s, "Azula, Cunning Usurper");
    spend_colorless(&mut s);
    advance_targeting_opponent(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::Decline { .. })));
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == ogre_card),
    );
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == strike),
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, strike), Some(ZoneType::Exile));

    for only_type in ["WW", "UU", "BB", "RR", "GG"] {
        let mut branch = s.clone();
        branch.set_player_mana_pool(0, only_type);
        assert!(castable(&mut branch, strike), "{only_type}");
        cast_card(&mut branch, strike);
        assert!(branch.choose_target(Target::Player(PlayerId(1))));
        settle(&mut branch);
        branch.assert_life(1, 17);
        assert_eq!(pool(&branch).total(), 0);
    }

    s.set_player_mana_pool(0, "2");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, ogre_card));
    assert!(can_cast(&s, strike));
    cast_card(&mut s, strike);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert_eq!(zone_of(&s, strike), Some(ZoneType::Stack));
    settle(&mut s);
    s.assert_life(1, 17);
    assert_eq!(pool(&s).total(), 0);
    assert_eq!(zone_of(&s, strike), Some(ZoneType::Graveyard));
    s.set_player_mana_pool(0, "2");
    assert!(
        !castable(&mut s, strike),
        "the exile permission cannot cast it again"
    );

    // Gray Ogre ({2}{R}) for three colorless: it enters under your control.
    s.set_player_mana_pool(0, "3");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, ogre_card));
    cast_card(&mut s, ogre_card);
    settle(&mut s);
    let ogre_card = now(&s, ogre_card);
    let stolen = permanent_of(&s, ogre_card).expect("Ogre on battlefield");
    let permanent = s.game().state.permanents[stolen].as_ref().unwrap();
    assert_eq!(permanent.controller, PlayerId(0));
    assert_eq!(s.game().state[ogre_card].owner, PlayerId(1));
    assert!(s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Battlefield, PlayerId(0))
        .contains(ogre_card));
    let observation = Observation::for_player(s.game(), PlayerId(0));
    let id = s.game().state[ogre_card].id.0 as i32;
    assert!(observation
        .agent_permanents
        .iter()
        .any(|p| p.id == permanent.id.0 as i32));
    assert!(observation
        .agent_permanents
        .iter()
        .any(|p| p.object_id == Some(id)));

    // It dies into its owner's graveyard.
    s.set_player_mana_pool(0, "1R");
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(stolen)));
    settle(&mut s);
    assert!(s
        .game()
        .state
        .zones
        .contains(now(&s, ogre_card), ZoneType::Graveyard, PlayerId(1)));
}

/// Azula's any-type spending applies to the total cost (CR 601.2h), after
/// reductions and additional costs settle it (CR 601.2f): an exiled
/// Lightning Strike ({1}{R}) under Glamdring on a 2/2 costs {R}, so one mana
/// of any type, never nothing; a kicked Into the Roil ({1}{U} + {1}{U})
/// takes four colorless.
#[test]
fn azula_spends_any_mana_on_the_cost_after_reductions_and_kicker() {
    use managym::state::player::ManaPayment;
    let exiled_by_azula = |spell: &str| {
        let mut s = five_color_setup(&[
            "Azula, Cunning Usurper",
            "Lightning Strike",
            "Into the Roil",
            "Alchemist's Retrieval",
            "Gray Ogre",
            "Glamdring, Foe-hammer",
        ]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let ogre_card = s.game().state.permanents[ogre].as_ref().unwrap().object;
        let card = library_card(&s, 1, spell);
        let card = move_card(&mut s, card, ZoneType::Graveyard);
        cast(&mut s, "Azula, Cunning Usurper");
        spend_colorless(&mut s);
        advance_targeting_opponent(&mut s, ActionSpaceKind::LookAndSelect);
        choose(
            &mut s,
            |a| matches!(a, Action::SelectCard { object, .. } if *object == ogre_card),
        );
        choose(
            &mut s,
            |a| matches!(a, Action::SelectCard { object, .. } if *object == card),
        );
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        (s, card)
    };

    let (mut s, strike) = exiled_by_azula("Lightning Strike");
    let glamdring = s
        .game_mut()
        .scenario_force_battlefield(PlayerId(0), "Glamdring, Foe-hammer", true)
        .unwrap();
    let bearer = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "2");
    activate(&mut s, glamdring, 0);
    assert!(s.choose_target(Target::Permanent(bearer)));
    settle(&mut s);
    s.set_player_mana_pool(0, "");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, strike), "{{R}} remains to pay");
    s.set_player_mana_pool(0, "1");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, strike));
    cast_card(&mut s, strike);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    settle(&mut s);
    s.assert_life(1, 17);

    let (mut s, roil) = exiled_by_azula("Into the Roil");
    let target = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "4");
    cast_card(&mut s, roil);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert!(s.choose_target(Target::Permanent(target)));
    assert!(top_spell(&s).kicked);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    let drawn = hand(&s, 0).len();
    settle(&mut s);
    assert!(s.game().state.permanents[target].is_none());
    assert_eq!(hand(&s, 0).len(), drawn + 1, "kicked: draw a card");

    let (mut s, retrieval) = exiled_by_azula("Alchemist's Retrieval");
    let ours = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let mut unpaid = s.clone();
    unpaid.set_player_mana_pool(0, "");
    assert!(!castable(&mut unpaid, retrieval));
    s.set_player_mana_pool(0, "2");
    assert_eq!(
        crate::support::play::cast_profiles(&mut s, retrieval),
        [SpellProfile::Front, SpellProfile::Swapped(TextSwap::Cleave)]
    );
    let mut normal = s.clone();
    crate::support::play::cast_profile(&mut normal, retrieval, SpellProfile::Front);
    assert!(!offered_targets(&normal).contains(&Target::Permanent(theirs)));
    assert!(normal.choose_target(Target::Permanent(ours)));
    assert_eq!(top_spell(&normal).spent.mana().len(), 1);
    crate::support::play::cast_profile(&mut s, retrieval, SpellProfile::Swapped(TextSwap::Cleave));
    assert!(s.choose_target(Target::Permanent(theirs)));
    assert_eq!(top_spell(&s).spent.mana().len(), 2);
    settle(&mut s);
    assert!(s.game().state.permanents[theirs].is_none());
}

#[test]
fn badgermole_cub_rewards_only_the_mana_ability_sources_own_tap_cost() {
    use managym::state::ability::PaymentCost;
    use managym::state::predicate::CardPredicate;

    for tap_source in [false, true] {
        let mut s =
            five_color_unfunded_setup(&["Badgermole Cub", "Supportive Parents", "Gray Ogre"]);
        let cub = s.force_permanent_on_battlefield(0, "Badgermole Cub");
        let parents = s.force_permanent_on_battlefield(0, "Supportive Parents");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        clear_summoning_sickness(&mut s, parents);
        if tap_source {
            // Same shared-tap cost, with an additional {T} on the source.
            // Exactly one of the three taps should reward the Cub.
            until_end_of_turn(
                &mut s,
                parents,
                Modification::GrantActivated(Box::new(ActivatedAbilityDefinition {
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::tap(CardPredicate::creature(), 2),
                    ],
                    effects: vec![Effect::any_color_mana()],
                    ..Default::default()
                })),
            );
        }
        s.allow_priority_floats();
        activate(&mut s, parents, usize::from(tap_source));
        for helper in [ogre, cub] {
            let card = card_of(&s, helper);
            select_card(&mut s, card);
        }
        choose_mode(&mut s, 1);
        assert_eq!(tapped(&s, parents), tap_source);
        assert!(tapped(&s, cub) && tapped(&s, ogre));
        assert_eq!(*pool(&s), Mana::parse(if tap_source { "UG" } else { "U" }));
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        assert!(s.game().state.stack_objects.is_empty());
    }
}

/// Badgermole Cub earthbends 1 on entering; tapping a creature for mana adds
/// an extra {G}.
#[test]
fn badgermole_cub_earthbends_and_adds_green_when_a_creature_taps_for_mana() {
    let mut s = five_color_setup(&["Badgermole Cub", "Hermitic Herbalist"]);
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    cast(&mut s, "Badgermole Cub");
    // The generic pip is an explicit spending choice from this mixed pool.
    assert_choice_contract(&s);
    spend_named(&mut s, |label| label.contains("{C}"));
    assert_eq!(*pool(&s), Mana::parse("19WWWWUUUUBBBBRRRRGGG"));
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(forest)));
    settle(&mut s);
    assert_eq!(counters(&s, forest), 1);
    assert!(is_land_creature(&s, forest));

    let herbalist = s.force_permanent_on_battlefield(0, "Hermitic Herbalist");
    clear_summoning_sickness(&mut s, herbalist);
    s.set_player_mana_pool(0, "0");
    s.allow_priority_floats();
    activate(&mut s, herbalist, 0);
    choose_mode(&mut s, 1);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(*pool(&s), Mana::parse("UG"));
    // Each unit keeps the object that produced it: the Herbalist's chosen
    // output, and the Cub's triggered bonus.
    let produced_by = |color| {
        let origins: Vec<_> = s.game().state.players[0]
            .mana_pool
            .origins(None, color)
            .collect();
        assert_eq!(origins.len(), 1);
        let origin = origins[0].expect("an object produced it");
        assert_eq!(
            s.game().state[origin.object].definition_id,
            origin.definition
        );
        s.game().state[origin.object].name.clone()
    };
    assert_eq!(produced_by(Color::Blue), "Hermitic Herbalist");
    assert_eq!(produced_by(Color::Green), "Badgermole Cub");
}

fn pool(s: &Scenario) -> &managym::state::mana::Mana {
    &s.game().state.players[0].mana_pool
}

/// The mana ability may be activated once each turn (CR 602.5b); the count
/// resets on the next turn.
#[test]
fn barrels_of_blasting_jelly_filters_one_mana_once_each_turn() {
    let mut s = five_color_setup(&["Barrels of Blasting Jelly"]);
    s.allow_priority_floats();
    let barrels = s.force_permanent_on_battlefield(0, "Barrels of Blasting Jelly");
    s.set_player_mana_pool(0, "CC");
    activate(&mut s, barrels, 0);
    choose_mode(&mut s, 3);
    assert_eq!(pool(&s).mana, [0, 0, 0, 1, 0, 1]);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, barrels), "once this turn");

    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "C");
    activate(&mut s, barrels, 0);
    choose_mode(&mut s, 0);
    assert_eq!(pool(&s).mana, [1, 0, 0, 0, 0, 0]);
}

#[test]
fn barrels_of_blasting_jelly_sacrifices_to_deal_five_to_a_creature() {
    let mut s = five_color_setup(&["Barrels of Blasting Jelly", "Craw Wurm"]);
    let barrels = s.force_permanent_on_battlefield(0, "Barrels of Blasting Jelly");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let object = s.game().state.permanents[barrels].as_ref().unwrap().object;
    s.set_player_mana_pool(0, "4");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!s.action_space().actions.iter().any(|a| matches!(
        a,
        Action::ActivateAbility {
            ability_index: 1,
            ..
        }
    )));
    s.set_player_mana_pool(0, "5");
    activate(&mut s, barrels, 1);
    let targets = offered_targets(&s);
    assert!(targets.contains(&Target::Permanent(wurm)));
    assert!(!targets.contains(&Target::Player(PlayerId(1))));
    assert!(s.choose_target(Target::Permanent(wurm)));
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert_eq!(
        zone_of(&s, object),
        Some(ZoneType::Graveyard),
        "sacrificed as a cost"
    );
    settle(&mut s);
    assert!(
        s.game().state.permanents[wurm].is_none(),
        "5 damage kills the 6/4"
    );
}

fn cycling_index(s: &Scenario, object: ObjectId) -> usize {
    s.game().state[object]
        .activated_abilities
        .iter()
        .position(|ability| ability.discards_source())
        .unwrap()
}

/// Landcycling (CR 702.29e) functions only from hand: {2} and discarding the
/// card are costs, the search offers only cards of the land subtype, and the
/// found card is revealed into hand before the library is shuffled.
#[test]
fn landcyclers_discard_for_two_and_find_their_basic_type() {
    for (name, subtype) in [
        ("Canyon Crawler", "Swamp"),
        ("Mongoose Lizard", "Mountain"),
        ("Saber-Tooth Moose-Lion", "Forest"),
        ("Giant Koi", "Island"),
        ("Rabaroo Troop", "Plains"),
    ] {
        let mut s = five_color_setup(&[name]);
        let object = move_from_library(&mut s, 0, name, ZoneType::Hand);
        s.set_player_mana_pool(0, "1");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(!can_activate_card(&s, object), "{name} costs {{2}}");
        s.set_player_mana_pool(0, "2");
        // Programs compile in key order; cycling is the card's only hand ability.
        let index = cycling_index(&s, object);
        activate_card(&mut s, object, index);
        assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
        assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard), "{name}");
        // The receipt names the card as it was in hand when discarded.
        let [StackObject::ActivatedAbility(cycling)] = s.game().state.stack_objects.as_slice()
        else {
            panic!("{name}: one cycling ability")
        };
        assert_eq!(
            cycling
                .paid
                .contributed(How::Discarded, Toward::Printed)
                .collect::<Vec<_>>(),
            [object]
        );

        let library = s.zone_size(0, ZoneType::Library);
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        let offered: Vec<ObjectId> = s
            .action_space()
            .actions
            .iter()
            .filter_map(|a| match a {
                Action::SelectCard { object, .. } => Some(*object),
                _ => None,
            })
            .collect();
        assert_eq!(offered.len(), 16, "{name}: every {subtype} in the library");
        assert!(offered
            .iter()
            .all(|c| s.game().state[*c].subtypes.iter().any(|t| t == subtype)));
        choose(
            &mut s,
            |a| matches!(a, Action::SelectCard { object, .. } if *object == offered[0]),
        );
        assert_eq!(zone_of(&s, offered[0]), Some(ZoneType::Hand));
        assert_eq!(s.zone_size(0, ZoneType::Library), library - 1);
        let definition = current_object(&s, offered[0]).definition_id;
        assert_eq!(
            s.game().state.players[0].known_hand.get(&definition),
            Some(&1)
        );
        settle(&mut s);

        // On the battlefield the cycling ability does not function.
        let permanent = s.force_permanent_on_battlefield(0, name);
        s.set_player_mana_pool(0, "2");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(!s.action_space().actions.iter().any(|a| matches!(
            a,
            Action::ActivateAbility { permanent: p, ability_index, .. }
                if *p == permanent && *ability_index == index
        )));
    }
}

#[test]
fn canyon_crawler_has_deathtouch_and_makes_food_on_entering() {
    let mut s = five_color_setup(&["Canyon Crawler"]);
    s.set_player_mana_pool(0, "4BB");
    cast(&mut s, "Canyon Crawler");
    settle(&mut s);
    let crawler = s.battlefield_permanents_named(0, "Canyon Crawler")[0];
    assert!(keywords(&s, crawler).has(Keyword::Deathtouch));
    assert_eq!(s.game().characteristics(crawler).pt(), (6, 6));
    let food = s.battlefield_permanents_named(0, "Food Token");
    assert_eq!(food.len(), 1);
    let food_card = s.game().state.permanents[food[0]].as_ref().unwrap().object;
    assert!(s.game().state[food_card].types.is_artifact());
}

/// Dai Li Indoctrination's first mode reveals the opponent's hand (public
/// definition knowledge) and the caster picks a nonland permanent card for
/// them to discard; the second mode earthbends 2.
#[test]
fn dai_li_indoctrination_reveals_a_hand_and_discards_your_pick_or_earthbends_two() {
    let mut s = five_color_setup(&[
        "Dai Li Indoctrination",
        "Gray Ogre",
        "Lightning Strike",
        "Aang's Iceberg",
    ]);
    let ogre = move_from_library(&mut s, 1, "Gray Ogre", ZoneType::Hand);
    let iceberg = move_from_library(&mut s, 1, "Aang's Iceberg", ZoneType::Hand);
    let strike = move_from_library(&mut s, 1, "Lightning Strike", ZoneType::Hand);
    move_from_library(&mut s, 1, "Forest", ZoneType::Hand);
    cast(&mut s, "Dai Li Indoctrination");
    choose_mode(&mut s, 0);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Discard);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), 2);
    assert!(offered.contains(&ogre) && offered.contains(&iceberg));
    assert_eq!(
        s.game().state.players[1].known_hand.values().sum::<u32>(),
        4
    );
    // The chooser observes the offered cards in the opponent's hand.
    let view = managym::agent::observation::Observation::for_player(s.game(), PlayerId(0));
    let seen: Vec<i32> = view.opponent_cards.iter().map(|c| c.id).collect();
    for object in [ogre, iceberg] {
        assert!(seen.contains(&(s.game().state[object].id.0 as i32)));
    }
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == iceberg),
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, iceberg), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, strike), Some(ZoneType::Hand));
    assert_eq!(
        s.game().state.players[1].known_hand.values().sum::<u32>(),
        3
    );

    let forest = s.force_permanent_on_battlefield(0, "Forest");
    cast(&mut s, "Dai Li Indoctrination");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(forest)));
    settle(&mut s);
    assert_eq!(counters(&s, forest), 2);
}

/// A dies trigger still earthbends after its source left the battlefield.
#[test]
fn earth_village_ruffians_earthbends_two_when_it_dies() {
    let mut s = five_color_setup(&["Earth Village Ruffians", "Lightning Strike"]);
    let ruffians = s.force_permanent_on_battlefield(0, "Earth Village Ruffians");
    let swamp = s.force_permanent_on_battlefield(0, "Swamp");
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(ruffians)));
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.game().state.permanents[ruffians].is_none());
    assert_eq!(offered_targets(&s), vec![Target::Permanent(swamp)]);
    assert!(s.choose_target(Target::Permanent(swamp)));
    settle(&mut s);
    assert!(is_land_creature(&s, swamp));
    assert_eq!(counters(&s, swamp), 2);
}

/// Hybrid {B/G} is payable with either color.
#[test]
fn earth_village_ruffians_hybrid_cost_accepts_black_or_green() {
    for pool in ["2B", "2G"] {
        let mut s = five_color_setup(&["Earth Village Ruffians"]);
        s.set_player_mana_pool(0, pool);
        cast(&mut s, "Earth Village Ruffians");
        assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
        settle(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(0, "Earth Village Ruffians")
                .len(),
            1
        );
    }
}

fn is_land_creature(s: &Scenario, id: PermanentId) -> bool {
    s.game().characteristics(id).is_animated
}

/// Earthbend N: only lands you control are offered; the land becomes a 0/0
/// creature that is still a land, with N +1/+1 counters.
// Release notes: tla/earthbend #1 (CR 701.66a)
#[test]
fn earthbending_lesson_animates_only_an_own_land_with_four_counters() {
    let mut s = five_color_setup(&["Earthbending Lesson"]);
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    let opposing = s.force_permanent_on_battlefield(1, "Forest");
    cast(&mut s, "Earthbending Lesson");
    let targets = offered_targets(&s);
    assert!(targets.contains(&Target::Permanent(forest)));
    assert!(!targets.contains(&Target::Permanent(opposing)));
    assert!(s.choose_target(Target::Permanent(forest)));
    settle(&mut s);
    assert!(is_land_creature(&s, forest));
    assert_eq!(counters(&s, forest), 4);
    assert_eq!(s.game().characteristics(forest).pt(), (4, 4));
    assert!(keywords(&s, forest).has(Keyword::Haste));
    let land = card_of(&s, forest);
    for destination in [ZoneType::Graveyard, ZoneType::Exile] {
        let mut branch = s.clone();
        move_card(&mut branch, land, destination);
        branch.game_mut().scenario_refresh_priority().unwrap();
        branch.pass_priority();
        settle(&mut branch);
        let returned = permanent_of(&branch, land).expect("earthbent land returned");
        assert!(tapped(&branch, returned));
        assert!(!is_land_creature(&branch, returned));
        assert_eq!(counters(&branch, returned), 0);
    }
}

/// CR 205.3: Cave is a land type, so an earthbent Secret Tunnel is a creature
/// with no creature type, and Honest Work's creature-type replacement
/// (CR 205.1b) keeps the land's Cave subtype.
#[test]
fn an_earthbent_cave_keeps_its_land_type_out_of_its_creature_types() {
    let mut s = five_color_setup(&["Earthbending Lesson", "Secret Tunnel", "Honest Work"]);
    let tunnel = s.force_permanent_on_battlefield(1, "Secret Tunnel");
    s.advance_to_active_step(1, StepKind::Main);
    let lesson = force_new_card_in_hand(&mut s, 1, "Earthbending Lesson");
    s.set_player_mana_pool(1, "20WWWWUUUUBBBBRRRRGGGG");
    cast_card(&mut s, lesson);
    assert!(s.choose_target(Target::Permanent(tunnel)));
    settle(&mut s);
    assert!(is_land_creature(&s, tunnel));
    let view = s.game().characteristics(tunnel);
    assert!(view.has_subtype("Cave"));
    assert!(view.creature_types.is_empty(), "{:?}", view.creature_types);

    s.advance_to_active_step(0, StepKind::Main);
    enchant(&mut s, "Honest Work", "U", tunnel);
    let view = s.game().characteristics(tunnel);
    assert!(view.has_subtype("Cave"), "{:?}", view.subtypes);
    assert!(view.has_subtype("Citizen"));
    assert_eq!(view.creature_types.listed(), ["Citizen".to_string()]);
}

/// Elemental Teachings reveals up to four differently named lands; the
/// opponent chooses two for the graveyard and the rest enter tapped.
#[test]
fn elemental_teachings_finds_distinct_lands_and_the_opponent_bins_two() {
    let mut s = five_color_setup(&["Elemental Teachings"]);
    cast(&mut s, "Elemental Teachings");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let library_rows = |s: &Scenario, viewer: usize| {
        let obs = managym::agent::observation::Observation::for_player(s.game(), PlayerId(viewer));
        obs.agent_cards
            .iter()
            .chain(&obs.opponent_cards)
            .filter(|card| card.zone == ZoneType::Library)
            .count()
    };
    assert_eq!(library_rows(&s, 1), 0, "the search itself is private");
    let mut chosen = Vec::new();
    for name in ["Forest", "Island", "Swamp", "Mountain"] {
        let offered = offered_cards(&s);
        assert!(chosen.iter().all(|c| !offered.contains(c)));
        let object = *offered
            .iter()
            .find(|c| s.game().state[**c].name == name)
            .unwrap();
        if name == "Island" {
            // A second Forest is no longer offered.
            assert!(!offered.iter().any(|c| s.game().state[*c].name == "Forest"));
        }
        choose(
            &mut s,
            |a| matches!(a, Action::SelectCard { object: c, .. } if *c == object),
        );
        chosen.push(object);
    }
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), 4);
    // The four lands are revealed to both players; nothing else in the
    // library is, for either viewer, through the opponent's picks and a fork.
    let revealed_rows = |s: &Scenario, viewer: usize| -> Vec<i32> {
        let obs = managym::agent::observation::Observation::for_player(s.game(), PlayerId(viewer));
        let mut ids: Vec<i32> = obs
            .agent_cards
            .iter()
            .chain(&obs.opponent_cards)
            .filter(|card| card.zone == ZoneType::Library)
            .map(|card| card.id)
            .collect();
        ids.sort_unstable();
        ids
    };
    let mut lands: Vec<i32> = chosen
        .iter()
        .map(|c| s.game().state[*c].id.0 as i32)
        .collect();
    lands.sort_unstable();
    for viewer in [0, 1] {
        assert_eq!(revealed_rows(&s, viewer), lands, "viewer {viewer}");
    }
    let first = chosen[0];
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == first),
    );
    let fork = s.clone();
    for viewer in [0, 1] {
        assert_eq!(
            revealed_rows(&s, viewer),
            lands,
            "viewer {viewer} after a pick"
        );
        assert_eq!(
            revealed_rows(&fork, viewer),
            lands,
            "viewer {viewer} on a fork"
        );
    }
    assert_eq!(offered_cards(&s).len(), 3);
    assert!(!offered_cards(&s).contains(&first));
    let second = chosen[1];
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == second),
    );
    settle(&mut s);
    for viewer in [0, 1] {
        assert!(
            revealed_rows(&s, viewer).is_empty(),
            "viewer {viewer} after the moves"
        );
    }
    for object in &chosen[..2] {
        assert_eq!(zone_of(&s, *object), Some(ZoneType::Graveyard));
    }
    for object in &chosen[2..] {
        assert_eq!(zone_of(&s, *object), Some(ZoneType::Battlefield));
        let id = permanent_of(&s, *object).unwrap();
        assert!(s.game().state.permanents[id].as_ref().unwrap().tapped);
    }

    // If only one or two lands are found, the opponent must bin all of them.
    for count in [1, 2] {
        let mut s = five_color_setup(&["Elemental Teachings"]);
        cast(&mut s, "Elemental Teachings");
        spend_colorless(&mut s);
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        let mut lands = Vec::new();
        for _ in 0..count {
            let land = offered_cards(&s)[0];
            select_card(&mut s, land);
            lands.push(land);
        }
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        settle(&mut s);
        assert!(lands
            .iter()
            .all(|&land| zone_of(&s, land) == Some(ZoneType::Graveyard)));
    }
}

/// Printed flashback (CR 702.34): the graveyard copy costs {8}{R}, may be cast
/// at instant speed on either turn, and is exiled as it resolves.
#[test]
fn fire_nation_attacks_makes_firebending_soldiers_and_flashes_back_once() {
    let mut s = five_color_setup(&["Fire Nation Attacks"]);
    s.set_player_mana_pool(0, "4R");
    let spell = cast(&mut s, "Fire Nation Attacks");
    settle(&mut s);
    let soldiers = s.battlefield_permanents_named(0, "Soldier Token");
    assert_eq!(soldiers.len(), 2);
    assert_eq!(s.game().characteristics(soldiers[0]).pt(), (2, 2));
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));

    // {4}{R} pays the printed cost but not the flashback cost.
    s.set_player_mana_pool(0, "4R");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, spell));

    // On the opponent's turn, with priority, the instant flashes back.
    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    s.set_player_mana_pool(0, "8R");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, spell));
    cast_card(&mut s, spell);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Soldier Token").len(), 4);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Exile));
}

/// Soldier tokens attack for firebending 1: one red mana until end of combat.
#[test]
fn fire_nation_attacks_soldiers_add_red_when_attacking() {
    let mut s = five_color_setup(&["Fire Nation Attacks"]);
    cast(&mut s, "Fire Nation Attacks");
    settle(&mut s);
    let soldiers = s.battlefield_permanents_named(0, "Soldier Token");
    for soldier in &soldiers {
        clear_summoning_sickness(&mut s, *soldier);
    }
    s.set_player_mana_pool(0, "");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    // Attackers are offered one at a time: attack with the first, hold the other.
    choose(&mut s, |a| {
        matches!(
            a,
            Action::DeclareAttacker {
                attack: Some(_),
                ..
            }
        )
    });
    choose(&mut s, |a| {
        matches!(a, Action::DeclareAttacker { attack: None, .. })
    });
    pass_until(&mut s, ActionSpaceKind::Priority);
    while !s.game().state.stack_objects.is_empty() {
        s.pass_priority();
    }
    assert_eq!(s.current_step(), StepKind::DeclareAttackers);
    assert_eq!(combat_red(&s), 1);
}

/// Activation is restricted to its controller's turn; blockers with current
/// power 2 or less cannot block it.
#[test]
fn foggy_swamp_vinebender_grows_on_own_turn_and_evades_small_blockers() {
    let mut s = five_color_setup(&["Foggy Swamp Vinebender", "Gray Ogre", "Hill Giant"]);
    let vinebender = s.force_permanent_on_battlefield(0, "Foggy Swamp Vinebender");
    clear_summoning_sickness(&mut s, vinebender);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let pumped = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    set_counters(&mut s, pumped, CounterKind::PlusOnePlusOne, 1);

    s.set_player_mana_pool(0, "5");
    activate(&mut s, vinebender, 0);
    if s.action_space().kind == ActionSpaceKind::Waterbend {
        assert!(s.take_action_by_type(ActionType::PayCost));
    }
    settle(&mut s);
    assert_eq!(counters(&s, vinebender), 1);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    choose(
        &mut s,
        |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == vinebender),
    );
    for _ in 0..10 {
        if s.action_space().kind == ActionSpaceKind::DeclareBlocker {
            break;
        }
        s.advance_default_action();
    }
    let can_block = |s: &Scenario, blocker: PermanentId| {
        s.action_space().actions.iter().any(|a| {
            matches!(a, Action::DeclareBlocker { blocker: b, attacker: Some(at), .. }
            if *b == blocker && *at == vinebender)
        })
    };
    // Blocker declaration offers one blocker at a time; read every offer.
    let mut seen = Vec::new();
    for _ in 0..3 {
        assert_eq!(s.action_space().kind, ActionSpaceKind::DeclareBlocker);
        for id in [ogre, pumped, giant] {
            if can_block(&s, id) {
                seen.push(id);
            }
        }
        let current = s.action_space().actions.iter().find_map(|a| match a {
            Action::DeclareBlocker { blocker, .. } => Some(*blocker),
            _ => None,
        });
        choose(&mut s, |a| {
            matches!(a, Action::DeclareBlocker { attacker: None, .. })
        });
        if current.is_none() || s.action_space().kind != ActionSpaceKind::DeclareBlocker {
            break;
        }
    }
    assert!(!seen.contains(&ogre));
    assert!(seen.contains(&pumped));
    assert!(seen.contains(&giant));

    // Not on the opponent's turn, even while holding priority there.
    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();
    assert_eq!(s.game().active_player(), PlayerId(1));
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    s.set_player_mana_pool(0, "5");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, vinebender));
}

/// Waterbend {4} may be paid with creature taps (which make no mana); the
/// resolution draws first, then requires a discard from the new hand.
#[test]
fn geyser_leaper_waterbends_to_draw_then_discard() {
    let mut s = five_color_setup(&["Geyser Leaper", "Gray Ogre"]);
    let leaper = s.force_permanent_on_battlefield(0, "Geyser Leaper");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "3");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_activate(&s, leaper));
    activate(&mut s, leaper, 0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Waterbend);
    assert!(s.choose_waterbend_tap(ogre));
    assert!(s.take_action_by_type(ActionType::PayCost));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    assert!(s.game().state.permanents[ogre].as_ref().unwrap().tapped);
    let library = s.zone_size(0, ZoneType::Library);
    pass_until(&mut s, ActionSpaceKind::Discard);
    assert_eq!(s.zone_size(0, ZoneType::Library), library - 1);
    assert_eq!(s.zone_size(0, ZoneType::Hand), 1);
    s.step_action(0);
    assert_eq!(s.zone_size(0, ZoneType::Hand), 0);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 1);
    assert!(s.game().state.stack_objects.is_empty());
}

/// Waterbend {3} may be paid by tapping creatures; the Koi then can't be
/// blocked this turn.
#[test]
fn giant_koi_waterbends_to_become_unblockable() {
    let mut s = five_color_setup(&["Giant Koi", "Gray Ogre"]);
    let koi = s.force_permanent_on_battlefield(0, "Giant Koi");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "2");
    let object = s.game().state.permanents[koi].as_ref().unwrap().object;
    let unblockable = 1 - cycling_index(&s, object);
    activate(&mut s, koi, unblockable);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Waterbend);
    assert!(s.choose_waterbend_tap(ogre));
    assert!(s.take_action_by_type(ActionType::PayCost));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    settle(&mut s);
    assert!(s.game().cant_be_blocked(koi));
}

/// Pass priority, targeting the opponent when a trigger asks, until the
/// action space is `kind`.
fn advance_targeting_opponent(s: &mut Scenario, kind: ActionSpaceKind) {
    for _ in 0..10 {
        match s.action_space().kind {
            current if current == kind => return,
            ActionSpaceKind::ChooseTarget => {
                assert!(s.choose_target(Target::Player(PlayerId(1))));
            }
            _ => s.pass_priority(),
        }
    }
    assert_eq!(s.action_space().kind, kind);
}

/// Hama mills the opponent three, exiles a noncreature nonland card from
/// their graveyard, and lets you cast it on your turn by waterbending its
/// mana value.
#[test]
fn hama_exiles_a_milled_spell_and_casts_it_by_waterbending() {
    let mut s = five_color_setup(&["Hama, the Bloodbender", "Lightning Strike", "Gray Ogre"]);
    let strike = library_card(&s, 1, "Lightning Strike");
    put_on_top(&mut s, strike);
    let helpers: Vec<PermanentId> = (0..2)
        .map(|_| s.force_permanent_on_battlefield(0, "Gray Ogre"))
        .collect();
    cast(&mut s, "Hama, the Bloodbender");
    for _ in 0..3 {
        spend_named(&mut s, |label| label.starts_with("Spend {U}"));
    }
    spend_colorless(&mut s);
    assert_eq!(top_spell(&s).spent.amounts(), [0, 3, 0, 0, 0, 2]);
    advance_targeting_opponent(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(s.zone_size(1, ZoneType::Graveyard), 3);
    assert!(s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::Decline { .. })));
    let strike = now(&s, strike);
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == strike),
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, strike), Some(ZoneType::Exile));

    // Waterbend {2}: both Ogres tap; no mana is spent.
    s.set_player_mana_pool(0, "");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, strike));
    cast_card(&mut s, strike);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Waterbend);
    for helper in &helpers {
        choose(
            &mut s,
            |a| matches!(a, Action::WaterbendTap { permanent, .. } if permanent == helper),
        );
    }
    settle(&mut s);
    s.assert_life(1, 17);
    assert_eq!(zone_of(&s, strike), Some(ZoneType::Graveyard));
    assert_eq!(current_object(&s, strike).owner, PlayerId(1));
}

#[test]
fn lost_days_copies_keep_waterbend_receipts_within_512_facts() {
    let viewer = PlayerId(0);
    let mut s = five_color_setup(&[
        "Hama, the Bloodbender",
        "Lost Days",
        "Mirrorwing Dragon",
        "Gray Ogre",
    ]);
    let lost_days = library_card(&s, 1, "Lost Days");
    put_on_top(&mut s, lost_days);
    let dragon = s.force_permanent_on_battlefield(1, "Mirrorwing Dragon");
    for _ in 0..4 {
        s.force_permanent_on_battlefield(0, "Gray Ogre");
    }
    s.set_player_mana_pool(0, "UUUUU");
    cast(&mut s, "Hama, the Bloodbender");
    advance_targeting_opponent(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, lost_days);
    settle(&mut s);

    let hama = permanent_named(&s, "Hama, the Bloodbender");
    let payer = card_of(&s, hama);
    let definition = s.game().state[payer].definition_id.0;
    s.set_player_mana_pool(0, "4");
    cast_card(&mut s, lost_days);
    assert!(s.choose_target(Target::Permanent(dragon)));
    assert!(s.choose_waterbend_tap(hama));
    assert!(s.take_action_by_type(ActionType::PayCost));
    spend_colorless(&mut s);
    assert_eq!(
        s.game().state.stack_objects.len(),
        2,
        "Lost Days and Mirrorwing's trigger"
    );
    move_card(&mut s, payer, ZoneType::Graveyard);
    resolve_top(&mut s);
    for remaining in (1..=4).rev() {
        let recipients = offered_cards(&s);
        assert_eq!(recipients.len(), remaining);
        select_card(&mut s, recipients[0]);
    }
    assert_eq!(
        s.game().state.stack_objects.len(),
        5,
        "original and four copies"
    );

    let observation = Observation::for_player(s.game(), viewer);
    let label = |name| (TokenKind::Text as u16, name_value(name));
    assert_eq!(observation.continuation.len(), 5);
    for frame in &observation.continuation {
        let tokens = &frame.effect_execution;
        assert!(tokens.contains(&label("contribution")));
        let paid = tokens
            .iter()
            .position(|&token| token == label("paid by"))
            .unwrap();
        let slot = tokens[paid + 1].1;
        assert_eq!(
            frame.effect_execution_references[slot as usize - 1].definition,
            Some(definition)
        );
        assert!(!tokens.contains(&label("pre-event object")));
        assert!(!tokens.contains(&label("last known characteristics")));
    }
    let mut config = ObservationEncoderConfig::default();
    config.layout.limits.facts = 512;
    InputRows::read(&observation, &config).expect("the five Lost Days frames fit in 512 fact rows");

    let actor = s.action_space().player.unwrap();
    let pending = s.game().decision_context(actor).unwrap().pending;
    assert_eq!(
        pending
            .iter()
            .filter(|line| line.starts_with("Paid with:") && line.contains("Hama, the Bloodbender"))
            .count(),
        5
    );
    assert!(!pending
        .iter()
        .any(|line| line.starts_with("Last known Hama")));
}

/// Hama's waterbend {4} for Appeal to Eirdu keeps Appeal's convoke: an
/// artifact that cannot convoke can still waterbend, and a creature may pay
/// {1} by either, which the receipt keeps apart.
#[test]
fn hama_can_waterbend_for_a_spell_with_convoke() {
    let mut s = five_color_setup(&[
        "Hama, the Bloodbender",
        "Appeal to Eirdu",
        "Prophetic Prism",
        "Gray Ogre",
    ]);
    let appeal = library_card(&s, 1, "Appeal to Eirdu");
    put_on_top(&mut s, appeal);
    let ogres: Vec<PermanentId> = (0..2)
        .map(|_| s.force_permanent_on_battlefield(0, "Gray Ogre"))
        .collect();
    s.set_player_mana_pool(0, "UUUUU");
    cast(&mut s, "Hama, the Bloodbender");
    assert_eq!(s.game().state.stack_objects.len(), 1);
    advance_targeting_opponent(&mut s, ActionSpaceKind::LookAndSelect);
    let appeal = now(&s, appeal);
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == appeal),
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, appeal), Some(ZoneType::Exile));
    let prism = s.force_permanent_on_battlefield(0, "Prophetic Prism");
    s.set_player_mana_pool(0, "");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        can_cast(&s, appeal),
        "three creatures and one artifact can waterbend {{4}}"
    );
    let hama = s.battlefield_permanents_named(0, "Hama, the Bloodbender")[0];
    cast_card(&mut s, appeal);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogres[0])));
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    assert_eq!(s.action_space().kind, ActionSpaceKind::Waterbend);
    let tap = |s: &mut crate::support::game::Scenario, tapped: PermanentId| {
        choose(
            s,
            |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == tapped),
        );
    };
    // The Prism only waterbends: it pays at once.
    tap(&mut s, prism);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Waterbend);
    // A creature convokes or waterbends.
    // {1} by convoke is mode 5, {1} of the waterbend part mode 7.
    for (creature, mode) in [(ogres[0], 5), (ogres[1], 7), (hama, 7)] {
        tap(&mut s, creature);
        let choice = tap_pays_choice(&s);
        assert_eq!(choice.focus, [object_public_id(&s, creature)]);
        assert_eq!(choice.modes, [5, 7]);
        if creature == ogres[0] {
            assert_choice_contract(&s);
        }
        let labels = offer_labels(&s);
        assert_eq!(labels.len(), 2, "{labels:?}");
        assert!(labels[0].ends_with("pays {1} (convoke)"), "{labels:?}");
        assert!(labels[1].ends_with("pays {1} (waterbend)"), "{labels:?}");
        choose(
            &mut s,
            |a| matches!(a, Action::ChooseMode { mode: m, .. } if *m == mode),
        );
    }
    let spell = crate::support::inspect::top_spell(&s);
    assert_eq!(spell.spent.total(), 0);
    assert_eq!(
        spell
            .spent
            .contributed(How::Tapped, Toward::Waterbend)
            .collect::<Vec<_>>(),
        [prism, ogres[1], hama].map(|permanent| card_of(&s, permanent))
    );
    assert_eq!(
        spell
            .spent
            .contributed(How::Tapped, Toward::Convoke)
            .collect::<Vec<_>>(),
        [card_of(&s, ogres[0])]
    );
}

/// Hama can exile an opposing noncreature permanent card: cast by
/// waterbending, Prophetic Prism enters under your control, its enters
/// trigger draws for you, and its mana ability is yours to activate.
#[test]
fn hama_casts_an_opponents_artifact_under_your_control() {
    let mut s = five_color_setup(&["Hama, the Bloodbender", "Prophetic Prism", "Gray Ogre"]);
    s.allow_priority_floats();
    let prism = library_card(&s, 1, "Prophetic Prism");
    put_on_top(&mut s, prism);
    let helpers: Vec<PermanentId> = (0..2)
        .map(|_| s.force_permanent_on_battlefield(0, "Gray Ogre"))
        .collect();
    cast(&mut s, "Hama, the Bloodbender");
    for _ in 0..3 {
        spend_named(&mut s, |label| label.starts_with("Spend {U}"));
    }
    spend_colorless(&mut s);
    assert_eq!(top_spell(&s).spent.amounts(), [0, 3, 0, 0, 0, 2]);
    advance_targeting_opponent(&mut s, ActionSpaceKind::LookAndSelect);
    let prism = now(&s, prism);
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == prism),
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, prism), Some(ZoneType::Exile));

    s.set_player_mana_pool(0, "");
    let hands = (
        s.zone_size(0, ZoneType::Hand),
        s.zone_size(1, ZoneType::Hand),
    );
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, prism));
    cast_card(&mut s, prism);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Waterbend);
    for helper in &helpers {
        choose(
            &mut s,
            |a| matches!(a, Action::WaterbendTap { permanent, .. } if permanent == helper),
        );
    }
    settle(&mut s);
    let artifact = permanent_of(&s, prism).expect("Prism on battlefield");
    assert_eq!(
        s.game().state.permanents[artifact]
            .as_ref()
            .unwrap()
            .controller,
        PlayerId(0)
    );
    assert_eq!(s.zone_size(0, ZoneType::Hand), hands.0 + 1);
    assert_eq!(s.zone_size(1, ZoneType::Hand), hands.1);
    s.set_player_mana_pool(0, "1");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_activate(&s, artifact));
    // Each player's view lists the Prism on its controller's side.
    for viewer in [PlayerId(0), PlayerId(1)] {
        let view = Observation::for_player(s.game(), viewer);
        assert!(view.validate());
        let mine = view
            .agent_permanents
            .iter()
            .any(|permanent| permanent.characteristics.name == "Prophetic Prism");
        assert_eq!(mine, viewer == PlayerId(0));
    }
}

/// Hama's exiled sorcery follows sorcery timing, is paid only by waterbending
/// (mana alone never casts it), and a {X} spell has X = 0, so its waterbend
/// cost is its mana value with X counted as 0.
#[test]
fn hama_exiled_sorcery_keeps_timing_pays_only_waterbend_and_has_x_zero() {
    let mut s = five_color_setup(&["Hama, the Bloodbender", "Day of Black Sun", "Gray Ogre"]);
    let day = library_card(&s, 1, "Day of Black Sun");
    put_on_top(&mut s, day);
    s.set_player_mana_pool(0, "UUUUU");
    cast(&mut s, "Hama, the Bloodbender");
    advance_targeting_opponent(&mut s, ActionSpaceKind::LookAndSelect);
    let day = now(&s, day);
    select_card(&mut s, day);
    settle(&mut s);
    assert_eq!(zone_of(&s, day), Some(ZoneType::Exile));

    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let hama = permanent_named(&s, "Hama, the Bloodbender");
    // Not at instant speed: combat is not a main phase.
    s.advance_to_step(StepKind::BeginningOfCombat);
    s.set_player_mana_pool(0, "");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, day), "a sorcery waits for the main phase");
    s.advance_to_step(StepKind::PostcombatMain);
    s.set_player_mana_pool(0, "");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, day), "Hama and an Ogre waterbend {{2}}");
    cast_card(&mut s, day);
    // No X to announce and no {B}{B}: the only payment is the waterbend {2}.
    assert_eq!(s.action_space().kind, ActionSpaceKind::Waterbend);
    for helper in [ogre, hama] {
        choose(
            &mut s,
            |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == helper),
        );
    }
    assert_eq!(top_spell(&s).spent.total(), 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, day), Some(ZoneType::Graveyard));
    assert_eq!(
        s.battlefield_permanents_named(0, "Gray Ogre"),
        [ogre],
        "X = 0 destroys no creature of mana value 3"
    );
}

/// Haru triggers for each other Ally entering, not for itself. Two earthbends
/// on one land stack counters and leave two independent delayed returns: the
/// land returns once, tapped, as a new object.
// Release notes: tla/earthbend #5 (CR 701.66a)
#[test]
fn haru_earthbends_per_other_ally_and_a_doubly_bent_land_returns_once() {
    let mut s = five_color_setup(&[
        "Haru, Hidden Talent",
        "Hermitic Herbalist",
        "Lightning Strike",
    ]);
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    cast(&mut s, "Haru, Hidden Talent");
    settle(&mut s);
    assert_eq!(counters(&s, forest), 0);
    for _ in 0..2 {
        cast(&mut s, "Hermitic Herbalist");
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(forest)));
        settle(&mut s);
    }
    assert_eq!(counters(&s, forest), 2);
    assert_eq!(s.game().state.delayed_triggers.len(), 2);

    let land = card_of(&s, forest);
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(forest)));
    settle(&mut s);
    assert_eq!(zone_of(&s, land), Some(ZoneType::Battlefield));
    let forests = s.battlefield_permanents_named(0, "Forest");
    assert_eq!(forests.len(), 1);
    let returned = s.game().state.permanents[forests[0]].as_ref().unwrap();
    assert!(returned.tapped && !s.game().characteristics(forests[0]).is_animated);
    assert_eq!(returned.counter_count(CounterKind::PlusOnePlusOne), 0);
    assert!(s.game().state.delayed_triggers.is_empty());
}

/// Herbalist's second ability offers every unordered two-color pair once
/// (fifteen modes) and the mana pays only Lesson spells.
#[test]
fn hermitic_herbalist_offers_each_two_color_combination_once() {
    let mut s = five_color_setup(&["Hermitic Herbalist"]);
    s.allow_priority_floats();
    let herbalist = s.force_permanent_on_battlefield(0, "Hermitic Herbalist");
    clear_summoning_sickness(&mut s, herbalist);
    s.set_player_mana_pool(0, "0");
    activate(&mut s, herbalist, 1);
    let modes = s
        .action_space()
        .actions
        .iter()
        .filter(|a| matches!(a, Action::ChooseMode { .. }))
        .count();
    assert_eq!(modes, 15);
    choose_mode(&mut s, 1);
    settle(&mut s);
    let player = &s.game().state.players[0].mana_pool;
    assert_eq!(
        player.restricted_of(&ManaRestriction::spell(["Lesson"])),
        [1, 1, 0, 0, 0, 0]
    );
    assert_eq!(player.total(), 2);
}

/// Exhaust (CR 702.177a): once activated, this object never offers the
/// ability again, even after it resolves; a new object starts fresh.
// Release notes: tla/exhaust #2 (CR 400.7)
#[test]
fn hog_monkey_exhausts_once_for_two_counters() {
    let mut s = five_color_setup(&["Hog-Monkey"]);
    let monkey = s.force_permanent_on_battlefield(0, "Hog-Monkey");
    s.set_player_mana_pool(0, "4");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, monkey));
    s.set_player_mana_pool(0, "10");
    activate(&mut s, monkey, 0);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, monkey), "not even in response");
    settle(&mut s);
    assert_eq!(counters(&s, monkey), 2);
    assert_eq!(s.game().characteristics(monkey).pt(), (5, 4));
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, monkey));

    let object = s.game().state.permanents[monkey].as_ref().unwrap().object;
    let object = move_card(&mut s, object, ZoneType::Hand);
    move_card(&mut s, object, ZoneType::Battlefield);
    let again = s.battlefield_permanents_named(0, "Hog-Monkey")[0];
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_activate(&s, again));
}

/// At the beginning of combat on its controller's turn, only creatures they
/// control with a +1/+1 counter are targets; the target gains menace.
#[test]
fn hog_monkey_gives_menace_to_a_creature_with_a_counter_at_combat() {
    let mut s = five_color_setup(&["Hog-Monkey", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Hog-Monkey");
    let plain = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let countered = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let opposing = s.force_permanent_on_battlefield(1, "Gray Ogre");
    for id in [countered, opposing] {
        set_counters(&mut s, id, CounterKind::PlusOnePlusOne, 1);
    }
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert_eq!(offered_targets(&s), vec![Target::Permanent(countered)]);
    assert!(s.choose_target(Target::Permanent(countered)));
    settle(&mut s);
    assert!(keywords(&s, countered).has(Keyword::Menace));
    assert!(!keywords(&s, plain).has(Keyword::Menace));
}

/// Iroh, Grand Lotus attacks for firebending 2. (Its graveyard flashback grants
/// are witnessed in `tests/rules/temur_cards.rs`.)
#[test]
fn iroh_grand_lotus_firebends_two_when_attacking() {
    let mut s = five_color_setup(&["Iroh, Grand Lotus"]);
    let iroh = s.force_permanent_on_battlefield(0, "Iroh, Grand Lotus");
    clear_summoning_sickness(&mut s, iroh);
    s.set_player_mana_pool(0, "");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    choose(&mut s, |a| {
        matches!(
            a,
            Action::DeclareAttacker {
                attack: Some(_),
                ..
            }
        )
    });
    pass_until(&mut s, ActionSpaceKind::Priority);
    while !s.game().state.stack_objects.is_empty() {
        s.pass_priority();
    }
    assert_eq!(
        s.game().state.players[0].mana_pool,
        managym::state::mana::Mana::parse("RR")
            .with_expiry(managym::state::mana::ManaExpiry::EndOfCombat)
    );
}

#[test]
fn jasmine_dragon_tea_shop_taps_for_colorless_or_an_ally_token() {
    let mut s = five_color_setup(&["Jasmine Dragon Tea Shop"]);
    let shop = s.force_permanent_on_battlefield(0, "Jasmine Dragon Tea Shop");
    assert_eq!(
        s.game().producible_mana(PlayerId(0)).mana,
        [0, 0, 0, 0, 0, 1]
    );
    s.set_player_mana_pool(0, "5");
    activate(&mut s, shop, 1);
    settle(&mut s);
    let tokens = s.battlefield_permanents_named(0, "Ally Token");
    assert_eq!(tokens.len(), 1);
    assert_eq!(s.game().characteristics(tokens[0]).pt(), (1, 1));
    assert!(s.game().state.permanents[shop].as_ref().unwrap().tapped);
}

/// Lost Days: the target's owner (not the caster) chooses second from the top
/// or the bottom of their library; the caster creates a Clue either way.
#[test]
fn lost_days_owner_puts_it_second_from_top_or_on_the_bottom_and_caster_gets_a_clue() {
    for second in [true, false] {
        let mut s = five_color_setup(&["Lost Days", "Gray Ogre", "Aang's Iceberg"]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let land = s.force_permanent_on_battlefield(1, "Forest");
        let ogre_card = card_of(&s, ogre);
        cast(&mut s, "Lost Days");
        assert!(!offered_targets(&s).contains(&Target::Permanent(land)));
        assert!(s.choose_target(Target::Permanent(ogre)));
        spend_colorless(&mut s);
        pass_until(&mut s, ActionSpaceKind::Modal);
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        choose_mode(&mut s, if second { 0 } else { 1 });
        settle(&mut s);
        let library = s
            .game()
            .state
            .zones
            .zone_objects(ZoneType::Library, PlayerId(1))
            .to_vec();
        let expected = if second { library.len() - 2 } else { 0 };
        let ogre_card = now(&s, ogre_card);
        assert_eq!(library[expected], ogre_card);
        assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 1);
    }
}

/// Graveyard-only (CR 113.6): returns that exact card; a card that left and
/// came back is a new object and the old activation does nothing.
#[test]
fn merchant_of_many_hats_returns_itself_from_the_graveyard() {
    let mut s = five_color_setup(&["Merchant of Many Hats"]);
    let merchant = move_from_library(&mut s, 0, "Merchant of Many Hats", ZoneType::Hand);
    s.set_player_mana_pool(0, "2B");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate_card(&s, merchant));
    let merchant = move_card(&mut s, merchant, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_activate_card(&s, merchant));
    s.set_player_mana_pool(0, "2");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate_card(&s, merchant));
    s.set_player_mana_pool(0, "2B");
    activate_card(&mut s, merchant, 0);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, merchant), Some(ZoneType::Hand));
    let definition = current_object(&s, merchant).definition_id;
    assert_eq!(
        s.game().state.players[0].known_hand.get(&definition),
        Some(&1)
    );

    // Leaving the graveyard in response makes the ability's object stale.
    let merchant = move_card(&mut s, merchant, ZoneType::Graveyard);
    s.set_player_mana_pool(0, "2B");
    activate_card(&mut s, merchant, 0);
    let merchant = move_card(&mut s, merchant, ZoneType::Exile);
    let merchant = move_card(&mut s, merchant, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(zone_of(&s, merchant), Some(ZoneType::Graveyard));

    let permanent = s.force_permanent_on_battlefield(0, "Merchant of Many Hats");
    assert!(s.game().state[s.game().state.permanents[permanent]
        .as_ref()
        .unwrap()
        .object]
        .types
        .is_creature());
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, permanent));
}

#[test]
fn mongoose_lizard_deals_one_damage_to_any_target_on_entering() {
    let mut s = five_color_setup(&["Mongoose Lizard", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Mongoose Lizard");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let targets = offered_targets(&s);
    assert!(targets.contains(&Target::Player(PlayerId(1))));
    assert!(targets.contains(&Target::Permanent(ogre)));
    let life = s.life(1);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(s.life(1), life - 1);
    let lizard = s.battlefield_permanents_named(0, "Mongoose Lizard")[0];
    assert!(keywords(&s, lizard).has(Keyword::Menace));
}

/// North Pole Patrol untaps another permanent you control, and its waterbend
/// ability taps an opposing creature; the Patrol's own {T} cannot also help
/// pay the waterbend cost.
#[test]
fn north_pole_patrol_untaps_another_and_waterbends_to_tap_an_opponent() {
    let mut s = five_color_setup(&["North Pole Patrol", "Gray Ogre"]);
    let patrol = s.force_permanent_on_battlefield(0, "North Pole Patrol");
    let own = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let foe = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, patrol);
    s.game_mut().state.permanents[own].as_mut().unwrap().tapped = true;
    // Abilities index in program key order: "tap" (0) before "untap" (1).
    activate(&mut s, patrol, 1);
    let targets = offered_targets(&s);
    assert!(!targets.contains(&Target::Permanent(patrol)));
    assert!(!targets.contains(&Target::Permanent(foe)));
    assert!(s.choose_target(Target::Permanent(own)));
    settle(&mut s);
    assert!(!s.game().state.permanents[own].as_ref().unwrap().tapped);

    s.game_mut().state.permanents[patrol]
        .as_mut()
        .unwrap()
        .tapped = false;
    s.set_player_mana_pool(0, "2");
    activate(&mut s, patrol, 0);
    assert_eq!(offered_targets(&s), vec![Target::Permanent(foe)]);
    assert!(s.choose_target(Target::Permanent(foe)));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Waterbend);
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == patrol)));
    assert!(s.choose_waterbend_tap(own));
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert!(s.game().state.permanents[foe].as_ref().unwrap().tapped);
    assert_eq!(pool(&s).total(), 0);
}

/// Professor Zei's {T}, discard: the discarded card is chosen as a cost
/// (no activation with an empty hand), then a card is drawn. Its sacrifice
/// ability returns an instant or sorcery card, only during your turn.
#[test]
fn professor_zei_discards_as_a_cost_to_draw_and_sacrifices_to_recall_a_spell() {
    let mut s = five_color_setup(&[
        "Professor Zei, Anthropologist",
        "Lightning Strike",
        "Gray Ogre",
    ]);
    let zei = s.force_permanent_on_battlefield(0, "Professor Zei, Anthropologist");
    clear_summoning_sickness(&mut s, zei);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!s.action_space().actions.iter().any(|a| matches!(
        a, Action::ActivateAbility { permanent, ability_index: 0, .. } if *permanent == zei
    )));
    let pitched = move_from_library(&mut s, 0, "Gray Ogre", ZoneType::Hand);
    activate(&mut s, zei, 0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == pitched),
    );
    assert_eq!(zone_of(&s, pitched), Some(ZoneType::Graveyard));
    assert!(s.game().state.permanents[zei].as_ref().unwrap().tapped);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 1);

    let strike = move_from_library(&mut s, 0, "Lightning Strike", ZoneType::Graveyard);
    s.game_mut().state.permanents[zei].as_mut().unwrap().tapped = false;
    activate(&mut s, zei, 1);
    let targets = offered_targets(&s);
    assert_eq!(targets.len(), 1, "the Strike, not the Ogre");
    choose(&mut s, |a| matches!(a, Action::ChooseTarget { .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, strike), Some(ZoneType::Hand));
    assert!(s
        .battlefield_permanents_named(0, "Professor Zei, Anthropologist")
        .is_empty());
}

/// Landfall counts only lands its controller's side gains; the flying grant
/// lasts until end of turn.
#[test]
fn rabaroo_troop_landfall_grants_flying_and_one_life() {
    let mut s = five_color_setup(&["Rabaroo Troop"]);
    let troop = s.force_permanent_on_battlefield(0, "Rabaroo Troop");
    let life = s.life(0);
    s.force_permanent_on_battlefield(1, "Plains");
    settle(&mut s);
    assert_eq!(s.life(0), life);
    assert!(!keywords(&s, troop).has(Keyword::Flying));

    let plains = move_from_library(&mut s, 0, "Plains", ZoneType::Hand);
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(
        &mut s,
        |a| matches!(a, Action::PlayLand { object, .. } if *object == plains),
    );
    settle(&mut s);
    assert_eq!(s.life(0), life + 1);
    assert!(keywords(&s, troop).has(Keyword::Flying));

    s.advance_to_active_step(1, StepKind::Main);
    assert!(!keywords(&s, troop).has(Keyword::Flying));
}

/// Counters go on the Captives, then earthbend 2 animates a land you control.
#[test]
fn rebellious_captives_exhausts_to_grow_and_earthbend_two() {
    let mut s = five_color_setup(&["Rebellious Captives"]);
    let captives = s.force_permanent_on_battlefield(0, "Rebellious Captives");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    let opposing = s.force_permanent_on_battlefield(1, "Forest");
    s.set_player_mana_pool(0, "6");
    activate(&mut s, captives, 0);
    let targets = offered_targets(&s);
    assert!(targets.contains(&Target::Permanent(forest)));
    assert!(!targets.contains(&Target::Permanent(opposing)));
    assert!(s.choose_target(Target::Permanent(forest)));
    settle(&mut s);
    assert_eq!(counters(&s, captives), 2);
    assert!(is_land_creature(&s, forest));
    assert_eq!(counters(&s, forest), 2);
    s.set_player_mana_pool(0, "6");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, captives));
}

/// X counts Forests you control on resolution, including an earthbent Forest
/// and excluding other lands and opponents' Forests; flashback reuses it.
#[test]
fn rockalanche_earthbends_by_forests_you_control_and_flashes_back() {
    let mut s = five_color_setup(&["Rockalanche"]);
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    s.force_permanent_on_battlefield(0, "Forest");
    s.force_permanent_on_battlefield(0, "Plains");
    s.force_permanent_on_battlefield(1, "Forest");
    let spell = cast(&mut s, "Rockalanche");
    assert!(s.choose_target(Target::Permanent(forest)));
    // A third Forest arriving before resolution counts.
    s.force_permanent_on_battlefield(0, "Forest");
    settle(&mut s);
    assert!(is_land_creature(&s, forest));
    assert_eq!(counters(&s, forest), 3);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));

    let plains = s.battlefield_permanents_named(0, "Plains")[0];
    s.set_player_mana_pool(0, "5G");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, spell));
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(plains)));
    settle(&mut s);
    assert_eq!(counters(&s, plains), 3);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Exile));
}

#[test]
fn rough_rhino_cavalry_firebends_two_and_exhausts_for_counters_and_trample() {
    let mut s = five_color_setup(&["Rough Rhino Cavalry"]);
    let rhino = s.force_permanent_on_battlefield(0, "Rough Rhino Cavalry");
    s.set_player_mana_pool(0, "8");
    activate(&mut s, rhino, 0);
    settle(&mut s);
    assert_eq!(counters(&s, rhino), 2);
    assert!(keywords(&s, rhino).has(Keyword::Trample));
    s.set_player_mana_pool(0, "8");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, rhino));

    clear_summoning_sickness(&mut s, rhino);
    s.set_player_mana_pool(0, "");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    choose(&mut s, |a| {
        matches!(
            a,
            Action::DeclareAttacker {
                attack: Some(_),
                ..
            }
        )
    });
    pass_until(&mut s, ActionSpaceKind::Priority);
    while !s.game().state.stack_objects.is_empty() {
        s.pass_priority();
    }
    assert_eq!(combat_red(&s), 2);
}

/// Cycling is an activated ability, so it is available at instant speed on
/// the opponent's turn.
#[test]
fn landcycling_works_on_the_opponents_turn() {
    let mut s = five_color_setup(&["Saber-Tooth Moose-Lion"]);
    let object = move_from_library(&mut s, 0, "Saber-Tooth Moose-Lion", ZoneType::Hand);
    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    s.set_player_mana_pool(0, "2");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_activate_card(&s, object));
}

#[test]
fn saber_tooth_moose_lion_has_reach() {
    let mut s = five_color_setup(&["Saber-Tooth Moose-Lion"]);
    let lion = s.force_permanent_on_battlefield(0, "Saber-Tooth Moose-Lion");
    assert!(keywords(&s, lion).has(Keyword::Reach));
    assert_eq!(s.game().characteristics(lion).pt(), (7, 7));
}

/// Modes choose distinct targets; the destroy mode accepts only creatures with
/// power 4 or greater, judged on current power.
#[test]
fn sandbenders_storm_destroys_large_creatures_or_earthbends_three() {
    let mut s = five_color_setup(&["Sandbenders' Storm", "Gray Ogre", "Craw Wurm"]);
    let small = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let large = s.force_permanent_on_battlefield(1, "Craw Wurm");
    cast(&mut s, "Sandbenders' Storm");
    choose_mode(&mut s, 0);
    let targets = offered_targets(&s);
    assert!(targets.contains(&Target::Permanent(large)));
    assert!(!targets.contains(&Target::Permanent(small)));
    assert!(s.choose_target(Target::Permanent(large)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[large].is_none());
    assert!(s.game().state.permanents[small].is_some());

    // A pumped Ogre has power 4 and becomes a legal destroy target.
    set_counters(&mut s, small, CounterKind::PlusOnePlusOne, 2);
    cast(&mut s, "Sandbenders' Storm");
    choose_mode(&mut s, 0);
    assert!(offered_targets(&s).contains(&Target::Permanent(small)));
    assert!(s.choose_target(Target::Permanent(small)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[small].is_none());

    let plains = s.force_permanent_on_battlefield(0, "Plains");
    cast(&mut s, "Sandbenders' Storm");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(plains)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(is_land_creature(&s, plains));
    assert_eq!(counters(&s, plains), 3);
}

/// Seismic Sense looks at one card per land you control (an earthbent land
/// still counts; opponents' lands do not) and may take a creature or land.
#[test]
fn seismic_sense_looks_at_cards_equal_to_your_lands_and_takes_a_creature_or_land() {
    let mut s = five_color_setup(&["Seismic Sense", "Gray Ogre", "Lightning Strike"]);
    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Forest");
    }
    s.force_permanent_on_battlefield(1, "Forest");
    let ogre = library_card(&s, 0, "Gray Ogre");
    let strike = library_card(&s, 0, "Lightning Strike");
    let below = library_card(&s, 0, "Island");
    put_on_top(&mut s, below);
    put_on_top(&mut s, ogre);
    put_on_top(&mut s, strike);
    cast(&mut s, "Seismic Sense");
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let selectable: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::SelectCard { object, .. } => Some(*object),
            _ => None,
        })
        .collect();
    assert_eq!(
        selectable.len(),
        2,
        "the Ogre and the Island, not the Strike"
    );
    let ogre = now(&s, ogre);
    let below = now(&s, below);
    assert!(selectable.contains(&ogre) && selectable.contains(&below));
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == ogre),
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Hand));
    let library = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Library, PlayerId(0))
        .to_vec();
    let (strike, below) = (now(&s, strike), now(&s, below));
    assert!(library[..2].contains(&strike) && library[..2].contains(&below));
}

/// Serpent of the Pass costs {1} less per noncreature, nonland card in your
/// graveyard (creatures and lands there do not count), and with three Lessons
/// there it may be cast at instant speed.
#[test]
fn serpent_of_the_pass_is_cheaper_per_graveyard_spell_and_flashes_with_three_lessons() {
    let mut s = five_color_setup(&[
        "Serpent of the Pass",
        "Lightning Strike",
        "Earthbending Lesson",
        "Gray Ogre",
    ]);
    let serpent = move_from_library(&mut s, 0, "Serpent of the Pass", ZoneType::Hand);
    move_from_library(&mut s, 0, "Gray Ogre", ZoneType::Graveyard);
    move_from_library(&mut s, 0, "Forest", ZoneType::Graveyard);
    for _ in 0..2 {
        move_from_library(&mut s, 0, "Lightning Strike", ZoneType::Graveyard);
    }
    // {5}{U}{U} less two.
    s.set_player_mana_pool(0, "2UU");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, serpent));
    s.set_player_mana_pool(0, "3UU");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, serpent));

    // Two Lessons: sorcery timing only, so not in the beginning of combat.
    for _ in 0..2 {
        move_from_library(&mut s, 0, "Earthbending Lesson", ZoneType::Graveyard);
    }
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    s.set_player_mana_pool(0, "20UU");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, serpent));
    move_from_library(&mut s, 0, "Earthbending Lesson", ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, serpent));
    // Seven noncreature, nonland cards reduce all {5} generic.
    s.set_player_mana_pool(0, "7U");
    assert!(!castable(&mut s, serpent), "the second blue is still owed");
    s.set_player_mana_pool(0, "UU");
    assert!(castable(&mut s, serpent));
}

/// Sokka discards up to two cards and only then draws that many, so a drawn
/// card cannot be discarded; casting an artifact or a Lesson grows him.
#[test]
fn sokka_discards_up_to_two_then_draws_that_many_and_grows_on_artifacts_and_lessons() {
    let mut s = five_color_setup(&[
        "Sokka, Bold Boomeranger",
        "Earthbending Lesson",
        "Barrels of Blasting Jelly",
        "Gray Ogre",
    ]);
    let kept = move_from_library(&mut s, 0, "Gray Ogre", ZoneType::Hand);
    let first = move_from_library(&mut s, 0, "Forest", ZoneType::Hand);
    let second = move_from_library(&mut s, 0, "Island", ZoneType::Hand);
    cast(&mut s, "Sokka, Bold Boomeranger");
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == first),
    );
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    assert_eq!(
        hand(&s, 0).len(),
        3,
        "no movement before the discard subset is complete"
    );
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == second),
    );
    settle(&mut s);
    let in_hand = hand(&s, 0);
    assert_eq!(in_hand.len(), 3);
    assert!(in_hand.contains(&kept));
    assert_eq!(zone_of(&s, first), Some(ZoneType::Graveyard));

    let sokka = s.battlefield_permanents_named(0, "Sokka, Bold Boomeranger")[0];
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    cast(&mut s, "Gray Ogre");
    settle(&mut s);
    assert_eq!(counters(&s, sokka), 0);
    cast(&mut s, "Barrels of Blasting Jelly");
    settle(&mut s);
    assert_eq!(counters(&s, sokka), 1);
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    cast(&mut s, "Earthbending Lesson");
    assert!(s.choose_target(Target::Permanent(forest)));
    settle(&mut s);
    assert_eq!(counters(&s, sokka), 2);

    // Declining at once discards nothing and draws nothing.
    let mut s = five_color_setup(&["Sokka, Bold Boomeranger"]);
    move_from_library(&mut s, 0, "Forest", ZoneType::Hand);
    cast(&mut s, "Sokka, Bold Boomeranger");
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 1);
}

/// Solstice Revelations exiles to the first nonland card and offers it free
/// only when its mana value is below the Mountains you control; otherwise it
/// goes to hand.
#[test]
fn solstice_revelations_casts_cheap_spells_free_and_keeps_the_rest() {
    let mut s = five_color_setup(&["Solstice Revelations", "Lightning Strike"]);
    let on_top = put_on_top;
    let strike = library_card(&s, 0, "Lightning Strike");
    on_top(&mut s, strike);
    let land = library_card(&s, 0, "Plains");
    on_top(&mut s, land);
    for _ in 0..2 {
        s.force_permanent_on_battlefield(0, "Mountain");
    }
    // Two Mountains: Strike's mana value 2 is not less, so it goes to hand.
    cast(&mut s, "Solstice Revelations");
    settle(&mut s);
    assert_eq!(zone_of(&s, land), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, strike), Some(ZoneType::Hand));

    // Three Mountains: the exiled Strike is offered and cast for free.
    on_top(&mut s, strike);
    s.force_permanent_on_battlefield(0, "Mountain");
    let solstice = cast(&mut s, "Solstice Revelations");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    let strike = now(&s, strike);
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == strike),
    );
    // CR 608.2: Solstice finishes resolving only after Strike is cast.
    assert_eq!(zone_of(&s, solstice), Some(ZoneType::Stack));
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    if s.action_space().kind == ActionSpaceKind::PayOrNot {
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    }
    assert_eq!(zone_of(&s, solstice), Some(ZoneType::Graveyard));
    settle(&mut s);
    s.assert_life(1, 17);
    assert_eq!(zone_of(&s, strike), Some(ZoneType::Graveyard));

    // Flashback from the graveyard for {6}{R}, then it is exiled.
    let exiled_before = s.zone_size(0, ZoneType::Exile);
    s.set_player_mana_pool(0, "6R");
    on_top(&mut s, strike);
    cast_card(&mut s, solstice);
    resolve_top(&mut s);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert_eq!(zone_of(&s, strike), Some(ZoneType::Hand));
    assert_eq!(s.zone_size(0, ZoneType::Exile), exiled_before + 1);
    assert!(s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0))
        .iter()
        .any(|&obj| s.game().state[obj].name == "Solstice Revelations"));
}

#[test]
fn solstice_revelations_free_cast_can_target_the_resolving_spell() {
    solstice_revelations_free_counterspell(ZoneType::Hand, ZoneType::Graveyard);
}

#[test]
fn solstice_revelations_flashback_free_cast_can_target_the_resolving_spell() {
    solstice_revelations_free_counterspell(ZoneType::Graveyard, ZoneType::Exile);
}

#[test]
fn solstice_revelations_from_exile_stays_targetable_until_the_free_cast_commits() {
    solstice_revelations_free_counterspell(ZoneType::Exile, ZoneType::Graveyard);
}

fn solstice_revelations_free_counterspell(origin: ZoneType, destination: ZoneType) {
    use managym::{flow::cast_permission::PlayGrant, state::permission::PlayDuration};

    let mut s = five_color_setup(&["Solstice Revelations", "It'll Quench Ya!"]);
    force_lands(&mut s, 0, "Mountain", 3);
    let quench = library_card(&s, 0, "It'll Quench Ya!");
    put_on_top(&mut s, quench);
    let solstice = move_from_library(&mut s, 0, "Solstice Revelations", origin);
    if origin == ZoneType::Exile {
        s.game_mut().state.cast_permissions.grant(PlayGrant::new(
            solstice,
            PlayerId(0),
            PlayDuration::ThisTurn,
            Default::default(),
        ));
    }
    s.set_player_mana_pool(
        0,
        if origin == ZoneType::Graveyard {
            "6R"
        } else {
            "2R"
        },
    );
    cast_card(&mut s, solstice);
    spend_colorless(&mut s);
    assert_eq!(top_spell(&s).cast_from, Some(origin));
    let resolving = top_spell(&s).object;
    assert_eq!(s.game().state.stack_objects.len(), 1);

    resolve_top(&mut s);
    select_card(&mut s, quench);
    // CR 608.2m: the only target is the spell that opened the cast window.
    let target = Target::StackSpell(resolving);
    assert_eq!(offered_targets(&s), [target]);
    assert!(s.choose_target(target));
    if s.action_space().kind == ActionSpaceKind::PayOrNot {
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    }
    let counterspell = top_spell(&s).object;
    assert_eq!(top_spell(&s).answers.chosen, [target]);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert_eq!(zone_of(&s, solstice), Some(destination));
    let events = s.game_mut().drain_events();
    let cast = events.iter().position(|event| matches!(event,
        GameEvent::SpellCast { object_id, targets, .. } if *object_id == counterspell && targets == &[target]
    )).unwrap();
    let resolved = events
        .iter()
        .position(|event| {
            matches!(event,
                GameEvent::SpellResolved { object_id } if *object_id == resolving
            )
        })
        .unwrap();
    assert!(cast < resolved);

    // CR 608.2b: the newly cast spell no longer has a legal target.
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(zone_of(&s, quench), Some(ZoneType::Graveyard));
    assert!(s
        .game_mut()
        .drain_events()
        .iter()
        .any(|event| matches!(event,
            GameEvent::SpellCountered { object_id, by: None } if *object_id == counterspell
        )));
}

#[test]
fn solstice_revelations_offers_charring_bite_from_exile() {
    let mut s = five_color_setup(&["Solstice Revelations", "Twinmaw Stormbrood", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let target = card_of(&s, ogre);
    let dragon = library_card(&s, 0, "Twinmaw Stormbrood");
    put_on_top(&mut s, dragon);
    force_lands(&mut s, 0, "Mountain", 3);
    cast(&mut s, "Solstice Revelations");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let exiled = now(&s, dragon);
    assert_eq!(zone_of(&s, dragon), Some(ZoneType::Exile));
    assert!(!has_action(
        &s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == exiled)
    ));
    let mut decline =
        crate::support::play::fork_choosing(&s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut decline);
    assert_eq!(zone_of(&decline, dragon), Some(ZoneType::Hand));
    choose(
        &mut s,
        |a| matches!(a, Action::CastSpell { object, profile: SpellProfile::Omen, .. } if *object == exiled),
    );
    let context = s.game().decision_context(PlayerId(0)).unwrap();
    assert_eq!(context.stage, "targets");
    assert_eq!(context.source.0.unwrap().label, "Charring Bite");
    assert!(s
        .game()
        .continuation_frames(PlayerId(0))
        .iter()
        .any(|frame| frame.kind == 4 && frame.spell_profile == 2));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, target), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, dragon), Some(ZoneType::Library));
}

/// ...nor when an opponent's Ally enters...
#[test]
fn avatar_enthusiasts_no_counter_for_opponents_ally() {
    let (mut s, enthusiasts) = enthusiasts_scenario();

    enters_battlefield_with_triggers(&mut s, 1, "South Pole Voyager");
    resolve_until_priority(&mut s);

    assert_eq!(counters(&s, enthusiasts), 0);
}

/// ...nor for itself entering ("another").
#[test]
fn avatar_enthusiasts_does_not_count_itself() {
    let list = deck(&[("Plains", 24), ("Avatar Enthusiasts", 16)]);
    let mut s = Scenario::new(list.clone(), list, 12);

    let entered = enters_battlefield_with_triggers(&mut s, 0, "Avatar Enthusiasts");
    resolve_until_priority(&mut s);

    assert_eq!(counters(&s, entered), 0);
}

/// A created Ally token is "another Ally you control entering" too.
#[test]
fn avatar_enthusiasts_counts_token_allies() {
    let (mut s, enthusiasts) = enthusiasts_scenario();

    s.game_mut().create_token("token.ally", PlayerId(0));
    resolve_until_priority(&mut s);

    assert_eq!(counters(&s, enthusiasts), 1);
}

#[test]
fn azula_announces_both_modes_then_binds_independent_targets_including_same_object() {
    for same in [false, true] {
        let mut s = five_color_setup(&["Azula Always Lies", "Gnarled Professor"]);
        let first = s.force_permanent_on_battlefield(0, "Gnarled Professor");
        let second = if same {
            first
        } else {
            s.force_permanent_on_battlefield(1, "Gnarled Professor")
        };
        let spell = cast(&mut s, "Azula Always Lies");
        assert_eq!(zone_of(&s, spell), Some(ZoneType::Stack));
        assert_eq!(s.action_space().actions.len(), 2);
        choose_mode(&mut s, 0);
        assert_eq!(top_spell(&s).chosen_modes, [0]);
        choose_mode(&mut s, 1);
        assert!(s.choose_target(Target::Permanent(first)));
        assert!(s.choose_target(Target::Permanent(second)));
        settle(&mut s);
        assert_eq!(counters(&s, second), 1);
        assert_eq!(
            s.game().characteristics(first).power,
            if same { 5 } else { 4 }
        );
    }
}

fn cub_deck() -> BTreeMap<String, usize> {
    deck(&[("Forest", 24), ("Badgermole Cub", 16)])
}

/// Cast a Cub with lands out; answer the earthbend target choice with the
/// first offered land. Returns the animated land's permanent id.
fn earthbend_a_land(s: &mut Scenario) -> PermanentId {
    cast_and_resolve(s);
    // ETB trigger needs a target: land you control.
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    let target = s
        .action_space()
        .actions
        .iter()
        .find_map(|action| match action {
            Action::ChooseTarget {
                target: managym::state::target::Target::Permanent(p),
                ..
            } => Some(*p),
            _ => None,
        })
        .expect("land target should be offered");
    assert!(s.choose_target(Target::Permanent(target)));
    s.pass_priority();
    s.pass_priority(); // trigger resolves
    target
}

#[test]
fn earthbend_animates_land_with_counter() {
    let mut s = Scenario::new(cub_deck(), deck(&[("Plains", 40)]), 301);
    force_lands(&mut s, 0, "Forest", 3);
    clear_hand(&mut s, 0);
    s.force_card_in_hand(0, "Badgermole Cub");
    s.advance_to_active_step(0, StepKind::Main);

    let land = earthbend_a_land(&mut s);
    let perm = permanent(&s, land);
    assert!(
        s.game().characteristics(land).is_animated,
        "land should be animated"
    );
    assert_eq!(perm.counter_count(CounterKind::PlusOnePlusOne), 1);
    // 0/0 creature with one +1/+1 counter — a 1/1 that's still a land.
    assert_eq!(s.game().characteristics(land).power, 1);
    assert_eq!(s.game().characteristics(land).toughness, 1);
    let object = &s.game().state[perm.object];
    assert!(object.types.is_land(), "still a land");
    assert!(!object.types.is_creature(), "printed types unchanged");
}

#[test]
fn earthbend_targets_only_own_lands() {
    let mut s = Scenario::new(cub_deck(), deck(&[("Plains", 40)]), 302);
    force_lands(&mut s, 0, "Forest", 2);
    force_lands(&mut s, 1, "Plains", 2);
    clear_hand(&mut s, 0);
    s.force_card_in_hand(0, "Badgermole Cub");
    s.advance_to_active_step(0, StepKind::Main);
    cast_and_resolve(&mut s);

    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    // Only the controller's two forests are legal targets.
    assert_eq!(s.action_space().actions.len(), 2);
}

#[test]
fn earthbend_trigger_removed_without_lands() {
    let mut s = Scenario::new(
        deck(&[("Badgermole Cub", 40)]),
        deck(&[("Plains", 40)]),
        303,
    );
    clear_hand(&mut s, 0);
    s.advance_to_active_step(0, StepKind::Main);
    // Enter the battlefield through the event path so the ETB fires.
    let cub = find_owned_card(&s, 0, "Badgermole Cub");
    move_card(&mut s, cub, ZoneType::Battlefield);
    s.pass_priority();
    // No land to target: the trigger is removed (CR 603.3d); play goes on.
    assert!(s.game().state.pending_triggers.is_empty());
    assert!(s.game().state.trigger_placement.is_none());
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
}

#[test]
fn animated_land_attacks_with_haste_and_still_taps_for_mana() {
    let mut s = Scenario::new(cub_deck(), deck(&[("Plains", 40)]), 304);
    force_lands(&mut s, 0, "Forest", 3);
    clear_hand(&mut s, 0);
    s.force_card_in_hand(0, "Badgermole Cub");
    s.advance_to_active_step(0, StepKind::Main);
    // Pay from the pool so no forest is tapped for the cast.
    s.set_player_mana_pool(0, "1G");
    let land = earthbend_a_land(&mut s);

    // Still a land and still untapped (the cast was paid from the pool).
    assert!(!permanent(&s, land).tapped);

    // It can attack this very turn (haste; it was never summoning sick).
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    let mut attacked = false;
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        let space = s.action_space().clone();
        let attack_land = space.actions.iter().position(|action| {
        matches!(action, Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == land)
    });
        match attack_land {
            Some(index) => {
                s.step_action(index);
                attacked = true;
            }
            None => s.decline_attack(),
        }
    }
    assert!(attacked, "animated land should be an eligible attacker");
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    // Unblocked 1/1: one damage to the defender.
    s.assert_life(1, 19);
}

#[test]
fn animated_land_dies_and_returns_tapped_as_plain_land() {
    let mut s = Scenario::new(
        cub_deck(),
        deck(&[("Mountain", 24), ("Lightning Bolt", 16)]),
        305,
    );
    force_lands(&mut s, 0, "Forest", 3);
    force_lands(&mut s, 1, "Mountain", 1);
    clear_hand(&mut s, 0);
    clear_hand(&mut s, 1);
    s.force_card_in_hand(0, "Badgermole Cub");
    s.force_card_in_hand(1, "Lightning Bolt");
    s.advance_to_active_step(0, StepKind::Main);
    let land = earthbend_a_land(&mut s);
    let land_card = permanent(&s, land).object;

    // Opponent bolts the 1/1 land-creature.
    s.pass_priority();
    cast_only(&mut s);
    assert!(s.choose_target(Target::Permanent(land)));
    s.pass_priority();
    s.pass_priority(); // bolt resolves, land dies -> delayed trigger fires
    s.pass_priority();
    s.pass_priority(); // return trigger resolves

    assert_eq!(
        zone_of(&s, land_card),
        Some(ZoneType::Battlefield),
        "land should be returned to the battlefield"
    );
    let new_perm_id = permanent_of(&s, land_card).expect("re-entered");
    let new_perm = permanent(&s, new_perm_id);
    assert!(new_perm.tapped, "returns tapped");
    assert!(
        !s.game().characteristics(new_perm_id).is_animated,
        "returns as a plain land"
    );
    assert_eq!(
        new_perm.counter_count(CounterKind::PlusOnePlusOne),
        0,
        "counters do not persist"
    );
    assert!(
        s.game().state.delayed_triggers.is_empty(),
        "delayed trigger is one-shot"
    );
}

#[test]
fn animated_land_exiled_returns_tapped() {
    let mut s = Scenario::new(cub_deck(), deck(&[("Plains", 40)]), 306);
    force_lands(&mut s, 0, "Forest", 3);
    clear_hand(&mut s, 0);
    s.force_card_in_hand(0, "Badgermole Cub");
    s.advance_to_active_step(0, StepKind::Main);
    let land = earthbend_a_land(&mut s);
    let land_card = permanent(&s, land).object;

    // Exile it directly (no Milestone-1 card exiles a land; the delayed
    // trigger must still see it).
    let land_card = move_card(&mut s, land_card, ZoneType::Exile);
    resolve_everything(&mut s); // return trigger resolves

    assert_eq!(zone_of(&s, land_card), Some(ZoneType::Battlefield));
    let new_perm_id = permanent_of(&s, land_card).expect("re-entered");
    assert!(permanent(&s, new_perm_id).tapped);
}

#[test]
fn animated_land_bounced_drops_the_delayed_trigger() {
    let mut s = Scenario::new(cub_deck(), deck(&[("Plains", 40)]), 307);
    force_lands(&mut s, 0, "Forest", 3);
    clear_hand(&mut s, 0);
    s.force_card_in_hand(0, "Badgermole Cub");
    s.advance_to_active_step(0, StepKind::Main);
    let land = earthbend_a_land(&mut s);
    let land_card = permanent(&s, land).object;
    assert_eq!(s.game().state.delayed_triggers.len(), 1);

    // To hand is neither "dies" nor "is exiled": the delayed trigger is
    // dropped, not fired.
    let land_card = move_card(&mut s, land_card, ZoneType::Hand);
    assert!(s.game().state.delayed_triggers.is_empty());
    assert!(s.game().state.pending_triggers.is_empty());
    assert_eq!(zone_of(&s, land_card), Some(ZoneType::Hand));
}

#[test]
fn zero_toughness_animated_land_dies_by_sba_and_returns() {
    let mut s = Scenario::new(cub_deck(), deck(&[("Plains", 40)]), 308);
    force_lands(&mut s, 0, "Forest", 3);
    clear_hand(&mut s, 0);
    s.force_card_in_hand(0, "Badgermole Cub");
    s.advance_to_active_step(0, StepKind::Main);
    let land = earthbend_a_land(&mut s);
    let land_card = permanent(&s, land).object;

    // Strip its counter: a 0/0 creature dies as a state-based action
    // (CR 704.5f) — and the earthbend delayed trigger returns it tapped.
    set_counters(&mut s, land, CounterKind::PlusOnePlusOne, 0);
    s.pass_priority(); // any action: SBAs run, the 0/0 dies
    resolve_everything(&mut s); // return trigger resolves

    assert_eq!(zone_of(&s, land_card), Some(ZoneType::Battlefield));
    let new_perm_id = permanent_of(&s, land_card).expect("re-entered");
    assert!(permanent(&s, new_perm_id).tapped);
    assert!(!s.game().characteristics(new_perm_id).is_animated);
}

#[test]
fn boomerang_draws_only_when_its_target_was_controlled_by_the_caster() {
    for player in [0, 1] {
        let mut s = five_color_setup(&["Boomerang Basics", "Gnarled Professor"]);
        let target = s.force_permanent_on_battlefield(player, "Gnarled Professor");
        let target_card = s.game().state.permanents[target].as_ref().unwrap().object;
        cast(&mut s, "Boomerang Basics");
        assert!(s.choose_target(Target::Permanent(target)));
        settle(&mut s);
        assert_eq!(zone_of(&s, target_card), Some(ZoneType::Hand));
        assert_eq!(
            s.zone_size(0, ZoneType::Hand),
            if player == 0 { 2 } else { 0 }
        );
    }
}

#[test]
fn boomerang_and_zuko_use_resolution_time_control_after_target_announcement() {
    for spell in ["Boomerang Basics", "Zuko's Exile"] {
        let mut s = five_color_setup(&[spell, "Gnarled Professor"]);
        let target = s.force_permanent_on_battlefield(1, "Gnarled Professor");
        cast(&mut s, spell);
        assert!(s.choose_target(Target::Permanent(target)));
        // The scenario seam models a completed control-change effect in response.
        s.game_mut().state.permanents[target]
            .as_mut()
            .unwrap()
            .controller = PlayerId(0);
        let hand = s.zone_size(0, ZoneType::Hand);
        settle(&mut s);
        if spell == "Boomerang Basics" {
            assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
            assert_eq!(s.zone_size(1, ZoneType::Hand), 1); // owner's hand, controller draws
        } else {
            assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 1);
            assert!(s.battlefield_permanents_named(1, "Clue Token").is_empty());
        }
    }
}

#[test]
fn cat_gator_uses_swamps_and_lifelink_on_its_enter_trigger() {
    let mut s = five_color_setup(&["Cat-Gator"]);
    s.force_permanent_on_battlefield(0, "Swamp");
    s.force_permanent_on_battlefield(0, "Swamp");
    cast(&mut s, "Cat-Gator");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(s.life(1), 18);
    assert_eq!(s.life(0), 22);
}

#[test]
fn announced_enter_trigger_keeps_its_controller_when_its_source_changes_control() {
    let mut s = five_color_setup(&["Cat-Gator"]);
    s.force_permanent_on_battlefield(0, "Swamp");
    cast(&mut s, "Cat-Gator");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    let source = permanent_named(&s, "Cat-Gator");
    s.game_mut().state.permanents[source]
        .as_mut()
        .unwrap()
        .controller = PlayerId(1);
    let life = s.life(1);
    settle(&mut s);
    // The trigger counts its controller's Swamps, while lifelink follows the live source.
    assert_eq!(s.life(1), life);
    assert_eq!(s.life(0), 20);
}

#[test]
fn cat_owl_attack_untaps_artifacts_or_creatures_in_either_control() {
    for artifact in [false, true] {
        let mut s = five_color_setup(&["Cat-Owl", "Prophetic Prism", "Gray Ogre"]);
        let owl = s.force_permanent_on_battlefield(0, "Cat-Owl");
        assert!(keywords(&s, owl).has(Keyword::Flying));
        s.game_mut().state.permanents[owl]
            .as_mut()
            .unwrap()
            .without_continuous_control = false;
        let target = s.force_permanent_on_battlefield(
            if artifact { 1 } else { 0 },
            if artifact {
                "Prophetic Prism"
            } else {
                "Gray Ogre"
            },
        );
        s.game_mut().state.permanents[target]
            .as_mut()
            .unwrap()
            .tapped = true;
        let land = s.force_permanent_on_battlefield(1, "Island");
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        choose(
            &mut s,
            |a| matches!(a,Action::DeclareAttacker{permanent,attack:Some(_),..} if *permanent==owl),
        );
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(!s
            .action_space()
            .actions
            .iter()
            .any(|a| matches!(a,Action::ChooseTarget{target:Target::Permanent(p),..} if *p==land)));
        assert!(s.choose_target(Target::Permanent(target)));
        settle(&mut s);
        assert!(!tapped(&s, target));
    }
}

fn plant_lessons(s: &mut Scenario, player: usize, n: usize) {
    for _ in 0..n {
        let object = find_owned_card(s, player, "Accumulate Wisdom");
        move_card(s, object, ZoneType::Graveyard);
    }
}

/// Combustion Technique cast at a Water Tribe Rallier with five +1/+1 counters,
/// with `lessons` Lessons in player 0's graveyard.
fn combustion(lessons: usize) -> (Scenario, ObjectId, PermanentId) {
    let mut s = ur_lessons_setup();
    plant_lessons(&mut s, 0, lessons);
    plant_lessons(&mut s, 1, 3); // opponent's Lessons are irrelevant
    put_onto_battlefield(&mut s, 0, "Mountain");
    put_onto_battlefield(&mut s, 0, "Mountain");
    let victim = put_onto_battlefield(&mut s, 1, "Water Tribe Rallier"); // 3/2
    set_counters(&mut s, victim, CounterKind::PlusOnePlusOne, 5);
    let spell = cast_owned(&mut s, "Combustion Technique");
    assert!(s.choose_target(Target::Permanent(victim)));
    resolve_top(&mut s);
    (s, spell, victim)
}

#[test]
fn combustion_damage_counts_own_lessons_excludes_resolving_spell_and_exiles_later_death() {
    for lessons in [0, 3] {
        let (mut s, spell, victim) = combustion(lessons);
        let permanent = s.game().state.permanents[victim].as_ref().unwrap();
        let object = permanent.object;
        assert_eq!(permanent.damage, 2 + lessons as i32);
        assert!(s.game().exiled_if_it_would_die(victim));
        assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
        let obs = Observation::new(s.game(), &[]);
        assert!(obs
            .opponent_permanents
            .iter()
            .any(|p| p.exile_if_dies_this_turn));
        // With nonlethal damage still marked, a move to the graveyard is
        // replaced as well (CR 614.1a).
        let object = move_card(&mut s, object, ZoneType::Graveyard);
        assert_eq!(zone_of(&s, object), Some(ZoneType::Exile));
    }
}

#[test]
fn combustion_lethal_damage_exiles_without_a_graveyard_move() {
    let mut s = ur_lessons_setup();
    put_onto_battlefield(&mut s, 0, "Mountain");
    put_onto_battlefield(&mut s, 0, "Mountain");
    let victim = put_onto_battlefield(&mut s, 1, "Gran-Gran");
    let object = card_of(&s, victim);
    cast_owned(&mut s, "Combustion Technique");
    assert!(s.choose_target(Target::Permanent(victim)));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Exile));
}

#[test]
fn combustion_replacement_expires_at_cleanup_and_does_not_follow_reentry() {
    for bounce in [false, true] {
        let (mut s, _, victim) = combustion(0);
        let object = card_of(&s, victim);
        if bounce {
            let object = move_card(&mut s, object, ZoneType::Hand);
            move_card(&mut s, object, ZoneType::Battlefield);
        } else {
            s.advance_to_active_step(1, StepKind::Upkeep);
        }
        let current = permanent_of(&s, object).unwrap();
        assert!(!s.game().exiled_if_it_would_die(current));
        let object = move_card(&mut s, object, ZoneType::Graveyard);
        assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
    }
}

#[test]
fn combustion_is_an_owned_learn_candidate() {
    let mut s = Scenario::with_sideboards(
        ur_lessons_deck(),
        ur_lessons_deck(),
        BTreeMap::from([("Combustion Technique".into(), 1)]),
        BTreeMap::new(),
        88,
    );
    s.advance_to_active_step(0, StepKind::Main);
    for _ in 0..3 {
        put_onto_battlefield(&mut s, 0, "Island");
    }
    cast_owned(&mut s, "Pop Quiz");
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Learn);
    let (index, object) = s
        .action_space()
        .actions
        .iter()
        .enumerate()
        .find_map(|(i, a)| match a {
            Action::LearnTakeLesson { object, .. } => Some((i, *object)),
            _ => None,
        })
        .unwrap();
    assert_eq!(
        s.game().state.objects.retained_base(object).unwrap().1.name,
        "Combustion Technique"
    );
    s.step_action(index);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Hand));
}

#[test]
fn combustion_invalid_target_does_not_damage_or_mark_new_incarnation() {
    let mut s = ur_lessons_setup();
    put_onto_battlefield(&mut s, 0, "Mountain");
    put_onto_battlefield(&mut s, 0, "Mountain");
    let gran = put_onto_battlefield(&mut s, 1, "Gran-Gran");
    let spell = cast_owned(&mut s, "Combustion Technique");
    assert!(s.choose_target(Target::Permanent(gran)));
    let object = card_of(&s, gran);
    let object = move_card(&mut s, object, ZoneType::Hand);
    let object = move_card(&mut s, object, ZoneType::Battlefield);
    let new = permanent_of(&s, object).unwrap();
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
    let permanent = s.game().state.permanents[new].as_ref().unwrap();
    assert_eq!(permanent.damage, 0);
    assert!(!s.game().exiled_if_it_would_die(new));
}

#[test]
fn combustion_replacement_is_hashed_visible_and_rolls_back_with_its_damage() {
    use managym::search_state::witness;
    let mut s = ur_lessons_setup();
    put_onto_battlefield(&mut s, 0, "Mountain");
    put_onto_battlefield(&mut s, 0, "Mountain");
    let gran = put_onto_battlefield(&mut s, 1, "Gran-Gran");
    set_counters(&mut s, gran, CounterKind::PlusOnePlusOne, 3);
    cast_owned(&mut s, "Combustion Technique");
    assert!(s.choose_target(Target::Permanent(gran)));
    s.pass_priority();
    let root = witness(s.game());
    let mut branch = s.game().clone();
    let mark = branch.clone();
    let index = branch
        .action_space()
        .unwrap()
        .actions
        .iter()
        .position(|a| matches!(a, Action::PassPriority { .. }))
        .unwrap();
    branch.step(index).unwrap();
    assert!(branch.exiled_if_it_would_die(gran));
    assert_ne!(witness(&branch), root);
    branch = mark;
    assert_eq!(witness(&branch), root);
    assert_eq!(witness(s.game()), root);
}

#[test]
fn healer_tap_gains_life_and_scries() {
    let mut s = Scenario::new(
        deck(&[("Plains", 24), ("Compassionate Healer", 16)]),
        deck(&[("Plains", 40)]),
        351,
    );
    let healer = s.force_permanent_on_battlefield(0, "Compassionate Healer");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, healer));
    assert!(!tapped(&s, healer));
    assert!(s.game().state.stack_objects.is_empty());
    s.assert_life(0, 20);
    clear_summoning_sickness(&mut s, healer);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, healer);
    // Attacking without vigilance taps the Healer -> trigger.
    s.pass_priority();
    s.pass_priority(); // trigger resolves: gain 1 life, then scry decision
    s.assert_life(0, 21);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Scry);
    // Keep the top card.
    let top = *s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Library, PlayerId(0))
        .last()
        .expect("library nonempty");
    let keep = s
        .action_space()
        .actions
        .iter()
        .position(|action| {
            matches!(
                action,
                Action::ScryCard {
                    to_bottom: false,
                    ..
                }
            )
        })
        .expect("keep action");
    s.step_action(keep);
    assert_eq!(
        s.game()
            .state
            .zones
            .zone_objects(ZoneType::Library, PlayerId(0))
            .last(),
        Some(&top)
    );
}

#[test]
fn cunning_maneuver_buffs_and_investigates_but_all_invalid_targets_stop_it() {
    for remove in [false, true] {
        let mut s = five_color_setup(&["Cunning Maneuver", "Gray Ogre"]);
        let creature = s.force_permanent_on_battlefield(0, "Gray Ogre");
        cast(&mut s, "Cunning Maneuver");
        assert!(s.choose_target(Target::Permanent(creature)));
        if remove {
            let id = s.game().state.permanents[creature].as_ref().unwrap().object;
            move_card(&mut s, id, ZoneType::Graveyard);
        }
        settle(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(0, "Clue Token").len(),
            usize::from(!remove)
        );
        if !remove {
            assert_eq!(s.game().characteristics(creature).pt(), (5, 3));
            s.advance_to_active_step(1, StepKind::Main);
            assert_eq!(s.game().characteristics(creature).power, 2);
        }
    }
}

#[test]
fn farm_animals_can_decline_target_and_still_pay_sacrifice() {
    let mut s = five_color_setup(&["Curious Farm Animals"]);
    play_and_settle(&mut s, "Curious Farm Animals");
    s.game_mut().create_token("token.food", PlayerId(0));
    let id = permanent_named(&s, "Curious Farm Animals");
    activate_first(&mut s, id);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.game().state.players[0].life, 23);
    assert!(s
        .battlefield_permanents_named(0, "Curious Farm Animals")
        .is_empty());
    assert_eq!(s.battlefield_permanents_named(0, "Food Token").len(), 1);
}

#[test]
fn farm_animals_activates_without_any_artifact_or_enchantment_on_battlefield() {
    let mut s = five_color_setup(&["Curious Farm Animals"]);
    play_and_settle(&mut s, "Curious Farm Animals");
    let id = permanent_named(&s, "Curious Farm Animals");
    activate_first(&mut s, id);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.game().state.players[0].life, 23);
    assert!(s
        .battlefield_permanents_named(0, "Curious Farm Animals")
        .is_empty());
}

#[test]
fn farm_animals_destroy_an_artifact_without_targeting_a_creature() {
    let mut s = five_color_setup(&["Curious Farm Animals", "Callous Inspector"]);
    play_and_settle(&mut s, "Curious Farm Animals");
    play_and_settle(&mut s, "Callous Inspector");
    s.game_mut().create_token("token.food", PlayerId(0));
    let food = permanent_named(&s, "Food Token");
    let animal = permanent_named(&s, "Curious Farm Animals");
    let creature = permanent_named(&s, "Callous Inspector");
    activate_first(&mut s, animal);
    assert!(!s.action_space().actions.iter().any(
        |a| matches!(a,Action::ChooseTarget {target:Target::Permanent(id),..} if *id==creature)
    ));
    choose(
        &mut s,
        |a| matches!(a,Action::ChooseTarget {target:Target::Permanent(id),..} if *id==food),
    );
    spend_colorless(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Curious Farm Animals")
        .is_empty());
    assert_eq!(s.battlefield_permanents_named(0, "Food Token").len(), 1);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Food Token").is_empty());
    assert_eq!(s.game().state.players[0].life, 23);
}

#[test]
fn cycle_sacrifices_during_resolution_and_searches_two_distinct_basics() {
    let mut s = five_color_setup(&["Cycle of Renewal"]);
    let sacrificed = play_and_settle(&mut s, "Forest");
    cast(&mut s, "Cycle of Renewal");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, sacrificed);
    let one = library_card(&s, 0, "Forest");
    select_card(&mut s, one);
    let two = library_card(&s, 0, "Swamp");
    select_card(&mut s, two);
    settle(&mut s);
    for found in [one, two] {
        let id = permanent_of(&s, found).unwrap();
        assert!(s.game().state.permanents[id].as_ref().unwrap().tapped);
    }
    assert_eq!(zone_of(&s, sacrificed), Some(ZoneType::Graveyard));
}

#[test]
fn dai_li_targets_same_land_twice_then_drains_for_creatures_with_counters() {
    let mut s = five_color_setup(&["Dai Li Agents"]);
    let land = s.force_permanent_on_battlefield(0, "Forest");
    cast(&mut s, "Dai Li Agents");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(land)));
    assert!(s.choose_target(Target::Permanent(land)));
    settle(&mut s);
    assert_eq!(counters(&s, land), 2);
    let agents = permanent_named(&s, "Dai Li Agents");
    s.game_mut().state.permanents[agents]
        .as_mut()
        .unwrap()
        .without_continuous_control = false;
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    s.pass_priority();
    s.pass_priority();
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        let index = s.action_space().actions.iter().position(|a| matches!(a, Action::DeclareAttacker { permanent, attack, .. } if (*permanent == agents) == attack.is_some())).unwrap();
        s.step_action(index);
    }
    assert!(matches!(
        s.game().state.stack_objects.last(),
        Some(StackObject::TriggeredAbility(_))
    ));
    set_counters(&mut s, agents, CounterKind::PlusOnePlusOne, 1);
    resolve_top(&mut s);
    s.assert_life(0, 22);
    s.assert_life(1, 18);
}

#[test]
fn dai_li_agents_can_earthbend_two_distinct_lands() {
    let mut s = combat_priority_setup(&["Dai Li Agents"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    let swamp = s.force_permanent_on_battlefield(0, "Swamp");
    cast(&mut s, "Dai Li Agents");
    for land in [swamp, forest] {
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(land)));
    }
    settle(&mut s);
    for land in [swamp, forest] {
        let characteristics = s.game().characteristics(land);
        assert!(characteristics.is_animated);
        assert!(characteristics.types.is_land());
        assert!(characteristics.types.is_creature());
        assert_eq!(counters(&s, land), 1);
    }
}

#[test]
fn precision_has_a_real_four_mana_alternative() {
    let mut s = five_color_setup(&["Deadly Precision", "Callous Inspector"]);
    let victim = play_and_settle(&mut s, "Callous Inspector");
    let id = permanent_named(&s, "Callous Inspector");
    // Generic payment must leave black available for the base spell cost.
    s.set_player_mana_pool(0, "BGGGG");
    cast(&mut s, "Deadly Precision");
    // Pay {4} rather than sacrifice, announced before targets (CR 601.2b).
    choose_mode(&mut s, 1);
    choose(
        &mut s,
        |a| matches!(a,Action::ChooseTarget {target:Target::Permanent(p),..} if *p==id),
    );
    assert_eq!(zone_of(&s, victim), Some(ZoneType::Battlefield));
    assert_eq!(s.game().state.players[0].mana_pool.mana, [0; 6]);
    settle(&mut s);
    assert_eq!(zone_of(&s, victim), Some(ZoneType::Graveyard));
}

#[test]
fn treasure_completes_an_announced_cost_without_a_priority_window() {
    let mut s = five_color_setup(&["Deadly Precision", "Callous Inspector"]);
    let victim = play_and_settle(&mut s, "Callous Inspector");
    let target = permanent_named(&s, "Callous Inspector");
    s.game_mut().create_token("token.treasure", PlayerId(0));
    s.set_player_mana_pool(0, "0");
    cast(&mut s, "Deadly Precision");
    choose(
        &mut s,
        |a| matches!(a,Action::ChooseTarget {target:Target::Permanent(p),..} if *p==target),
    );
    assert_choice_contract(&s);
    select_card(&mut s, victim);
    let context = s.game().decision_context(PlayerId(0)).unwrap();
    assert_eq!(context.stage, "payment");
    assert_eq!(context.mana_cost.0.as_deref(), Some("{B}"));
    assert_eq!(
        context.reserved_sacrifice.0.unwrap().entity_id,
        victim.slot() as u32
    );
    assert_eq!(context.targets[0].clause, 0);
    let public = s.game().decision_context(PlayerId(1)).unwrap();
    assert_eq!(public.actor, 0);
    assert!(public.source.0.is_none() && public.targets.is_empty());
    let treasure = permanent_named(&s, "Treasure Token");
    activate_first(&mut s, treasure);
    assert_eq!(s.action_space().actions.len(), 1);
    let context = s.game().decision_context(PlayerId(0)).unwrap();
    assert_eq!(context.stage, "mana_color");
    assert_eq!(context.source.0.unwrap().label, "Deadly Precision");
    assert!(context
        .recent_facts
        .iter()
        .any(|fact| fact.contains("sacrificed Treasure")));
    let frame = s.game().semantic_decision_frame().unwrap();
    assert_eq!(frame.offers[0].label, "Add {B}");
    assert_choice_contract(&s);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 2, .. }));
    assert_eq!(zone_of(&s, victim), Some(ZoneType::Graveyard));
    assert!(s
        .battlefield_permanents_named(0, "Treasure Token")
        .is_empty());
}

#[test]
fn deadly_precision_sacrifices_artifact_before_destroying_a_different_creature() {
    let mut s = five_color_setup(&["Deadly Precision", "Gray Ogre"]);
    let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let victim_card = s.game().state.permanents[victim].as_ref().unwrap().object;
    s.game_mut().create_token("token.clue", PlayerId(0));
    let clue = permanent_named(&s, "Clue Token");
    let clue_card = s.game().state.permanents[clue].as_ref().unwrap().object;
    s.set_player_mana_pool(0, "B");
    cast(&mut s, "Deadly Precision");
    assert!(s.choose_target(Target::Permanent(victim)));
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::PayCost { .. })));
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == clue_card),
    );
    assert!(s.game().state.permanents[clue].is_none());
    assert!(s.game().state.permanents[victim].is_some());
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, victim_card), Some(ZoneType::Graveyard));
}

#[test]
fn disciple_targets_another_small_creature_pays_tap_and_survives_source_departure() {
    let mut s = five_color_setup(&[
        "Deserter's Disciple",
        "Monastery Swiftspear",
        "Gnarled Professor",
    ]);
    let disciple = s.force_permanent_on_battlefield(0, "Deserter's Disciple");
    let small = s.force_permanent_on_battlefield(0, "Monastery Swiftspear");
    s.force_permanent_on_battlefield(0, "Gnarled Professor");
    s.game_mut().state.permanents[disciple]
        .as_mut()
        .unwrap()
        .without_continuous_control = false;
    s.game_mut().scenario_refresh_priority().unwrap();
    let index = s
        .action_space()
        .actions
        .iter()
        .position(
            |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == disciple),
        )
        .unwrap();
    s.step_action(index);
    assert_eq!(s.action_space().actions.len(), 1);
    assert!(s.choose_target(Target::Permanent(small)));
    let source = s.game().state.permanents[disciple].as_ref().unwrap().object;
    assert!(s.game().state.permanents[disciple].as_ref().unwrap().tapped);
    move_card(&mut s, source, ZoneType::Graveyard);
    // Resolve on exact forks as well: the independent target mutation stays
    // in the source while each fork resolves.
    assert_choice_contract(&s);
    settle(&mut s);
    assert!(s.game().cant_be_blocked(small));
}

#[test]
fn disciple_rechecks_power_and_its_effect_expires() {
    for increased_before_resolution in [false, true] {
        let mut s = five_color_setup(&["Deserter's Disciple", "Gray Ogre"]);
        let disciple = s.force_permanent_on_battlefield(0, "Deserter's Disciple");
        let target = s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.game_mut().state.permanents[disciple]
            .as_mut()
            .unwrap()
            .without_continuous_control = false;
        activate(&mut s, disciple, 0);
        assert!(!s.choose_target(Target::Permanent(disciple)));
        assert!(s.choose_target(Target::Permanent(target)));
        if increased_before_resolution {
            set_counters(&mut s, target, CounterKind::PlusOnePlusOne, 1);
        }
        settle(&mut s);
        if !increased_before_resolution {
            set_counters(&mut s, target, CounterKind::PlusOnePlusOne, 1);
        }
        assert_eq!(
            s.game().cant_be_blocked(target),
            !increased_before_resolution
        );
        s.advance_to_active_step(1, StepKind::Main);
        assert!(!s.game().cant_be_blocked(target));
    }
}

#[test]
fn dragon_and_soldier_tokens_firebend_their_printed_amount() {
    for (key, name, amount) in [
        ("token.dragon", "Dragon Token", 4),
        ("token.soldier", "Soldier Token", 1),
    ] {
        let mut s = five_color_setup(&[]);
        s.game_mut().create_token(key, PlayerId(0));
        let token = permanent_named(&s, name);
        s.game_mut().state.permanents[token]
            .as_mut()
            .unwrap()
            .without_continuous_control = false;
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        choose(
            &mut s,
            |a| matches!(a,Action::DeclareAttacker{permanent,attack:Some(_),..} if *permanent==token),
        );
        pass_until(&mut s, ActionSpaceKind::Priority);
        settle(&mut s);
        assert_eq!(combat_red(&s), amount);
        s.advance_to_active_step(0, StepKind::PostcombatMain);
        assert_eq!(combat_red(&s), 0);
    }
}

#[test]
fn dragonfly_swarm_power_counts_noncreature_nonland_graveyard_cards() {
    let mut s = Scenario::new(
        deck(&[
            ("Island", 12),
            ("Mountain", 8),
            ("Dragonfly Swarm", 4),
            ("Pop Quiz", 8),
            ("Otter-Penguin", 8),
        ]),
        deck(&[("Plains", 36), ("Pop Quiz", 4)]),
        332,
    );
    let swarm = s.force_permanent_on_battlefield(0, "Dragonfly Swarm");
    let in_hand = force_new_card_in_hand(&mut s, 0, "Dragonfly Swarm");
    assert_eq!(s.game().object_pt(in_hand), (0, 3));
    assert_eq!(s.game().characteristics(swarm).pt(), (0, 3));

    plant_in_graveyard(&mut s, 0, "Pop Quiz");
    plant_in_graveyard(&mut s, 0, "Pop Quiz");
    assert_eq!(s.game().object_pt(in_hand), (2, 3));
    assert_eq!(s.game().characteristics(swarm).pt(), (2, 3));

    plant_in_graveyard(&mut s, 0, "Otter-Penguin");
    plant_in_graveyard(&mut s, 0, "Island");
    plant_in_graveyard(&mut s, 1, "Pop Quiz");
    assert_eq!(s.game().object_pt(in_hand), (2, 3));
    assert_eq!(s.game().characteristics(swarm).pt(), (2, 3));
}

#[test]
fn dragonfly_swarm_death_trigger_needs_lesson_at_fire_time() {
    let mut s = Scenario::new(
        deck(&[
            ("Island", 12),
            ("Dragonfly Swarm", 4),
            ("It'll Quench Ya!", 12),
            ("Otter-Penguin", 12),
        ]),
        deck(&[("Mountain", 24), ("Lightning Bolt", 16)]),
        333,
    );
    // Without a Lesson in the graveyard: dying does not trigger.
    let swarm = s.force_permanent_on_battlefield(0, "Dragonfly Swarm");
    let swarm_card = permanent(&s, swarm).object;
    let hand_before = s.zone_size(0, ZoneType::Hand);
    move_card(&mut s, swarm_card, ZoneType::Graveyard);
    assert!(s.game().state.pending_triggers.is_empty());
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand_before);

    // With a Lesson: dying draws a card.
    plant_in_graveyard(&mut s, 0, "It'll Quench Ya!");
    let swarm2 = s.force_permanent_on_battlefield(0, "Dragonfly Swarm");
    let swarm2_card = permanent(&s, swarm2).object;
    let hand_before = s.zone_size(0, ZoneType::Hand);
    move_card(&mut s, swarm2_card, ZoneType::Graveyard);
    resolve_everything(&mut s); // death trigger resolves
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand_before + 1);
}

/// Earth Kingdom Jailer in hand with three Plains out; player 1 holds creatures and Bolts.
fn jailer_scenario(seed: u64) -> Scenario {
    let mut s = Scenario::new(
        deck(&[("Plains", 24), ("Earth Kingdom Jailer", 16)]),
        deck(&[
            ("Mountain", 16),
            ("Gray Ogre", 8),
            ("Raging Goblin", 8),
            ("Lightning Bolt", 8),
        ]),
        seed,
    );
    force_lands(&mut s, 0, "Plains", 3);
    clear_hand(&mut s, 0);
    clear_hand(&mut s, 1);
    s.force_card_in_hand(0, "Earth Kingdom Jailer");
    s
}

#[test]
fn jailer_exiles_and_returns_on_leaving() {
    let mut s = jailer_scenario(311);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = permanent(&s, ogre).object;
    s.advance_to_active_step(0, StepKind::Main);
    cast_and_resolve(&mut s);

    // ETB: choose the Ogre (mv 3).
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    s.pass_priority();
    s.pass_priority(); // trigger resolves

    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Exile));
    assert_eq!(s.game().state.exile_links.len(), 1);

    // Kill the Jailer: the Ogre returns immediately, under its owner.
    let jailer = s.battlefield_permanents_named(0, "Earth Kingdom Jailer")[0];
    let jailer_card = permanent(&s, jailer).object;
    move_card(&mut s, jailer_card, ZoneType::Graveyard);

    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Battlefield));
    let returned = permanent_of(&s, ogre_card).expect("re-entered");
    assert_eq!(permanent(&s, returned).controller, PlayerId(1));
    assert!(s.game().state.exile_links.is_empty());
}

/// CR 400.7j lets the original effect find only the appearance it exiled.
#[test]
fn jailer_does_not_return_a_card_that_left_exile_and_was_exiled_again() {
    let mut s = jailer_scenario(316);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let object = permanent(&s, ogre).object;
    s.advance_to_active_step(0, StepKind::Main);
    cast_and_resolve(&mut s);
    assert!(s.choose_target(Target::Permanent(ogre)));
    s.pass_priority();
    s.pass_priority();
    assert_eq!(zone_of(&s, object), Some(ZoneType::Exile));
    let exiled = now(&s, object);
    assert_eq!(s.game().state.exile_links[0].exiled_object, exiled);
    // Retained v16 link bytes still name the old numeric row.
    let link = serde_json::to_value(&s.game().state.exile_links[0]).unwrap();
    assert_eq!(link["exiled_card"], serde_json::to_value(object).unwrap());

    let object = move_card(&mut s, object, ZoneType::Hand);
    let object = move_card(&mut s, object, ZoneType::Exile);
    assert_ne!(s.game().state.live(now(&s, object)), Some(exiled));
    let jailer = s.battlefield_permanents_named(0, "Earth Kingdom Jailer")[0];
    let source = permanent(&s, jailer).object;
    move_card(&mut s, source, ZoneType::Graveyard);

    assert_eq!(zone_of(&s, object), Some(ZoneType::Exile));
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    assert!(s.game().state.exile_links.is_empty());
}

#[test]
fn jailer_target_is_up_to_one_and_mv_gated() {
    let mut s = jailer_scenario(312);
    let _ogre = s.force_permanent_on_battlefield(1, "Gray Ogre"); // mv 3
    let _goblin = s.force_permanent_on_battlefield(1, "Raging Goblin"); // mv 1
    s.advance_to_active_step(0, StepKind::Main);
    cast_and_resolve(&mut s);

    let space = s.action_space().clone();
    assert_eq!(space.kind, ActionSpaceKind::ChooseTarget);
    // One legal target (the Ogre; the Goblin's mana value is too small)
    // plus Decline ("up to one").
    assert_eq!(space.actions.len(), 2);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    s.pass_priority();
    s.pass_priority(); // trigger resolves with no target

    assert_eq!(s.game().state.zones.size(ZoneType::Exile, PlayerId(1)), 0);
    assert!(s.game().state.exile_links.is_empty());
}

#[test]
fn jailer_trigger_still_fires_with_no_legal_targets() {
    let mut s = jailer_scenario(313);
    let _goblin = s.force_permanent_on_battlefield(1, "Raging Goblin"); // mv 1 only
    s.advance_to_active_step(0, StepKind::Main);
    cast_and_resolve(&mut s);
    // "Up to one target" with zero legal targets: no choice surfaces, the
    // trigger resolves as a no-op, play continues.
    s.advance_until(
        |scenario| scenario.action_space().kind == ActionSpaceKind::Priority,
        "expected play to continue".to_string(),
    );
    assert_eq!(s.game().state.zones.size(ZoneType::Exile, PlayerId(1)), 0);
}

#[test]
fn jailer_killed_in_response_exiles_nothing() {
    let mut s = jailer_scenario(314);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = permanent(&s, ogre).object;
    force_lands(&mut s, 1, "Mountain", 1);
    s.force_card_in_hand(1, "Lightning Bolt");
    s.advance_to_active_step(0, StepKind::Main);
    cast_and_resolve(&mut s);

    assert!(s.choose_target(Target::Permanent(ogre)));
    // Trigger is on the stack. In response, the opponent bolts the 3/3
    // Jailer.
    let jailer = s.battlefield_permanents_named(0, "Earth Kingdom Jailer")[0];
    s.pass_priority();
    cast_only(&mut s);
    assert!(s.choose_target(Target::Permanent(jailer)));
    s.pass_priority();
    s.pass_priority(); // bolt resolves, Jailer dies
    s.pass_priority();
    s.pass_priority(); // exile trigger resolves — source gone, no exile

    assert_eq!(
        zone_of(&s, ogre_card),
        Some(ZoneType::Battlefield),
        "nothing is exiled when the Jailer left first (CR 610.3a)"
    );
    assert!(s.game().state.exile_links.is_empty());
}

#[test]
fn jailer_old_trigger_does_not_follow_reentered_source() {
    let mut s = jailer_scenario(315);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = permanent(&s, ogre).object;
    s.advance_to_active_step(0, StepKind::Main);
    cast_and_resolve(&mut s);

    assert!(s.choose_target(Target::Permanent(ogre)));
    let jailer = s.battlefield_permanents_named(0, "Earth Kingdom Jailer")[0];
    let jailer_card = permanent(&s, jailer).object;
    let old_ref = s
        .game()
        .state
        .live(now(&s, jailer_card))
        .expect("old Jailer ref");

    let jailer_card = move_card(&mut s, jailer_card, ZoneType::Hand);
    let jailer_card = move_card(&mut s, jailer_card, ZoneType::Battlefield);
    // Ignore the later incarnation's ETB trigger and resolve only the old
    // trigger already on the stack.
    s.game_mut().state.pending_triggers.clear();
    let new_ref = s
        .game()
        .state
        .live(now(&s, jailer_card))
        .expect("new Jailer ref");
    assert_ne!(old_ref, new_ref);
    assert_eq!(
        s.game().state.card_id(old_ref),
        s.game().state.card_id(new_ref)
    );

    s.pass_priority();
    s.pass_priority();

    assert_eq!(
        zone_of(&s, ogre_card),
        Some(ZoneType::Battlefield),
        "the old trigger must not attach its duration to the new Jailer object"
    );
    assert!(s.game().state.exile_links.is_empty());
}

#[test]
fn protectors_sacrifice_is_committed_and_only_another_own_ally_is_legal() {
    let mut s = five_color_setup(&[
        "Earth Kingdom Protectors",
        "Avatar Enthusiasts",
        "Gray Ogre",
    ]);
    let protector = s.force_permanent_on_battlefield(0, "Earth Kingdom Protectors");
    let ally = s.force_permanent_on_battlefield(0, "Avatar Enthusiasts");
    let other = s.force_permanent_on_battlefield(1, "Avatar Enthusiasts");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(keywords(&s, protector).has(Keyword::Vigilance));
    activate(&mut s, protector, 0);
    for illegal in [protector, other, ogre] {
        assert!(!s.action_space().actions.iter().any(
            |a| matches!(a,Action::ChooseTarget{target:Target::Permanent(p),..} if *p==illegal)
        ));
    }
    assert!(s.choose_target(Target::Permanent(ally)));
    settle(&mut s);
    assert!(s.game().state.permanents[protector].is_none());
    assert!(keywords(&s, ally).has(Keyword::Indestructible));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!keywords(&s, ally).has(Keyword::Indestructible));
}

#[test]
fn earth_kingdom_soldier_offers_zero_one_or_two_distinct_own_creatures() {
    for count in 0..=2 {
        let mut s = five_color_setup(&["Earth Kingdom Soldier", "Gray Ogre"]);
        let a = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let b = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let opponent = s.force_permanent_on_battlefield(1, "Gray Ogre");
        cast(&mut s, "Earth Kingdom Soldier");
        spend_named(&mut s, |label| label.starts_with("Spend {G}"));
        spend_colorless(&mut s);
        assert_eq!(top_spell(&s).spent.amounts(), [0, 0, 0, 0, 1, 4]);
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(!s.action_space().actions.iter().any(
            |act| matches!(act,Action::ChooseTarget{target:Target::Permanent(p),..} if *p==opponent)
        ));
        if count >= 1 {
            assert!(s.choose_target(Target::Permanent(a)));
            assert!(!s.action_space().actions.iter().any(
                |act| matches!(act,Action::ChooseTarget{target:Target::Permanent(p),..} if *p==a)
            ));
        }
        if count == 2 {
            assert!(s.choose_target(Target::Permanent(b)));
        } else {
            choose(&mut s, |act| matches!(act, Action::Decline { .. }));
        }
        settle(&mut s);
        assert_eq!(counters(&s, a), i32::from(count >= 1));
        assert_eq!(counters(&s, b), i32::from(count == 2));
        assert_eq!(counters(&s, opponent), 0);
        assert!(keywords(&s, permanent_named(&s, "Earth Kingdom Soldier")).has(Keyword::Vigilance));
    }
}

#[test]
fn lieutenant_counters_each_other_ally_and_grows() {
    let mut s = Scenario::new(
        deck(&[
            ("Plains", 8),
            ("Forest", 8),
            ("Earth King's Lieutenant", 8),
            ("Kyoshi Warriors", 8),
            ("Otter-Penguin", 4),
            ("Invasion Reinforcements", 4),
        ]),
        deck(&[("Plains", 40)]),
        361,
    );
    let kyoshi = s.force_permanent_on_battlefield(0, "Kyoshi Warriors");
    let penguin = s.force_permanent_on_battlefield(0, "Otter-Penguin");
    force_lands(&mut s, 0, "Plains", 2);
    force_lands(&mut s, 0, "Forest", 2);
    clear_hand(&mut s, 0);
    s.force_card_in_hand(0, "Earth King's Lieutenant");
    s.advance_to_active_step(0, StepKind::Main);
    cast_and_resolve(&mut s);
    // Force the next castable into hand *before* the trigger resolves so
    // the recomputed action space can see it.
    force_new_card_in_hand(&mut s, 0, "Invasion Reinforcements");
    s.pass_priority();
    s.pass_priority(); // ETB trigger resolves

    let lieutenant = s.battlefield_permanents_named(0, "Earth King's Lieutenant")[0];
    assert_eq!(
        permanent(&s, kyoshi).counter_count(CounterKind::PlusOnePlusOne),
        1,
        "other Ally gets a counter"
    );
    assert_eq!(
        permanent(&s, penguin).counter_count(CounterKind::PlusOnePlusOne),
        0,
        "non-Ally does not"
    );
    assert_eq!(
        permanent(&s, lieutenant).counter_count(CounterKind::PlusOnePlusOne),
        0,
        "not itself"
    );

    // Another Ally enters: the Lieutenant grows — twice, because the
    // Reinforcements' Ally token is itself another entering Ally.
    cast_and_resolve(&mut s);
    resolve_everything(&mut s); // Lieutenant + Reinforcements triggers
    assert_eq!(
        permanent(&s, lieutenant).counter_count(CounterKind::PlusOnePlusOne),
        2
    );
}

#[test]
fn avatar_state_grants_a_visible_incarnation_local_subtype_and_cleans_up() {
    let mut s = five_color_setup(&["Enter the Avatar State", "Gnarled Professor"]);
    let target = s.force_permanent_on_battlefield(0, "Gnarled Professor");
    settle(&mut s);
    cast(&mut s, "Enter the Avatar State");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert_choice_contract(&s);
    s.choose_target(Target::Permanent(target));
    use managym::search_state::witness;
    let mut branch = s.game().clone();
    let root = witness(&branch);
    let mark = branch.clone();
    for _ in 0..8 {
        if !branch.characteristics(target).added_subtypes.is_empty() {
            break;
        }
        let index = branch
            .action_space()
            .unwrap()
            .actions
            .iter()
            .position(|action| matches!(action, Action::PassPriority { .. }))
            .unwrap();
        branch.step(index).unwrap();
    }
    assert_eq!(
        branch.characteristics(target).added_subtypes,
        vec!["Avatar"]
    );
    branch = mark;
    assert_eq!(witness(&branch), root);
    settle(&mut s);
    let permanent = s.game().state.permanents[target].as_ref().unwrap();
    assert_eq!(
        s.game().characteristics(target).added_subtypes,
        vec!["Avatar"]
    );
    let keywords = s.game().characteristics(target).keywords;
    assert!(
        keywords.has(Keyword::Flying)
            && keywords.has(Keyword::FirstStrike)
            && keywords.has(Keyword::Lifelink)
            && keywords.has(Keyword::Hexproof)
    );
    let obs = Observation::for_player(s.game(), PlayerId(0));
    assert_eq!(
        obs.agent_permanents
            .iter()
            .find(|p| p.id == permanent.id.0 as i32)
            .unwrap()
            .temp_subtypes,
        vec!["Avatar"]
    );
    let mut branch = s.game().clone();
    let object_id = branch.state.permanents[target].as_ref().unwrap().object;
    let object_id = branch.move_object(object_id, ZoneType::Hand);
    let object_id = branch.move_object(object_id, ZoneType::Battlefield);
    let reentered = branch.state.permanent_of(object_id).unwrap();
    assert!(branch.characteristics(reentered).added_subtypes.is_empty());
    assert_eq!(
        s.game().characteristics(target).added_subtypes,
        vec!["Avatar"]
    );
    s.advance_to_active_step(1, StepKind::Main);
    assert!(s.game().characteristics(target).added_subtypes.is_empty());
}

#[test]
fn avatar_state_grants_keywords_and_hexproof_blocks_opponent_targeting() {
    let mut s = Scenario::new(
        deck(&[
            ("Plains", 16),
            ("Enter the Avatar State", 12),
            ("Kyoshi Warriors", 12),
        ]),
        deck(&[("Mountain", 24), ("Lightning Bolt", 16)]),
        373,
    );
    let kyoshi = s.force_permanent_on_battlefield(0, "Kyoshi Warriors");
    force_lands(&mut s, 0, "Plains", 1);
    force_lands(&mut s, 1, "Mountain", 1);
    clear_hand(&mut s, 0);
    clear_hand(&mut s, 1);
    s.force_card_in_hand(0, "Enter the Avatar State");
    s.force_card_in_hand(1, "Lightning Bolt");
    s.advance_to_active_step(0, StepKind::Main);

    cast_only(&mut s);
    assert!(s.choose_target(Target::Permanent(kyoshi)));
    s.pass_priority();
    s.pass_priority();

    let granted = keywords(&s, kyoshi);
    assert!(
        granted.has(Keyword::Flying)
            && granted.has(Keyword::FirstStrike)
            && granted.has(Keyword::Lifelink)
            && granted.has(Keyword::Hexproof)
    );

    // All four grants are agent-visible on the permanent entry.
    let obs = Observation::new(s.game(), &[]);
    let kyoshi_object_id = permanent(&s, kyoshi).id.0 as i32;
    let kyoshi_perm = obs
        .agent_permanents
        .iter()
        .chain(obs.opponent_permanents.iter())
        .find(|perm| perm.id == kyoshi_object_id)
        .expect("Kyoshi Warriors permanent should be observable");
    assert!(
        kyoshi_perm.keywords.has(Keyword::Flying)
            && kyoshi_perm.keywords.has(Keyword::FirstStrike)
            && kyoshi_perm.keywords.has(Keyword::Lifelink)
            && kyoshi_perm.keywords.has(Keyword::Hexproof),
        "granted keywords (incl. hexproof) must be encoded"
    );

    // The opponent's Bolt cannot target the hexproof creature: the only
    // remaining legal target is a player, so targeting it is impossible.
    s.pass_priority();
    cast_only(&mut s);
    assert!(
        !s.choose_target(Target::Permanent(kyoshi)),
        "hexproof forbids opponent targeting"
    );
    // Bolt the controller instead to unwind the pending choice.
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    s.pass_priority();
    s.pass_priority();
    s.assert_life(0, 17);

    // Wears off at cleanup.
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(!keywords(&s, kyoshi).has(Keyword::Hexproof));
}

#[test]
fn fancy_footwork_untaps_and_buffs_one_or_two_targets() {
    let mut s = Scenario::new(
        deck(&[
            ("Plains", 16),
            ("Fancy Footwork", 12),
            ("Kyoshi Warriors", 12),
        ]),
        deck(&[("Plains", 40)]),
        372,
    );
    let w1 = s.force_permanent_on_battlefield(0, "Kyoshi Warriors");
    let w2 = s.force_permanent_on_battlefield(0, "Kyoshi Warriors");
    s.game_mut().state.permanents[w1]
        .as_mut()
        .expect("w1")
        .tapped = true;
    s.game_mut().state.permanents[w2]
        .as_mut()
        .expect("w2")
        .tapped = true;
    force_lands(&mut s, 0, "Plains", 3);
    clear_hand(&mut s, 0);
    s.force_card_in_hand(0, "Fancy Footwork");
    s.advance_to_active_step(0, StepKind::Main);

    cast_only(&mut s);
    assert!(s.choose_target(Target::Permanent(w1)));
    // Min 1 met; the second target is optional but we take it.
    assert!(s.choose_target(Target::Permanent(w2)));
    s.pass_priority();
    s.pass_priority();

    assert!(!permanent(&s, w1).tapped);
    assert!(!permanent(&s, w2).tapped);
    assert_eq!(s.game().characteristics(w1).pt(), (5, 5));
    assert_eq!(s.game().characteristics(w2).pt(), (5, 5));
}

#[test]
fn fancy_footwork_one_target_or_one_remaining_target_expires() {
    for two in [false, true] {
        let mut s = five_color_setup(&["Fancy Footwork", "Gray Ogre"]);
        let own = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let other = s.force_permanent_on_battlefield(1, "Gray Ogre");
        s.game_mut().state.permanents[other]
            .as_mut()
            .unwrap()
            .tapped = true;
        cast(&mut s, "Fancy Footwork");
        assert!(!s
            .action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::Decline { .. })));
        assert!(s.choose_target(Target::Permanent(other)));
        assert!(!s.choose_target(Target::Permanent(other)));
        if two {
            assert!(s.choose_target(Target::Permanent(own)));
            let id = s.game().state.permanents[own].as_ref().unwrap().object;
            move_card(&mut s, id, ZoneType::Hand);
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        assert!(!tapped(&s, other));
        assert_eq!(s.game().characteristics(other).pt(), (4, 4));
        s.advance_to_active_step(1, StepKind::Main);
        assert_eq!(s.game().characteristics(other).pt(), (2, 2));
    }
}

/// Fire Nation Cadets ready to attack, optionally with a Lesson in the graveyard
/// so its firebending is granted.
fn cadets_scenario(seed: u64, with_lesson: bool) -> (Scenario, PermanentId) {
    let mut s = Scenario::new(
        deck(&[
            ("Mountain", 12),
            ("Fire Nation Cadets", 8),
            ("Firebending Lesson", 12),
            ("It'll Quench Ya!", 8),
        ]),
        deck(&[("Plains", 24), ("Wall of Stone", 16)]),
        seed,
    );
    let cadets = s.force_permanent_on_battlefield(0, "Fire Nation Cadets");
    clear_summoning_sickness(&mut s, cadets);
    clear_hand(&mut s, 0);
    if with_lesson {
        plant_in_graveyard(&mut s, 0, "It'll Quench Ya!");
    }
    (s, cadets)
}

#[test]
fn firebending_only_triggers_with_lesson_in_graveyard() {
    let (mut s, cadets) = cadets_scenario(341, false);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, cadets);
    // No Lesson: the granted ability does not exist, no trigger fires.
    assert!(s.game().state.pending_triggers.is_empty());
    assert_eq!(combat_red(&s), 0);
}

#[test]
fn firebending_mana_lasts_until_end_of_combat_and_casts_spells() {
    let (mut s, cadets) = cadets_scenario(342, true);
    s.force_card_in_hand(0, "Firebending Lesson");
    let wall = s.force_permanent_on_battlefield(1, "Wall of Stone");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, cadets);
    s.pass_priority();
    s.pass_priority(); // firebending trigger resolves

    assert_eq!(combat_red(&s), 2, "firebending 2 added {{R}}{{R}}");

    // The mana survives into the declare-blockers step (a normal pool
    // would have emptied at the step boundary)...
    s.advance_to_step(StepKind::DeclareBlockers);
    while s.action_space().kind == ActionSpaceKind::DeclareBlocker {
        s.decline_block();
    }
    assert_eq!(combat_red(&s), 2);

    // ...and casts an instant with no lands at all (Firebending Lesson,
    // {R}, unkicked — kicker {4} is unaffordable).
    cast_only(&mut s);
    assert!(s.choose_target(Target::Permanent(wall)));
    s.pass_priority();
    s.pass_priority();
    assert_eq!(permanent(&s, wall).damage, 2);
    assert_eq!(combat_red(&s), 1, "one {{R}} spent from the combat pool");

    // Whatever's left empties as combat ends.
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(combat_red(&s), 0);
}

#[test]
fn cadets_pump_ability_buffs_until_end_of_turn() {
    let (mut s, cadets) = cadets_scenario(343, false);
    force_lands(&mut s, 0, "Mountain", 2);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(s.take_action_by_type(ActionType::PriorityActivateAbility));
    s.pass_priority();
    s.pass_priority(); // ability resolves
    assert_eq!(s.game().characteristics(cadets).pt(), (2, 2));
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(s.game().characteristics(cadets).pt(), (1, 2));
}

#[test]
fn cadets_keep_announced_firebending_after_last_lesson_leaves() {
    let mut s = five_color_setup(&["Fire Nation Cadets", "Firebending Lesson"]);
    let cadets = s.force_permanent_on_battlefield(0, "Fire Nation Cadets");
    let lesson = library_card(&s, 0, "Firebending Lesson");
    let lesson = move_card(&mut s, lesson, ZoneType::Graveyard);
    s.game_mut().state.permanents[cadets]
        .as_mut()
        .unwrap()
        .without_continuous_control = false;
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    choose(
        &mut s,
        |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == cadets),
    );
    pass_until(&mut s, ActionSpaceKind::Priority);
    move_card(&mut s, lesson, ZoneType::Exile);
    settle(&mut s);
    // The ability existed when attacking. Losing it cannot remove its trigger.
    assert_eq!(combat_red(&s), 2);
}

#[test]
fn cadets_gaining_firebending_after_attacking_do_not_trigger_it() {
    let mut s = five_color_unfunded_setup(&["Fire Nation Cadets", "Firebending Lesson"]);
    let cadets = s.force_permanent_on_battlefield(0, "Fire Nation Cadets");
    clear_summoning_sickness(&mut s, cadets);
    declare_attackers(&mut s, &[cadets]);
    assert!(s.game().state.stack_objects.is_empty());
    plant_in_graveyard(&mut s, 0, "Firebending Lesson");
    settle(&mut s);
    assert_eq!(combat_red(&s), 0);

    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    declare_attackers(&mut s, &[cadets]);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);
    assert_eq!(combat_red(&s), 2);
}

#[test]
fn fire_sages_counter_cost_and_firebending_mana_lifetime() {
    let mut s = five_color_setup(&["Fire Sages"]);
    let sages = s.force_permanent_on_battlefield(0, "Fire Sages");
    s.set_player_mana_pool(0, "1RR");
    activate(&mut s, sages, 0);
    settle(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    assert_eq!(counters(&s, sages), 1);
    s.game_mut().state.permanents[sages]
        .as_mut()
        .unwrap()
        .without_continuous_control = false;
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    choose(
        &mut s,
        |a| matches!(a,Action::DeclareAttacker { permanent,attack:Some(_),.. } if *permanent==sages),
    );
    pass_until(&mut s, ActionSpaceKind::Priority);
    settle(&mut s);
    assert_eq!(combat_red(&s), 1);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    assert_eq!(combat_red(&s), 1);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(combat_red(&s), 0);
}

/// Firebending Lesson in hand at player 0's main phase, with a Wall of Stone to target.
fn firebending_setup(seed: u64, mountains: usize) -> (Scenario, PermanentId) {
    let mut s = Scenario::new(
        deck(&[("Mountain", 24), ("Firebending Lesson", 16)]),
        deck(&[("Plains", 24), ("Wall of Stone", 16)]),
        seed,
    );
    let wall = s.force_permanent_on_battlefield(1, "Wall of Stone");
    force_lands(&mut s, 0, "Mountain", mountains);
    clear_hand(&mut s, 0);
    s.force_card_in_hand(0, "Firebending Lesson");
    s.advance_to_active_step(0, StepKind::Main);
    (s, wall)
}

#[test]
fn treasure_is_available_when_announcing_a_kicker_cost() {
    let mut s = five_color_setup(&["Firebending Lesson", "Gnarled Professor"]);
    let victim = s.force_permanent_on_battlefield(1, "Gnarled Professor");
    s.game_mut().create_token("token.treasure", PlayerId(0));
    s.set_player_mana_pool(0, "3R");
    cast(&mut s, "Firebending Lesson");
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    choose(
        &mut s,
        |a| matches!(a,Action::ChooseTarget {target:Target::Permanent(id),..} if *id==victim),
    );
    let treasure = permanent_named(&s, "Treasure Token");
    activate_first(&mut s, treasure);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 4, .. }));
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(1, "Gnarled Professor")
        .is_empty());
}

#[test]
fn firebending_lesson_kicked_deals_five() {
    let (mut s, wall) = firebending_setup(31, 5);
    cast_only(&mut s);
    let space = s.action_space();
    assert_eq!(space.kind, ActionSpaceKind::PayOrNot);
    assert_eq!(space.player, Some(PlayerId(0)));
    assert!(s.take_action_by_type(ActionType::PayCost));
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(wall)));
    // All five mountains paid for {R} + kicker {4}.
    assert_eq!(s.untapped_permanents_named(0, "Mountain"), 0);
    s.pass_priority();
    s.pass_priority();
    assert_eq!(permanent(&s, wall).damage, 5);
}

#[test]
fn firebending_lesson_unkicked_deals_two() {
    let (mut s, wall) = firebending_setup(32, 5);
    cast_only(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    assert!(s.choose_target(Target::Permanent(wall)));
    s.pass_priority();
    s.pass_priority();
    assert_eq!(permanent(&s, wall).damage, 2);
}

/// With only enough mana for the base cost, the kicker choice is not
/// offered - casting goes straight to targeting.
#[test]
fn firebending_lesson_kicker_not_offered_when_unaffordable() {
    let (mut s, wall) = firebending_setup(33, 2);
    cast_only(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(wall)));
    s.pass_priority();
    s.pass_priority();
    assert_eq!(permanent(&s, wall).damage, 2);
}

#[test]
fn first_time_flyer_conditional_static_recomputes_on_read() {
    let mut s = Scenario::new(
        deck(&[
            ("Island", 16),
            ("First-Time Flyer", 12),
            ("It'll Quench Ya!", 12),
        ]),
        deck(&[("Plains", 40)]),
        323,
    );
    let flyer = s.force_permanent_on_battlefield(0, "First-Time Flyer");
    assert_eq!(s.game().characteristics(flyer).pt(), (1, 2));

    // A Lesson hits the graveyard: the buff switches on...
    let lesson = plant_in_graveyard(&mut s, 0, "It'll Quench Ya!");
    assert_eq!(s.game().characteristics(flyer).pt(), (2, 3));

    // ...and off again when it leaves (recomputed on read, no state).
    s.game_mut()
        .state
        .place_object(lesson, PlayerId(0), ZoneType::Library);
    assert_eq!(s.game().characteristics(flyer).pt(), (1, 2));
}

// Release notes: tla/clue #1 (CR 111.10f)
#[test]
fn fortune_teller_clue_sacrifices_to_draw_and_ceases_to_exist() {
    let mut s = Scenario::new(
        deck(&[("Island", 24), ("Forecasting Fortune Teller", 16)]),
        deck(&[("Island", 40)]),
        31,
    );
    force_lands(&mut s, 0, "Island", 4);
    s.force_card_in_hand(0, "Forecasting Fortune Teller");
    s.advance_to_active_step(0, StepKind::Main);
    cast_and_resolve(&mut s);
    resolve_until_priority(&mut s);

    let clues = s.battlefield_permanents_named(0, "Clue Token");
    assert_eq!(clues.len(), 1, "Clue token should be created");
    let clue_card = permanent(&s, clues[0]).object;
    assert!(s.game().state[clue_card].kind() == ObjectKind::Token);
    assert!(s.game().state[clue_card].types.is_artifact());

    // "{2}, Sacrifice this token: Draw a card."
    let hand_before = s.zone_size(0, ZoneType::Hand);
    s.assert_action_available(ActionType::PriorityActivateAbility);
    assert!(s.take_action_by_type(ActionType::PriorityActivateAbility));
    // The sacrifice is paid on activation: the Clue is already gone.
    assert!(s.battlefield_permanents_named(0, "Clue Token").is_empty());
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand_before + 1);

    // CR 704.5d — the token ceased to exist instead of staying in a zone.
    assert_eq!(zone_of(&s, clue_card), None);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 0);
}

#[test]
fn gather_creates_per_plains_and_scry_orders_both_library_ends_privately() {
    let mut s = five_color_setup(&["Gather the White Lotus"]);
    s.force_permanent_on_battlefield(0, "Plains");
    s.force_permanent_on_battlefield(0, "Plains");
    let objects = pin_top(&mut s, &["Island", "Forest"]);
    cast(&mut s, "Gather the White Lotus");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Scry);
    assert_eq!(s.battlefield_permanents_named(0, "Ally Token").len(), 2);
    assert_eq!(s.action_space().actions.len(), 4);
    for placement in [[false, false], [true, true], [false, true]] {
        let mut branch = s.clone();
        for (object, to_bottom) in objects.iter().rev().zip(placement) {
            let other = Observation::for_player(branch.game(), PlayerId(1));
            assert!(other.opponent.known_library.is_empty());
            assert!(other
                .opponent_cards
                .iter()
                .all(|c| c.zone != ZoneType::Library));
            assert_eq!(library_top(&branch, 0), objects[0]);
            let index = branch
                .action_space()
                .actions
                .iter()
                .position(|a| {
                    matches!(a, Action::ScryCard { object: c, to_bottom: bottom, .. }
                        if c == object && *bottom == to_bottom)
                })
                .unwrap();
            branch.step_action(index);
        }
        let cards = branch
            .game()
            .state
            .zones
            .zone_objects(ZoneType::Library, PlayerId(0));
        let expected = [now(&branch, objects[1]), now(&branch, objects[0])];
        match placement {
            [true, true] => assert_eq!([cards[0], cards[1]], expected),
            [false, false] => {
                assert_eq!(cards.last(), Some(&expected[0]));
                assert_eq!(cards[cards.len() - 2], expected[1]);
            }
            [false, true] => {
                assert_eq!(cards.last(), Some(&expected[0]));
                assert_eq!(cards[0], expected[1]);
            }
            _ => unreachable!(),
        }
    }
}

#[test]
fn scry_respects_instructions_before_and_after_it() {
    let mut gather = five_color_setup(&["Gather the White Lotus"]);
    gather.force_permanent_on_battlefield(0, "Plains");
    cast(&mut gather, "Gather the White Lotus");
    spend_colorless(&mut gather);
    pass_until(&mut gather, ActionSpaceKind::Scry);
    assert_eq!(
        gather.battlefield_permanents_named(0, "Ally Token").len(),
        1
    );

    let mut kuruk = five_color_setup(&["The Legend of Kuruk"]);
    let pinned = pin_top(&mut kuruk, &["Island", "Forest"]);
    let saga = cast(&mut kuruk, "The Legend of Kuruk");
    spend_colorless(&mut kuruk);
    pass_until(&mut kuruk, ActionSpaceKind::Scry);
    assert!(permanent_of(&kuruk, saga).is_some());
    assert!(hand(&kuruk, 0).is_empty(), "chapter has not drawn yet");
    for (object, bottom) in [(pinned[0], true), (pinned[1], false)] {
        choose(&mut kuruk, |a| {
            matches!(a, Action::ScryCard { object: card, to_bottom, .. }
            if *card == object && *to_bottom == bottom)
        });
    }
    assert_eq!(hand(&kuruk, 0), [now(&kuruk, pinned[1])]);
    assert_eq!(library(&kuruk, 0)[0], now(&kuruk, pinned[0]));
}

#[test]
fn vizier_library_top_cast_preserves_the_private_scry_order() {
    let mut s = five_color_setup(&[
        "Gather the White Lotus",
        "Vizier of the Menagerie",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Vizier of the Menagerie");
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let cards = pin_top(&mut s, &["Forest", "Island"]);
    cast(&mut s, "Gather the White Lotus");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Scry);
    for card in &cards {
        choose(
            &mut s,
            |a| matches!(a, Action::ScryCard {object, to_bottom: false, ..} if object == card),
        );
    }
    settle(&mut s);
    let ogre = move_card(&mut s, ogre, ZoneType::Library);
    s.game_mut().scenario_refresh_priority().unwrap();
    let forest = s.game().state[cards[0]].definition_id.0;
    let island = s.game().state[cards[1]].definition_id.0;
    let before = Observation::for_player(s.game(), PlayerId(0));
    assert_eq!(before.agent.known_library.get(&1), Some(&forest));
    assert_eq!(before.agent.known_library.get(&2), Some(&island));

    cast_card(&mut s, ogre);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Battlefield));
    let owner = Observation::for_player(s.game(), PlayerId(0));
    assert_eq!(owner.agent.known_library.get(&0), Some(&forest));
    // Vizier shows the new top. Only memory can supply the next position.
    assert_eq!(owner.agent.known_library.get(&1), Some(&island));
    let other = Observation::for_player(s.game(), PlayerId(1));
    assert!(other.opponent.known_library.is_empty());
}

#[test]
fn scry_possible_world_materialization_preserves_inspected_cards_and_order_choices() {
    use managym::possible_worlds::{MaterializeMode, PossibleWorldSpace};
    let mut s = five_color_setup(&["Gather the White Lotus"]);
    cast(&mut s, "Gather the White Lotus");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Scry);
    for partial in [false, true] {
        if partial {
            s.step_action(0);
        }
        let view = Observation::for_player(s.game(), PlayerId(0)).to_json();
        let space = PossibleWorldSpace::for_viewer(s.game(), PlayerId(0));
        for seed in 0..5 {
            let branch = space
                .materialize_index(s.game(), 0, seed, MaterializeMode::PreserveViewerRoot)
                .unwrap();
            assert_eq!(
                Observation::for_player(&branch, PlayerId(0)).to_json(),
                view
            );
            assert_eq!(branch.action_space(), s.game().action_space());
        }
    }
}

/// Glider Kids resolved with three Plains out, stopped at its enter trigger's scry 1.
fn glider_kids_scry_setup(seed: u64) -> Scenario {
    let mut s = Scenario::new(
        deck(&[("Plains", 24), ("Glider Kids", 16)]),
        deck(&[("Island", 40)]),
        seed,
    );
    force_lands(&mut s, 0, "Plains", 3);
    clear_hand(&mut s, 0);
    s.force_card_in_hand(0, "Glider Kids");
    s.advance_to_active_step(0, StepKind::Main);
    cast_and_resolve(&mut s); // creature resolves, ETB trigger on stack
    s.pass_priority();
    s.pass_priority(); // trigger resolves -> scry decision
    s
}

#[test]
fn glider_kids_scry_surfaces_binary_decision_to_controller() {
    let s = glider_kids_scry_setup(21);
    let space = s.action_space();
    assert_eq!(space.kind, ActionSpaceKind::Scry);
    assert_eq!(space.player, Some(PlayerId(0)));
    assert_eq!(space.actions.len(), 2);
    assert_eq!(space.actions[0].action_type(), ActionType::ScryKeep);
    assert_eq!(space.actions[1].action_type(), ActionType::ScryBottom);
}

#[test]
fn glider_kids_scry_bottom_moves_top_card_to_bottom() {
    let mut s = glider_kids_scry_setup(22);
    let top = library_top(&s, 0);
    assert!(s.take_action_by_type(ActionType::ScryBottom));
    let lib = library(&s, 0);
    assert_eq!(lib[0], top, "scried card should be on the bottom");
    assert_ne!(library_top(&s, 0), top);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
}

#[test]
fn glider_kids_scry_keep_leaves_top_card() {
    let mut s = glider_kids_scry_setup(23);
    let top = library_top(&s, 0);
    assert!(s.take_action_by_type(ActionType::ScryKeep));
    assert_eq!(library_top(&s, 0), top);
}

/// Glider Kids has flying (oracle: {2}{W} 2/3 "Flying / When this creature
/// enters, scry 1.") — a ground creature can't block it.
#[test]
fn glider_kids_flies_over_ground_blockers() {
    let mut s = Scenario::new(
        deck(&[("Plains", 24), ("Glider Kids", 16)]),
        deck(&[("Forest", 24), ("Llanowar Elves", 16)]),
        25,
    );
    let kids = s.force_permanent_on_battlefield(0, "Glider Kids");
    let _elf = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    s.game_mut().state.permanents[kids]
        .as_mut()
        .expect("permanent should exist")
        .without_continuous_control = false;

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_active_step(0, StepKind::DeclareBlockers);

    assert!(
        !s.action_space().actions.iter().any(|action| {
            matches!(
                action,
                Action::DeclareBlocker {
                    attacker: Some(_),
                    ..
                }
            )
        }),
        "ground creature should have no legal block against the flying Glider Kids"
    );
}

/// The deciding agent sees the revealed card in its observation (zone
/// Library) and the scry actions focus it.
#[test]
fn scry_revealed_card_is_observation_encodable() {
    let mut s = glider_kids_scry_setup(24);
    let top = library_top(&s, 0);
    let top_object_id = s.game().state[top].id.0 as i32;

    let events = s.drain_events();
    let obs = Observation::new(s.game(), &events);
    assert!(obs.validate());
    let revealed: Vec<_> = obs
        .agent_cards
        .iter()
        .filter(|object| object.zone == ZoneType::Library)
        .collect();
    assert_eq!(revealed.len(), 1, "exactly the revealed card is visible");
    assert_eq!(revealed[0].id, top_object_id);
    // Both scry actions focus the revealed card.
    for action in &obs.action_space.actions {
        assert_eq!(action.focus, vec![top_object_id]);
    }
}

/// Determinize during a scry pins the revealed card back on top — it is
/// known information for the deciding player.
#[test]
fn determinize_pins_scry_revealed_cards_on_top() {
    let mut s = glider_kids_scry_setup(25);
    let top = library_top(&s, 0);
    s.game_mut().determinize(PlayerId(0), 12345).unwrap();
    assert_eq!(library_top(&s, 0), top);
    // The decision is still answerable.
    assert!(s.take_action_by_type(ActionType::ScryBottom));
    assert_eq!(library(&s, 0)[0], top);
}

#[test]
fn gran_gran_taps_to_loot_mandatorily_and_can_discard_the_drawn_card() {
    let mut s = ur_lessons_setup();
    let gran = put_onto_battlefield(&mut s, 0, "Gran-Gran");
    s.game_mut().state.permanents[gran]
        .as_mut()
        .unwrap()
        .without_continuous_control = false;
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    let top = *s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Library, PlayerId(0))
        .last()
        .unwrap();
    let before = s.zone_size(0, ZoneType::Hand);
    let index = s.action_space().actions.iter().position(|a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == gran)).unwrap();
    s.step_action(index);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
    assert_eq!(s.zone_size(0, ZoneType::Hand), before + 1);
    assert!(s
        .action_space()
        .actions
        .iter()
        .all(|a| matches!(a, Action::SelectCard { .. })));
    let top = now(&s, top);
    let gy_before = s.zone_size(0, ZoneType::Graveyard);
    let top_name = s.game().state[top].name.clone();
    select_card(&mut s, top);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), gy_before + 1);
    assert!(s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Graveyard, PlayerId(0))
        .iter()
        .any(|&obj| s.game().state[obj].name == top_name));
    assert_eq!(s.zone_size(0, ZoneType::Hand), before);
}

#[test]
fn gran_gran_reduction_threshold_noncreature_and_generic_floor() {
    let mut s = ur_lessons_setup();
    let gran = put_onto_battlefield(&mut s, 0, "Gran-Gran");
    let proft = find_owned_card(&s, 0, "Proft's Eidetic Memory");
    let tiger = find_owned_card(&s, 0, "Otter-Penguin");
    for object in [proft, tiger] {
        move_card(&mut s, object, ZoneType::Hand);
    }
    put_onto_battlefield(&mut s, 0, "Island");
    plant_lessons(&mut s, 0, 2);
    s.game_mut().scenario_refresh_priority().unwrap();
    let offered = |s: &Scenario, object| {
        s.action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::CastSpell { object: c, .. } if *c == object))
    };
    assert!(!offered(&s, proft));
    plant_lessons(&mut s, 0, 1);
    let wisdom = find_owned_card(&s, 0, "Accumulate Wisdom");
    let wisdom = move_card(&mut s, wisdom, ZoneType::Hand);
    s.game_mut().scenario_refresh_priority().unwrap();
    let proft = now(&s, proft);
    assert!(offered(&s, proft));
    assert!(!offered(&s, tiger)); // {1}{U} creature is never reduced.
    assert!(offered(&s, wisdom)); // {U} is still {U}.
    let gran_card = card_of(&s, gran);
    move_card(&mut s, gran_card, ZoneType::Hand);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!offered(&s, proft));
}

#[test]
fn legend_choice_and_lethal_damage_share_one_sba_batch() {
    let mut s = ur_lessons_setup();
    let first = put_onto_battlefield(&mut s, 0, "Gran-Gran");
    let doomed = put_onto_battlefield(&mut s, 0, "Gran-Gran");
    let first_card = card_of(&s, first);
    let doomed_card = card_of(&s, doomed);
    s.game_mut().state.permanents[doomed]
        .as_mut()
        .unwrap()
        .damage = 2;
    s.pass_priority();
    assert_eq!(s.action_space().kind, ActionSpaceKind::LegendRule);
    // Keeping the lethally damaged legend does not rescue the other one.
    let i = s
        .action_space()
        .actions
        .iter()
        .position(|a| matches!(a, Action::SelectCard { object, .. } if *object == doomed_card))
        .unwrap();
    s.step_action(i);
    for object in [first_card, doomed_card] {
        assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
    }
}

#[test]
fn guide_grants_tap_mana_with_sickness_and_removes_it_on_departure() {
    let mut s = five_color_setup(&["Great Divide Guide", "Hermitic Herbalist"]);
    s.allow_priority_floats();
    let guide = enter_and_settle(&mut s, "Great Divide Guide");
    s.set_player_mana_pool(0, "0");
    s.game_mut().scenario_refresh_priority().unwrap();
    let source = permanent_named(&s, "Great Divide Guide");
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == source)));
    ready(&mut s, "Great Divide Guide");
    activate_named(&mut s, "Great Divide Guide", 0);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 4, .. }));
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("G"));
    let forest = enter_and_settle(&mut s, "Forest");
    let land = permanent_of(&s, forest).unwrap();
    assert!(s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == land)));
    move_card(&mut s, guide, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == land)));
}

/// Sozin's Comet grants firebending 5 to the creatures you control as it
/// resolves: one attacking adds five red mana that lasts until end of combat.
/// A creature arriving later gains nothing (CR 611.2c).
#[test]
fn sozins_comet_grants_firebending_five_until_end_of_turn() {
    let mut s = five_color_setup(&["Sozin's Comet", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    cast(&mut s, "Sozin's Comet");
    settle(&mut s);
    let late = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, late);
    s.set_player_mana_pool(0, "");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    for _ in 0..2 {
        choose(&mut s, |a| {
            matches!(
                a,
                Action::DeclareAttacker {
                    attack: Some(_),
                    ..
                }
            )
        });
    }
    pass_until(&mut s, ActionSpaceKind::Priority);
    while !s.game().state.stack_objects.is_empty() {
        s.pass_priority();
    }
    assert_eq!(s.current_step(), StepKind::DeclareAttackers);
    assert_eq!(combat_red(&s), 5);
}

/// Each firebending instance a continuous effect grants is its own attack
/// trigger (CR 702.189b), so Katara doubles each one: one Comet yields two
/// five-mana triggers and two Comets four. Countering one leaves the rest.
// Release notes: tla/firebending #4–5 (CR 702.189a, 605.1b)
#[test]
fn sozins_comet_grants_firebending_as_ordinary_attack_triggers_katara_doubles() {
    use managym::state::stack_object::StackObject;
    for (comets, countered, mana) in [(1, false, 10), (2, false, 20), (2, true, 15)] {
        let mut s = five_color_setup(&["Sozin's Comet", "Katara, the Fearless"]);
        let katara = s.force_permanent_on_battlefield(0, "Katara, the Fearless");
        clear_summoning_sickness(&mut s, katara);
        for _ in 0..comets {
            let comet = force_new_card_in_hand(&mut s, 0, "Sozin's Comet");
            cast_card(&mut s, comet);
            settle(&mut s);
        }
        s.set_player_mana_pool(0, "");
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, katara);
        pass_until(&mut s, ActionSpaceKind::Priority);
        let triggers = s
            .game()
            .state
            .stack_objects
            .iter()
            .filter(|object| matches!(object, StackObject::TriggeredAbility(_)))
            .count();
        assert_eq!(triggers, 2 * comets, "{comets} comets");
        if countered {
            s.game_mut().state.stack_objects.pop();
        }
        while !s.game().state.stack_objects.is_empty() {
            s.pass_priority();
        }
        assert_eq!(combat_red(&s), mana);
    }
}

fn foretell_offered(s: &mut Scenario, object: ObjectId) -> bool {
    s.game_mut().scenario_refresh_priority().unwrap();
    let actions = &s.action_space().actions;
    actions
        .iter()
        .any(|a| matches!(a, Action::Foretell { object: c, .. } if *c == object))
        || s.game().action_aliases().iter().any(|&(idx, alias)| {
            alias == object && matches!(actions.get(idx), Some(Action::Foretell { .. }))
        })
}

/// Foretell (CR 702.143a): during its owner's turn, pay {2} and exile Sozin's
/// Comet face down without using the stack. Only its owner sees which card it
/// is; the move is public, its identity is not. On a later turn its owner
/// casts it for {2}{R}.
#[test]
fn sozins_comet_foretells_face_down_and_casts_on_a_later_turn() {
    let mut s = five_color_setup(&["Sozin's Comet"]);
    let comet = library_card(&s, 0, "Sozin's Comet");
    let comet = move_card(&mut s, comet, ZoneType::Hand);
    s.set_player_mana_pool(0, "3");
    assert!(foretell_offered(&mut s, comet));
    s.drain_events();
    choose(
        &mut s,
        |a| matches!(a, Action::Foretell { object, .. } if *object == comet),
    );
    assert_eq!(zone_of(&s, comet), Some(ZoneType::Exile));
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(s.game().state.players[0].mana_pool.total(), 1);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);

    // The arrival is public but names no card.
    let events = s.drain_events();
    let comet = now(&s, comet);
    assert!(events.iter().any(
        |e| matches!(e, GameEvent::CardMoved { object_id: object, face_down: true, .. } if *object == comet)
    ));
    let recent = Observation::new(s.game(), &events).recent_events;
    let arrival = recent
        .iter()
        .find(|e| e.to_zone == ZoneType::Exile as i32)
        .expect("exile arrival");
    assert_eq!(arrival.source_kind, EventEntityKind::None as i32);

    let id = s.game().state[comet].id.0 as i32;
    let owner = Observation::for_player(s.game(), PlayerId(0));
    assert!(owner.agent_cards.iter().any(|c| c.id == id && c.face_down));
    let opponent = Observation::for_player(s.game(), PlayerId(1));
    assert!(opponent.opponent_cards.iter().all(|c| c.id != id));
    assert_eq!(opponent.opponent.zone_counts[ZoneType::Exile as usize], 1);
    let definition = s.game().state[comet].definition_id.0;
    assert!(opponent.policy_history.iter().all(|row| !matches!(
        row.source,
        HistoryReference::Card { definition: d, .. } if d == Some(definition)
    )));

    // Not castable this turn; castable for {2}{R} on its owner's next turn.
    s.set_player_mana_pool(0, "20RRRR");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, comet));
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "2R");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, comet));
    cast_card(&mut s, comet);
    settle(&mut s);
    assert_eq!(zone_of(&s, comet), Some(ZoneType::Graveyard));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
}

/// Foretell is a special action of its owner's turn only: holding priority
/// during another player's turn is not enough.
#[test]
fn foretell_is_unavailable_on_an_opponents_turn() {
    let mut s = five_color_setup(&["Sozin's Comet"]);
    let comet = library_card(&s, 1, "Sozin's Comet");
    let comet = move_card(&mut s, comet, ZoneType::Hand);
    s.set_player_mana_pool(1, "20");
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert!(!foretell_offered(&mut s, comet));
}

/// With two foretold cards, determinization fills each face-down slot with a
/// distinct foretell-bearing card: one slot never takes the other's card, so
/// every card stays in exactly one zone and each foretold card keeps one grant.
#[test]
fn determinize_fills_two_foretold_slots_with_distinct_cards() {
    let mut s = five_color_setup(&["Sozin's Comet"]);
    let a = library_card(&s, 0, "Sozin's Comet");
    let a = move_card(&mut s, a, ZoneType::Hand);
    let b = library_card(&s, 0, "Sozin's Comet");
    let b = move_card(&mut s, b, ZoneType::Hand);
    let comets = [a, b];
    s.set_player_mana_pool(0, "4");
    for comet in comets {
        assert!(foretell_offered(&mut s, comet));
        choose(
            &mut s,
            |a| matches!(a, Action::Foretell { object: object_id, .. } if *object_id == comet),
        );
    }
    let zones = [
        ZoneType::Library,
        ZoneType::Hand,
        ZoneType::Battlefield,
        ZoneType::Graveyard,
        ZoneType::Stack,
        ZoneType::Exile,
        ZoneType::Command,
    ];
    let mut resampled = false;
    for seed in 0..256 {
        let mut game = s.game().clone();
        game.determinize(PlayerId(1), seed).unwrap();
        let mut seen = BTreeMap::new();
        for player in [PlayerId(0), PlayerId(1)] {
            for zone in zones {
                for &object_id in game.state.zones.zone_objects(zone, player).iter() {
                    assert_eq!(game.state.zones.zone_of(object_id), Some(zone));
                    *seen.entry(object_id.slot()).or_insert(0) += 1;
                }
            }
        }
        for index in 0..game.state.objects.len() {
            assert_eq!(seen.get(&index), Some(&1), "card {index} in one zone");
        }
        let foretold = game
            .state
            .zones
            .zone_objects(ZoneType::Exile, PlayerId(0))
            .to_vec();
        assert_eq!(foretold.len(), 2);
        let grants = &game.state.cast_permissions.grants;
        assert_eq!(
            grants
                .iter()
                .filter(|grant| grant.keyword
                    == Some(managym::state::permission::PlayKeyword::Foretold))
                .count(),
            2
        );
        for object_id in &foretold {
            assert_eq!(game.state[*object_id].name, "Sozin's Comet");
            let object = game.state.live(*object_id);
            assert_eq!(
                grants
                    .iter()
                    .filter(|grant| Some(grant.object) == object)
                    .count(),
                1
            );
        }
        resampled |= foretold.iter().any(|object_id| !comets.contains(object_id));
    }
    assert!(resampled);
}

const LOCATIONS: [(&str, &str, usize); 5] = [
    ("Abandoned Air Temple", "Healer's Hawk", 0),
    ("Agna Qel'a", "Wind Drake", 2),
    ("Ba Sing Se", "Llanowar Elves", 0),
    ("Fire Nation Palace", "Monastery Swiftspear", 0),
    ("Realm of Koh", "Typhoid Rats", 0),
];

#[test]
fn locations_enter_tapped_unless_you_control_a_basic_land() {
    for (name, _, _) in LOCATIONS {
        let mut s = five_color_unfunded_setup(&[name, "Agna Qel'a"]);
        let alone = play_land(&mut s, name);
        assert!(tapped(&s, alone), "{name} enters tapped with no lands");

        let mut s = five_color_unfunded_setup(&[name, "Kyoshi Village"]);
        s.force_permanent_on_battlefield(1, "Forest");
        s.force_permanent_on_battlefield(0, "Kyoshi Village");
        let without_basic = play_land(&mut s, name);
        assert!(
            tapped(&s, without_basic),
            "{name}: an opposing basic or own nonbasic land does not count"
        );

        let mut s = five_color_unfunded_setup(&[name]);
        s.force_permanent_on_battlefield(0, "Plains");
        let with_basic = play_land(&mut s, name);
        assert!(!tapped(&s, with_basic), "{name} enters untapped");
    }
}

#[test]
fn locations_tap_for_their_color() {
    for (name, spell, generic) in LOCATIONS {
        let mut s = five_color_unfunded_setup(&[name, spell]);
        let basic = s.force_permanent_on_battlefield(0, "Plains");
        let land = play_land(&mut s, name);
        s.game_mut().state.permanents[basic]
            .as_mut()
            .unwrap()
            .tapped = true;
        for _ in 0..generic {
            s.force_permanent_on_battlefield(0, "Plains");
            s.force_permanent_on_battlefield(0, "Plains");
        }
        let id = cast(&mut s, spell);
        settle(&mut s);
        assert!(tapped(&s, land), "{name} pays for {spell}");
        assert_eq!(zone_of(&s, id), Some(ZoneType::Battlefield));
    }
}

#[test]
fn abandoned_air_temple_counters_each_creature_you_control_only() {
    let mut s = five_color_unfunded_setup(&["Abandoned Air Temple", "Gray Ogre"]);
    let temple = s.force_permanent_on_battlefield(0, "Abandoned Air Temple");
    let first = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let second = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "2W");
    assert!(!offers_ability(&mut s, temple, 0), "{{3}}{{W}} is required");
    s.set_player_mana_pool(0, "3W");
    activate(&mut s, temple, 0);
    assert!(tapped(&s, temple));
    settle(&mut s);
    assert_eq!(counters(&s, first), 1);
    assert_eq!(counters(&s, second), 1);
    assert_eq!(counters(&s, theirs), 0);
    assert_eq!(counters(&s, temple), 0, "a noncreature land gets none");
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
}

#[test]
fn agna_qel_a_draws_then_discards() {
    let mut s = five_color_unfunded_setup(&["Agna Qel'a", "Gray Ogre"]);
    let agna = s.force_permanent_on_battlefield(0, "Agna Qel'a");
    let kept = move_to_hand(&mut s, "Gray Ogre");
    let top = *s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Library, PlayerId(0))
        .last()
        .unwrap();
    s.set_player_mana_pool(0, "2U");
    activate(&mut s, agna, 0);
    pass_until(&mut s, ActionSpaceKind::Discard);
    assert_eq!(zone_of(&s, top), Some(ZoneType::Hand));
    // The drawn card is itself a legal discard; discard the older card.
    let top = now(&s, top);
    assert!(has_action(
        &s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == top)
    ));
    assert!(!has_action(&s, |a| matches!(a, Action::Decline { .. })));
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == kept),
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, kept), Some(ZoneType::Graveyard));
    assert_eq!(s.zone_size(0, ZoneType::Hand), 1);
}

#[test]
fn ba_sing_se_earthbends_only_at_sorcery_timing() {
    let mut s = five_color_unfunded_setup(&["Ba Sing Se", "Abandon Attachments"]);
    let city = s.force_permanent_on_battlefield(0, "Ba Sing Se");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    s.set_player_mana_pool(0, "2GUU");

    cast(&mut s, "Abandon Attachments");
    spend_colorless(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert!(
        !offers_ability(&mut s, city, 0),
        "not with a spell on the stack"
    );
    settle(&mut s);

    s.set_player_mana_pool(0, "2G");
    assert!(offers_ability(&mut s, city, 0));
    activate(&mut s, city, 0);
    assert!(s.choose_target(Target::Permanent(forest)));
    settle(&mut s);
    assert!(tapped(&s, city));
    assert_eq!(counters(&s, forest), 2);
    assert!(
        s.game().characteristics(forest).is_animated,
        "the land becomes a creature"
    );

    let mut s = five_color_unfunded_setup(&["Ba Sing Se"]);
    let city = s.force_permanent_on_battlefield(0, "Ba Sing Se");
    s.force_permanent_on_battlefield(0, "Forest");
    s.advance_to_active_step(1, StepKind::Main);
    if s.action_space().player == Some(PlayerId(1)) {
        s.pass_priority();
    }
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    s.set_player_mana_pool(0, "2G");
    assert!(
        !offers_ability(&mut s, city, 0),
        "not on an opponent's turn"
    );
}

#[test]
fn fire_nation_palace_grants_firebending_four_to_one_creature() {
    let mut s = five_color_unfunded_setup(&["Fire Nation Palace", "Gray Ogre"]);
    let palace = s.force_permanent_on_battlefield(0, "Fire Nation Palace");
    let chosen = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let other = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, chosen);
    clear_summoning_sickness(&mut s, other);
    s.set_player_mana_pool(0, "R");
    assert!(!offers_ability(&mut s, palace, 0), "{{1}}{{R}} is required");
    s.set_player_mana_pool(0, "1R");
    activate(&mut s, palace, 0);
    assert!(
        !s.choose_target(Target::Permanent(theirs)),
        "only a creature you control"
    );
    assert!(s.choose_target(Target::Permanent(chosen)));
    settle(&mut s);
    assert!(tapped(&s, palace));
    let firebending = |s: &Scenario, id: PermanentId| s.game().characteristics(id).firebending;
    assert_eq!(firebending(&s, chosen), 4);
    assert_eq!(firebending(&s, other), 0);
    assert_eq!(
        observed(&s, chosen).granted_firebending,
        4,
        "the grant is observed"
    );
    assert_eq!(observed(&s, other).granted_firebending, 0);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    for _ in 0..2 {
        choose(&mut s, |a| {
            matches!(
                a,
                Action::DeclareAttacker {
                    attack: Some(_),
                    ..
                }
            )
        });
    }
    pass_until(&mut s, ActionSpaceKind::Priority);
    while !s.game().state.stack_objects.is_empty() {
        s.pass_priority();
    }
    assert_eq!(s.current_step(), StepKind::DeclareAttackers);
    let pool = &s.game().state.players[0].mana_pool;
    let combat_class =
        managym::state::mana::ManaClass::from(managym::state::mana::ManaExpiry::EndOfCombat);
    assert_eq!(pool.class_of(&combat_class)[Color::Red as usize], 4);
    assert_eq!(combat_red(&s), 4);
}

#[test]
fn realm_of_koh_creates_a_spirit() {
    let mut s = five_color_unfunded_setup(&["Realm of Koh"]);
    let realm = s.force_permanent_on_battlefield(0, "Realm of Koh");
    s.set_player_mana_pool(0, "3B");
    activate(&mut s, realm, 0);
    settle(&mut s);
    assert!(tapped(&s, realm));
    assert_eq!(s.battlefield_permanents_named(0, "Spirit Token").len(), 1);
    assert!(s.battlefield_permanents_named(1, "Spirit Token").is_empty());
}

fn observed_keywords(s: &Scenario, id: PermanentId) -> KeywordData {
    observed(s, id).characteristics.keywords
}

fn mark_damage(s: &mut Scenario, id: PermanentId, damage: i32) {
    s.game_mut().state.permanents[id].as_mut().unwrap().damage = damage;
}

#[test]
fn the_walls_of_ba_sing_se_protect_other_permanents_you_control() {
    let mut s = five_color_unfunded_setup(&["The Walls of Ba Sing Se", "Gray Ogre"]);
    let walls = s.force_permanent_on_battlefield(0, "The Walls of Ba Sing Se");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let land = s.force_permanent_on_battlefield(0, "Forest");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    assert!(observed_keywords(&s, walls).has(Keyword::Defender));
    assert!(!observed_keywords(&s, walls).has(Keyword::Indestructible));
    assert!(observed_keywords(&s, land).has(Keyword::Indestructible));
    assert!(!observed_keywords(&s, theirs).has(Keyword::Indestructible));

    let ogre_card = card_of(&s, ogre);
    let theirs_card = card_of(&s, theirs);
    mark_damage(&mut s, ogre, 5);
    mark_damage(&mut s, theirs, 5);
    s.pass_priority();
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, theirs_card), Some(ZoneType::Graveyard));
}

#[test]
fn the_walls_preserve_lethally_damaged_creatures_but_not_zero_loyalty_planeswalkers() {
    let mut s = five_color_unfunded_setup(&[
        "The Walls of Ba Sing Se",
        "Gray Ogre",
        "Chandra, Dressed to Kill",
        "Lightning Bolt",
        "Disenchant",
    ]);
    let walls = s.force_permanent_on_battlefield(1, "The Walls of Ba Sing Se");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    let chandra = s.force_permanent_on_battlefield(1, "Chandra, Dressed to Kill");
    let chandra_card = card_of(&s, chandra);
    set_counters(&mut s, chandra, CounterKind::Loyalty, 4);
    assert!(keywords(&s, chandra).has(Keyword::Indestructible));

    for target in [chandra, ogre, chandra] {
        s.set_player_mana_pool(0, "R");
        cast(&mut s, "Lightning Bolt");
        assert!(s.choose_target(Target::Permanent(target)));
        settle(&mut s);
        if target == ogre {
            assert_eq!(permanent(&s, ogre).damage, 3);
            assert_eq!(counters_of(&s, chandra, CounterKind::Loyalty), 1);
        }
    }
    assert_eq!(zone_of(&s, chandra_card), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Battlefield));
    s.set_player_mana_pool(0, "1W");
    cast(&mut s, "Disenchant");
    assert!(s.choose_target(Target::Permanent(walls)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Graveyard));
}

#[test]
fn air_nomad_legacy_makes_a_clue_and_pumps_your_fliers() {
    let mut s = five_color_unfunded_setup(&["Air Nomad Legacy", "Wind Drake", "Gray Ogre"]);
    let drake = s.force_permanent_on_battlefield(0, "Wind Drake");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let granted = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Wind Drake");
    until_end_of_turn(
        &mut s,
        granted,
        Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
    );
    s.set_player_mana_pool(0, "WU");
    cast(&mut s, "Air Nomad Legacy");
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 1);
    assert_eq!(s.game().characteristics(drake).pt(), (3, 3));
    assert_eq!(s.game().characteristics(granted).pt(), (3, 3));
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
    assert_eq!(s.game().characteristics(theirs).pt(), (2, 2));
}

#[test]
fn badgermole_earthbends_and_grants_trample_to_countered_creatures() {
    let mut s = five_color_unfunded_setup(&["Badgermole", "Gray Ogre"]);
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let countered = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let stunned = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    for id in [countered, theirs] {
        set_counters(&mut s, id, CounterKind::PlusOnePlusOne, 1);
    }
    add_counters(&mut s, stunned, CounterKind::Stun, 1);
    s.set_player_mana_pool(0, "4G");
    let object = cast(&mut s, "Badgermole");
    for _ in 0..4 {
        if s.choose_target(Target::Permanent(forest)) {
            break;
        }
        s.pass_priority();
    }
    settle(&mut s);
    let badgermole = permanent_of(&s, object).unwrap();
    assert_eq!(counters(&s, forest), 2);
    assert!(s.game().characteristics(forest).is_animated);
    assert!(observed_keywords(&s, forest).has(Keyword::Trample));
    assert!(observed_keywords(&s, countered).has(Keyword::Trample));
    assert!(!observed_keywords(&s, ogre).has(Keyword::Trample));
    assert!(!observed_keywords(&s, stunned).has(Keyword::Trample));
    assert!(!observed_keywords(&s, badgermole).has(Keyword::Trample));
    assert!(!observed_keywords(&s, theirs).has(Keyword::Trample));
}

#[test]
fn diligent_zookeeper_counts_creature_types_of_non_humans() {
    let mut s =
        five_color_unfunded_setup(&["Diligent Zookeeper", "Gray Ogre", "Momo, Friendly Flier"]);
    let keeper = s.force_permanent_on_battlefield(0, "Diligent Zookeeper");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let momo = s.force_permanent_on_battlefield(0, "Momo, Friendly Flier");
    let many = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let land = s.force_permanent_on_battlefield(0, "Forest");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    until_end_of_turn(
        &mut s,
        many,
        Modification::AddSubtypes(
            [
                "Angel", "Ape", "Archer", "Bear", "Beast", "Bird", "Cat", "Dragon", "Elf", "Fish",
                "Goblin", "Wolf",
            ]
            .map(String::from)
            .to_vec(),
        ),
    );
    animate(&mut s, land);
    set_counters(&mut s, land, CounterKind::PlusOnePlusOne, 1);
    assert_eq!(s.game().characteristics(keeper).pt(), (4, 4));
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 3));
    assert_eq!(
        s.game().characteristics(momo).pt(),
        (4, 4),
        "Lemur, Bat and Ally"
    );
    assert_eq!(
        s.game().characteristics(many).pt(),
        (12, 12),
        "capped at ten"
    );
    assert_eq!(
        s.game().characteristics(land).pt(),
        (1, 1),
        "Forest is not a creature type"
    );
    assert_eq!(s.game().characteristics(theirs).pt(), (2, 2));

    until_end_of_turn(
        &mut s,
        ogre,
        Modification::AddSubtypes(vec!["Ally".into(), "Ogre".into()]),
    );
    assert_eq!(
        s.game().characteristics(ogre).pt(),
        (4, 4),
        "a granted type counts once"
    );
}

#[test]
fn foggy_swamp_hunters_gain_lifelink_and_menace_after_two_draws() {
    let mut s = five_color_unfunded_setup(&["Foggy Swamp Hunters"]);
    let hunters = s.force_permanent_on_battlefield(0, "Foggy Swamp Hunters");
    s.game_mut().state.turn.history[0].cards_drawn = 1;
    let keywords = observed_keywords(&s, hunters);
    assert!(!keywords.has(Keyword::Lifelink) && !keywords.has(Keyword::Menace));
    s.game_mut().state.turn.history[0].cards_drawn = 2;
    let keywords = observed_keywords(&s, hunters);
    assert!(keywords.has(Keyword::Lifelink) && keywords.has(Keyword::Menace));
    s.game_mut().state.turn.history[1].cards_drawn = 5;
    s.game_mut().state.turn.history[0].cards_drawn = 0;
    assert!(
        !observed_keywords(&s, hunters).has(Keyword::Lifelink),
        "only its controller's draws count"
    );
}

#[test]
fn rowdy_snowballers_stun_replaces_the_next_untap() {
    let mut s = five_color_unfunded_setup(&["Rowdy Snowballers", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "2U");
    cast(&mut s, "Rowdy Snowballers");
    s.pass_priority();
    s.choose_target(Target::Permanent(ogre));
    settle(&mut s);
    assert!(tapped(&s, ogre));
    assert_eq!(counters_of(&s, ogre, CounterKind::Stun), 1);
    assert_eq!(observed(&s, ogre).counters.get("stun"), Some(&1));

    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(
        tapped(&s, ogre),
        "the untap step removes the stun counter instead"
    );
    assert_eq!(counters_of(&s, ogre, CounterKind::Stun), 0);
    assert_eq!(observed(&s, ogre).counters.get("stun"), None);

    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(!tapped(&s, ogre), "the next untap step untaps it");
}

#[test]
fn mai_jaded_edge_exhausts_into_a_double_strike_counter() {
    let mut s = five_color_unfunded_setup(&["Mai, Jaded Edge"]);
    let mai = s.force_permanent_on_battlefield(0, "Mai, Jaded Edge");
    assert!(!observed_keywords(&s, mai).has(Keyword::DoubleStrike));
    s.set_player_mana_pool(0, "3");
    activate(&mut s, mai, 0);
    settle(&mut s);
    assert_eq!(counters_of(&s, mai, CounterKind::DoubleStrike), 1);
    assert!(observed_keywords(&s, mai).has(Keyword::DoubleStrike));

    s.set_player_mana_pool(0, "3");
    assert!(
        !offers_ability(&mut s, mai, 0),
        "exhaust activates only once"
    );

    clear_summoning_sickness(&mut s, mai);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_active_step(0, StepKind::End);
    s.assert_life(1, 18);
}

fn add_counters(s: &mut Scenario, id: PermanentId, kind: CounterKind, count: i32) {
    s.game_mut().state.permanents[id]
        .as_mut()
        .unwrap()
        .change_counters(kind, count);
}

#[test]
fn heartless_act_destroys_only_a_creature_with_no_counters() {
    let mut s = five_color_unfunded_setup(&["Heartless Act", "Gray Ogre"]);
    let plain = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let stunned = s.force_permanent_on_battlefield(1, "Gray Ogre");
    add_counters(&mut s, stunned, CounterKind::Stun, 1);
    s.set_player_mana_pool(0, "1B");
    cast(&mut s, "Heartless Act");
    choose_mode(&mut s, 0);
    assert!(
        !s.choose_target(Target::Permanent(stunned)),
        "a stun counter is a counter"
    );
    assert!(s.choose_target(Target::Permanent(plain)));
    settle(&mut s);
    assert!(s.game().state.permanents[plain].is_none());
    assert!(s.game().state.permanents[stunned].is_some());
}

#[test]
fn heartless_act_never_switches_modes_after_its_target_becomes_illegal() {
    for mode in [0, 1] {
        let mut s = five_color_unfunded_setup(&["Heartless Act", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let card = card_of(&s, ogre);
        set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, mode as i32);
        s.set_player_mana_pool(0, "1B");
        let spell = cast(&mut s, "Heartless Act");
        choose_mode(&mut s, mode);
        assert!(s.choose_target(Target::Permanent(ogre)));
        set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1 - mode as i32);
        resolve_top(&mut s);
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
        assert_eq!(permanent_of(&s, card), Some(ogre));
        assert_eq!(counters(&s, ogre), 1 - mode as i32);
    }
}

#[test]
fn heartless_act_removes_up_to_three_counters_of_chosen_kinds() {
    let mut s = five_color_unfunded_setup(&["Heartless Act", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    add_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 2);
    add_counters(&mut s, ogre, CounterKind::Stun, 2);
    s.set_player_mana_pool(0, "1B");
    cast(&mut s, "Heartless Act");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(ogre)));
    pass_until(&mut s, ActionSpaceKind::Modal);
    // Modes: +1/+1, stun, stop.
    assert_eq!(s.action_space().actions.len(), 3);
    choose_mode(&mut s, 1);
    choose_mode(&mut s, 1);
    // Stun counters are gone; only +1/+1 and stop remain.
    assert_eq!(s.action_space().actions.len(), 2);
    choose_mode(&mut s, 1);
    settle(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::Stun), 0);
    assert_eq!(counters(&s, ogre), 2);

    let mut s = five_color_unfunded_setup(&["Heartless Act", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    add_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 5);
    s.set_player_mana_pool(0, "1B");
    cast(&mut s, "Heartless Act");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(ogre)));
    pass_until(&mut s, ActionSpaceKind::Modal);
    for _ in 0..3 {
        choose_mode(&mut s, 0);
    }
    assert_eq!(
        s.action_space().kind,
        ActionSpaceKind::Priority,
        "three is the limit"
    );
    assert_eq!(counters(&s, ogre), 2);
}

#[test]
fn flexible_waterbender_sets_base_pt_under_counters_until_end_of_turn() {
    let mut s = five_color_unfunded_setup(&["Flexible Waterbender", "Gray Ogre"]);
    let bender = s.force_permanent_on_battlefield(0, "Flexible Waterbender");
    let helpers = [
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
    ];
    add_counters(&mut s, bender, CounterKind::PlusOnePlusOne, 1);
    assert_eq!(s.game().characteristics(bender).pt(), (3, 6));

    s.set_player_mana_pool(0, "1");
    activate(&mut s, bender, 0);
    for helper in helpers {
        assert!(s.choose_waterbend_tap(helper));
    }
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert!(helpers.iter().all(|helper| tapped(&s, *helper)));
    assert_eq!(s.game().characteristics(bender).pt(), (6, 3));

    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(bender).pt(), (3, 6));
}

#[test]
fn flexible_waterbender_can_pay_with_mana_taps_or_both() {
    for used_lands in [0, 2, 3] {
        let mut s = five_color_unfunded_setup(&[
            "Flexible Waterbender",
            "Prophetic Prism",
            "Swiftfoot Boots",
        ]);
        s.game_mut().skip_trivial = true;
        s.allow_priority_floats();
        s.force_permanent_on_battlefield(1, "Mountain");
        let bender = s.force_permanent_on_battlefield(0, "Flexible Waterbender");
        force_lands(&mut s, 0, "Island", used_lands);
        let lands = s.battlefield_permanents_named(0, "Island");
        let helpers = (used_lands == 0).then(|| {
            ["Prophetic Prism", "Swiftfoot Boots"]
                .map(|name| s.force_permanent_on_battlefield(0, name))
        });
        activate(&mut s, bender, 0);
        if used_lands < 3 && s.action_space().kind == ActionSpaceKind::Waterbend {
            assert!(s.choose_waterbend_tap(bender));
        }
        for helper in helpers.into_iter().flatten() {
            if s.action_space().kind == ActionSpaceKind::Waterbend {
                assert!(s.choose_waterbend_tap(helper));
            }
            assert!(tapped(&s, helper));
        }
        if s.action_space().kind == ActionSpaceKind::Waterbend {
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        }
        settle(&mut s);
        assert_eq!(s.game().characteristics(bender).pt(), (5, 2));
        assert_eq!(tapped(&s, bender), used_lands < 3);
        assert!(lands.into_iter().all(|land| tapped(&s, land)));
    }
}

#[test]
fn turtle_duck_sets_base_power_and_gains_trample_until_end_of_turn() {
    let mut s = five_color_unfunded_setup(&["Turtle-Duck"]);
    let duck = s.force_permanent_on_battlefield(0, "Turtle-Duck");
    add_counters(&mut s, duck, CounterKind::PlusOnePlusOne, 1);
    assert!(!observed_keywords(&s, duck).has(Keyword::Trample));

    s.set_player_mana_pool(0, "3");
    activate(&mut s, duck, 0);
    settle(&mut s);
    assert_eq!(s.game().characteristics(duck).pt(), (5, 5));
    assert!(observed_keywords(&s, duck).has(Keyword::Trample));

    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(duck).pt(), (1, 5));
    assert!(!observed_keywords(&s, duck).has(Keyword::Trample));
}

fn equip(s: &mut Scenario, equipment: PermanentId, creature: PermanentId) {
    activate(s, equipment, 0);
    assert!(s.choose_target(Target::Permanent(creature)));
    settle(s);
}

fn battlefield_token(s: &Scenario, player: usize) -> PermanentId {
    s.game()
        .state
        .zones
        .zone_objects(ZoneType::Battlefield, PlayerId(player))
        .iter()
        .find(|object| s.game().state[**object].kind() == ObjectKind::Token)
        .and_then(|object| permanent_of(s, *object))
        .expect("a token")
}

#[test]
fn kyoshi_battle_fan_attaches_to_its_ally_token_then_equips_at_sorcery_speed() {
    let mut s = five_color_unfunded_setup(&["Kyoshi Battle Fan", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "2");
    let fan = cast(&mut s, "Kyoshi Battle Fan");
    settle(&mut s);
    let fan = permanent_of(&s, fan).expect("fan entered");
    let ally = battlefield_token(&s, 0);
    assert_eq!(s.game().characteristics(ally).pt(), (2, 1));

    s.set_player_mana_pool(0, "2");
    equip(&mut s, fan, ogre);
    assert_eq!(s.game().characteristics(ally).pt(), (1, 1));
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 2));

    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(0, "2");
    assert!(
        !offers_ability(&mut s, fan, 0),
        "equip only as a sorcery on your own turn"
    );
}

#[test]
fn meteor_sword_destroys_a_permanent_and_stays_when_its_creature_dies() {
    let mut s = five_color_unfunded_setup(&["Meteor Sword", "Gray Ogre"]);
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ours = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "7");
    let sword = cast(&mut s, "Meteor Sword");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(theirs)));
    settle(&mut s);
    assert!(s.game().state.permanents[theirs].is_none());
    let sword = permanent_of(&s, sword).expect("sword entered");

    s.set_player_mana_pool(0, "3");
    equip(&mut s, sword, ours);
    assert_eq!(s.game().characteristics(ours).pt(), (5, 5));

    mark_damage(&mut s, ours, 5);
    s.pass_priority();
    assert!(s.game().state.permanents[ours].is_none(), "lethal damage");
    let sword = s.game().state.permanents[sword].as_ref().expect("stays");
    assert_eq!(sword.attached_object(), None);
}

#[test]
fn twin_blades_attaches_on_entry_and_grants_double_strike_this_turn() {
    let mut s = five_color_unfunded_setup(&["Twin Blades", "Gray Ogre"]);
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ours = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ours);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    s.set_player_mana_pool(0, "2R");
    cast(&mut s, "Twin Blades");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(
        !s.choose_target(Target::Permanent(theirs)),
        "only a creature you control"
    );
    assert!(s.choose_target(Target::Permanent(ours)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ours).pt(), (3, 3));
    assert!(observed_keywords(&s, ours).has(Keyword::DoubleStrike));

    s.game_mut().state.permanents[theirs]
        .as_mut()
        .unwrap()
        .tapped = true;
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_active_step(0, StepKind::End);
    s.assert_life(1, 14);

    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(ours).pt(), (3, 3));
    assert!(!observed_keywords(&s, ours).has(Keyword::DoubleStrike));
}

#[test]
fn glider_staff_airbends_a_creature_and_gives_its_bearer_flying() {
    let mut s = five_color_unfunded_setup(&["Glider Staff", "Gray Ogre"]);
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ours = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let their_card = card_of(&s, theirs);
    s.set_player_mana_pool(0, "2W");
    let staff = cast(&mut s, "Glider Staff");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::Decline { .. })));
    assert!(s.choose_target(Target::Permanent(theirs)));
    settle(&mut s);
    assert_eq!(zone_of(&s, their_card), Some(ZoneType::Exile));
    let staff = permanent_of(&s, staff).expect("staff entered");
    assert_eq!(s.game().characteristics(ours).pt(), (2, 2));
    assert!(!observed_keywords(&s, ours).has(Keyword::Flying));

    s.set_player_mana_pool(0, "2");
    assert_eq!(observed(&s, staff).attached_to, None);
    equip(&mut s, staff, ours);
    assert_eq!(s.game().characteristics(ours).pt(), (3, 3));
    assert!(observed_keywords(&s, ours).has(Keyword::Flying));
    assert_eq!(observed(&s, staff).attached_to, Some(observed(&s, ours).id));

    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "2");
    assert!(castable(&mut s, their_card));
    cast_card(&mut s, their_card);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 1);
}

fn enchant(s: &mut Scenario, name: &str, mana: &str, creature: PermanentId) -> PermanentId {
    s.set_player_mana_pool(0, mana);
    let aura = cast(s, name);
    pass_until(s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(creature)));
    settle(s);
    let aura = permanent_of(s, aura).expect("aura entered");
    assert_eq!(
        s.game().state.permanents[aura]
            .as_ref()
            .unwrap()
            .attached_object(),
        s.game().permanent_object(creature),
        "CR 303.4f: the Aura enters attached to its target"
    );
    aura
}

fn offered_in_combat(s: &Scenario, id: PermanentId) -> bool {
    has_action(s, |a| {
        matches!(a, Action::DeclareAttacker { permanent, .. } if *permanent == id)
            || matches!(a, Action::DeclareBlocker { blocker, .. } if *blocker == id)
    })
}

#[test]
fn path_to_redemption_pacifies_then_exiles_for_an_ally_on_your_turn() {
    let mut s = five_color_unfunded_setup(&["Path to Redemption", "Gray Ogre"]);
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let free = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ours = s.force_permanent_on_battlefield(0, "Gray Ogre");
    for id in [theirs, free, ours] {
        clear_summoning_sickness(&mut s, id);
    }
    let path = enchant(&mut s, "Path to Redemption", "1W", theirs);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::DeclareBlocker,
        "blockers".into(),
    );
    assert!(offered_in_combat(&s, free));
    assert!(!offered_in_combat(&s, theirs), "can't block");

    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(0, "5");
    assert!(!offers_ability(&mut s, path, 0), "only during your turn");
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::DeclareAttacker,
        "attackers".into(),
    );
    assert!(offered_in_combat(&s, free));
    assert!(!offered_in_combat(&s, theirs), "can't attack");

    s.advance_to_active_step(0, StepKind::Main);
    let theirs_card = card_of(&s, theirs);
    let path_card = card_of(&s, path);
    s.set_player_mana_pool(0, "5");
    activate(&mut s, path, 0);
    settle(&mut s);
    let zones = &s.game().state.zones;
    let (theirs_card, path_card) = (now(&s, theirs_card), now(&s, path_card));
    assert_eq!(zones.zone_of(theirs_card), Some(ZoneType::Exile));
    assert_eq!(zones.zone_of(path_card), Some(ZoneType::Graveyard));
    let ally = battlefield_token(&s, 0);
    assert_eq!(s.game().characteristics(ally).pt(), (1, 1));
}

#[test]
fn path_to_redemption_follows_its_creature_to_the_graveyard() {
    let mut s = five_color_unfunded_setup(&["Path to Redemption", "Gray Ogre"]);
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let path = enchant(&mut s, "Path to Redemption", "1W", theirs);
    let path_card = card_of(&s, path);
    mark_damage(&mut s, theirs, 2);
    s.pass_priority();
    assert!(s.game().state.permanents[theirs].is_none(), "lethal damage");
    assert_eq!(zone_of(&s, path_card), Some(ZoneType::Graveyard));
}

#[test]
fn path_to_redemption_without_its_target_does_not_resolve() {
    let mut s = five_color_unfunded_setup(&["Path to Redemption", "Gray Ogre"]);
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "1W");
    let spell = cast(&mut s, "Path to Redemption");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(theirs)));
    // The countered object is the spell on the stack.
    let spell = now(&s, spell);
    mark_damage(&mut s, theirs, 2);
    s.drain_events();
    settle(&mut s);
    assert!(s.game().state.permanents[theirs].is_none(), "lethal damage");
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
    assert!(s.drain_events().iter().any(
        |event| matches!(event, GameEvent::SpellCountered { object_id: object, .. } if *object == spell)
    ));
}

#[test]
fn watery_grasp_holds_a_creature_tapped_then_shuffles_it_away() {
    let mut s = five_color_unfunded_setup(&["Watery Grasp", "Gray Ogre"]);
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let helpers = [
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
    ];
    s.game_mut().state.permanents[theirs]
        .as_mut()
        .unwrap()
        .tapped = true;
    let grasp = enchant(&mut s, "Watery Grasp", "U", theirs);
    let grasp_card = card_of(&s, grasp);

    s.advance_to_active_step(1, StepKind::Main);
    assert!(tapped(&s, theirs), "doesn't untap");
    assert!(helpers.iter().all(|helper| !tapped(&s, *helper)));

    s.advance_to_active_step(0, StepKind::Main);
    let theirs_card = card_of(&s, theirs);
    let library = s.zone_size(1, ZoneType::Library);
    s.set_player_mana_pool(0, "3");
    activate(&mut s, grasp, 0);
    for helper in helpers {
        assert!(s.choose_waterbend_tap(helper));
    }
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, theirs_card), Some(ZoneType::Library));
    assert_eq!(s.zone_size(1, ZoneType::Library), library + 1);
    assert_eq!(zone_of(&s, grasp_card), Some(ZoneType::Graveyard));
}

/// CR 608.2h: "enchanted creature" is read as the ability resolves. Watery
/// Grasp moved to another creature after activation shuffles that creature,
/// not the one it enchanted when activated.
#[test]
fn watery_grasp_shuffles_the_creature_it_enchants_at_resolution() {
    let mut s = five_color_unfunded_setup(&["Watery Grasp", "Gray Ogre"]);
    let first = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let second = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let grasp = enchant(&mut s, "Watery Grasp", "U", first);
    let (first_card, second_card) = (card_of(&s, first), card_of(&s, second));
    s.set_player_mana_pool(0, "5");
    activate(&mut s, grasp, 0);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert_eq!(s.game().state.stack_objects.len(), 1);
    let second_object = now(&s, second_card);
    s.game_mut().state.permanents[grasp]
        .as_mut()
        .unwrap()
        .attached_to = Some(managym::state::game_object::AttachmentTarget::Permanent(
        second_object,
    ));
    settle(&mut s);
    assert_eq!(zone_of(&s, second_card), Some(ZoneType::Library));
    assert_eq!(zone_of(&s, first_card), Some(ZoneType::Battlefield));
}

#[test]
fn swampsnare_trap_costs_less_onto_a_flier_and_shrinks_its_creature() {
    let mut s = five_color_unfunded_setup(&["Swampsnare Trap", "Wind Drake", "Craw Wurm"]);
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    s.set_player_mana_pool(0, "1B");
    let trap = move_to_hand(&mut s, "Swampsnare Trap");
    assert!(
        !has_action(
            &s,
            |a| matches!(a, Action::CastSpell { object, .. } if *object == trap)
        ),
        "no flier to earn the reduction"
    );

    let drake = s.force_permanent_on_battlefield(1, "Wind Drake");
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(
        &mut s,
        |a| matches!(a, Action::CastSpell { object, .. } if *object == trap),
    );
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(!has_action(&s, |a| {
        matches!(a, Action::ChooseTarget { target, .. } if *target == Target::Permanent(wurm))
    }));
    assert!(s.choose_target(Target::Permanent(drake)));
    settle(&mut s);
    assert!(s.game().state.permanents[drake].is_none(), "2/2 gets -5/-3");
    assert_eq!(zone_of(&s, trap), Some(ZoneType::Graveyard));

    enchant(&mut s, "Swampsnare Trap", "2B", wurm);
    assert_eq!(s.game().characteristics(wurm).pt(), (1, 1));
}

fn is_creature(s: &Scenario, id: PermanentId) -> bool {
    s.game().characteristics(id).is_creature()
}

fn crew_with(s: &mut Scenario, creature: PermanentId) {
    let object = card_of(s, creature);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    choose(
        s,
        |a| matches!(a, Action::SelectCard { object: c, .. } if *c == object),
    );
}

#[test]
fn fire_nation_warship_crews_until_end_of_turn_and_leaves_a_clue() {
    let mut s = five_color_unfunded_setup(&["Fire Nation Warship", "Llanowar Elves"]);
    let ship = s.force_permanent_on_battlefield(0, "Fire Nation Warship");
    let first = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    clear_summoning_sickness(&mut s, ship);
    assert!(!is_creature(&s, ship));
    assert!(!offers_ability(&mut s, ship, 0), "power 1 can't crew 2");

    let second = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    activate(&mut s, ship, 0);
    assert!(
        !has_action(&s, |a| matches!(a, Action::SelectCard { object, .. }
            if *object == card_of(&s, ship))),
        "a Vehicle doesn't crew itself"
    );
    crew_with(&mut s, first);
    crew_with(&mut s, second);
    settle(&mut s);
    assert!(tapped(&s, first) && tapped(&s, second));
    assert!(is_creature(&s, ship));
    assert!(
        observed(&s, ship).is_animated,
        "the policy sees the crewed Vehicle"
    );
    assert_eq!(s.game().characteristics(ship).pt(), (4, 4));
    assert!(observed_keywords(&s, ship).has(Keyword::Reach));

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert!(offered_in_combat(&s, ship));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!is_creature(&s, ship), "crew lasts until end of turn");

    s.advance_to_active_step(0, StepKind::Main);
    activate(&mut s, ship, 0);
    crew_with(&mut s, first);
    crew_with(&mut s, second);
    settle(&mut s);
    let ship_card = card_of(&s, ship);
    mark_damage(&mut s, ship, 4);
    s.pass_priority();
    settle(&mut s);
    assert_eq!(zone_of(&s, ship_card), Some(ZoneType::Graveyard));
    let clue = battlefield_token(&s, 0);
    assert_eq!(s.game().state[card_of(&s, clue)].name, "Clue Token");
}

#[test]
fn tundra_tank_protects_on_entry_and_firebends_once_crewed() {
    let mut s = five_color_unfunded_setup(&["Tundra Tank", "Gray Ogre", "Llanowar Elves"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    clear_summoning_sickness(&mut s, ogre);
    s.set_player_mana_pool(0, "2B");
    let tank = cast(&mut s, "Tundra Tank");
    settle(&mut s);
    let tank = permanent_of(&s, tank).expect("tank entered");
    assert!(observed_keywords(&s, ogre).has(Keyword::Indestructible));

    activate(&mut s, tank, 0);
    crew_with(&mut s, elves);
    settle(&mut s);
    assert!(is_creature(&s, tank));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert!(!offered_in_combat(&s, tank), "summoning sick");

    s.advance_to_active_step(0, StepKind::Main);
    activate(&mut s, tank, 0);
    crew_with(&mut s, elves);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    choose(
        &mut s,
        |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == tank),
    );
    s.advance_until(
        |s| s.game().state.players[0].mana_pool.mana[3] == 1,
        "firebending".into(),
    );
}

#[test]
fn war_balloon_flies_once_it_has_three_fire_counters() {
    let mut s = five_color_unfunded_setup(&["War Balloon"]);
    let balloon = s.force_permanent_on_battlefield(0, "War Balloon");
    for count in 1..=3 {
        assert!(!is_creature(&s, balloon));
        s.set_player_mana_pool(0, "1");
        activate(&mut s, balloon, 1);
        settle(&mut s);
        assert_eq!(counters_of(&s, balloon, CounterKind::Fire), count);
    }
    assert!(is_creature(&s, balloon));
    assert_eq!(s.game().characteristics(balloon).pt(), (4, 3));
    assert!(observed_keywords(&s, balloon).has(Keyword::Flying));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(is_creature(&s, balloon), "not limited to this turn");
}

#[test]
fn invasion_submersible_bounces_another_permanent_then_surfaces_once() {
    let mut s = five_color_unfunded_setup(&["Invasion Submersible", "Gray Ogre"]);
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let theirs_card = card_of(&s, theirs);
    let helpers = [
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
    ];
    s.set_player_mana_pool(0, "2U");
    let sub = cast(&mut s, "Invasion Submersible");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let sub = permanent_of(&s, sub).expect("entered");
    assert!(!s.choose_target(Target::Permanent(sub)), "another target");
    assert!(s.choose_target(Target::Permanent(theirs)));
    settle(&mut s);
    assert_eq!(zone_of(&s, theirs_card), Some(ZoneType::Hand));
    assert!(!is_creature(&s, sub));

    s.set_player_mana_pool(0, "1");
    activate(&mut s, sub, 0);
    for helper in helpers {
        assert!(s.choose_waterbend_tap(helper));
    }
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert!(is_creature(&s, sub));
    assert_eq!(s.game().characteristics(sub).pt(), (3, 3));
    s.advance_to_active_step(0, StepKind::Main);
    assert!(is_creature(&s, sub), "no duration");
    s.set_player_mana_pool(0, "3");
    assert!(!offers_ability(&mut s, sub, 0), "exhaust");
}

fn untap(s: &mut Scenario, id: PermanentId) {
    s.game_mut().state.permanents[id].as_mut().unwrap().tapped = false;
}

#[test]
fn great_divide_guide_grants_lands_and_allies_any_color() {
    let mut s = five_color_unfunded_setup(&["Great Divide Guide", "Healer's Hawk"]);
    s.allow_priority_floats();
    let guide = s.force_permanent_on_battlefield(0, "Great Divide Guide");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    assert!(!offers_ability(&mut s, guide, 0), "summoning sick");

    activate(&mut s, forest, 0);
    choose_mode(&mut s, 0);
    assert_eq!(*pool(&s), Mana::parse("W"));
    cast(&mut s, "Healer's Hawk");
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Healer's Hawk").len(), 1);
    assert_eq!(pool(&s).total(), 0);

    clear_summoning_sickness(&mut s, guide);
    activate(&mut s, guide, 0);
    choose_mode(&mut s, 4);
    assert_eq!(*pool(&s), Mana::parse("G"), "the Guide is its own Ally");
    untap(&mut s, forest);
    let guide_card = card_of(&s, guide);
    move_card(&mut s, guide_card, ZoneType::Graveyard);
    assert!(
        !offers_ability(&mut s, forest, 0),
        "the grant ends with its source"
    );

    let mut s = five_color_unfunded_setup(&["Great Divide Guide"]);
    s.allow_priority_floats();
    s.force_permanent_on_battlefield(0, "Great Divide Guide");
    let theirs = s.force_permanent_on_battlefield(1, "Forest");
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!offers_ability(&mut s, theirs, 0), "only lands you control");
}

/// CR 613.1f: a Great Divide Guide that has lost its abilities grants none.
#[test]
fn great_divide_guide_grants_nothing_once_it_loses_its_abilities() {
    let mut s = five_color_unfunded_setup(&["Honest Work", "Great Divide Guide"]);
    let guide = s.force_permanent_on_battlefield(1, "Great Divide Guide");
    let forest = s.force_permanent_on_battlefield(1, "Forest");
    let granted = s.game().characteristics(forest).activated_abilities.len();
    assert_eq!(
        granted, 1,
        "the Guide grants the Forest an any-color ability"
    );

    enchant(&mut s, "Honest Work", "U", guide);
    s.advance_to_active_step(1, StepKind::Main);
    assert!(s
        .game()
        .characteristics(forest)
        .activated_abilities
        .is_empty());
    assert!(!offers_ability(&mut s, forest, 0));
}

#[test]
fn raucous_audience_adds_more_with_a_four_power_creature() {
    let mut s = five_color_unfunded_setup(&["Raucous Audience", "Gray Ogre"]);
    s.allow_priority_floats();
    let audience = s.force_permanent_on_battlefield(0, "Raucous Audience");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, audience);
    add_counters(&mut s, theirs, CounterKind::PlusOnePlusOne, 2);
    activate(&mut s, audience, 0);
    choose_mode(&mut s, 0);
    assert_eq!(*pool(&s), Mana::parse("G"));

    untap(&mut s, audience);
    s.set_player_mana_pool(0, "0");
    move_to_hand(&mut s, "Raucous Audience");
    assert!(
        !has_action(&s, |a| matches!(a, Action::CastSpell { .. })),
        "{{G}} alone can't pay {{1}}{{G}}"
    );
    add_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 2);
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(&mut s, |a| matches!(a, Action::CastSpell { .. }));
    for _ in 0..4 {
        match s.action_space().kind {
            ActionSpaceKind::Priority => break,
            ActionSpaceKind::Modal => choose_mode(&mut s, 0),
            _ if has_action(&s, |a| matches!(a, Action::PayCost { .. })) => {
                choose(&mut s, |a| matches!(a, Action::PayCost { .. }))
            }
            _ => choose(
                &mut s,
                |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == audience),
            ),
        }
    }
    settle(&mut s);
    assert!(tapped(&s, audience));
    assert_eq!(
        s.battlefield_permanents_named(0, "Raucous Audience").len(),
        2
    );
    assert_eq!(pool(&s).total(), 0);
}

#[test]
fn white_lotus_tile_adds_one_color_for_the_largest_shared_type() {
    let mut s = five_color_unfunded_setup(&["White Lotus Tile", "Gray Ogre", "Llanowar Elves"]);
    s.allow_priority_floats();
    s.set_player_mana_pool(0, "4");
    let tile = cast(&mut s, "White Lotus Tile");
    settle(&mut s);
    let tile = permanent_of(&s, tile).expect("entered");
    assert!(tapped(&s, tile));

    untap(&mut s, tile);
    activate(&mut s, tile, 0);
    choose_mode(&mut s, 0);
    assert!(tapped(&s, tile));
    assert_eq!(pool(&s).total(), 0, "no creatures");

    for _ in 0..2 {
        s.force_permanent_on_battlefield(0, "Gray Ogre");
    }
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    for _ in 0..3 {
        s.force_permanent_on_battlefield(1, "Gray Ogre");
    }
    untap(&mut s, tile);
    activate(&mut s, tile, 0);
    choose_mode(&mut s, 1);
    assert_eq!(*pool(&s), Mana::parse("UU"));

    until_end_of_turn(
        &mut s,
        elves,
        Modification::AddSubtypes(vec!["Ogre".into()]),
    );
    s.set_player_mana_pool(0, "0");
    untap(&mut s, tile);
    activate(&mut s, tile, 0);
    assert_eq!(
        s.action_space().actions.len(),
        5,
        "only the color is a choice"
    );
    choose_mode(&mut s, 3);
    assert_eq!(
        *pool(&s),
        Mana::parse("RRR"),
        "counts the largest shared type, not just the Elf type"
    );

    until_end_of_turn(
        &mut s,
        elves,
        Modification::SetTypes {
            types: vec![CardType::Kindred, CardType::Enchantment],
            subtypes: vec!["Ogre".into()],
        },
    );
    s.set_player_mana_pool(0, "0");
    untap(&mut s, tile);
    activate(&mut s, tile, 0);
    choose_mode(&mut s, 3);
    assert_eq!(*pool(&s), Mana::parse("RRR"), "includes Kindred permanents");
}

#[test]
fn the_lion_turtle_waits_for_three_lessons_to_fight() {
    let mut s = five_color_unfunded_setup(&["The Lion-Turtle", "Waterbending Lesson", "Gray Ogre"]);
    s.allow_priority_floats();
    let attacker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, attacker);
    s.set_player_mana_pool(0, "1GU");
    let turtle = cast(&mut s, "The Lion-Turtle");
    settle(&mut s);
    let turtle = permanent_of(&s, turtle).expect("entered");
    assert_eq!(s.game().state.players[0].life, 23);
    clear_summoning_sickness(&mut s, turtle);
    activate(&mut s, turtle, 0);
    choose_mode(&mut s, 2);
    assert_eq!(*pool(&s), Mana::parse("B"));
    untap(&mut s, turtle);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert_eq!(
        s.action_space().kind,
        ActionSpaceKind::Priority,
        "can't attack"
    );
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_active_step(1, StepKind::DeclareBlockers);
    assert_eq!(
        s.action_space().kind,
        ActionSpaceKind::Priority,
        "can't block"
    );

    for _ in 0..3 {
        let lesson = library_card(&s, 0, "Waterbending Lesson");
        move_card(&mut s, lesson, ZoneType::Graveyard);
    }
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_active_step(1, StepKind::DeclareBlockers);
    assert!(offered_in_combat(&s, turtle), "blocks with three Lessons");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    choose(
        &mut s,
        |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == turtle),
    );
    assert!(!tapped(&s, turtle), "vigilance");
}

#[test]
fn earthen_ally_grows_with_ally_colors_and_earthbends_five() {
    let mut s =
        five_color_unfunded_setup(&["Earthen Ally", "Toph, the First Metalbender", "Gray Ogre"]);
    let ally = s.force_permanent_on_battlefield(0, "Earthen Ally");
    assert_eq!(s.game().characteristics(ally).pt(), (1, 2));
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Toph, the First Metalbender");
    assert_eq!(s.game().characteristics(ally).pt(), (1, 2));
    s.force_permanent_on_battlefield(0, "Toph, the First Metalbender");
    assert_eq!(
        s.game().characteristics(ally).pt(),
        (3, 2),
        "green, red and white"
    );

    let forest = s.force_permanent_on_battlefield(0, "Forest");
    s.set_player_mana_pool(0, "2WUBRG");
    activate(&mut s, ally, 0);
    assert!(s.choose_target(Target::Permanent(forest)));
    settle(&mut s);
    assert_eq!(counters(&s, forest), 5);
    assert_eq!(s.game().characteristics(forest).pt(), (5, 5));
}

fn declare_attackers(s: &mut Scenario, attackers: &[PermanentId]) {
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::DeclareAttacker,
        "attackers".into(),
    );
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        choose(s, |a| {
            matches!(a, Action::DeclareAttacker { permanent, attack, .. }
                if attack.is_some() == attackers.contains(permanent))
        });
    }
}

fn is_block_of(action: &Action, attacker: PermanentId) -> bool {
    matches!(action, Action::DeclareBlocker { attacker: Some(target), .. } if *target == attacker)
}

fn may_block(s: &Scenario, attacker: PermanentId) -> bool {
    has_action(s, |a| is_block_of(a, attacker))
}

#[test]
fn flopsie_counters_your_team_and_limits_big_attackers_to_one_blocker() {
    let mut s =
        five_color_unfunded_setup(&["Flopsie, Bumi's Buddy", "Gray Ogre", "Llanowar Elves"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "4GG");
    let flopsie = cast(&mut s, "Flopsie, Bumi's Buddy");
    settle(&mut s);
    let flopsie = permanent_of(&s, flopsie).expect("entered");
    assert_eq!(counters(&s, flopsie), 1);
    assert_eq!(counters(&s, ogre), 1);
    assert_eq!(counters(&s, theirs), 0);
    for _ in 0..3 {
        s.force_permanent_on_battlefield(1, "Llanowar Elves");
    }
    clear_summoning_sickness(&mut s, flopsie);
    clear_summoning_sickness(&mut s, ogre);

    declare_attackers(&mut s, &[flopsie, ogre]);
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::DeclareBlocker,
        "blockers".into(),
    );
    assert!(may_block(&s, flopsie));
    choose(&mut s, |a| is_block_of(a, flopsie));
    assert!(!may_block(&s, flopsie), "a second blocker is refused");
    assert!(may_block(&s, ogre));
    choose(&mut s, |a| is_block_of(a, ogre));
    assert!(may_block(&s, ogre), "a 3/3 can be blocked by two");
}

#[test]
fn flopsie_does_not_undo_a_double_block_when_power_grows_afterward() {
    let mut s =
        five_color_unfunded_setup(&["Flopsie, Bumi's Buddy", "Gray Ogre", "Llanowar Elves"]);
    let flopsie = s.force_permanent_on_battlefield(0, "Flopsie, Bumi's Buddy");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    for _ in 0..2 {
        s.force_permanent_on_battlefield(1, "Llanowar Elves");
    }
    clear_summoning_sickness(&mut s, flopsie);
    clear_summoning_sickness(&mut s, ogre);

    declare_attackers(&mut s, &[ogre]);
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::DeclareBlocker,
        "blockers".into(),
    );
    choose(&mut s, |a| is_block_of(a, ogre));
    assert!(
        may_block(&s, ogre),
        "a power-3 attacker can be double-blocked"
    );
    choose(&mut s, |a| is_block_of(a, ogre));
    add_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 2);
    s.game_mut().scenario_refresh_priority().unwrap();
    let blockers = s
        .game()
        .state
        .combat
        .as_ref()
        .map(|c| c.attacker_to_blockers.get(&ogre).map_or(0, Vec::len));
    assert_eq!(
        blockers,
        Some(2),
        "the block is not undone by later power growth"
    );
}

#[test]
fn the_boulder_earthbends_for_each_four_power_creature_on_attack() {
    let mut s = five_color_unfunded_setup(&["The Boulder, Ready to Rumble", "Gray Ogre"]);
    let boulder = s.force_permanent_on_battlefield(0, "The Boulder, Ready to Rumble");
    let big = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    add_counters(&mut s, big, CounterKind::PlusOnePlusOne, 2);
    add_counters(&mut s, theirs, CounterKind::PlusOnePlusOne, 2);
    clear_summoning_sickness(&mut s, boulder);

    declare_attackers(&mut s, &[boulder]);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(forest)));
    settle(&mut s);
    assert_eq!(counters(&s, forest), 2);
}

#[test]
fn platypus_bear_mills_two_and_attacks_once_a_lesson_is_in_your_graveyard() {
    let mut s = five_color_unfunded_setup(&["Platypus-Bear", "Abandon Attachments"]);
    s.set_player_mana_pool(0, "1G");
    let bear = cast(&mut s, "Platypus-Bear");
    let library = s.game().state.zones.size(ZoneType::Library, PlayerId(0));
    settle(&mut s);
    let bear = permanent_of(&s, bear).expect("entered");
    assert_eq!(
        s.game().state.zones.size(ZoneType::Library, PlayerId(0)),
        library - 2
    );
    let graveyard = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Graveyard, PlayerId(0))
        .to_vec();
    assert_eq!(graveyard.len(), 2);
    for object in graveyard {
        move_card(&mut s, object, ZoneType::Exile);
    }
    clear_summoning_sickness(&mut s, bear);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert!(!offered_in_combat(&s, bear), "defender");

    let lesson = library_card(&s, 0, "Abandon Attachments");
    move_card(&mut s, lesson, ZoneType::Graveyard);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert!(offered_in_combat(&s, bear));
    assert!(observed_keywords(&s, bear).has(Keyword::Defender));
}

#[test]
fn toph_makes_your_nontoken_artifacts_lands_and_earthbends_at_your_end_step() {
    let mut s = five_color_unfunded_setup(&["Toph, the First Metalbender", "White Lotus Tile"]);
    s.force_permanent_on_battlefield(0, "Toph, the First Metalbender");
    let in_hand = force_new_card_in_hand(&mut s, 0, "White Lotus Tile");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!has_action(
        &s,
        |a| matches!(a, Action::PlayLand { object, .. } if *object == in_hand)
    ));
    let tile = s.force_permanent_on_battlefield(0, "White Lotus Tile");
    let theirs = s.force_permanent_on_battlefield(1, "White Lotus Tile");
    let clue = s
        .game_mut()
        .create_token("token.clue", PlayerId(0))
        .expect("clue");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    assert!(
        observed(&s, tile).is_granted_land,
        "a land only through Toph"
    );
    assert!(!observed(&s, theirs).is_granted_land);
    assert!(!observed(&s, forest).is_granted_land, "a printed land");

    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::ChooseTarget,
        "end step trigger".into(),
    );
    assert_eq!(s.current_step(), StepKind::End);
    let offered = |s: &Scenario, id: PermanentId| {
        has_action(s, |a| {
            matches!(a, Action::ChooseTarget { target, .. }
            if *target == Target::Permanent(id))
        })
    };
    assert!(offered(&s, tile) && offered(&s, forest));
    assert!(!offered(&s, clue), "tokens stay nonland");
    assert!(!offered(&s, theirs), "only artifacts you control");
    assert!(s.choose_target(Target::Permanent(tile)));
    settle(&mut s);
    assert!(is_creature(&s, tile));
    assert_eq!(s.game().characteristics(tile).pt(), (2, 2));

    s.advance_to_active_step(1, StepKind::End);
    assert_ne!(
        s.action_space().kind,
        ActionSpaceKind::ChooseTarget,
        "not on an opponent's end step"
    );
}

#[test]
fn the_mechanist_makes_clues_and_flies_them_until_end_of_turn() {
    let mut s = five_color_unfunded_setup(&[
        "The Mechanist, Aerial Artisan",
        "Abandon Attachments",
        "Llanowar Elves",
        "White Lotus Tile",
    ]);
    let mechanist = s.force_permanent_on_battlefield(0, "The Mechanist, Aerial Artisan");
    let tile = s.force_permanent_on_battlefield(0, "White Lotus Tile");
    clear_summoning_sickness(&mut s, mechanist);
    s.set_player_mana_pool(0, "1U");
    cast(&mut s, "Abandon Attachments");
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 1);
    s.set_player_mana_pool(0, "G");
    cast(&mut s, "Llanowar Elves");
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 1);

    let clue = battlefield_token(&s, 0);
    activate(&mut s, mechanist, 0);
    assert!(!s.choose_target(Target::Permanent(tile)));
    assert!(s.choose_target(Target::Permanent(clue)));
    settle(&mut s);
    assert!(tapped(&s, mechanist));
    let view = s.game().characteristics(clue);
    assert!(view.types.is_artifact() && view.types.is_creature());
    assert!(view.has_subtype("Clue") && view.has_subtype("Construct"));
    assert_eq!(view.pt(), (3, 1));
    let observation = observed(&s, clue);
    assert!(observation.characteristics.keywords.has(Keyword::Flying));
    assert_eq!(observation.creature_types, Some(vec!["Construct".into()]));
    assert!(observation.temp_subtypes.is_empty());

    s.advance_to_active_step(1, StepKind::Main);
    let view = s.game().characteristics(clue);
    assert!(view.types.is_artifact() && !view.is_creature());
    assert!(view.has_subtype("Clue") && !view.has_subtype("Construct"));
    let observation = observed(&s, clue);
    assert!(!observation.characteristics.keywords.has(Keyword::Flying));
    assert!(observation.creature_types.is_none());
}

#[test]
fn the_mechanist_replaces_the_creature_type_of_a_thopter() {
    let mut s = combat_priority_setup(&["The Mechanist, Aerial Artisan"]);
    let mechanist = s.force_permanent_on_battlefield(0, "The Mechanist, Aerial Artisan");
    clear_summoning_sickness(&mut s, mechanist);
    let thopter = s
        .game_mut()
        .create_token("token.thopter_1_1_c_flying", PlayerId(0))
        .unwrap();
    activate(&mut s, mechanist, 0);
    settle(&mut s);
    let view = s.game().characteristics(thopter);
    assert!(view.types.is_artifact() && view.types.is_creature());
    assert_eq!(view.pt(), (3, 1));
    assert!(view.keywords.has(Keyword::Flying));
    assert!(view.has_subtype("Construct"));
    assert!(!view.has_subtype("Thopter"));
    let observation = observed(&s, thopter);
    assert_eq!(observation.creature_types, Some(vec!["Construct".into()]));
    assert!(observation.temp_subtypes.is_empty());

    s.advance_to_active_step(1, StepKind::Main);
    let view = s.game().characteristics(thopter);
    assert!(view.types.is_artifact() && view.types.is_creature());
    assert_eq!(view.pt(), (1, 1));
    assert!(view.keywords.has(Keyword::Flying));
    assert!(view.has_subtype("Thopter") && !view.has_subtype("Construct"));
    assert!(observed(&s, thopter).creature_types.is_none());
}

#[test]
fn energybending_lets_your_lands_tap_for_any_color_this_turn() {
    let mut s = five_color_unfunded_setup(&["Energybending", "Typhoid Rats"]);
    s.allow_priority_floats();
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    let theirs = s.force_permanent_on_battlefield(1, "Forest");
    assert!(
        !offers_ability(&mut s, forest, 0),
        "a Forest only taps for G"
    );

    s.set_player_mana_pool(0, "2");
    cast(&mut s, "Energybending");
    settle(&mut s);
    assert_eq!(
        s.game().state.zones.size(ZoneType::Hand, PlayerId(0)),
        1,
        "draws a card"
    );
    assert!(observed(&s, forest)
        .temp_subtypes
        .contains(&"Swamp".to_owned()));
    assert!(observed(&s, theirs).temp_subtypes.is_empty());

    activate(&mut s, forest, 0);
    choose_mode(&mut s, 2);
    assert_eq!(*pool(&s), Mana::parse("B"));
    cast(&mut s, "Typhoid Rats");
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Typhoid Rats").len(), 1);
    assert_eq!(pool(&s).total(), 0);

    untap(&mut s, forest);
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!offers_ability(&mut s, forest, 0), "until end of turn");
}

#[test]
fn ozai_keeps_unspent_mana_as_red_and_flies_on_six() {
    let mut s = five_color_unfunded_setup(&["Ozai, the Phoenix King"]);
    let ozai = s.force_permanent_on_battlefield(0, "Ozai, the Phoenix King");
    s.set_player_mana_pool(0, "WUB");
    let lesson = ManaRestriction::spell(["Lesson"]);
    s.game_mut().state.players[0].mana_pool.add(
        &Mana::restricted_to(lesson.clone(), [0, 0, 0, 0, 1, 0]),
        None,
    );
    assert!(!observed_keywords(&s, ozai).has(Keyword::Flying));

    declare_attackers(&mut s, &[ozai]);
    settle(&mut s);
    let combat_class =
        managym::state::mana::ManaClass::from(managym::state::mana::ManaExpiry::EndOfCombat);
    assert_eq!(
        s.game().state.players[0].mana_pool.class_of(&combat_class),
        [0, 0, 0, 4, 0, 0]
    );
    let keywords = observed_keywords(&s, ozai);
    assert!(
        keywords.has(Keyword::Flying) && keywords.has(Keyword::Indestructible),
        "eight unspent"
    );
    // Firebending's mana names Ozai, the source of the effect that added it.
    let ozai_object = s.game().state.permanents[ozai].as_ref().unwrap().object;
    let from_ozai = |pool: &managym::state::mana::ManaPool,
                     class: Option<&managym::state::mana::ManaClass>| {
        pool.origins(class, Color::Red)
            .filter(|origin| origin.is_some_and(|origin| origin.object == ozai_object))
            .count()
    };
    assert_eq!(
        from_ozai(&s.game().state.players[0].mana_pool, Some(&combat_class)),
        4
    );

    s.advance_to_active_step(0, StepKind::PostcombatMain);
    let mut red = Mana::parse("RRRRRRR");
    red.add(&Mana::restricted_to(lesson, [0, 0, 0, 1, 0, 0]));
    assert_eq!(*pool(&s), red);
    assert_eq!(combat_red(&s), 0);
    // Becoming red and outliving combat changes a unit's color and expiry,
    // never where it came from: Ozai's four, beside the fixture's three.
    let regular = &s.game().state.players[0].mana_pool;
    assert_eq!(from_ozai(regular, None), 4);
    assert_eq!(regular.origins(None, Color::Red).flatten().count(), 4);
    assert!(observed_keywords(&s, ozai).has(Keyword::Indestructible));

    s.set_player_mana_pool(0, "RRRRR");
    assert!(
        !observed_keywords(&s, ozai).has(Keyword::Flying),
        "five unspent"
    );
    let object = card_of(&s, ozai);
    move_card(&mut s, object, ZoneType::Graveyard);
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(pool(&s).total(), 0);
}

#[test]
fn ozai_retains_mana_across_turns_without_erasing_restrictions_or_riders() {
    let mut s = five_color_unfunded_setup(&[
        "Ozai, the Phoenix King",
        "White Lotus Hideout",
        "Animal Attendant",
        "Firebending Lesson",
        "Gray Ogre",
        "Fanatical Firebrand",
        "Lightning Bolt",
    ]);
    let ozai = s.force_permanent_on_battlefield(0, "Ozai, the Phoenix King");
    let hideout = s.force_permanent_on_battlefield(0, "White Lotus Hideout");
    let attendant = s.force_permanent_on_battlefield(0, "Animal Attendant");
    clear_summoning_sickness(&mut s, attendant);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.allow_priority_floats();

    activate(&mut s, hideout, 0);
    choose_mode(&mut s, 0);
    activate(&mut s, attendant, 0);
    choose_mode(&mut s, 1);
    s.advance_to_active_step(0, StepKind::End);
    s.advance_to_active_step(1, StepKind::Main);
    let restriction = ManaRestriction::spell(["Lesson", "Shrine"]);
    assert_eq!(pool(&s).restricted_of(&restriction), [0, 0, 0, 1, 0, 0]);
    assert_eq!(pool(&s).total(), 2);

    for source in [attendant, hideout] {
        let source = card_of(&s, source);
        move_card(&mut s, source, ZoneType::Graveyard);
    }
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(pool(&s).total(), 2);
    // The non-Human enters with the rider's counter even though the unit
    // was blue when Animal Attendant made it on the previous turn.
    let creature = cast(&mut s, "Fanatical Firebrand");
    settle(&mut s);
    assert_eq!(counters(&s, permanent_of(&s, creature).unwrap()), 1);
    assert_eq!(pool(&s).total(), 1);

    cast(&mut s, "Firebending Lesson");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(pool(&s).total(), 0);

    let mountain = s.force_permanent_on_battlefield(0, "Mountain");
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(
        &mut s,
        |a| matches!(a, Action::TapForMana { permanent, .. } if *permanent == mountain),
    );
    let object = card_of(&s, ozai);
    move_card(&mut s, object, ZoneType::Graveyard);
    assert_eq!(
        pool(&s).total(),
        1,
        "Ozai's departure does not empty the pool"
    );
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    assert!(
        castable(&mut s, bolt),
        "the mana is usable in the current step"
    );
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert_eq!(pool(&s).total(), 0);
}

#[test]
fn fated_firepower_enters_with_x_fire_counters_and_adds_them_to_damage() {
    let mut s = five_color_unfunded_setup(&[
        "Fated Firepower",
        "Typhoid Rats",
        "Wind Drake",
        "Gray Ogre",
        "Firebending Lesson",
    ]);
    let rats = s.force_permanent_on_battlefield(0, "Typhoid Rats");
    let drake = s.force_permanent_on_battlefield(1, "Wind Drake");
    s.game_mut().state.permanents[rats]
        .as_mut()
        .unwrap()
        .without_continuous_control = false;

    s.set_player_mana_pool(0, "RRR2");
    cast(&mut s, "Fated Firepower");
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    let offered: Vec<usize> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::ChooseMode { mode, .. } => Some(*mode),
            _ => None,
        })
        .collect();
    assert_eq!(offered, vec![0, 1, 2], "every payable X");
    choose_mode(&mut s, 2);
    settle(&mut s);
    assert_eq!(pool(&s).total(), 0, "X = 2 paid with the generic mana");
    let firepower = s.battlefield_permanents_named(0, "Fated Firepower")[0];
    assert_eq!(counters_of(&s, firepower, CounterKind::Fire), 2);

    declare_attackers(&mut s, &[rats]);
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::DeclareBlocker,
        "blockers".into(),
    );
    while s.action_space().kind == ActionSpaceKind::DeclareBlocker {
        choose(&mut s, |a| {
            matches!(a, Action::DeclareBlocker { attacker: None, .. })
        });
    }
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(s.game().state.players[1].life, 17, "1 combat damage + 2");

    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let lesson_damage = |s: &mut Scenario, target: PermanentId| {
        s.set_player_mana_pool(0, "R");
        cast(s, "Firebending Lesson");
        pass_until(s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(target)));
        s.drain_events();
        settle(s);
        s.drain_events()
            .iter()
            .find_map(|event| match event {
                GameEvent::DamageDealt { amount, .. } => Some(*amount),
                _ => None,
            })
            .unwrap()
    };
    assert_eq!(
        lesson_damage(&mut s, ogre),
        2,
        "your own creature: unchanged"
    );
    assert_eq!(lesson_damage(&mut s, drake), 4, "their creature: 2 + 2");
}

#[test]
fn fated_firepower_adds_damage_after_combat_assignment_to_each_recipient() {
    use managym::flow::event::DamageTarget;

    let mut s = combat_priority_setup(&["Fated Firepower", "War Mammoth", "Gray Ogre"]);
    let enchantment = s.force_permanent_on_battlefield(0, "Fated Firepower");
    set_counters(&mut s, enchantment, CounterKind::Fire, 2);
    let mammoth = s.force_permanent_on_battlefield(0, "War Mammoth");
    clear_summoning_sickness(&mut s, mammoth);
    add_counters(&mut s, mammoth, CounterKind::PlusOnePlusOne, 2);
    let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    declare_attackers(&mut s, &[mammoth]);
    block_with(&mut s, blocker, mammoth);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 2);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    let hit = |target| {
        s.game().state.events.iter().find_map(|event| match event {
            GameEvent::DamageDealt {
                target: recipient,
                amount,
                combat: true,
                ..
            } if *recipient == target => Some(*amount),
            _ => None,
        })
    };
    assert_eq!(hit(DamageTarget::Permanent(blocker)), Some(4));
    assert_eq!(hit(DamageTarget::Player(PlayerId(1))), Some(5));
    assert_eq!(s.life(1), 15);
}

#[test]
fn fated_firepower_lets_the_damaged_side_order_replacements_and_cannot_restore_zero() {
    let mut s = five_color_unfunded_setup(&[
        "Fated Firepower",
        "Fanatical Firebrand",
        "Daunting Defender",
        "Joined Researchers",
    ]);
    let enchantment = s.force_permanent_on_battlefield(0, "Fated Firepower");
    set_counters(&mut s, enchantment, CounterKind::Fire, 2);
    let firebrand = s.force_permanent_on_battlefield(0, "Fanatical Firebrand");
    let researchers = s.force_permanent_on_battlefield(1, "Joined Researchers");
    let researchers_card = card_of(&s, researchers);
    s.force_permanent_on_battlefield(1, "Daunting Defender");
    activate(&mut s, firebrand, 0);
    assert!(s.choose_target(Target::Permanent(researchers)));
    pass_until(&mut s, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert_eq!(s.action_space().actions.len(), 2);
    let mut damage = Vec::new();
    for order in [0, 1] {
        let mut branch = s.clone();
        branch.drain_events();
        choose_mode(&mut branch, order);
        settle(&mut branch);
        damage.push(
            branch
                .drain_events()
                .iter()
                .filter_map(|event| match event {
                    GameEvent::DamageDealt { amount, .. } => Some(*amount),
                    _ => None,
                })
                .sum::<u32>(),
        );
        if damage.last() == Some(&0) {
            assert_eq!(permanent(&branch, researchers).damage, 0);
        } else {
            assert_eq!(
                zone_of(&branch, researchers_card),
                Some(ZoneType::Graveyard)
            );
        }
    }
    damage.sort_unstable();
    assert_eq!(damage, [0, 2]);

    // Use a fresh player-directed hit, with two non-commuting modifiers.
    let mut s =
        five_color_unfunded_setup(&["Fated Firepower", "Fanatical Firebrand", "Twinflame Tyrant"]);
    let enchantment = s.force_permanent_on_battlefield(0, "Fated Firepower");
    set_counters(&mut s, enchantment, CounterKind::Fire, 2);
    s.force_permanent_on_battlefield(0, "Twinflame Tyrant");
    let firebrand = s.force_permanent_on_battlefield(0, "Fanatical Firebrand");
    activate(&mut s, firebrand, 0);
    target_opponent(&mut s);
    pass_until(&mut s, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert_eq!(s.action_space().actions.len(), 2);
    let mut life = [0; 2];
    for (order, result) in life.iter_mut().enumerate() {
        let mut branch = s.clone();
        choose_mode(&mut branch, order);
        settle(&mut branch);
        *result = branch.life(1);
    }
    life.sort_unstable();
    assert_eq!(life, [14, 16]);
}

#[test]
fn fated_firepower_extra_damage_comes_from_the_original_source() {
    let mut s = five_color_unfunded_setup(&["Fated Firepower", "Wind Drake", "Firebending Lesson"]);
    let drake = s.force_permanent_on_battlefield(1, "Wind Drake");
    s.set_player_mana_pool(0, "RRR2");
    cast(&mut s, "Fated Firepower");
    choose_mode(&mut s, 2);
    settle(&mut s);

    s.set_player_mana_pool(0, "R");
    cast(&mut s, "Firebending Lesson");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(drake)));
    s.drain_events();
    settle(&mut s);
    let sources: Vec<_> = s
        .drain_events()
        .iter()
        .filter_map(|event| match event {
            GameEvent::DamageDealt { source, amount, .. } => Some((*source, *amount)),
            _ => None,
        })
        .collect();
    assert_eq!(sources.iter().map(|(_, a)| *a).sum::<u32>(), 4);
    assert!(
        sources.windows(2).all(|w| w[0].0 == w[1].0),
        "one source: {sources:?}"
    );
}

#[test]
fn day_of_black_sun_strips_and_destroys_creatures_with_mana_value_x_or_less() {
    let mut s = five_color_unfunded_setup(&[
        "Day of Black Sun",
        "Curious Farm Animals",
        "Pretending Poxbearers",
        "Wind Drake",
    ]);
    let animals = s.force_permanent_on_battlefield(1, "Curious Farm Animals");
    use managym::state::{
        ability::{Ability, Actor, TriggerCondition},
        predicate::CardPredicate,
    };
    let animal_card = card_of(&s, animals);
    // Give the same catalog card a graveyard-functioning trigger, alongside
    // its printed dies trigger. Ability loss is scoped to the old appearance.
    crate::support::game::inject_ability(
        &mut s,
        animal_card,
        Ability::Triggered {
            condition: TriggerCondition::InGraveyard {
                condition: Box::new(TriggerCondition::PutIntoGraveyard {
                    whose: Actor::You,
                    predicate: CardPredicate {
                        named: Some("Curious Farm Animals".into()),
                        ..Default::default()
                    },
                    except_from: None,
                    per: managym_state::ability::Per::Object,
                }),
            },
            intervening_if: None,
            program: vec![Effect::gain_life(3)].into(),
        },
    );
    let poxbearers = s.force_permanent_on_battlefield(0, "Pretending Poxbearers");
    let drake = s.force_permanent_on_battlefield(1, "Wind Drake");
    until_end_of_turn(
        &mut s,
        poxbearers,
        Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
    );

    s.set_player_mana_pool(0, "BB22");
    cast(&mut s, "Day of Black Sun");
    choose_mode(&mut s, 2);
    settle(&mut s);

    assert!(s.game().state.permanents[animals].is_none());
    assert!(
        s.game().state.permanents[poxbearers].is_none(),
        "indestructible lost"
    );
    assert!(s.game().state.permanents[drake].is_some(), "mana value 3");
    assert_eq!(s.life(0), 20, "no dies trigger");
    assert_eq!(
        s.life(1),
        23,
        "the from-anywhere trigger works in the graveyard"
    );
    assert!(s.battlefield_permanents_named(0, "Ally Token").is_empty());
    assert!(!s.game().characteristics(drake).abilities_lost);
}

#[test]
fn katara_waterbends_x_to_set_your_creatures_base_pt() {
    let mut s = five_color_unfunded_setup(&["Katara, Water Tribe's Hope", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    add_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    s.set_player_mana_pool(0, "2WUU");
    cast(&mut s, "Katara, Water Tribe's Hope");
    settle(&mut s);
    let katara = s.battlefield_permanents_named(0, "Katara, Water Tribe's Hope")[0];
    let ally = s.battlefield_permanents_named(0, "Ally Token")[0];

    s.set_player_mana_pool(0, "1");
    activate(&mut s, katara, 0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    let offered: Vec<usize> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::ChooseMode { mode, .. } => Some(*mode),
            _ => None,
        })
        .collect();
    assert_eq!(
        offered,
        vec![1, 2, 3, 4],
        "three taps and one mana; X can't be 0"
    );
    choose_mode(&mut s, 2);
    assert!(s.choose_waterbend_tap(ally));
    assert!(s.choose_waterbend_tap(ogre));
    settle(&mut s);
    assert_eq!(*pool(&s), Mana::parse("1"), "two taps paid X = 2");
    assert_eq!(s.game().characteristics(katara).pt(), (2, 2));
    assert_eq!(s.game().characteristics(ally).pt(), (2, 2));
    assert_eq!(
        s.game().characteristics(ogre).pt(),
        (3, 3),
        "counter still applies"
    );
    assert_eq!(s.game().characteristics(theirs).pt(), (2, 2));

    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(ally).pt(), (1, 1));
    s.set_player_mana_pool(0, "5");
    assert!(!offers_ability(&mut s, katara, 0), "only during your turn");
}

/// Ozai's unspent-mana reads plus Air Nomad Legacy's flying read couple the
/// payment search. Every waterbend window must still offer a way forward and
/// finish under both payment modes.
fn finish_coupled_waterbend(s: &mut Scenario, spent: usize) {
    for _ in 0..40 {
        let space = s.action_space();
        if space.kind != ActionSpaceKind::Waterbend {
            return;
        }
        assert!(
            !space.actions.is_empty(),
            "empty non-terminal action space: Waterbend after {spent} steps"
        );
        let pick = space
            .actions
            .iter()
            .position(|a| matches!(a, Action::TapForMana { .. }))
            .or_else(|| {
                space
                    .actions
                    .iter()
                    .position(|a| matches!(a, Action::WaterbendTap { .. }))
            })
            .or_else(|| {
                space
                    .actions
                    .iter()
                    .position(|a| matches!(a, Action::PayCost { .. }))
            })
            .expect("a payment step");
        s.step_action(pick);
    }
    panic!("waterbend payment did not finish");
}

fn coupled_waterbend_board(names: &[&str], lands: usize, ogres: usize) -> Scenario {
    let mut s = five_color_unfunded_setup(names);
    s.force_permanent_on_battlefield(0, "Ozai, the Phoenix King");
    s.force_permanent_on_battlefield(0, "Air Nomad Legacy");
    for _ in 0..lands {
        s.force_permanent_on_battlefield(0, "Island");
    }
    for _ in 0..ogres {
        s.force_permanent_on_battlefield(0, "Gray Ogre");
    }
    s
}

#[test]
fn katara_waterbend_completes_on_a_coupled_board_under_both_payment_modes() {
    use managym::state::player::ManaPayment;
    for mode in [ManaPayment::Auto, ManaPayment::Manual] {
        for wanted in [2usize, usize::MAX] {
            let mut s = coupled_waterbend_board(
                &[
                    "Katara, Water Tribe's Hope",
                    "Ozai, the Phoenix King",
                    "Air Nomad Legacy",
                    "Gray Ogre",
                ],
                5,
                7,
            );
            let katara = s.force_permanent_on_battlefield(0, "Katara, Water Tribe's Hope");
            s.game_mut().mana_payment[0] = mode;
            activate(&mut s, katara, 0);
            let offered: Vec<usize> = s
                .action_space()
                .actions
                .iter()
                .filter_map(|a| match a {
                    Action::ChooseMode { mode, .. } => Some(*mode),
                    _ => None,
                })
                .collect();
            let x = wanted.min(*offered.iter().max().unwrap());
            assert!(x >= 2, "{offered:?}");
            choose_mode(&mut s, x);
            finish_coupled_waterbend(&mut s, x);
            settle(&mut s);
            assert_eq!(s.game().characteristics(katara).pt(), (x as i32, x as i32));
        }
    }
}

#[test]
fn watery_grasp_waterbend_completes_on_a_coupled_board_under_both_payment_modes() {
    use managym::state::player::ManaPayment;
    for mode in [ManaPayment::Auto, ManaPayment::Manual] {
        let mut s = coupled_waterbend_board(
            &[
                "Watery Grasp",
                "Ozai, the Phoenix King",
                "Air Nomad Legacy",
                "Gray Ogre",
            ],
            4,
            1,
        );
        let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let grasp = enchant(&mut s, "Watery Grasp", "U", theirs);
        let card = card_of(&s, theirs);
        s.set_player_mana_pool(0, "");
        s.game_mut().mana_payment[0] = mode;
        for permanent in s.game_mut().state.permanents.iter_mut().flatten() {
            permanent.tapped = false;
        }
        activate(&mut s, grasp, 0);
        if mode == ManaPayment::Manual {
            let space = s.action_space();
            assert_eq!(space.kind, ActionSpaceKind::Waterbend);
            assert!(space
                .actions
                .iter()
                .any(|a| matches!(a, Action::TapForMana { .. })));
            assert!(
                !space.actions.iter().any(|a| matches!(a, Action::WaterbendTap { .. })),
                "creatures alone cannot pay Waterbend {{5}}, so no WaterbendTap is a legal first step"
            );
        }
        finish_coupled_waterbend(&mut s, 5);
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Library));
    }
}

#[test]
fn watery_grasp_waterbend_on_an_uncoupled_board_still_offers_creature_taps() {
    use managym::state::player::ManaPayment;
    let mut s = five_color_unfunded_setup(&["Watery Grasp", "Gray Ogre"]);
    for _ in 0..4 {
        s.force_permanent_on_battlefield(0, "Island");
    }
    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Gray Ogre");
    }
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let grasp = enchant(&mut s, "Watery Grasp", "U", theirs);
    let card = card_of(&s, theirs);
    s.set_player_mana_pool(0, "");
    s.game_mut().mana_payment[0] = ManaPayment::Manual;
    for permanent in s.game_mut().state.permanents.iter_mut().flatten() {
        permanent.tapped = false;
    }
    activate(&mut s, grasp, 0);
    let space = s.action_space();
    assert_eq!(space.kind, ActionSpaceKind::Waterbend);
    assert!(space
        .actions
        .iter()
        .any(|a| matches!(a, Action::WaterbendTap { .. })));
    finish_coupled_waterbend(&mut s, 5);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Library));
}

#[test]
fn avatar_kuruk_waterbend_completes_on_a_coupled_board_with_distinct_creatures() {
    use managym::state::player::ManaPayment;
    for mode in [ManaPayment::Auto, ManaPayment::Manual] {
        let mut s = coupled_waterbend_board(
            &[
                "The Legend of Kuruk",
                "Ozai, the Phoenix King",
                "Air Nomad Legacy",
                "Wind Drake",
                "Gray Ogre",
            ],
            12,
            3,
        );
        for _ in 0..3 {
            s.force_permanent_on_battlefield(0, "Wind Drake");
        }
        let kuruk = transformed_saga(&mut s, "The Legend of Kuruk");
        s.set_player_mana_pool(0, "");
        s.game_mut().mana_payment[0] = mode;
        for permanent in s.game_mut().state.permanents.iter_mut().flatten() {
            permanent.tapped = false;
        }
        activate(&mut s, kuruk, 0);
        finish_coupled_waterbend(&mut s, 20);
        settle(&mut s);
        assert_eq!(
            s.game().state.turn.extra_turns,
            vec![managym::flow::turn::ExtraTurn::plain(PlayerId(0))]
        );
    }
}

#[test]
fn katara_announces_x_before_paying_with_mana_and_artifact_taps() {
    let mut s = five_color_unfunded_setup(&[
        "Katara, Water Tribe's Hope",
        "Prophetic Prism",
        "Swiftfoot Boots",
    ]);
    s.game_mut().skip_trivial = true;
    s.allow_priority_floats();
    s.force_permanent_on_battlefield(1, "Mountain");
    let katara = s.force_permanent_on_battlefield(0, "Katara, Water Tribe's Hope");
    let island = s.force_permanent_on_battlefield(0, "Island");
    let helpers = ["Prophetic Prism", "Swiftfoot Boots"]
        .map(|name| s.force_permanent_on_battlefield(0, name));
    activate(&mut s, katara, 0);
    choose_mode(&mut s, 4);
    for payer in [katara, helpers[0], helpers[1]] {
        if s.action_space().kind == ActionSpaceKind::Waterbend {
            assert!(s.choose_waterbend_tap(payer));
        }
        assert!(tapped(&s, payer));
    }
    if s.action_space().kind == ActionSpaceKind::Waterbend {
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    }
    settle(&mut s);
    assert!(tapped(&s, island));
    assert_eq!(s.game().characteristics(katara).pt(), (4, 4));
}
fn block_with(s: &mut Scenario, blocker: PermanentId, attacker: PermanentId) {
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::DeclareBlocker,
        "blockers".into(),
    );
    while s.action_space().kind == ActionSpaceKind::DeclareBlocker {
        choose(s, |a| match a {
            Action::DeclareBlocker {
                blocker: b,
                attacker: chosen,
                ..
            } if *b == blocker => *chosen == Some(attacker),
            Action::DeclareBlocker { attacker: None, .. } => true,
            _ => false,
        });
    }
}

#[test]
fn razor_rings_gains_life_equal_to_excess_damage_to_a_creature_in_combat() {
    let mut s = five_color_unfunded_setup(&["Razor Rings", "Gray Ogre", "Wind Drake"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let drake = s.force_permanent_on_battlefield(1, "Wind Drake");
    clear_summoning_sickness(&mut s, ogre);
    s.set_player_mana_pool(0, "1W");
    move_to_hand(&mut s, "Razor Rings");
    assert!(
        !has_action(&s, |a| matches!(a, Action::CastSpell { .. })),
        "no creature is attacking or blocking"
    );

    declare_attackers(&mut s, &[ogre]);
    block_with(&mut s, drake, ogre);
    mark_damage(&mut s, drake, 1);
    s.set_player_mana_pool(0, "1W");
    cast(&mut s, "Razor Rings");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(drake)));
    settle(&mut s);
    assert!(s.game().state.permanents[drake].is_none());
    assert_eq!(
        s.game().state.players[0].life,
        23,
        "4 - 1 lethal = 3 excess"
    );
}

fn agni_kai_fight_setup(other_cards: &[&str]) -> (Scenario, PermanentId, PermanentId) {
    let mut names = vec![
        "The Last Agni Kai",
        "Felidar Savior",
        "Joined Researchers",
        "Gray Ogre",
    ];
    names.extend_from_slice(other_cards);
    let mut s = combat_priority_setup(&names);
    let fighter = s.force_permanent_on_battlefield(0, "Felidar Savior");
    let victim = s.force_permanent_on_battlefield(1, "Joined Researchers");
    // Distinct legal targets keep both announced choices available.
    for player in [0, 1] {
        s.force_permanent_on_battlefield(player, "Gray Ogre");
    }
    add_counters(&mut s, fighter, CounterKind::PlusOnePlusOne, 3);
    (s, fighter, victim)
}

fn cast_agni_kai(s: &mut Scenario, fighter: PermanentId, victim: PermanentId) {
    s.set_player_mana_pool(0, "1R");
    cast(s, "The Last Agni Kai");
    pass_until(s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(fighter)));
    assert!(s.choose_target(Target::Permanent(victim)));
    settle(s);
}

#[test]
fn the_last_agni_kai_adds_red_for_excess_fight_damage_and_keeps_red_mana() {
    let (mut s, fighter, victim) = agni_kai_fight_setup(&[]);
    let prey = card_of(&s, victim);
    cast_agni_kai(&mut s, fighter, victim);
    s.assert_life(0, 25);
    assert_eq!(zone_of(&s, prey), Some(ZoneType::Graveyard));
    assert_eq!(permanent(&s, fighter).damage, 2, "the creature fights back");
    assert_eq!(*pool(&s), Mana::parse("RRR"), "5 power - 2 lethal");

    s.set_player_mana_pool(0, "RRRG");
    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(*pool(&s), Mana::parse("RRR"), "green is lost");
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(pool(&s).total(), 0, "the effect ends with the turn");
}

#[test]
fn the_last_agni_kai_counts_damage_past_one_as_excess_with_deathtouch() {
    let mut s = five_color_unfunded_setup(&["The Last Agni Kai", "Typhoid Rats", "Craw Wurm"]);
    let rats = s.force_permanent_on_battlefield(0, "Typhoid Rats");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let prey = card_of(&s, wurm);
    add_counters(&mut s, rats, CounterKind::PlusOnePlusOne, 1);
    assert_eq!(s.game().characteristics(rats).power, 2);
    assert_eq!(s.game().characteristics(wurm).toughness, 4);
    cast_agni_kai(&mut s, rats, wurm);
    assert_eq!(zone_of(&s, prey), Some(ZoneType::Graveyard));
    assert_eq!(*pool(&s), Mana::parse("R"), "two damage minus one lethal");
}

#[test]
fn the_last_agni_kai_adds_no_mana_for_fully_prevented_damage() {
    let (mut s, fighter, victim) = agni_kai_fight_setup(&["Crystal Barricade"]);
    s.force_permanent_on_battlefield(1, "Crystal Barricade");
    cast_agni_kai(&mut s, fighter, victim);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(0, 20);
    assert_eq!(permanent(&s, victim).damage, 0);
    assert_eq!(pool(&s).total(), 0);
}

#[test]
fn the_last_agni_kai_counts_only_damage_after_partial_prevention() {
    let (mut s, fighter, victim) = agni_kai_fight_setup(&["Daunting Defender"]);
    s.force_permanent_on_battlefield(1, "Daunting Defender");
    let prey = card_of(&s, victim);
    cast_agni_kai(&mut s, fighter, victim);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(0, 24);
    assert_eq!(zone_of(&s, prey), Some(ZoneType::Graveyard));
    assert_eq!(*pool(&s), Mana::parse("RR"));
}

#[test]
fn the_last_agni_kai_counts_doubled_fight_damage() {
    let (mut s, fighter, victim) = agni_kai_fight_setup(&["Twinflame Tyrant"]);
    s.force_permanent_on_battlefield(0, "Twinflame Tyrant");
    let prey = card_of(&s, victim);
    cast_agni_kai(&mut s, fighter, victim);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(0, 30);
    assert_eq!(zone_of(&s, prey), Some(ZoneType::Graveyard));
    assert_eq!(*pool(&s), Mana::parse("RRRRRRRR"));
}

#[test]
fn the_last_agni_kai_without_its_victim_deals_no_damage() {
    let mut s = five_color_unfunded_setup(&["The Last Agni Kai", "Gray Ogre", "Wind Drake"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let drake = s.force_permanent_on_battlefield(1, "Wind Drake");
    s.set_player_mana_pool(0, "1R");
    cast(&mut s, "The Last Agni Kai");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(drake)));
    let object = card_of(&s, drake);
    move_card(&mut s, object, ZoneType::Hand);
    settle(&mut s);
    s.assert_life(1, 20);
    assert_eq!(pool(&s).total(), 0);
}

#[test]
fn lo_and_li_tutor_a_lesson_or_noble_and_grant_lifelink() {
    let mut s = five_color_unfunded_setup(&[
        "Lo and Li, Twin Tutors",
        "Uncle Iroh",
        "Firebending Lesson",
        "Gray Ogre",
        "Craw Wurm",
        "Rocky Rebuke",
    ]);
    let theirs = s.force_permanent_on_battlefield(1, "Uncle Iroh");
    s.set_player_mana_pool(0, "4B");
    cast(&mut s, "Lo and Li, Twin Tutors");
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let offered: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::SelectCard { object, .. } => Some(s.game().state[*object].name.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(offered.len(), 8, "four Lessons and four Nobles");
    assert!(offered
        .iter()
        .all(|name| name == "Uncle Iroh" || name == "Firebending Lesson"));
    assert!(has_action(&s, |a| matches!(a, Action::Decline { .. })));
    let iroh_card = s
        .action_space()
        .actions
        .iter()
        .find_map(|a| match a {
            Action::SelectCard { object, .. } if s.game().state[*object].name == "Uncle Iroh" => {
                Some(*object)
            }
            _ => None,
        })
        .unwrap();
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == iroh_card),
    );
    settle(&mut s);
    let hand = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Hand, PlayerId(0));
    assert_eq!(hand.len(), 1);
    assert_eq!(s.game().state[hand[0]].name, "Uncle Iroh");

    let iroh = s.force_permanent_on_battlefield(0, "Uncle Iroh");
    assert!(observed_keywords(&s, iroh).has(Keyword::Lifelink));
    assert!(!observed_keywords(&s, theirs).has(Keyword::Lifelink));

    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "R");
    cast(&mut s, "Firebending Lesson");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    let observation = Observation::for_player(s.game(), PlayerId(1));
    let lesson = observation.stack_objects.last().unwrap();
    assert!(lesson
        .granted_keywords
        .as_ref()
        .is_some_and(|k| k.has(Keyword::Lifelink)));
    settle(&mut s);
    assert_eq!(
        s.game().state.players[0].life,
        22,
        "the Lesson has lifelink"
    );

    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let spell = force_new_card_in_hand(&mut s, 0, "Rocky Rebuke");
    // Classify the spell as a Lesson so the printed grant gives it lifelink.
    s.game_mut().state[spell].subtypes.push("Lesson".into());
    s.set_player_mana_pool(0, "1G");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(wurm)));
    let view = Observation::for_player(s.game(), PlayerId(0));
    assert!(view
        .stack_objects
        .last()
        .unwrap()
        .granted_keywords
        .as_ref()
        .is_some_and(|k| k.has(Keyword::Lifelink)));
    assert!(!keywords(&s, ogre).has(Keyword::Lifelink));
    settle(&mut s);
    assert_eq!(permanent(&s, wurm).damage, 2);
    s.assert_life(0, 22);
}

fn library_to_top(s: &mut Scenario, player: usize, name: &str) -> ObjectId {
    let id = library_card(s, player, name);
    let id = move_card(s, id, ZoneType::Exile);
    let id = move_card(s, id, ZoneType::Library);
    s.game_mut().scenario_refresh_priority().unwrap();
    id
}

fn sees_library_card(s: &Scenario, player: usize, object: ObjectId) -> bool {
    let id = s.game().state[object].id.0 as i32;
    let observation = Observation::for_player(s.game(), PlayerId(player));
    observation
        .agent_cards
        .iter()
        .chain(&observation.opponent_cards)
        .any(|c| c.id == id && c.zone == ZoneType::Library)
}

#[test]
fn hakoda_reveals_the_top_card_to_you_and_casts_allies_from_it() {
    let mut s = five_color_unfunded_setup(&[
        "Hakoda, Selfless Commander",
        "Avatar Enthusiasts",
        "Gray Ogre",
    ]);
    let ally = library_to_top(&mut s, 0, "Avatar Enthusiasts");
    s.set_player_mana_pool(0, "2W");
    assert!(!sees_library_card(&s, 0, ally), "no permission yet");
    assert!(!castable(&mut s, ally));

    let hakoda = s.force_permanent_on_battlefield(0, "Hakoda, Selfless Commander");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(sees_library_card(&s, 0, ally));
    assert!(!sees_library_card(&s, 1, ally), "private to its controller");
    let no_priority = {
        let mut branch = s.clone();
        branch.advance_to_active_step(1, StepKind::Main);
        branch
    };
    assert_eq!(no_priority.action_space().player, Some(PlayerId(1)));
    assert!(no_priority.game().state.stack_objects.is_empty());
    assert!(sees_library_card(&no_priority, 0, ally));
    assert!(!sees_library_card(&no_priority, 1, ally));
    let mut wrong_time = no_priority;
    wrong_time.pass_priority();
    wrong_time.set_player_mana_pool(0, "2W");
    assert!(!castable(&mut wrong_time, ally), "ordinary creature timing");

    s.set_player_mana_pool(0, "1W");
    assert!(!castable(&mut s, ally), "the top card is not free");
    s.set_player_mana_pool(0, "2W");
    assert!(castable(&mut s, ally));
    choose(
        &mut s,
        |a| matches!(a, Action::CastSpell { object, .. } if *object == ally),
    );
    assert_eq!(top_spell(&s).spent.mana().len(), 3);
    settle(&mut s);
    assert_eq!(zone_of(&s, ally), Some(ZoneType::Battlefield));

    let ogre = library_to_top(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "2W");
    assert!(sees_library_card(&s, 0, ogre));
    assert!(!castable(&mut s, ogre), "not an Ally");

    let source = card_of(&s, hakoda);
    move_card(&mut s, source, ZoneType::Graveyard);
    assert!(!sees_library_card(&s, 0, ogre), "permission ended");
}

#[test]
fn hakoda_hides_the_next_top_card_until_the_cast_from_the_top_finishes() {
    let mut s = five_color_unfunded_setup(&[
        "Hakoda, Selfless Commander",
        "Avatar Enthusiasts",
        "Gray Ogre",
    ]);
    let next = library_to_top(&mut s, 0, "Gray Ogre");
    let ally = library_to_top(&mut s, 0, "Avatar Enthusiasts");
    s.set_player_mana_pool(0, "WWGGRR");
    s.force_permanent_on_battlefield(0, "Hakoda, Selfless Commander");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(sees_library_card(&s, 0, ally));
    choose(
        &mut s,
        |a| matches!(a, Action::CastSpell { object, .. } if *object == ally),
    );
    assert_ne!(
        s.action_space().kind,
        ActionSpaceKind::Priority,
        "payment is open"
    );
    assert!(
        !sees_library_card(&s, 0, next),
        "the new top card stays hidden while the cast is in progress"
    );
    spend_named(&mut s, |label| label.contains("{G}"));
    spend_named(&mut s, |label| label.contains("{G}"));
    settle(&mut s);
    assert_eq!(zone_of(&s, ally), Some(ZoneType::Battlefield));
    assert!(
        sees_library_card(&s, 0, next),
        "visible once the cast is done"
    );
}

#[test]
fn hakoda_sacrifices_to_fortify_your_creatures() {
    let mut s = five_color_unfunded_setup(&["Hakoda, Selfless Commander", "Gray Ogre"]);
    let hakoda = s.force_permanent_on_battlefield(0, "Hakoda, Selfless Commander");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    activate(&mut s, hakoda, 0);
    settle(&mut s);
    assert!(s.game().state.permanents[hakoda].is_none());
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 7));
    assert!(observed_keywords(&s, ogre).has(Keyword::Indestructible));
    assert_eq!(s.game().characteristics(theirs).pt(), (2, 2));
    assert!(!observed_keywords(&s, theirs).has(Keyword::Indestructible));

    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
    assert!(!observed_keywords(&s, ogre).has(Keyword::Indestructible));
}

fn observed_ability(s: &mut Scenario, id: PermanentId, index: usize) -> bool {
    s.game_mut().scenario_refresh_priority().unwrap();
    let object = s.game().state.permanents[id].as_ref().unwrap().id.0 as i32;
    Observation::for_player(s.game(), PlayerId(0))
        .action_space
        .actions
        .iter()
        .any(|action| action.ability_index == Some(index) && action.focus == [object])
}

#[test]
fn trusty_boomerang_grants_its_creature_a_tap_ability_that_returns_it() {
    let mut s = five_color_unfunded_setup(&["Trusty Boomerang", "Gray Ogre"]);
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let first = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let second = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, first);
    let boomerang = s.force_permanent_on_battlefield(0, "Trusty Boomerang");
    let object = card_of(&s, boomerang);
    s.set_player_mana_pool(0, "1");
    assert!(!observed_ability(&mut s, first, 0), "unequipped");

    equip(&mut s, boomerang, first);
    s.set_player_mana_pool(0, "1");
    equip(&mut s, boomerang, second);
    s.set_player_mana_pool(0, "1");
    assert!(
        !observed_ability(&mut s, first, 0),
        "left with the Equipment"
    );
    assert!(
        !observed_ability(&mut s, second, 0),
        "{{T}} needs a creature without summoning sickness"
    );

    s.set_player_mana_pool(0, "1");
    equip(&mut s, boomerang, first);
    s.set_player_mana_pool(0, "1");
    assert!(observed_ability(&mut s, first, 0));
    activate(&mut s, first, 0);
    assert!(s.choose_target(Target::Permanent(theirs)));
    settle(&mut s);
    assert!(tapped(&s, first) && tapped(&s, theirs));
    assert_eq!(zone_of(&s, object), Some(ZoneType::Hand));
    assert!(!offers_ability(&mut s, first, 0));
}

#[test]
fn trusty_boomerang_that_left_the_battlefield_does_not_return() {
    let mut s = five_color_unfunded_setup(&["Trusty Boomerang", "Gray Ogre"]);
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let boomerang = s.force_permanent_on_battlefield(0, "Trusty Boomerang");
    let object = card_of(&s, boomerang);
    s.set_player_mana_pool(0, "1");
    equip(&mut s, boomerang, ogre);

    s.set_player_mana_pool(0, "1");
    activate(&mut s, ogre, 0);
    assert!(s.choose_target(Target::Permanent(theirs)));
    let object = move_card(&mut s, object, ZoneType::Graveyard);
    settle(&mut s);
    assert!(tapped(&s, theirs));
    assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
}

#[test]
fn honest_work_turns_the_creature_into_a_humble_merchant() {
    let mut s = five_color_unfunded_setup(&["Honest Work", "Wind Drake", "Trusty Boomerang"]);
    s.allow_priority_floats();
    let drake = s.force_permanent_on_battlefield(1, "Wind Drake");
    let boomerang = s.force_permanent_on_battlefield(1, "Trusty Boomerang");
    let attached = s.game().permanent_object(drake);
    let game = s.game_mut();
    game.state.permanents[boomerang]
        .as_mut()
        .unwrap()
        .attached_to = attached.map(managym::state::game_object::AttachmentTarget::Permanent);
    let permanent = game.state.permanents[drake].as_mut().unwrap();
    permanent.change_counters(CounterKind::PlusOnePlusOne, 2);
    permanent.change_counters(CounterKind::Stun, 1);
    assert_eq!(s.game().characteristics(drake).pt(), (4, 4));
    assert!(observed_keywords(&s, drake).has(Keyword::Flying));
    assert_eq!(observed(&s, drake).counters.get("stun"), Some(&1));
    assert_eq!(observed(&s, drake).name, None, "the printed name applies");

    let work = enchant(&mut s, "Honest Work", "U", drake);
    assert!(tapped(&s, drake), "the entry trigger taps it");
    for kind in CounterKind::ALL {
        assert_eq!(counters_of(&s, drake, kind), 0, "{kind:?} removed");
    }
    assert_eq!(s.game().characteristics(drake).pt(), (1, 1));
    assert!(!observed_keywords(&s, drake).has(Keyword::Flying));
    assert_eq!(s.game().characteristics(drake).name, "Humble Merchant");
    assert!(s.game().characteristics(drake).has_subtype("Citizen"));
    assert!(!s.game().characteristics(drake).has_subtype("Drake"));
    let seen = observed(&s, drake);
    assert_eq!(seen.counters.get("stun"), None);
    assert_eq!(seen.name.as_deref(), Some("Humble Merchant"));
    assert_eq!(seen.creature_types, Some(vec!["Citizen".into()]));
    assert_eq!(observed(&s, work).attached_to, Some(seen.id));

    s.advance_to_active_step(1, StepKind::Main);
    clear_summoning_sickness(&mut s, drake);
    assert!(
        !tapped(&s, drake),
        "no stun counter remains to replace the untap"
    );
    s.set_player_mana_pool(1, "1");
    assert!(
        offers_ability(&mut s, drake, 0),
        "the merchant's mana ability"
    );
    assert!(
        !offers_ability(&mut s, drake, 1),
        "the Boomerang's grant is lost"
    );
    s.set_player_mana_pool(1, "");
    activate(&mut s, drake, 0);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { .. }));
    assert_eq!(s.game().state.players[1].mana_pool, Mana::parse("C"));
    assert!(tapped(&s, drake));
}

#[test]
fn honest_work_replaces_a_printed_mana_ability_until_it_leaves() {
    let mut s = five_color_unfunded_setup(&["Honest Work", "Llanowar Elves"]);
    let elves = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    clear_summoning_sickness(&mut s, elves);
    let green = |s: &mut Scenario| s.game().producible_mana(PlayerId(1));
    assert_eq!(green(&mut s), Mana::parse("G"));

    let aura = enchant(&mut s, "Honest Work", "U", elves);
    s.game_mut().state.permanents[elves]
        .as_mut()
        .unwrap()
        .tapped = false;
    assert_eq!(green(&mut s), Mana::default(), "no fixed {{G}} remains");
    assert!(!s.game().characteristics(elves).has_subtype("Elf"));

    let aura = card_of(&s, aura);
    move_card(&mut s, aura, ZoneType::Graveyard);
    assert_eq!(green(&mut s), Mana::parse("G"));
    assert_eq!(s.game().characteristics(elves).name, "Llanowar Elves");
    assert!(s.game().characteristics(elves).has_subtype("Elf"));
}

fn set_sick(s: &mut Scenario, id: PermanentId, sick: bool) {
    let permanent = s.game_mut().state.permanents[id].as_mut().unwrap();
    permanent.tapped = false;
    permanent.without_continuous_control = sick;
}

#[test]
fn honest_work_takes_haste_from_a_summoning_sick_merchant() {
    let mut s = five_color_unfunded_setup(&["Honest Work", "Raging Goblin"]);
    s.allow_priority_floats();
    let goblin = s.force_permanent_on_battlefield(1, "Raging Goblin");
    enchant(&mut s, "Honest Work", "U", goblin);
    s.advance_to_active_step(1, StepKind::Main);

    set_sick(&mut s, goblin, true);
    assert!(!offers_ability(&mut s, goblin, 0), "no haste remains");
    set_sick(&mut s, goblin, false);
    assert!(offers_ability(&mut s, goblin, 0));
}

/// CR 613.7: Honest Work's characteristics apply at the Aura's timestamp, so
/// a grant from before it entered is lost and later records still apply.
#[test]
fn honest_work_applies_at_its_timestamp_and_later_records_still_apply() {
    let mut s = five_color_unfunded_setup(&["Honest Work", "Raging Goblin"]);
    let ogre = s.force_permanent_on_battlefield(1, "Raging Goblin");
    assert!(keywords(&s, ogre).has(Keyword::Haste));
    let lifelink = Modification::AddKeywords(Keywords::of(&[Keyword::Lifelink]));
    until_end_of_turn(&mut s, ogre, lifelink);
    enchant(&mut s, "Honest Work", "U", ogre);
    assert!(s.game().characteristics(ogre).abilities_lost);
    assert!(!keywords(&s, ogre).has(Keyword::Haste));
    assert!(
        !keywords(&s, ogre).has(Keyword::Lifelink),
        "an earlier grant is lost"
    );
    assert_eq!(s.game().characteristics(ogre).pt(), (1, 1));

    until_end_of_turn(
        &mut s,
        ogre,
        Modification::ModifyPt {
            power: 2,
            toughness: 0,
        },
    );
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
    );
    assert_eq!(
        s.game().characteristics(ogre).pt(),
        (3, 1),
        "a later pump applies"
    );
    assert!(
        keywords(&s, ogre).has(Keyword::Flying),
        "a later grant applies"
    );
    assert!(!keywords(&s, ogre).has(Keyword::Lifelink));
    assert_eq!(s.game().characteristics(ogre).name, "Humble Merchant");
}

#[test]
fn a_static_haste_grant_lets_a_creature_tap_the_turn_it_enters() {
    let mut s = five_color_unfunded_setup(&["Badgermole", "Llanowar Elves"]);
    let badgermole = s.force_permanent_on_battlefield(0, "Badgermole");
    let object = card_of(&s, badgermole);
    let statics = &mut s.game_mut().state[object].statics;
    let Some(StaticAbility::KeywordGrant(grant)) = statics
        .iter_mut()
        .find(|ability| matches!(ability, StaticAbility::KeywordGrant(_)))
    else {
        panic!("Badgermole grants keywords");
    };
    grant.keywords = Keywords::of(&[Keyword::Haste]);
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let mana = |s: &mut Scenario| s.game().producible_mana(PlayerId(0));
    assert_eq!(mana(&mut s), Mana::default(), "sick without the grant");

    add_counters(&mut s, elves, CounterKind::PlusOnePlusOne, 1);
    assert_eq!(mana(&mut s), Mana::parse("G"));
}

fn unblockable(s: &Scenario, id: PermanentId) -> bool {
    s.game().cant_be_blocked(id)
}

fn offers_target(s: &Scenario, id: PermanentId) -> bool {
    has_action(
        s,
        |a| matches!(a, Action::ChooseTarget { target, .. } if *target == Target::Permanent(id)),
    )
}

#[test]
fn secret_tunnel_makes_two_creatures_sharing_a_type_unblockable() {
    let mut s = five_color_unfunded_setup(&[
        "Secret Tunnel",
        "Deserter's Disciple",
        "Iroh, Tea Master",
        "The Unagi of Kyoshi Island",
    ]);
    let tunnel = s.force_permanent_on_battlefield(0, "Secret Tunnel");
    let iroh = s.force_permanent_on_battlefield(0, "Iroh, Tea Master");
    let unagi = s.force_permanent_on_battlefield(0, "The Unagi of Kyoshi Island");
    for id in [iroh, unagi] {
        until_end_of_turn(&mut s, id, Modification::AddTypes(vec![CardType::Artifact]));
    }
    assert_eq!(s.game().producible_mana(PlayerId(0)), Mana::parse("C"));
    s.set_player_mana_pool(0, "4");
    assert!(
        !offers_ability(&mut s, tunnel, 0),
        "artifact and legendary are not creature types"
    );

    let disciple = s.force_permanent_on_battlefield(0, "Deserter's Disciple");
    assert!(offers_ability(&mut s, tunnel, 0));
    activate(&mut s, tunnel, 0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(offers_target(&s, iroh) && offers_target(&s, disciple));
    assert!(!offers_target(&s, unagi), "the Serpent has no partner");
    assert!(s.choose_target(Target::Permanent(iroh)));
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(offers_target(&s, disciple) && !offers_target(&s, iroh));
    assert!(!has_action(&s, |a| matches!(a, Action::Decline { .. })));
    assert!(s.choose_target(Target::Permanent(disciple)));
    settle(&mut s);

    assert!(tapped(&s, tunnel));
    assert!(unblockable(&s, iroh) && unblockable(&s, disciple));
    assert!(!unblockable(&s, unagi));
}

#[test]
fn secret_tunnel_survivor_shares_with_the_departed_target() {
    for shared_on_departure in [false, true] {
        let mut s = five_color_unfunded_setup(&[
            "Secret Tunnel",
            "Deserter's Disciple",
            "Earth Kingdom Soldier",
        ]);
        let tunnel = s.force_permanent_on_battlefield(0, "Secret Tunnel");
        let soldier = s.force_permanent_on_battlefield(0, "Earth Kingdom Soldier");
        let disciple = s.force_permanent_on_battlefield(0, "Deserter's Disciple");
        s.set_player_mana_pool(0, "4");
        activate(&mut s, tunnel, 0);
        assert!(s.choose_target(Target::Permanent(soldier)));
        assert!(s.choose_target(Target::Permanent(disciple)));
        assert_eq!(s.game().state.stack_objects.len(), 1);

        if !shared_on_departure {
            until_end_of_turn(
                &mut s,
                disciple,
                Modification::SetCreatureTypes(vec!["Lemur".into()]),
            );
        }
        let object = card_of(&s, disciple);
        move_card(&mut s, object, ZoneType::Graveyard);
        settle(&mut s);
        assert_eq!(unblockable(&s, soldier), shared_on_departure);
    }
}

#[test]
fn secret_tunnel_cannot_be_blocked_once_animated() {
    let mut s = five_color_unfunded_setup(&["Secret Tunnel", "Gray Ogre"]);
    let tunnel = s.force_permanent_on_battlefield(0, "Secret Tunnel");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    animate(&mut s, tunnel);
    s.game_mut().state.permanents[tunnel]
        .as_mut()
        .unwrap()
        .without_continuous_control = false;
    add_counters(&mut s, tunnel, CounterKind::PlusOnePlusOne, 2);

    declare_attackers(&mut s, &[tunnel]);
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::DeclareBlocker,
        "blockers".into(),
    );
    assert!(!may_block(&s, tunnel));
}

/// The possible-world space counts an opponent's foretold card among the
/// unseen cards: worlds fix only the hand, each weighted by the ways to fill
/// the face-down slot with a Sozin's Comet the hand leaves. Which copy was
/// foretold changes neither the space nor its weights, and materialized
/// branches refill the slot rather than keeping the real card.
#[test]
fn possible_worlds_resample_an_opponents_foretold_card() {
    let foretell_one = |first: bool| {
        let mut s = five_color_setup(&["Sozin's Comet"]);
        let a = library_card(&s, 0, "Sozin's Comet");
        let a = move_card(&mut s, a, ZoneType::Hand);
        let b = library_card(&s, 0, "Sozin's Comet");
        let b = move_card(&mut s, b, ZoneType::Hand);
        let foretold = if first { a } else { b };
        assert!(foretell_offered(&mut s, foretold));
        let idx = s
            .action_space()
            .actions
            .iter()
            .position(|a| matches!(a, Action::Foretell { object, .. } if *object == foretold))
            .or_else(|| {
                s.game().action_aliases().iter().find_map(|&(idx, alias)| {
                    (alias == foretold
                        && matches!(
                            s.action_space().actions.get(idx),
                            Some(Action::Foretell { .. })
                        ))
                    .then_some(idx)
                })
            })
            .unwrap();
        let actual = match s.action_space().actions[idx] {
            Action::Foretell { object, .. } => object,
            _ => foretold,
        };
        s.step_action(idx);
        spend_colorless(&mut s);
        (s, actual)
    };
    let (s, comet) = foretell_one(true);
    let (twin, _) = foretell_one(false);
    let viewer = PlayerId(1);
    let space = PossibleWorldSpace::for_viewer(s.game(), viewer);
    assert_eq!(
        space.projection(),
        PossibleWorldSpace::for_viewer(twin.game(), viewer).projection()
    );

    // 80 basics and 4 comets are unseen; one card is in hand, one comet is
    // foretold: 4 ways to fill the slot, then 83 hands.
    let projection = space.projection();
    assert_eq!(projection.foretold, 1);
    assert_eq!(space.pool()["Sozin's Comet"], 4);
    assert_eq!(space.total_weight(), 4 * 83);
    let with_comet = space
        .worlds()
        .iter()
        .find(|world| world.hand.get("Sozin's Comet") == Some(&1))
        .expect("a world holds a comet");
    assert_eq!(with_comet.weight, 4 * 3);

    let observation = viewer_observation(s.game(), viewer);
    let mut resampled = false;
    for seed in 0..32 {
        let branch = space.materialize(s.game(), with_comet, seed).unwrap();
        assert_eq!(viewer_observation(&branch, viewer), observation);
        let exiled = branch
            .state
            .zones
            .zone_objects(ZoneType::Exile, PlayerId(0))
            .to_vec();
        assert_eq!(exiled.len(), 1);
        let foretold = exiled[0];
        assert_eq!(branch.state[foretold].name, "Sozin's Comet");
        let grant = &branch.state.cast_permissions.grants[0];
        assert_eq!(Some(grant.object), branch.state.live(foretold));
        resampled |= foretold != comet;
    }
    assert!(resampled);
}

/// Sparring Dummy cannot attack. Its {T} mills one card: a milled land may go
/// to hand, and a milled Lesson gains 2 life.
#[test]
fn sparring_dummy_mills_a_land_to_hand_or_a_lesson_for_two_life() {
    let mut s = five_color_setup(&["Sparring Dummy", "Earthbending Lesson", "Gray Ogre"]);
    let dummy = s.force_permanent_on_battlefield(0, "Sparring Dummy");
    clear_summoning_sickness(&mut s, dummy);
    let object = s.game().state.permanents[dummy].as_ref().unwrap().object;
    assert!(s.game().state[object].keywords.has(Keyword::Defender));

    let forest = library_card(&s, 0, "Forest");
    put_on_top(&mut s, forest);
    activate(&mut s, dummy, 0);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let forest = now(&s, forest);
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == forest),
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, forest), Some(ZoneType::Hand));
    s.assert_life(0, 20);

    for (name, life) in [("Earthbending Lesson", 22), ("Gray Ogre", 22)] {
        s.game_mut().state.permanents[dummy]
            .as_mut()
            .unwrap()
            .tapped = false;
        let milled = library_card(&s, 0, name);
        put_on_top(&mut s, milled);
        activate(&mut s, dummy, 0);
        settle(&mut s);
        assert_eq!(zone_of(&s, milled), Some(ZoneType::Graveyard));
        s.assert_life(0, life);
    }
}

/// The optional waterbend {6} is offered only when payable and may be paid by
/// tapping creatures; paid, the spell reshuffles the graveyard, draws seven
/// and lifts the maximum hand size. Either way it exiles itself.
#[test]
fn spirit_water_revival_waterbends_its_additional_cost() {
    let mut s = five_color_setup(&["Spirit Water Revival", "Gray Ogre", "Craw Wurm"]);
    let ogres: Vec<PermanentId> = ["Gray Ogre", "Craw Wurm"]
        .into_iter()
        .flat_map(|name| [name; 3])
        .map(|name| s.force_permanent_on_battlefield(0, name))
        .collect();
    let binned = library_card(&s, 0, "Gray Ogre");
    let binned = move_card(&mut s, binned, ZoneType::Graveyard);

    // Unkicked: with {1}{U}{U} and no untapped helpers, no choice is offered.
    for ogre in &ogres {
        s.game_mut().state.permanents[*ogre]
            .as_mut()
            .unwrap()
            .tapped = true;
    }
    s.set_player_mana_pool(0, "1UU");
    let hand = s.zone_size(0, ZoneType::Hand);
    let first = cast(&mut s, "Spirit Water Revival");
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 2);
    assert_eq!(zone_of(&s, first), Some(ZoneType::Exile));
    assert!(!s.game().has_no_maximum_hand_size_effect(PlayerId(0)));

    // Kicked: five creatures and {1} more mana pay the {6}.
    for ogre in &ogres[..5] {
        clear_summoning_sickness(&mut s, *ogre);
        s.game_mut().state.permanents[*ogre]
            .as_mut()
            .unwrap()
            .tapped = false;
    }
    s.set_player_mana_pool(0, "2UU");
    let second = cast(&mut s, "Spirit Water Revival");
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Waterbend);
    for ogre in &ogres[..5] {
        choose(
            &mut s,
            |a| matches!(a, Action::WaterbendTap { permanent, .. } if permanent == ogre),
        );
    }
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    let hand = s.zone_size(0, ZoneType::Hand);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 7);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 0);
    assert_ne!(zone_of(&s, binned), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, second), Some(ZoneType::Exile));
    assert!(s.game().has_no_maximum_hand_size_effect(PlayerId(0)));
}

// Release notes: tla/waterbend #3 (CR 701.67b)
#[test]
fn spirit_water_revival_reduces_both_ordinary_mana_and_waterbend() {
    let mut s =
        five_color_unfunded_setup(&["Spirit Water Revival", "Archmage of Runes", "Gray Ogre"]);
    s.game_mut().skip_trivial = true;
    for _ in 0..2 {
        let reducer = s.force_permanent_on_battlefield(0, "Archmage of Runes");
        s.game_mut().state.permanents[reducer]
            .as_mut()
            .unwrap()
            .tapped = true;
    }
    let helper = s.force_permanent_on_battlefield(0, "Gray Ogre");
    force_lands(&mut s, 0, "Island", 6);
    let lands = s.battlefield_permanents_named(0, "Island");
    let before = s.zone_size(0, ZoneType::Hand);
    cast(&mut s, "Spirit Water Revival");
    choose(&mut s, |action| matches!(action, Action::PayCost { .. }));
    if s.action_space().kind == ActionSpaceKind::Waterbend {
        assert!(s.choose_waterbend_tap(helper));
    }
    if s.action_space().kind == ActionSpaceKind::Waterbend {
        choose(&mut s, |action| matches!(action, Action::PayCost { .. }));
    }
    settle(&mut s);
    assert!(tapped(&s, helper));
    assert!(lands.into_iter().all(|land| tapped(&s, land)));
    // Seven from the waterbent spell and one from each Archmage.
    s.assert_zone_size(0, ZoneType::Hand, before + 9);
}

// Release notes: tla/waterbend #1–2 (CR 701.67a–b)
#[test]
fn cr_701_67b_spirit_water_revival_taps_only_for_waterbend() {
    let mut s = five_color_unfunded_setup(&["Spirit Water Revival", "Gray Ogre", "Sol Ring"]);
    let helpers: Vec<_> = ["Gray Ogre", "Sol Ring"]
        .into_iter()
        .flat_map(|name| [name; 3])
        .map(|name| s.force_permanent_on_battlefield(0, name))
        .collect();
    for &helper in &helpers {
        // Disable mana production so each Sol Ring only contributes its tap.
        if s.game().characteristics(helper).types.is_artifact() {
            until_end_of_turn(&mut s, helper, Modification::LoseAllAbilities);
        }
    }
    let spell = move_to_hand(&mut s, "Spirit Water Revival");
    s.set_player_mana_pool(0, "UU");
    assert!(
        !castable(&mut s, spell),
        "creatures or artifacts cannot pay the printed generic mana"
    );
    s.set_player_mana_pool(0, "1UU");
    cast_card(&mut s, spell);
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    for &helper in &helpers {
        assert!(s.choose_waterbend_tap(helper));
    }
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    let spent = &top_spell(&s).spent;
    assert_eq!(spent.total(), 3);
    assert_eq!(spent.contributed(How::Tapped, Toward::Waterbend).count(), 6);
    assert!(helpers.into_iter().all(|id| tapped(&s, id)));
    settle(&mut s);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Exile));
}

#[test]
fn crashing_wave_waterbends_x_taps_up_to_x_and_distributes_three_stun_counters() {
    use managym::state::stack_object::StackObject;
    let mut s = five_color_unfunded_setup(&["Crashing Wave", "Gray Ogre"]);
    let helpers: Vec<PermanentId> = (0..2)
        .map(|_| s.force_permanent_on_battlefield(0, "Gray Ogre"))
        .collect();
    let ours = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let [first, second, tapped_already, untouched] =
        [(); 4].map(|_| s.force_permanent_on_battlefield(1, "Gray Ogre"));
    for id in helpers.iter().chain([&ours]) {
        clear_summoning_sickness(&mut s, *id);
    }
    s.game_mut().state.permanents[tapped_already]
        .as_mut()
        .unwrap()
        .tapped = true;
    s.game_mut().state.permanents[ours].as_mut().unwrap().tapped = true;

    // {U}{U} plus two helpers: X may be 0, 1 or 2.
    s.set_player_mana_pool(0, "UU");
    let wave = cast(&mut s, "Crashing Wave");
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    let offered: Vec<usize> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::ChooseMode { mode, .. } => Some(*mode),
            _ => None,
        })
        .collect();
    assert_eq!(offered, vec![0, 1, 2]);
    assert_eq!(
        s.game().state[wave].mana_cost.as_ref().unwrap().mana_value,
        2
    );
    choose_mode(&mut s, 2);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(first)));
    assert!(s.choose_target(Target::Permanent(second)));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Waterbend);
    for helper in &helpers {
        choose(
            &mut s,
            |a| matches!(a, Action::WaterbendTap { permanent, .. } if permanent == helper),
        );
    }
    let Some(StackObject::Spell(spell)) = s.game().state.stack_objects.last() else {
        panic!("Crashing Wave is not on the stack");
    };
    assert_eq!(spell.x, 2);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);

    resolve_top(&mut s);
    assert!(tapped(&s, first) && tapped(&s, second));
    assert!(!tapped(&s, untouched));
    let recipients = offered_cards(&s);
    assert_eq!(recipients.len(), 3);
    for id in [first, second, tapped_already] {
        assert!(recipients.contains(&card_of(&s, id)));
    }
    for id in [ours, untouched] {
        assert!(
            !recipients.contains(&card_of(&s, id)),
            "only tapped opposing creatures"
        );
    }
    for id in [first, first, tapped_already] {
        let pick = card_of(&s, id);
        choose(
            &mut s,
            |a| matches!(a, Action::SelectCard { object, .. } if *object == pick),
        );
    }
    settle(&mut s);
    assert_eq!(counters_of(&s, first, CounterKind::Stun), 2);
    assert_eq!(counters_of(&s, second, CounterKind::Stun), 0);
    assert_eq!(counters_of(&s, tapped_already, CounterKind::Stun), 1);
    assert_eq!(zone_of(&s, wave), Some(ZoneType::Graveyard));
}

#[test]
fn crashing_wave_with_no_legal_targets_does_not_place_stun_counters() {
    let mut s = five_color_unfunded_setup(&["Crashing Wave", "Gray Ogre"]);
    let target = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let already_tapped = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut().state.permanents[already_tapped]
        .as_mut()
        .unwrap()
        .tapped = true;
    s.set_player_mana_pool(0, "1UU");
    let wave = cast(&mut s, "Crashing Wave");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(target)));
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    let target_card = card_of(&s, target);
    move_card(&mut s, target_card, ZoneType::Graveyard);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(zone_of(&s, wave), Some(ZoneType::Graveyard));
    assert_eq!(counters_of(&s, already_tapped, CounterKind::Stun), 0);
}

#[test]
fn crashing_wave_for_zero_targets_nothing_and_places_no_counters() {
    let mut s = five_color_unfunded_setup(&["Crashing Wave", "Gray Ogre"]);
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "UU");
    cast(&mut s, "Crashing Wave");
    choose_mode(&mut s, 0);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    settle(&mut s);
    assert!(!tapped(&s, theirs));
    assert_eq!(counters_of(&s, theirs, CounterKind::Stun), 0);
}

/// "Attacks alone" fires only when exactly one creature is declared; X counts
/// creatures you control on resolution.
#[test]
fn team_avatar_locks_in_its_attack_bonus_on_resolution() {
    let mut s = five_color_unfunded_setup(&["Team Avatar", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Team Avatar");
    let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, attacker);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, attacker);
    assert!(matches!(
        s.game().state.stack_objects.last(),
        Some(StackObject::TriggeredAbility(_))
    ));
    let helper = s.force_permanent_on_battlefield(0, "Gray Ogre");
    resolve_top(&mut s);
    assert_eq!(s.game().characteristics(attacker).pt(), (4, 4));
    let helper = card_of(&s, helper);
    move_card(&mut s, helper, ZoneType::Graveyard);
    assert_eq!(s.game().characteristics(attacker).pt(), (4, 4));
}

#[test]
fn team_avatar_buffs_a_creature_attacking_alone() {
    for attackers in [1, 2] {
        let mut s = five_color_setup(&["Team Avatar", "Gray Ogre"]);
        s.force_permanent_on_battlefield(0, "Team Avatar");
        let first = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let second = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let third = s.force_permanent_on_battlefield(0, "Gray Ogre");
        for id in [first, second, third] {
            clear_summoning_sickness(&mut s, id);
        }
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        for declared in 0..3 {
            choose(
                &mut s,
                |a| matches!(a, Action::DeclareAttacker { attack, .. } if attack.is_some() == (declared < attackers)),
            );
        }
        pass_until(&mut s, ActionSpaceKind::Priority);
        while !s.game().state.stack_objects.is_empty() {
            s.pass_priority();
        }
        // Alone, the attacker gets +3/+3 (three creatures); otherwise no
        // creature changes.
        let buffed: Vec<_> = [first, second, third]
            .into_iter()
            .map(|id| s.game().characteristics(id).pt())
            .collect();
        let expected = usize::from(attackers == 1);
        assert_eq!(
            buffed.iter().filter(|pt| **pt == (5, 5)).count(),
            expected,
            "{attackers} attacking: {buffed:?}"
        );
        assert_eq!(
            buffed.iter().filter(|pt| **pt == (2, 2)).count(),
            3 - expected
        );
    }
}

/// From hand only: {2}{W} and discarding Team Avatar pay for damage equal to
/// the creatures you control, to a target creature.
#[test]
fn team_avatar_discards_from_hand_to_deal_damage_per_creature() {
    let mut s = five_color_setup(&["Team Avatar", "Gray Ogre", "Craw Wurm"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let avatar = move_from_library(&mut s, 0, "Team Avatar", ZoneType::Hand);
    s.set_player_mana_pool(0, "2");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate_card(&s, avatar));
    s.set_player_mana_pool(0, "2W");
    activate_card(&mut s, avatar, 0);
    let targets = offered_targets(&s);
    assert!(targets.contains(&Target::Permanent(wurm)));
    assert!(!targets.contains(&Target::Player(PlayerId(1))));
    assert!(s.choose_target(Target::Permanent(wurm)));
    assert_eq!(zone_of(&s, avatar), Some(ZoneType::Graveyard));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    // A third creature arriving before resolution counts.
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    settle(&mut s);
    assert_eq!(s.game().state.permanents[wurm].as_ref().unwrap().damage, 3);

    // From the battlefield or graveyard the ability does not function.
    let enchantment = s.force_permanent_on_battlefield(0, "Team Avatar");
    s.set_player_mana_pool(0, "2W");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, enchantment));
    assert!(!can_activate_card(&s, avatar));
}

/// X is announced while casting: offers run from 0 to the most the caster can
/// pay, the stack object keeps it, and the spell makes X Allies before every
/// creature you control gets a counter.
#[test]
fn united_front_announces_x_and_counts_it_on_resolution() {
    use managym::state::stack_object::StackObject;
    let mut s = five_color_setup(&["United Front", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let opposing = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "3WW");
    cast(&mut s, "United Front");
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    let offered: Vec<usize> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::ChooseMode { mode, .. } => Some(*mode),
            _ => None,
        })
        .collect();
    assert_eq!(offered, vec![0, 1, 2, 3]);
    choose_mode(&mut s, 3);
    let Some(StackObject::Spell(spell)) = s.game().state.stack_objects.last() else {
        panic!("United Front is not on the stack");
    };
    assert_eq!(spell.x, 3);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    settle(&mut s);
    let allies = s.battlefield_permanents_named(0, "Ally Token");
    assert_eq!(allies.len(), 3);
    for ally in allies {
        assert_eq!(counters(&s, ally), 1);
    }
    assert_eq!(counters(&s, ogre), 1);
    assert_eq!(counters(&s, opposing), 0);
}

#[test]
fn ally_entry_context_buffs_the_entering_ally_and_haru_earthbends() {
    let mut s = five_color_setup(&[
        "Wartime Protestors",
        "Haru, Hidden Talent",
        "Pretending Poxbearers",
    ]);
    s.force_permanent_on_battlefield(0, "Wartime Protestors");
    s.force_permanent_on_battlefield(0, "Haru, Hidden Talent");
    let land = s.force_permanent_on_battlefield(0, "Forest");
    cast(&mut s, "Pretending Poxbearers");
    spend_named(&mut s, |label| label.starts_with("Spend {W}"));
    spend_colorless(&mut s);
    assert_eq!(top_spell(&s).spent.amounts(), [1, 0, 0, 0, 0, 1]);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(land)));
    settle(&mut s);
    let ally = permanent_named(&s, "Pretending Poxbearers");
    assert_eq!(counters(&s, ally), 1);
    assert_eq!(counters(&s, land), 1);
    let view = Observation::for_player(s.game(), PlayerId(0));
    assert!(view
        .agent_permanents
        .iter()
        .find(|p| p.id == s.game().state.permanents[ally].as_ref().unwrap().id.0 as i32)
        .unwrap()
        .keywords
        .has(Keyword::Haste));
}

#[test]
fn herbalist_restriction_survives_color_selection_and_cannot_pay_abilities() {
    let mut s = five_color_setup(&[
        "Hermitic Herbalist",
        "Firebending Lesson",
        "Lightning Strike",
        "Prophetic Prism",
    ]);
    s.allow_priority_floats();
    enter_and_settle(&mut s, "Hermitic Herbalist");
    enter_and_settle(&mut s, "Prophetic Prism");
    ready(&mut s, "Hermitic Herbalist");
    s.set_player_mana_pool(0, "0");
    activate_named(&mut s, "Hermitic Herbalist", 1);
    assert_choice_contract(&s);
    // The two-color choice is unordered; red/red is one distinct output.
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 12, .. }));
    assert_eq!(
        s.game().state.players[0]
            .mana_pool
            .restricted_of(&ManaRestriction::spell(["Lesson"])),
        [0, 0, 0, 2, 0, 0]
    );
    let lesson = library_card(&s, 0, "Firebending Lesson");
    let strike = library_card(&s, 0, "Lightning Strike");
    let lesson = move_card(&mut s, lesson, ZoneType::Hand);
    let strike = move_card(&mut s, strike, ZoneType::Hand);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, lesson));
    assert!(!can_cast(&s, strike));
    let prism = permanent_named(&s, "Prophetic Prism");
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == prism)));
}

#[test]
fn a_committed_nonlesson_cost_excludes_herbalists_restricted_activation() {
    let mut s = five_color_setup(&["Hermitic Herbalist", "Lightning Strike"]);
    enter_and_settle(&mut s, "Hermitic Herbalist");
    ready(&mut s, "Hermitic Herbalist");
    s.set_player_mana_pool(0, "R");
    // The player may float during this payment, but only a mode that
    // leaves the Strike payable can be activated.
    s.allow_priority_floats();
    cast(&mut s, "Lightning Strike");
    choose(&mut s, |a| {
        matches!(
            a,
            Action::ChooseTarget {
                target: managym::state::game_object::Target::Player(PlayerId(1)),
                ..
            }
        )
    });
    let herbalist = permanent_named(&s, "Hermitic Herbalist");
    assert!(!s.action_space().actions.iter().any(|a| matches!(a, Action::ActivateAbility { permanent, ability_index: 1, .. } if *permanent == herbalist)));
    assert_choice_contract(&s);
    activate_named(&mut s, "Hermitic Herbalist", 0);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
    settle(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
}

#[test]
fn iguana_and_boar_trigger_only_on_own_noncreature_casts() {
    let mut s = five_color_setup(&[
        "Iguana Parrot",
        "Boar-q-pine",
        "Gray Ogre",
        "Abandon Attachments",
    ]);
    let parrot = s.force_permanent_on_battlefield(0, "Iguana Parrot");
    let boar = s.force_permanent_on_battlefield(0, "Boar-q-pine");
    let opponent = s.force_permanent_on_battlefield(1, "Boar-q-pine");
    cast(&mut s, "Gray Ogre");
    settle(&mut s);
    assert_eq!(counters(&s, boar), 0);
    assert_eq!(s.game().characteristics(parrot).power, 2);
    cast(&mut s, "Abandon Attachments");
    settle(&mut s);
    assert_eq!(counters(&s, boar), 1);
    assert_eq!(counters(&s, opponent), 0);
    assert_eq!(s.game().characteristics(parrot).pt(), (3, 3));
    let keywords = keywords(&s, parrot);
    assert!(keywords.has(Keyword::Flying) && keywords.has(Keyword::Vigilance));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(parrot).power, 2);
    assert_eq!(s.game().characteristics(boar).power, 3);
}

/// Invasion Reinforcements has flash: castable during the opponent's turn,
/// and its ETB still makes an Ally token.
#[test]
fn invasion_reinforcements_flash_cast_on_opponents_turn() {
    let mut s = Scenario::new(
        deck(&[("Plains", 24), ("Invasion Reinforcements", 16)]),
        deck(&[("Island", 40)]),
        13,
    );
    force_lands(&mut s, 0, "Plains", 2);
    s.force_card_in_hand(0, "Invasion Reinforcements");

    // Opponent's turn, opponent holds priority first; pass to player 0.
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(0)));

    s.assert_action_available(ActionType::PriorityCastSpell);
    cast_and_resolve(&mut s);
    resolve_until_priority(&mut s);

    assert_eq!(
        s.battlefield_permanents_named(0, "Invasion Reinforcements")
            .len(),
        1
    );
    assert_eq!(s.battlefield_permanents_named(0, "Ally Token").len(), 1);
}

#[test]
fn iroh_casts_lessons_for_one_and_exiles_on_resolution_or_bounce() {
    for bounce in [false, true] {
        let mut s = five_color_setup(&["Iroh, Grand Lotus", "Waterbending Lesson"]);
        enter_and_settle(&mut s, "Iroh, Grand Lotus");
        let lesson = library_card(&s, 0, "Waterbending Lesson");
        let lesson = move_card(&mut s, lesson, ZoneType::Graveyard);
        s.set_player_mana_pool(0, "1");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(can_cast(&s, lesson));
        assert_choice_contract(&s);
        choose(
            &mut s,
            |a| matches!(a, Action::CastSpell { object, .. } if *object == lesson),
        );
        assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
        if bounce {
            move_card(&mut s, lesson, ZoneType::Hand);
        } else {
            pass_until(&mut s, ActionSpaceKind::Waterbend);
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
            settle(&mut s);
        }
        assert_eq!(zone_of(&s, lesson), Some(ZoneType::Exile));
    }
}

#[test]
fn iroh_leaves_graveyard_permanents_to_muldrothas_permission() {
    use managym::flow::cast_permission::PlayRoute;

    let permanents = [
        "Gray Ogre",
        "Prophetic Prism",
        "Omniscience",
        "Smaug, the Great Calamity",
    ];
    let mut deck = vec!["Iroh, Grand Lotus", "Muldrotha, the Gravetide"];
    deck.extend(permanents);
    let mut s = five_color_setup(&deck);
    let iroh = s.force_permanent_on_battlefield(0, "Iroh, Grand Lotus");
    let cards = permanents.map(|name| plant_in_graveyard(&mut s, 0, name));
    s.game_mut().scenario_refresh_priority().unwrap();
    for (card, name) in cards.into_iter().zip(permanents) {
        assert!(!can_cast(&s, card), "Iroh offered {name}");
    }

    let ogre = cards[0];
    s.force_permanent_on_battlefield(0, "Muldrotha, the Gravetide");
    s.game_mut().scenario_refresh_priority().unwrap();
    let casts: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .filter(|a| matches!(a, Action::CastSpell {object, ..} if *object == ogre))
        .collect();
    assert!(matches!(
        casts.as_slice(),
        [Action::CastSpell { route: None, .. }]
    ));

    let mut forged = s.game().clone();
    let actions = &mut forged.action_space_mut().unwrap().actions;
    let index = actions.len();
    actions.push(Action::CastSpell {
        player: PlayerId(0),
        object: ogre,
        route: Some(PlayRoute::Static {
            source: s.game().state.permanents[iroh].as_ref().unwrap().object,
            permanent_id: s.game().state.permanents[iroh].as_ref().unwrap().id,
            slot: 1,
            kind: None,
        }),
        profile: SpellProfile::Front,
    });
    let before = witness(&forged);
    assert!(forged.step(index).is_err());
    assert_eq!(witness(&forged), before);

    cast_card(&mut s, ogre);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Battlefield));
}

#[test]
fn iroh_preserves_sorcery_timing_and_nonlesson_printed_cost() {
    let mut s = five_color_setup(&[
        "Iroh, Grand Lotus",
        "Lightning Strike",
        "Waterbending Lesson",
    ]);
    enter_and_settle(&mut s, "Iroh, Grand Lotus");
    let strike = library_card(&s, 0, "Lightning Strike");
    let lesson = library_card(&s, 0, "Waterbending Lesson");
    let strike = move_card(&mut s, strike, ZoneType::Graveyard);
    let lesson = move_card(&mut s, lesson, ZoneType::Graveyard);
    s.set_player_mana_pool(0, "1");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, strike));
    s.set_player_mana_pool(0, "1R");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, strike));
    s.advance_to_active_step(1, managym::flow::turn::StepKind::Main);
    s.game_mut().state.priority.holder = PlayerId(0);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, strike));
    assert!(!can_cast(&s, lesson));
}

#[test]
fn flashback_is_exiled_when_countered_after_iroh_leaves() {
    let mut s = five_color_setup(&["Iroh, Grand Lotus", "Waterbending Lesson", "Counterspell"]);
    let iroh = enter_and_settle(&mut s, "Iroh, Grand Lotus");
    let lesson = library_card(&s, 0, "Waterbending Lesson");
    let lesson = move_card(&mut s, lesson, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(
        &mut s,
        |a| matches!(a, Action::CastSpell { object, .. } if *object == lesson),
    );
    spend_colorless(&mut s);
    move_card(&mut s, iroh, ZoneType::Graveyard);
    let counter = library_card(&s, 1, "Counterspell");
    let counter = move_card(&mut s, counter, ZoneType::Hand);
    s.pass_priority();
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(
        &mut s,
        |a| matches!(a, Action::CastSpell { object, .. } if *object == counter),
    );
    let lesson = now(&s, lesson);
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: managym::state::game_object::Target::StackSpell(id), .. } if *id == lesson),
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, lesson), Some(ZoneType::Exile));
}

#[test]
fn iroh_modes_gate_targets_and_damage_only_opponent_creatures() {
    let mut s = five_color_setup(&[
        "Iroh's Demonstration",
        "Gnarled Professor",
        "Monastery Swiftspear",
    ]);
    let own = s.force_permanent_on_battlefield(0, "Gnarled Professor");
    let other = s.force_permanent_on_battlefield(1, "Gnarled Professor");
    cast(&mut s, "Iroh's Demonstration");
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(s.game().state.permanents[own].as_ref().unwrap().damage, 0);
    assert_eq!(s.game().state.permanents[other].as_ref().unwrap().damage, 1);
    cast(&mut s, "Iroh's Demonstration");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(other)));
    settle(&mut s);
    assert!(s.game().state.permanents[other].is_none());
    let mut empty = five_color_setup(&["Iroh's Demonstration"]);
    cast(&mut empty, "Iroh's Demonstration");
    assert_eq!(empty.action_space().actions.len(), 1);
    assert!(matches!(
        empty.action_space().actions[0],
        Action::ChooseMode { mode: 0, .. }
    ));
}

/// It'll Quench Ya! resolving against player 1's Gray Ogre, stopped at player 1's
/// pay-{2}-or-not decision.
fn quench_setup(seed: u64, p1_mountains: usize) -> Scenario {
    let mut s = Scenario::new(
        deck(&[("Island", 24), ("It'll Quench Ya!", 16)]),
        deck(&[("Mountain", 24), ("Gray Ogre", 16)]),
        seed,
    );
    force_lands(&mut s, 0, "Island", 2);
    force_lands(&mut s, 1, "Mountain", p1_mountains);
    clear_hand(&mut s, 0);
    clear_hand(&mut s, 1);
    s.force_card_in_hand(0, "It'll Quench Ya!");
    s.force_card_in_hand(1, "Gray Ogre");
    s.advance_to_active_step(1, StepKind::Main);
    // P1 casts Gray Ogre, then passes; P0 responds with the counter.
    cast_only(&mut s);
    s.pass_priority(); // P1 passes
    cast_only(&mut s); // P0 casts It'll Quench Ya!
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    let ogre = stack_spell_card(&s, "Gray Ogre");
    assert!(s.choose_target(Target::StackSpell(now(&s, ogre))));
    s.pass_priority();
    s.pass_priority(); // It'll Quench Ya! resolves -> pay-or-not for P1
    s
}

#[test]
fn quench_controller_declines_and_spell_is_countered() {
    let mut s = quench_setup(41, 3);
    let space = s.action_space();
    assert_eq!(space.kind, ActionSpaceKind::PayOrNot);
    assert_eq!(
        space.player,
        Some(PlayerId(1)),
        "the spell's controller decides"
    );
    assert!(s.take_action_by_type(ActionType::DeclineChoice));

    // Gray Ogre countered; both spells in graveyards; stack empty.
    assert_eq!(s.game().state.stack_objects.len(), 0);
    assert_eq!(s.zone_size(1, ZoneType::Graveyard), 1);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 1);
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 0);
}

#[test]
fn quench_controller_pays_and_spell_resolves() {
    let mut s = quench_setup(42, 5);
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    assert!(s.take_action_by_type(ActionType::PayCost));
    // Ogre still on the stack; let it resolve.
    assert_eq!(s.game().state.stack_objects.len(), 1);
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 1);
}

#[test]
fn quench_pay_option_absent_when_controller_cannot_pay() {
    let mut s = quench_setup(43, 3);
    // All three of P1's mountains were tapped casting the Ogre.
    let space = s.action_space();
    assert_eq!(space.kind, ActionSpaceKind::PayOrNot);
    assert_eq!(space.actions.len(), 1);
    assert_eq!(space.actions[0].action_type(), ActionType::DeclineChoice);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 0);
}

/// Jeong Jeong's Deserters puts a +1/+1 counter on target creature; the
/// counter raises toughness for the lethal-damage check (CR 704.5g).
#[test]
fn jeong_jeongs_deserters_targeted_counter_and_lethal_sba() {
    let mut s = Scenario::new(
        deck(&[("Plains", 24), ("Jeong Jeong's Deserters", 16)]),
        deck(&[("Plains", 40)]),
        17,
    );
    force_lands(&mut s, 0, "Plains", 2);
    s.force_card_in_hand(0, "Jeong Jeong's Deserters");
    s.advance_to_active_step(0, StepKind::Main);
    cast_and_resolve(&mut s);

    // The ETB trigger needs a target.
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    s.choose_target_named("Jeong Jeong's Deserters");
    resolve_until_priority(&mut s);

    let deserters = s.battlefield_permanents_named(0, "Jeong Jeong's Deserters")[0];
    assert_eq!(counters(&s, deserters), 1);

    // 1/2 with a +1/+1 counter is 2/3: 2 damage is not lethal...
    s.game_mut().state.permanents[deserters]
        .as_mut()
        .unwrap()
        .damage = 2;
    s.pass_priority();
    assert!(!s
        .battlefield_permanents_named(0, "Jeong Jeong's Deserters")
        .is_empty());

    // ...but 3 damage is.
    s.game_mut().state.permanents[deserters]
        .as_mut()
        .unwrap()
        .damage = 3;
    s.pass_priority();
    assert!(s
        .battlefield_permanents_named(0, "Jeong Jeong's Deserters")
        .is_empty());
    assert_eq!(
        s.game()
            .state
            .zones
            .zone_objects(ZoneType::Graveyard, PlayerId(0))
            .len(),
        1
    );
}

#[test]
fn jet_entry_damage_and_death_choose_up_to_two_distinct_creatures() {
    let mut s = five_color_setup(&[
        "Jet, Freedom Fighter",
        "Gnarled Professor",
        "Lightning Strike",
    ]);
    let own = s.force_permanent_on_battlefield(0, "Gnarled Professor");
    let other = s.force_permanent_on_battlefield(1, "Gnarled Professor");
    cast(&mut s, "Jet, Freedom Fighter");
    for _ in 0..3 {
        spend_named(&mut s, |label| label.starts_with("Spend {W}"));
    }
    spend_colorless(&mut s);
    assert_eq!(top_spell(&s).spent.amounts(), [3, 0, 0, 0, 0, 2]);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(other)));
    assert!(matches!(
        s.game().state.stack_objects.last(),
        Some(StackObject::TriggeredAbility(_))
    ));
    let late = s.force_permanent_on_battlefield(0, "Gnarled Professor");
    settle(&mut s);
    assert_eq!(permanent(&s, other).damage, 3);
    let late_card = card_of(&s, late);
    move_card(&mut s, late_card, ZoneType::Graveyard);
    let jet = permanent_named(&s, "Jet, Freedom Fighter");
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(jet)));
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(own)));
    assert!(!s.action_space().actions.iter().any(|a| matches!(a, Action::ChooseTarget { target: managym::state::target::Target::Permanent(id), .. } if *id == own)));
    assert!(s.choose_target(Target::Permanent(other)));
    settle(&mut s);
    assert_eq!(counters(&s, own), 1);
    assert_eq!(counters(&s, other), 1);
}

/// Player 0's Joo Dee on the battlefield, ready to tap.
fn joo_dee_setup() -> (Scenario, PermanentId) {
    let mut s = five_color_setup(&["Joo Dee, One of Many", "Avatar Destiny", "Trusty Boomerang"]);
    let joo_dee = enter_battlefield(&mut s, "Joo Dee, One of Many");
    clear_summoning_sickness(&mut s, joo_dee);
    s.game_mut().scenario_refresh_priority().unwrap();
    (s, joo_dee)
}

fn joo_dees(s: &Scenario) -> Vec<PermanentId> {
    s.battlefield_permanents_named(0, "Joo Dee, One of Many")
}

#[test]
fn joo_dee_surveils_copies_its_copiable_values_then_sacrifices_a_chosen_creature() {
    let (mut s, joo_dee) = joo_dee_setup();
    let aura = enchant(&mut s, "Avatar Destiny", "2GG", joo_dee);
    let equipment = s.force_permanent_on_battlefield(0, "Trusty Boomerang");
    s.set_player_mana_pool(0, "1");
    equip(&mut s, equipment, joo_dee);
    s.set_player_mana_pool(0, "B");
    set_counters(&mut s, joo_dee, CounterKind::PlusOnePlusOne, 2);
    until_end_of_turn(
        &mut s,
        joo_dee,
        Modification::AddTypes(vec![CardType::Artifact]),
    );
    until_end_of_turn(
        &mut s,
        joo_dee,
        Modification::SetColors([Color::Red].into()),
    );
    until_end_of_turn(
        &mut s,
        joo_dee,
        Modification::ModifyPt {
            power: 3,
            toughness: 0,
        },
    );
    let top = library_top(&s, 0);
    activate(&mut s, joo_dee, 0);
    assert!(tapped(&s, joo_dee));
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(offered_cards(&s), [top]);
    let top_id = s.game().state[top].id.0 as i32;
    let seen = |viewer: usize| {
        let observation = Observation::for_player(s.game(), PlayerId(viewer));
        observation
            .agent_cards
            .iter()
            .chain(&observation.opponent_cards)
            .any(|object| object.id == top_id)
    };
    assert!(seen(0), "the surveilling player sees the card");
    assert!(!seen(1), "the opponent does not");
    assert!(s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::Decline { .. })));
    select_card(&mut s, top);
    assert_eq!(zone_of(&s, top), Some(ZoneType::Graveyard));

    // The copy enters before the sacrifice, and both are offered.
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    let both = joo_dees(&s);
    assert_eq!(both.len(), 2);
    let token = *both.iter().find(|id| **id != joo_dee).unwrap();
    let original = card_of(&s, joo_dee);
    for attachment in [aura, equipment] {
        assert_eq!(permanent(&s, attachment).attached_object(), Some(original));
    }
    let copied = s.game().characteristics(token);
    assert!(!copied.types.is_artifact());
    assert!(!copied.has_subtype("Avatar"));
    assert_eq!(copied.colors, [Color::Black].into());
    assert_eq!(copied.activated_abilities.len(), 1, "no Boomerang ability");
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), 3);
    assert!(offered.contains(&card_of(&s, equipment)));
    let token_card = card_of(&s, token);
    assert!(offered.contains(&original) && offered.contains(&token_card));
    assert!(!has_action(&s, |a| matches!(
        a,
        Action::PassPriority { .. } | Action::Decline { .. }
    )));
    let mut sacrifice_copy = s.clone();
    select_card(&mut sacrifice_copy, token_card);
    assert_eq!(joo_dees(&sacrifice_copy), [joo_dee]);

    select_card(&mut s, original);
    assert_eq!(joo_dees(&s), [token]);
    settle(&mut s);
    let copy = permanent(&s, token);
    assert!(s.game().state[copy.object].kind() == ObjectKind::Token);
    assert!(!copy.tapped);
    assert_eq!(counters(&s, token), 0);
    assert_eq!(s.game().characteristics(token).pt(), (2, 2));
    assert_eq!(
        s.game().state[copy.object].activated_abilities.len(),
        1,
        "the token has Joo Dee's ability"
    );
}

#[test]
fn joo_dee_declined_surveil_keeps_the_card_and_a_token_copies_itself() {
    let (mut s, joo_dee) = joo_dee_setup();
    s.game_mut().create_token("token.clue", PlayerId(0));
    let top = library_top(&s, 0);
    activate(&mut s, joo_dee, 0);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert_eq!(library_top(&s, 0), top);
    let clue = card_of(&s, permanent_named(&s, "Clue Token"));
    assert!(
        offered_cards(&s).contains(&clue),
        "an artifact may be sacrificed"
    );
    select_card(&mut s, clue);
    settle(&mut s);
    assert_eq!(joo_dees(&s).len(), 2);

    // A copy of the token copies the token's copiable values.
    let token = *joo_dees(&s).iter().find(|id| **id != joo_dee).unwrap();
    clear_summoning_sickness(&mut s, token);
    activate(&mut s, token, 0);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert_eq!(offered_cards(&s).len(), 3);
    let sacrificed = card_of(&s, token);
    select_card(&mut s, sacrificed);
    settle(&mut s);
    let remaining = joo_dees(&s);
    assert_eq!(remaining.len(), 2);
    let newest = *remaining.iter().find(|id| **id != joo_dee).unwrap();
    let object = &s.game().state[card_of(&s, newest)];
    assert!(object.kind() == ObjectKind::Token);
    assert_eq!(object.name, "Joo Dee, One of Many");
    assert_eq!(object.mana_cost.as_ref().unwrap().mana_value, 2);
    let printed = s.game().state[card_of(&s, joo_dee)].definition_id;
    assert_eq!(
        object.copy(),
        Some(&CopyEffect {
            of: printed,
            exceptions: vec![],
            linked_sets: vec![],
        }),
        "a copy of a copy records the printed definition at the chain's root"
    );
}

#[test]
fn joo_dee_surveil_choices_name_what_they_do() {
    let (mut s, joo_dee) = joo_dee_setup();
    let top = library_top(&s, 0);
    let name = s.game().state[top].name.clone();
    activate(&mut s, joo_dee, 0);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let observation = Observation::for_player(s.game(), PlayerId(0));
    let labels: Vec<_> = observation
        .action_space
        .actions
        .iter()
        .map(|action| (action.action_type, action.description.as_deref()))
        .collect();
    assert_eq!(
        labels,
        [
            (
                ActionType::SelectCard,
                Some(format!("Put {name} into your graveyard").as_str())
            ),
            (ActionType::DeclineChoice, Some("Keep on top")),
        ]
    );
}

#[test]
fn joo_dee_activates_only_as_a_sorcery() {
    let two_ready = || {
        let (mut s, joo_dee) = joo_dee_setup();
        let second = enter_battlefield(&mut s, "Joo Dee, One of Many");
        clear_summoning_sickness(&mut s, second);
        s.game_mut().scenario_refresh_priority().unwrap();
        (s, joo_dee, second)
    };
    let (mut s, joo_dee, second) = two_ready();
    assert!(can_activate(&s, joo_dee));
    activate(&mut s, joo_dee, 0);
    assert!(!s.game().state.stack_objects.is_empty());
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert!(!can_activate(&s, second), "not with a nonempty stack");

    for (player, step) in [
        (0, StepKind::BeginningOfCombat),
        (0, StepKind::End),
        (1, StepKind::Main),
    ] {
        let (mut s, joo_dee, _) = two_ready();
        s.advance_to_active_step(player, step);
        s.set_player_mana_pool(0, "BBBB");
        if s.action_space().player != Some(PlayerId(0)) {
            s.pass_priority();
        }
        s.game_mut().scenario_refresh_priority().unwrap();
        assert_eq!(s.action_space().player, Some(PlayerId(0)), "{step:?}");
        assert!(!can_activate(&s, joo_dee), "{player} {step:?}");
    }
}

#[test]
fn june_sacrifices_another_creature_only_on_its_controllers_turn() {
    let mut s = five_color_setup(&["June, Bounty Hunter", "Callous Inspector"]);
    let june = play_and_settle(&mut s, "June, Bounty Hunter");
    let fodder = play_and_settle(&mut s, "Callous Inspector");
    let source = permanent_named(&s, "June, Bounty Hunter");
    activate_first(&mut s, source);
    assert!(s
        .action_space()
        .actions
        .iter()
        .all(|a| !matches!(a,Action::SelectCard {object,..} if *object==june)));
    select_card(&mut s, fodder);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 2);
    s.advance_to_active_step(1, managym::flow::turn::StepKind::Main);
    s.pass_priority();
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a,Action::ActivateAbility {permanent,..} if *permanent==source)));
}

#[test]
fn june_is_unblockable_after_two_draws() {
    for draws in [0, 2] {
        let mut s = five_color_setup(&["June, Bounty Hunter", "Callous Inspector"]);
        let june = s.force_permanent_on_battlefield(0, "June, Bounty Hunter");
        s.force_permanent_on_battlefield(1, "Callous Inspector");
        s.game_mut().state.permanents[june]
            .as_mut()
            .unwrap()
            .without_continuous_control = false;
        s.game_mut().draw_cards(PlayerId(0), draws);
        s.advance_to_active_step(0, managym::flow::turn::StepKind::DeclareAttackers);
        s.declare_attack();
        s.advance_to_active_step(0, managym::flow::turn::StepKind::DeclareBlockers);
        assert_eq!(
            s.action_space()
                .actions
                .iter()
                .any(|a| matches!(a,Action::DeclareBlocker {attacker:Some(id),..} if *id==june)),
            draws == 0
        );
        let id = s.game().state.permanents[june].as_ref().unwrap().id.0 as i32;
        let observation =
            managym::agent::observation::Observation::for_player(s.game(), PlayerId(0));
        let june = observation
            .agent_permanents
            .iter()
            .find(|p| p.id == id)
            .unwrap();
        assert_eq!(june.cant_be_blocked_this_turn, draws == 2);
    }
}

/// Kyoshi Warriors: "When this creature enters, create a 1/1 white Ally
/// creature token." The targetless trigger still uses the stack and both
/// players receive priority before it resolves (CR 603.3, 117.3d).
#[test]
fn kyoshi_warriors_etb_creates_ally_token_via_stack() {
    let mut s = Scenario::new(
        deck(&[("Plains", 24), ("Kyoshi Warriors", 16)]),
        deck(&[("Plains", 40)]),
        7,
    );
    force_lands(&mut s, 0, "Plains", 4);
    s.force_card_in_hand(0, "Kyoshi Warriors");
    s.advance_to_active_step(0, StepKind::Main);

    cast_and_resolve(&mut s);

    // The ETB trigger is on the stack; both players get a response window.
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert_eq!(s.game().state.stack_objects.len(), 1);
    s.pass_priority();

    let tokens = s.battlefield_permanents_named(0, "Ally Token");
    assert_eq!(tokens.len(), 1, "one Ally token should have been created");
    let token = permanent(&s, tokens[0]);
    let token_card = &s.game().state[token.object];
    assert!(token_card.kind() == ObjectKind::Token);
    assert!(token_card.has_subtype("Ally"));
    assert!(token_card.types.is_creature());
    assert_eq!(token_card.power, Some(1));
    assert_eq!(token_card.toughness, Some(1));
    assert_eq!(
        token_card.colors(),
        managym::state::mana::Colors::from([managym::state::mana::Color::White])
    );
    assert_eq!(token.controller, PlayerId(0));
}

#[test]
fn master_piandao_reveals_a_selected_ally_and_bottoms_the_rest() {
    let mut s = five_color_setup(&[
        "Master Piandao",
        "Pretending Poxbearers",
        "Abandon Attachments",
    ]);
    let master = s.force_permanent_on_battlefield(0, "Master Piandao");
    s.game_mut().state.permanents[master]
        .as_mut()
        .unwrap()
        .without_continuous_control = false;
    let top = pin_top(
        &mut s,
        &[
            "Plains",
            "Pretending Poxbearers",
            "Abandon Attachments",
            "Island",
        ],
    );
    let ally = top[1];
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    s.pass_priority();
    s.pass_priority();
    s.declare_attack();
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    assert_eq!(
        s.action_space()
            .actions
            .iter()
            .filter(|a| matches!(a, Action::SelectCard { .. }))
            .count(),
        2
    );
    let index = s
        .action_space()
        .actions
        .iter()
        .position(|a| matches!(a,Action::SelectCard{object,..} if *object==ally))
        .unwrap();
    s.step_action(index);
    settle(&mut s);
    assert_eq!(zone_of(&s, ally), Some(ZoneType::Hand));
    let definition = current_object(&s, ally).definition_id.0;
    let other = Observation::for_player(s.game(), PlayerId(1));
    assert_eq!(other.opponent.known_hand.get(&definition), Some(&1));
    assert!(other
        .opponent_cards
        .iter()
        .all(|c| c.zone != ZoneType::Hand));
}

#[test]
fn piandao_can_take_a_lesson_or_equipment_or_decline_without_revealing_remainder() {
    for selection in [None, Some(0), Some(1)] {
        let mut s = five_color_setup(&["Master Piandao", "Abandon Attachments", "Prophetic Prism"]);
        let master = s.force_permanent_on_battlefield(0, "Master Piandao");
        s.game_mut().state.permanents[master]
            .as_mut()
            .unwrap()
            .without_continuous_control = false;
        let top = pin_top(
            &mut s,
            &["Abandon Attachments", "Prophetic Prism", "Forest", "Island"],
        );
        // A controlled Equipment fixture isolates that subtype branch without
        // implementing a later batch's equip/attachment mechanics.
        s.game_mut().state[top[1]].subtypes.push("Equipment".into());
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        s.declare_attack();
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        assert_eq!(s.action_space().actions.len(), 3);
        choose(&mut s, |a| match selection {
            Some(index) => matches!(a, Action::SelectCard { object, .. } if *object == top[index]),
            None => matches!(a, Action::Decline { .. }),
        });
        settle(&mut s);
        let view = Observation::for_player(s.game(), PlayerId(1));
        let library = s
            .game()
            .state
            .zones
            .zone_objects(ZoneType::Library, PlayerId(0));
        for (index, id) in top.iter().enumerate() {
            let definition = current_object(&s, *id).definition_id.0;
            assert_eq!(
                view.opponent
                    .known_hand
                    .get(&definition)
                    .copied()
                    .unwrap_or(0),
                u32::from(selection == Some(index))
            );
            if selection != Some(index) {
                assert!(library
                    .iter()
                    .take(4 - usize::from(selection.is_some()))
                    .any(|object| object == id));
            }
        }
    }
}

#[test]
fn hybrid_draw_payoffs_use_draw_count_and_trigger_on_the_second_draw_only() {
    let mut s = five_color_setup(&[
        "Messenger Hawk",
        "Knowledge Seeker",
        "Foggy Swamp Spirit Keeper",
        "Spectral Sailor",
    ]);
    let hawk = s.force_permanent_on_battlefield(0, "Messenger Hawk");
    let fox = s.force_permanent_on_battlefield(0, "Knowledge Seeker");
    s.force_permanent_on_battlefield(0, "Foggy Swamp Spirit Keeper");
    let sailor = s.force_permanent_on_battlefield(0, "Spectral Sailor");
    for draw in 1..=3 {
        s.game_mut().scenario_refresh_priority().unwrap();
        let index = s
            .action_space()
            .actions
            .iter()
            .position(|a| matches!(a,Action::ActivateAbility{permanent,..} if *permanent==sailor))
            .unwrap();
        s.step_action(index);
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(counters(&s, fox), if draw >= 2 { 1 } else { 0 });
        assert_eq!(
            s.battlefield_permanents_named(0, "Spirit Token").len(),
            if draw >= 2 { 1 } else { 0 }
        );
        assert_eq!(
            s.game().characteristics(hawk).power,
            if draw >= 2 { 3 } else { 1 }
        );
    }
}

/// Foggy Swamp Spirit Keeper triggers on the second card drawn each turn, once
/// per turn: a draw-three spell triggers it after resolving, and cards put into
/// hand without "draw" (Master Piandao) are not draws.
#[test]
fn spirit_keeper_counts_only_draws_triggers_once_and_waits_for_the_spell() {
    let mut s = five_color_setup(&["Foggy Swamp Spirit Keeper", "Waterbending Lesson"]);
    s.force_permanent_on_battlefield(0, "Foggy Swamp Spirit Keeper");
    let lesson = library_card(&s, 0, "Waterbending Lesson");
    move_card(&mut s, lesson, ZoneType::Hand);
    s.set_player_mana_pool(0, "3U");
    cast(&mut s, "Waterbending Lesson");
    resolve_top(&mut s);
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "the trigger waits until the draw-three spell has finished resolving"
    );
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Spirit Token").len(),
        1,
        "triggered on the second card only, not again on the third"
    );

    let mut s = five_color_setup(&[
        "Foggy Swamp Spirit Keeper",
        "Master Piandao",
        "Abandon Attachments",
    ]);
    s.force_permanent_on_battlefield(0, "Foggy Swamp Spirit Keeper");
    let master = s.force_permanent_on_battlefield(0, "Master Piandao");
    s.game_mut().state.permanents[master]
        .as_mut()
        .unwrap()
        .without_continuous_control = false;
    let top = pin_top(
        &mut s,
        &["Abandon Attachments", "Forest", "Island", "Swamp"],
    );
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == top[0]),
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Hand));
    s.game_mut().draw_cards(PlayerId(0), 1);
    settle(&mut s);
    assert!(
        s.battlefield_permanents_named(0, "Spirit Token").is_empty(),
        "putting a card into hand was not a draw, so this is only the first draw"
    );
}

#[test]
fn messenger_hawk_accepts_either_hybrid_color_and_investigates_on_entry() {
    for pool in ["2U", "2B"] {
        let mut s = five_color_setup(&["Messenger Hawk"]);
        s.set_player_mana_pool(0, pool);
        cast(&mut s, "Messenger Hawk");
        settle(&mut s);
        assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 1);
        assert_eq!(
            s.game()
                .characteristics(permanent_named(&s, "Messenger Hawk"))
                .power,
            1
        );
    }
}

#[test]
fn momo_reduces_first_matching_spell_only_and_grows_when_another_flier_enters() {
    let mut s = five_color_setup(&["Momo, Friendly Flier", "Messenger Hawk"]);
    let momo = s.force_permanent_on_battlefield(0, "Momo, Friendly Flier");
    let hawk = library_card(&s, 0, "Messenger Hawk");
    let hawk = move_card(&mut s, hawk, ZoneType::Hand);
    s.set_player_mana_pool(0, "1U");
    s.game_mut().scenario_refresh_priority().unwrap();
    let index = s
        .action_space()
        .actions
        .iter()
        .position(|a| matches!(a, Action::CastSpell { object, .. } if *object == hawk))
        .unwrap();
    s.step_action(index);
    settle(&mut s);
    assert_eq!(s.game().characteristics(momo).power, 2);
    let next = library_card(&s, 0, "Messenger Hawk");
    let next = move_card(&mut s, next, ZoneType::Hand);
    s.set_player_mana_pool(0, "1U");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::CastSpell { object, .. } if *object == next)));
}

/// An Omen sorcery is not Momo's first flying creature spell, even once it
/// has shuffled back into the library as the flying Dragon it shows there.
#[test]
fn momo_still_discounts_the_first_flier_after_a_resolved_omen() {
    use crate::support::play::cast_profile;
    use managym::state::{card::SpellProfile, game_object::Target};
    let mut s = five_color_setup(&[
        "Momo, Friendly Flier",
        "Twinmaw Stormbrood",
        "Messenger Hawk",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Momo, Friendly Flier");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let twinmaw = library_card(&s, 0, "Twinmaw Stormbrood");
    let twinmaw = move_card(&mut s, twinmaw, ZoneType::Hand);
    s.set_player_mana_pool(0, "1R");
    cast_profile(&mut s, twinmaw, SpellProfile::Omen);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let hawk = library_card(&s, 0, "Messenger Hawk");
    let hawk = move_card(&mut s, hawk, ZoneType::Hand);
    s.set_player_mana_pool(0, "1U");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::CastSpell { object, .. } if *object == hawk)));
}

#[test]
fn momo_counts_earlier_matching_casts_before_it_entered_and_resets_next_turn() {
    let mut s = five_color_setup(&["Momo, Friendly Flier", "Messenger Hawk"]);
    cast(&mut s, "Messenger Hawk");
    settle(&mut s);
    s.force_permanent_on_battlefield(0, "Momo, Friendly Flier");
    let next = library_card(&s, 0, "Messenger Hawk");
    let next = move_card(&mut s, next, ZoneType::Hand);
    s.set_player_mana_pool(0, "1U");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|action| matches!(action, Action::CastSpell { object, .. } if *object == next)));
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "1U");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(s
        .action_space()
        .actions
        .iter()
        .any(|action| matches!(action, Action::CastSpell { object, .. } if *object == next)));
}

#[test]
fn momo_excludes_lemurs_and_opponents_turn_and_its_pump_expires() {
    let mut s = five_color_setup(&["Momo, Friendly Flier", "Messenger Hawk"]);
    let momo = s.force_permanent_on_battlefield(0, "Momo, Friendly Flier");
    let other = s.force_permanent_on_battlefield(1, "Momo, Friendly Flier");
    let lemur = library_card(&s, 0, "Momo, Friendly Flier");
    let hawk = library_card(&s, 0, "Messenger Hawk");
    let lemur = move_card(&mut s, lemur, ZoneType::Hand);
    let hawk = move_card(&mut s, hawk, ZoneType::Hand);
    s.set_player_mana_pool(0, "1");
    s.game_mut().scenario_refresh_priority().unwrap();
    // A generic reduction must never remove white.
    assert!(!can_cast(&s, lemur));
    // Give the more expensive flier a Lemur subtype so exclusion has a
    // measurable generic component instead of being hidden by Momo's {W}.
    s.game_mut().state[hawk].subtypes.push("Lemur".into());
    s.set_player_mana_pool(0, "1U");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, hawk));
    s.game_mut().state[hawk].subtypes.retain(|t| t != "Lemur");
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(
        &mut s,
        |a| matches!(a, Action::CastSpell { object, .. } if *object == hawk),
    );
    settle(&mut s);
    assert_eq!(s.game().characteristics(momo).power, 2);
    assert_eq!(s.game().characteristics(other).power, 1);
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(momo).power, 1);
    let next = library_card(&s, 0, "Messenger Hawk");
    let next = move_card(&mut s, next, ZoneType::Hand);
    s.game_mut().state[next].keywords.insert(Keyword::Flash);
    s.set_player_mana_pool(0, "1U");
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    assert!(!can_cast(&s, next));
    s.set_player_mana_pool(0, "2U");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, next));
}

#[test]
fn octopus_form_untaps_only_own_target_and_expires() {
    let mut s = five_color_setup(&["Octopus Form", "Gray Ogre"]);
    let own = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let other = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut().state.permanents[own].as_mut().unwrap().tapped = true;
    cast(&mut s, "Octopus Form");
    assert!(!s.choose_target(Target::Permanent(other)));
    assert!(s.choose_target(Target::Permanent(own)));
    settle(&mut s);
    assert!(!tapped(&s, own));
    assert_eq!(s.game().characteristics(own).pt(), (3, 3));
    assert!(keywords(&s, own).has(Keyword::Hexproof));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(own).pt(), (2, 2));
    assert!(!keywords(&s, own).has(Keyword::Hexproof));
}

#[test]
fn origin_destroys_artifacts_or_protects_with_counter_and_indestructible() {
    let mut s = five_color_setup(&[
        "Origin of Metalbending",
        "Lightning Strike",
        "Power Word Kill",
        "Eyetwitch",
    ]);
    s.game_mut().create_token("token.clue", PlayerId(1));
    let clue = s.battlefield_permanents_named(1, "Clue Token")[0];
    cast(&mut s, "Origin of Metalbending");
    choose_mode(&mut s, 0);
    assert!(s.choose_target(Target::Permanent(clue)));
    settle(&mut s);
    assert!(s.game().state.permanents[clue].is_none());
    let creature = s.force_permanent_on_battlefield(0, "Eyetwitch");
    cast(&mut s, "Origin of Metalbending");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(creature)));
    settle(&mut s);
    assert_eq!(counters(&s, creature), 1);
    for removal in ["Power Word Kill", "Lightning Strike"] {
        cast(&mut s, removal);
        assert!(s.choose_target(Target::Permanent(creature)));
        settle(&mut s);
        assert!(s.game().state.permanents[creature].is_some());
    }
}

#[test]
fn origin_indestructible_expires_but_counter_remains() {
    let mut s = five_color_setup(&["Origin of Metalbending", "Gray Ogre"]);
    let target = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Origin of Metalbending");
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
    assert!(s.choose_target(Target::Permanent(target)));
    settle(&mut s);
    assert!(keywords(&s, target).has(Keyword::Indestructible));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!keywords(&s, target).has(Keyword::Indestructible));
    assert_eq!(counters(&s, target), 1);
}

#[test]
fn ostrich_mills_then_selects_only_a_milled_land_or_grows_when_declined() {
    for take in [false, true] {
        let mut s = five_color_setup(&["Ostrich-Horse", "Lightning Strike"]);
        let top = pin_top(&mut s, &["Lightning Strike", "Forest", "Island"]);
        cast(&mut s, "Ostrich-Horse");
        spend_colorless(&mut s);
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        assert_eq!(s.action_space().actions.len(), 3);
        assert!(top
            .iter()
            .all(|object| zone_of(&s, *object) == Some(ZoneType::Graveyard)));
        let index = s
            .action_space()
            .actions
            .iter()
            .position(|a| {
                if take {
                    matches!(a, Action::SelectCard { object, .. } if *object == now(&s, top[1]))
                } else {
                    matches!(a, Action::Decline { .. })
                }
            })
            .unwrap();
        s.step_action(index);
        settle(&mut s);
        assert_eq!(
            counters(&s, permanent_named(&s, "Ostrich-Horse")),
            if take { 0 } else { 1 }
        );
        assert_eq!(
            zone_of(&s, top[1]),
            Some(if take {
                ZoneType::Hand
            } else {
                ZoneType::Graveyard
            })
        );
    }
}

#[test]
fn otter_penguin_buffs_on_second_draw_only_and_resets() {
    let mut s = Scenario::new(
        deck(&[("Island", 24), ("Otter-Penguin", 16)]),
        deck(&[("Island", 40)]),
        23,
    );
    let otter = s.force_permanent_on_battlefield(0, "Otter-Penguin");
    // Player 0 skips their draw on turn 1; run the test from their second
    // turn, where the draw step provides the first card of the turn.
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);

    // Draw-step draw was the first card this turn — no buff yet.
    assert_eq!(s.game().state.turn.history[0].cards_drawn, 1);
    assert_eq!(pt_modifications(&s, otter).0, 0);

    // Second draw: +1/+2 and can't be blocked this turn.
    s.game_mut().draw_cards(PlayerId(0), 1);
    resolve_until_priority(&mut s);
    assert_eq!(pt_modifications(&s, otter).0, 1);
    assert_eq!(pt_modifications(&s, otter).1, 2);
    assert!(s.game().cant_be_blocked(otter));

    // Third draw: no further trigger.
    s.game_mut().draw_cards(PlayerId(0), 1);
    resolve_until_priority(&mut s);
    assert_eq!(pt_modifications(&s, otter).0, 1);

    // Cleanup clears the until-EOT buff and the unblockable flag; the
    // per-turn draw count resets.
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(pt_modifications(&s, otter).0, 0);
    assert_eq!(pt_modifications(&s, otter).1, 0);
    assert!(!s.game().cant_be_blocked(otter));
    assert_eq!(s.game().state.turn.history[0].cards_drawn, 0);

    // Next turn the "second card each turn" trigger works again.
    s.advance_to_active_step(0, StepKind::Main);
    s.game_mut().draw_cards(PlayerId(0), 1);
    resolve_until_priority(&mut s);
    assert_eq!(pt_modifications(&s, otter).0, 1);
}

/// The opponent drawing their second card must not trigger player 0's
/// Otter-Penguin.
#[test]
fn otter_penguin_ignores_opponent_draws() {
    let mut s = Scenario::new(
        deck(&[("Island", 24), ("Otter-Penguin", 16)]),
        deck(&[("Island", 40)]),
        29,
    );
    let otter = s.force_permanent_on_battlefield(0, "Otter-Penguin");
    s.advance_to_active_step(1, StepKind::Main);

    s.game_mut().draw_cards(PlayerId(1), 1);
    resolve_until_priority(&mut s);
    assert_eq!(s.game().state.turn.history[1].cards_drawn, 2);
    assert_eq!(pt_modifications(&s, otter).0, 0);
}

#[test]
fn court_official_and_ozai_make_the_target_player_choose_discards() {
    for name in ["Corrupt Court Official", "Ozai's Cruelty"] {
        let mut s = five_color_setup(&[name]);
        for _ in 0..3 {
            let id = library_card(&s, 1, "Plains");
            move_card(&mut s, id, ZoneType::Hand);
        }
        cast(&mut s, name);
        if name == "Corrupt Court Official" {
            spend_colorless(&mut s);
            pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        }
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        spend_colorless(&mut s);
        pass_until(&mut s, ActionSpaceKind::Discard);
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        settle(&mut s);
        assert_eq!(
            s.zone_size(1, ZoneType::Hand),
            if name == "Corrupt Court Official" {
                2
            } else {
                1
            }
        );
        assert_eq!(
            s.life(1),
            if name == "Corrupt Court Official" {
                20
            } else {
                18
            }
        );
    }
}

/// Player 0's Phoenix Fleet Airship in their main phase, with no mana.
fn airship_setup() -> (Scenario, PermanentId) {
    let mut s = five_color_unfunded_setup(&["Phoenix Fleet Airship"]);
    let airship = s.force_permanent_on_battlefield(0, "Phoenix Fleet Airship");
    s.advance_to_active_step(0, StepKind::Main);
    (s, airship)
}

fn airships(s: &Scenario) -> Vec<PermanentId> {
    s.battlefield_permanents_named(0, "Phoenix Fleet Airship")
}

/// Sacrifice a fresh Clue for player 0 (its "{2}, Sacrifice: draw").
fn sacrifice_a_clue(s: &mut Scenario) {
    s.game_mut().create_token("token.clue", PlayerId(0));
    let clue = permanent_named(s, "Clue Token");
    s.set_player_mana_pool(0, "2");
    activate(s, clue, 0);
    settle(s);
    assert!(s.battlefield_permanents_named(0, "Clue Token").is_empty());
}

#[test]
fn phoenix_fleet_airship_copies_itself_at_your_end_step_only_after_a_sacrifice() {
    let (mut s, airship) = airship_setup();
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(airships(&s).len(), 1, "no sacrifice this turn");

    // The opponent's sacrifice and end step do not count.
    s.advance_to_active_step(1, StepKind::Main);
    s.game_mut().create_token("token.clue", PlayerId(1));
    let clue = s.battlefield_permanents_named(1, "Clue Token")[0];
    s.set_player_mana_pool(1, "2");
    activate(&mut s, clue, 0);
    settle(&mut s);
    assert_eq!(
        s.game().state.turn.history[1].permanents_sacrificed,
        1,
        "the sacrifice is the opponent's history"
    );
    s.advance_to_active_step(1, StepKind::End);
    settle(&mut s);
    assert_eq!(airships(&s).len(), 1);

    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(
        s.game().state.turn.history[1].permanents_sacrificed,
        0,
        "history resets"
    );
    sacrifice_a_clue(&mut s);
    assert_eq!(s.game().state.turn.history[0].permanents_sacrificed, 1);
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    let fleet = airships(&s);
    assert_eq!(fleet.len(), 2);
    let token = *fleet.iter().find(|id| **id != airship).unwrap();
    let object = &s.game().state[card_of(&s, token)];
    assert!(object.kind() == ObjectKind::Token);
    assert_eq!(
        object.copy(),
        Some(&CopyEffect {
            of: s.game().state[card_of(&s, airship)].definition_id,
            exceptions: vec![],
            linked_sets: vec![],
        })
    );
    assert!(
        !observed(&s, token).is_animated,
        "two Airships are not eight"
    );
}

#[test]
fn phoenix_fleet_airship_copies_itself_as_it_last_existed_after_leaving() {
    let (mut s, airship) = airship_setup();
    sacrifice_a_clue(&mut s);
    s.advance_to_active_step(0, StepKind::End);
    assert!(
        !s.game().state.stack_objects.is_empty(),
        "the trigger waits on the stack"
    );
    let object = card_of(&s, airship);
    move_card(&mut s, object, ZoneType::Graveyard);
    settle(&mut s);
    let fleet = airships(&s);
    assert_eq!(fleet.len(), 1, "the copy of the departed Airship");
    let token = &s.game().state[card_of(&s, fleet[0])];
    assert!(token.kind() == ObjectKind::Token);
    assert!(token.keywords.has(Keyword::Flying));
    assert_eq!(
        token.activated_abilities[0].tap_power(),
        Some((1, managym::state::payment::Toward::Crew)),
        "it keeps crew 1"
    );

    s.advance_to_active_step(0, StepKind::Main);
    sacrifice_a_clue(&mut s);
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(airships(&s).len(), 2, "the token's own ability made a copy");
}

#[test]
fn phoenix_fleet_airship_is_a_creature_while_you_control_eight() {
    let airships = deck(&[("Phoenix Fleet Airship", 9), ("Swamp", 31)]);
    let mut s = Scenario::new(airships.clone(), airships, 161);
    let mut fleet = Vec::new();
    for _ in 0..7 {
        fleet.push(s.force_permanent_on_battlefield(0, "Phoenix Fleet Airship"));
    }
    let rival = s.force_permanent_on_battlefield(1, "Phoenix Fleet Airship");
    assert!(
        fleet.iter().all(|id| !observed(&s, *id).is_animated),
        "seven, and the opponent's does not count"
    );
    fleet.push(s.force_permanent_on_battlefield(0, "Phoenix Fleet Airship"));
    for id in &fleet {
        assert!(
            observed(&s, *id).is_animated,
            "the eighth makes all eight creatures"
        );
        assert_eq!(s.game().characteristics(*id).pt(), (4, 4));
    }
    assert!(!observed(&s, rival).is_animated);
    until_end_of_turn(&mut s, fleet[0], Modification::LoseAllAbilities);
    assert!(
        observed(&s, fleet[0]).is_animated,
        "CR 613.6: the layer-4 type effect continues past layer-6 ability loss"
    );
    assert!(
        observed(&s, fleet[1]).is_animated,
        "ability loss keeps the name"
    );
    let eighth = card_of(&s, fleet[7]);
    move_card(&mut s, eighth, ZoneType::Graveyard);
    assert!(fleet[..7].iter().all(|id| !observed(&s, *id).is_animated));
}

#[test]
fn phoenix_fleet_airship_crews_with_one_power() {
    let mut s = five_color_unfunded_setup(&["Phoenix Fleet Airship", "Llanowar Elves"]);
    let airship = s.force_permanent_on_battlefield(0, "Phoenix Fleet Airship");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    clear_summoning_sickness(&mut s, airship);
    assert!(!observed(&s, airship).is_animated);
    activate(&mut s, airship, 0);
    crew_with(&mut s, elves);
    settle(&mut s);
    assert!(tapped(&s, elves));
    assert!(observed(&s, airship).is_animated);
    assert!(observed_keywords(&s, airship).has(Keyword::Flying));
}

#[test]
fn pillar_launch_untaps_and_grants_temporary_reach_and_stats() {
    let mut s = five_color_setup(&["Pillar Launch", "Gray Ogre"]);
    let creature = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().state.permanents[creature]
        .as_mut()
        .unwrap()
        .tapped = true;
    cast(&mut s, "Pillar Launch");
    assert!(s.choose_target(Target::Permanent(creature)));
    settle(&mut s);
    assert!(!tapped(&s, creature));
    assert_eq!(s.game().characteristics(creature).pt(), (4, 4));
    assert!(keywords(&s, creature).has(Keyword::Reach));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(creature).power, 2);
    assert!(!keywords(&s, creature).has(Keyword::Reach));
}

/// Player 0 can cast Ran and Shaw with three instant or sorcery cards in the
/// graveyard, satisfying its copy trigger's intervening condition.
fn ran_and_shaw_setup() -> Scenario {
    let mut s = five_color_setup(&[
        "Ran and Shaw",
        "Waterbending Lesson",
        "Avatar Destiny",
        "Trusty Boomerang",
    ]);
    for _ in 0..3 {
        let lesson = library_card(&s, 0, "Waterbending Lesson");
        move_card(&mut s, lesson, ZoneType::Graveyard);
    }
    s
}

#[test]
fn ran_and_shaw_copy_is_nonlegendary_uncast_and_has_printed_abilities() {
    let mut s = ran_and_shaw_setup();
    cast(&mut s, "Ran and Shaw");
    settle(&mut s);
    let dragons = s.battlefield_permanents_named(0, "Ran and Shaw");
    assert_eq!(dragons.len(), 2);
    let token = dragons
        .iter()
        .find_map(|id| {
            let p = s.game().state.permanents[*id].as_ref().unwrap();
            (s.game().state[p.object].kind() == ObjectKind::Token).then_some(p)
        })
        .unwrap();
    assert!(token.spell_entry.is_none());
    let definition = &s.game().state[token.object];
    assert!(definition.supertypes.is_empty());
    assert!(definition.keywords.has(Keyword::Flying));
    assert_eq!(definition.abilities.len(), 2);
    assert_eq!(definition.activated_abilities.len(), 1);
    assert_eq!(definition.mana_cost.as_ref().unwrap().mana_value, 5);
    activate_named(&mut s, "Ran and Shaw", 0);
    settle(&mut s);
    for id in dragons {
        assert_eq!(s.game().characteristics(id).power, 6);
    }
}

#[test]
fn ran_and_shaw_copy_records_its_copy_effect_and_exception() {
    let mut s = ran_and_shaw_setup();
    cast(&mut s, "Ran and Shaw");
    settle(&mut s);
    let dragons = s.battlefield_permanents_named(0, "Ran and Shaw");
    assert_eq!(dragons.len(), 2);
    let objects = &s.game().state;
    let pair: [ObjectId; 2] = [card_of(&s, dragons[0]), card_of(&s, dragons[1])];
    let (copy, source) = match pair {
        [a, b] if objects[a].kind() == ObjectKind::Token => (a, b),
        [a, b] => (b, a),
    };
    assert!(objects[source].is_card());
    assert_eq!(objects[source].copy(), None);
    assert_eq!(
        objects[copy].copy(),
        Some(&CopyEffect {
            of: objects[source].definition_id,
            exceptions: vec![CopyException::Nonlegendary],
            linked_sets: vec![],
        })
    );
    assert_eq!(objects[copy].registry_key, objects[source].registry_key);

    // Both viewers see the copy effect and its exception, not just the
    // card row's token and legendary bits.
    for viewer in [0, 1] {
        let observation = Observation::for_player(s.game(), PlayerId(viewer));
        let permanents: Vec<_> = observation
            .agent_permanents
            .iter()
            .chain(&observation.opponent_permanents)
            .collect();
        let row = |object: ObjectId| {
            let id = s.game().state.permanents[permanent_of(&s, object).unwrap()]
                .as_ref()
                .unwrap()
                .id
                .0 as i32;
            *permanents.iter().find(|row| row.id == id).unwrap()
        };
        assert_eq!(row(source).copy, None);
        let data = row(copy).copy.as_ref().expect("the copy's copy effect");
        assert_eq!(data.registry_key, row(source).registry_key);
        assert_eq!(data.name, "Ran and Shaw");
        let exceptions: Vec<_> = data
            .exceptions
            .iter()
            .map(|e| e.modification.as_str())
            .collect();
        assert_eq!(exceptions, ["Nonlegendary"]);
    }
}

#[test]
fn ran_and_shaw_requires_a_cast_and_rechecks_graveyard_at_resolution() {
    for mode in 0..3 {
        let mut s = five_color_setup(&[
            "Ran and Shaw",
            "Waterbending Lesson",
            "Avatar Destiny",
            "Trusty Boomerang",
        ]);
        let mut lessons = Vec::new();
        for _ in 0..3 {
            let lesson = library_card(&s, 0, "Waterbending Lesson");
            let lesson = move_card(&mut s, lesson, ZoneType::Graveyard);
            lessons.push(lesson);
        }
        if mode == 0 {
            enter_and_settle(&mut s, "Ran and Shaw");
        } else {
            cast(&mut s, "Ran and Shaw");
            spend_colorless(&mut s);
            // Resolve the creature but leave its entry trigger on the stack.
            for _ in 0..10 {
                if s.battlefield_permanents_named(0, "Ran and Shaw").len() == 1 {
                    break;
                }
                s.pass_priority();
            }
            assert_eq!(s.battlefield_permanents_named(0, "Ran and Shaw").len(), 1);
            assert_choice_contract(&s);
            if mode == 1 {
                move_card(&mut s, lessons[0], ZoneType::Exile);
            }
            if mode == 2 {
                let source = permanent_named(&s, "Ran and Shaw");
                set_counters(&mut s, source, CounterKind::PlusOnePlusOne, 3);
                let source_object = s.game().state.permanents[source].as_ref().unwrap().object;
                move_card(&mut s, source_object, ZoneType::Graveyard);
            }
            settle(&mut s);
        }
        let dragons = s.battlefield_permanents_named(0, "Ran and Shaw");
        assert_eq!(dragons.len(), 1);
        let dragon = s.game().state.permanents[dragons[0]].as_ref().unwrap();
        assert_eq!(
            s.game().state[dragon.object].kind() == ObjectKind::Token,
            mode == 2
        );
        assert_eq!(s.game().characteristics(dragons[0]).power, 4);
    }
}

#[test]
fn ran_and_shaw_copy_ignores_the_sources_status_counters_and_effects() {
    let mut s = ran_and_shaw_setup();
    cast(&mut s, "Ran and Shaw");
    spend_colorless(&mut s);
    for _ in 0..10 {
        if s.battlefield_permanents_named(0, "Ran and Shaw").len() == 1 {
            break;
        }
        s.pass_priority();
    }
    let source = permanent_named(&s, "Ran and Shaw");
    let object = card_of(&s, source);
    for name in ["Avatar Destiny", "Trusty Boomerang"] {
        let attachment = s.force_permanent_on_battlefield(0, name);
        s.game_mut().state.permanents[attachment]
            .as_mut()
            .unwrap()
            .attached_to = Some(managym::state::game_object::AttachmentTarget::Permanent(
            object,
        ));
    }
    let original = s.game().state[object].clone();
    s.game_mut().state[object].become_copy_of(
        &original,
        &[CopyException::AddSubtypes(vec!["Hero".into()])],
    );
    until_end_of_turn(
        &mut s,
        source,
        Modification::AddTypes(vec![CardType::Artifact]),
    );
    until_end_of_turn(
        &mut s,
        source,
        Modification::SetColors([Color::Blue].into()),
    );
    s.game_mut().state.permanents[source]
        .as_mut()
        .unwrap()
        .tapped = true;
    set_counters(&mut s, source, CounterKind::PlusOnePlusOne, 2);
    until_end_of_turn(
        &mut s,
        source,
        Modification::ModifyPt {
            power: 3,
            toughness: 0,
        },
    );
    until_end_of_turn(
        &mut s,
        source,
        Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
    );
    settle(&mut s);
    let dragons = s.battlefield_permanents_named(0, "Ran and Shaw");
    assert_eq!(
        dragons.len(),
        2,
        "the original is legendary, the copy is not"
    );
    let token = *dragons.iter().find(|id| **id != source).unwrap();
    assert!(!tapped(&s, token));
    assert_eq!(counters(&s, token), 0);
    assert_eq!(s.game().characteristics(token).pt(), (4, 4));
    assert!(keywords(&s, token).has(Keyword::Flying));
    assert!(!keywords(&s, token).has(Keyword::Trample));
    let copied = s.game().characteristics(token);
    assert!(!copied.types.is_artifact());
    assert!(!copied.has_subtype("Avatar"));
    assert!(copied.has_subtype("Hero"), "the copy exception survives");
    assert!(!copied.is_legendary);
    assert_eq!(copied.colors, [Color::Red].into());
    assert!(
        copied.activated_abilities.len() == 1,
        "no Boomerang ability"
    );
}

#[test]
fn ran_and_shaw_firebend_and_pump_only_the_dragons_present_until_end_of_turn() {
    let mut s = five_color_setup(&["Ran and Shaw", "Gray Ogre"]);
    let dragon = s.force_permanent_on_battlefield(0, "Ran and Shaw");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, dragon);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, dragon);
    pass_until(&mut s, ActionSpaceKind::Priority);
    while !s.game().state.stack_objects.is_empty() {
        s.pass_priority();
    }
    assert_eq!(
        s.game().state.players[0].mana_pool,
        Mana::parse("RR").with_expiry(managym::state::mana::ManaExpiry::EndOfCombat),
        "firebending 2"
    );

    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.set_player_mana_pool(0, "RRRR");
    activate(&mut s, dragon, 0);
    settle(&mut s);
    assert_eq!(s.game().characteristics(dragon).pt(), (6, 4));
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2), "not a Dragon");
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(dragon).pt(), (4, 4));
}

#[test]
fn rumble_arena_scries_then_filters_one_paid_mana_without_using_the_stack() {
    let mut s = five_color_setup(&["Rumble Arena", "Crossroads of Destiny"]);
    s.allow_priority_floats();
    let arena = enter_battlefield(&mut s, "Rumble Arena");
    pass_until(&mut s, ActionSpaceKind::Scry);
    let top = *s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Library, PlayerId(0))
        .last()
        .unwrap();
    choose(&mut s, |a| {
        matches!(
            a,
            Action::ScryCard {
                to_bottom: true,
                ..
            }
        )
    });
    settle(&mut s);
    assert_eq!(
        s.game()
            .state
            .zones
            .zone_objects(ZoneType::Library, PlayerId(0))[0],
        top
    );
    assert!(!tapped(&s, arena));
    assert!(keywords(&s, arena).has(Keyword::Vigilance));
    s.set_player_mana_pool(0, "0");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        !s.action_space()
            .actions
            .iter()
            .any(|a| matches!(a,Action::ActivateAbility{permanent,..} if *permanent==arena)),
        "filter cannot pay for itself"
    );
    s.set_player_mana_pool(0, "1");
    activate(&mut s, arena, 0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    assert!(tapped(&s, arena));
    assert!(s.game().state.stack_objects.is_empty());
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 4, .. }));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 1);
    assert_eq!(s.game().state.players[0].mana_pool.mana[4], 1);
    s.game_mut().state.permanents[arena]
        .as_mut()
        .unwrap()
        .tapped = false;
    s.set_player_mana_pool(0, "0");
    cast(&mut s, "Crossroads of Destiny");
    settle(&mut s);
    assert!(tapped(&s, arena));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
}

#[test]
fn shared_roots_search_can_find_or_decline_without_leaking_the_library() {
    for take in [false, true] {
        let mut s = five_color_setup(&["Shared Roots", "Rumble Arena"]);
        cast(&mut s, "Shared Roots");
        spend_colorless(&mut s);
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        let forest = library_card(&s, 0, "Forest");
        let nonbasic = library_card(&s, 0, "Rumble Arena");
        assert!(!s
            .action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::SelectCard { object, .. } if *object == nonbasic)));
        assert!(Observation::for_player(s.game(), PlayerId(1))
            .opponent_cards
            .iter()
            .all(|c| c.zone != ZoneType::Library));
        choose(&mut s, |a| {
            if take {
                matches!(a, Action::SelectCard { object, .. } if *object == forest)
            } else {
                matches!(a, Action::Decline { .. })
            }
        });
        settle(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(0, "Forest").len(),
            usize::from(take)
        );
        if take {
            assert!(tapped(&s, permanent_named(&s, "Forest")));
        }
        assert!(s.game().state.suspended_decision.is_none());
    }
}

#[test]
fn sokka_binds_spell_and_land_separately_and_resolves_with_one_illegal_target() {
    let mut s = five_color_setup(&["Sokka's Haiku", "Lightning Strike"]);
    let land = s.force_permanent_on_battlefield(1, "Forest");
    s.game_mut().state.permanents[land].as_mut().unwrap().tapped = true;
    let strike = cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    spend_colorless(&mut s);
    cast(&mut s, "Sokka's Haiku");
    assert!(s.choose_target(Target::StackSpell(now(&s, strike))));
    assert!(s.choose_target(Target::Permanent(land)));
    // Remove one target in response: draw/mill and the other clause still resolve.
    let strike = move_card(&mut s, strike, ZoneType::Graveyard);
    s.game_mut().state.stack_objects.retain(|object| !matches!(object, managym::state::stack_object::StackObject::Spell(spell) if spell.object == strike));
    let library = s.zone_size(0, ZoneType::Library);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Library), library - 4);
    assert!(!s.game().state.permanents[land].as_ref().unwrap().tapped);
}

#[test]
fn sokkas_haiku_counters_draws_mills_and_untaps_and_needs_a_legal_target() {
    for invalid in [false, true] {
        let mut s = five_color_setup(&["Sokka's Haiku", "Lightning Strike"]);
        let land = s.force_permanent_on_battlefield(0, "Forest");
        let land_card = s.game().state.permanents[land].as_ref().unwrap().object;
        s.game_mut().state.permanents[land].as_mut().unwrap().tapped = true;
        let strike = cast(&mut s, "Lightning Strike");
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        spend_colorless(&mut s);
        cast(&mut s, "Sokka's Haiku");
        assert!(s.choose_target(Target::StackSpell(now(&s, strike))));
        assert!(s.choose_target(Target::Permanent(land)));
        let library = s.zone_size(0, ZoneType::Library);
        if invalid {
            move_card(&mut s, land_card, ZoneType::Hand);
            let strike = move_card(&mut s, strike, ZoneType::Graveyard);
            s.game_mut().state.stack_objects.retain(|o| !matches!(o, managym::state::stack_object::StackObject::Spell(spell) if spell.object == strike));
        }
        settle(&mut s);
        assert_eq!(s.life(1), 20);
        assert_eq!(
            s.zone_size(0, ZoneType::Library),
            library - if invalid { 0 } else { 4 }
        );
        assert_eq!(zone_of(&s, strike), Some(ZoneType::Graveyard));
        if !invalid {
            assert!(!tapped(&s, land));
        }
        assert_eq!(
            s.zone_size(0, ZoneType::Graveyard),
            if invalid { 2 } else { 5 }
        );
    }
}

#[test]
fn south_pole_voyager_returning_starts_its_own_resolution_count() {
    let mut s = five_color_setup(&["South Pole Voyager"]);
    let voyager = s.force_permanent_on_battlefield(0, "South Pole Voyager");
    s.advance_to_active_step(0, StepKind::Main);
    s.game_mut().create_token("token.ally", PlayerId(0));
    resolve_until_priority(&mut s);
    let hand = s.zone_size(0, ZoneType::Hand);
    let life = s.life(0);
    let card = card_of(&s, voyager);
    let exiled = move_card(&mut s, card, ZoneType::Exile);
    move_card(&mut s, exiled, ZoneType::Battlefield);
    resolve_until_priority(&mut s);
    assert_eq!(s.life(0), life + 1);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand);
    s.game_mut().create_token("token.ally", PlayerId(0));
    resolve_until_priority(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
}

#[test]
fn south_pole_voyager_second_resolution_draws() {
    let mut s = Scenario::new(
        deck(&[("Plains", 24), ("South Pole Voyager", 16)]),
        deck(&[("Plains", 40)]),
        41,
    );
    s.force_permanent_on_battlefield(0, "South Pole Voyager");
    s.advance_to_active_step(0, StepKind::Main);

    // First Ally entering this turn: gain 1 life, no draw.
    let hand_before = s.zone_size(0, ZoneType::Hand);
    let life_before = s.life(0);
    s.game_mut().create_token("token.ally", PlayerId(0));
    resolve_until_priority(&mut s);
    assert_eq!(s.life(0), life_before + 1);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand_before);

    // Second time the ability resolves this turn: gain 1 life AND draw.
    s.game_mut().create_token("token.ally", PlayerId(0));
    resolve_until_priority(&mut s);
    assert_eq!(s.life(0), life_before + 2);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand_before + 1);

    // Third time: life only.
    s.game_mut().create_token("token.ally", PlayerId(0));
    resolve_until_priority(&mut s);
    assert_eq!(s.life(0), life_before + 3);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand_before + 1);

    // The per-turn resolution count resets: next turn's first resolution
    // does not draw.
    s.advance_to_active_step(1, StepKind::Main);
    let hand_now = s.zone_size(0, ZoneType::Hand);
    s.game_mut().create_token("token.ally", PlayerId(0));
    resolve_until_priority(&mut s);
    assert_eq!(s.life(0), life_before + 4);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand_now);
}

#[test]
fn spirit_tokens_cannot_block_or_be_blocked_by_nonspirits() {
    for spirit_attacking in [false, true] {
        let mut s = five_color_setup(&["Gnarled Professor"]);
        s.game_mut().create_token("token.spirit", PlayerId(0));
        s.game_mut().create_token("token.spirit", PlayerId(1));
        let spirit = s.battlefield_permanents_named(0, "Spirit Token")[0];
        let defender = s.battlefield_permanents_named(1, "Spirit Token")[0];
        let ordinary = s.force_permanent_on_battlefield(0, "Gnarled Professor");
        let other = s.force_permanent_on_battlefield(1, "Gnarled Professor");
        for id in [spirit, ordinary] {
            s.game_mut().state.permanents[id]
                .as_mut()
                .unwrap()
                .without_continuous_control = false;
        }
        s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        s.pass_priority();
        s.pass_priority();
        let attacker = if spirit_attacking { spirit } else { ordinary };
        for _ in 0..2 {
            if s.action_space().kind != ActionSpaceKind::DeclareAttacker {
                break;
            }
            let index = s.action_space().actions.iter().position(|action| matches!(
            action,
            Action::DeclareAttacker { permanent, attack, .. } if (*permanent == attacker) == attack.is_some()
        )).unwrap();
            s.step_action(index);
        }
        s.advance_to_active_step(0, StepKind::DeclareBlockers);
        let mut checked = 0;
        while s.action_space().kind == ActionSpaceKind::DeclareBlocker {
            let blocker = s
                .action_space()
                .actions
                .iter()
                .find_map(|a| {
                    if let Action::DeclareBlocker { blocker, .. } = a {
                        Some(*blocker)
                    } else {
                        None
                    }
                })
                .unwrap();
            let allowed =
                s.action_space().actions.iter().any(
                    |a| matches!(a,Action::DeclareBlocker{attacker:Some(id),..} if *id==attacker),
                );
            assert_eq!(
                allowed,
                if spirit_attacking {
                    blocker == defender
                } else {
                    blocker == other
                }
            );
            checked += 1;
            s.decline_block();
        }
        assert_eq!(checked, 2);
    }
}

#[test]
fn suki_power_tracks_creature_count_and_attack_makes_a_token() {
    let mut s = Scenario::new(
        deck(&[
            ("Plains", 12),
            ("Forest", 12),
            ("Suki, Kyoshi Warrior", 8),
            ("Kyoshi Warriors", 8),
        ]),
        deck(&[("Plains", 40)]),
        331,
    );
    let suki = s.force_permanent_on_battlefield(0, "Suki, Kyoshi Warrior");
    // Alone: power = 1 (herself).
    assert_eq!(s.game().characteristics(suki).pt(), (1, 4));
    let _kyoshi = s.force_permanent_on_battlefield(0, "Kyoshi Warriors");
    assert_eq!(s.game().characteristics(suki).pt(), (2, 4));

    clear_summoning_sickness(&mut s, suki);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    // Attack with Suki only.
    let mut attacked = false;
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        let space = s.action_space().clone();
        let attack_suki = space.actions.iter().position(|action| {
        matches!(action, Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == suki)
    });
        match attack_suki {
            Some(index) => {
                s.step_action(index);
                attacked = true;
            }
            None => s.decline_attack(),
        }
    }
    assert!(attacked, "Suki should attack");
    s.pass_priority();
    s.pass_priority(); // attack trigger resolves: tapped-and-attacking token

    let allies = s.battlefield_permanents_named(0, "Ally Token");
    assert_eq!(allies.len(), 1);
    let token = allies[0];
    assert!(permanent(&s, token).tapped);
    assert!(permanent(&s, token).attacking);
    // CDA recomputed mid-combat: 3 creatures now.
    assert_eq!(s.game().characteristics(suki).pt(), (3, 4));

    s.advance_to_active_step(0, StepKind::EndOfCombat);
    // Suki (3) + token (1) both attacked unblocked.
    s.assert_life(1, 16);
}

#[test]
fn suki_counts_a_creature_after_gaining_control_until_it_phases_out() {
    let mut s = five_color_setup(&["Suki, Kyoshi Warrior", "Gray Ogre"]);
    let suki = s.force_permanent_on_battlefield(0, "Suki, Kyoshi Warrior");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    assert_eq!(s.game().characteristics(suki).power, 1);
    until_end_of_turn(&mut s, ogre, Modification::Control);
    assert_eq!(s.game().characteristics(suki).power, 2);
    s.game_mut().phase_out([ogre]);
    assert_eq!(s.game().characteristics(suki).power, 1);
}

/// Before a token created attacking enters, its defender is unchosen (CR
/// 508.4); the pending creation still says it will attack. Doubling
/// Season and Quina make the controller order replacements, so the sentence is shown.
#[test]
fn suki_pending_token_reads_attacking_before_its_defender_is_chosen() {
    let mut s = five_color_setup(&[
        "Suki, Kyoshi Warrior",
        "Doubling Season",
        "Quina, Qu Gourmet",
    ]);
    let suki = s.force_permanent_on_battlefield(0, "Suki, Kyoshi Warrior");
    s.force_permanent_on_battlefield(0, "Doubling Season");
    s.force_permanent_on_battlefield(0, "Quina, Qu Gourmet");
    clear_summoning_sickness(&mut s, suki);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, suki);
    let mut lines = Vec::new();
    for _ in 0..40 {
        let context = s.game().decision_context(PlayerId(0));
        lines.extend(
            context
                .into_iter()
                .flat_map(|context| context.pending)
                .filter(|line| line.starts_with("Pending: create")),
        );
        let settled = s.action_space().kind == ActionSpaceKind::Priority
            && s.game().state.stack_objects.is_empty();
        if settled {
            break;
        }
        let index = s
            .action_space()
            .actions
            .iter()
            .position(|a| matches!(a, Action::PassPriority { .. }))
            .unwrap_or(0);
        s.step_action(index);
    }
    assert_eq!(
        lines.first().map(String::as_str),
        Some("Pending: create 1 tapped Ally token attacking."),
        "{lines:?}"
    );
    let allies = s.battlefield_permanents_named(0, "Ally Token");
    assert_eq!(allies.len(), 2);
    assert!(allies
        .iter()
        .all(|ally| permanent(&s, *ally).tapped && permanent(&s, *ally).attacking));
}

#[test]
fn legend_rule_recognizes_existing_lowercase_supertypes() {
    let name = "Suki, Kyoshi Warrior";
    let mut objects = ur_lessons_deck();
    objects.insert(name.into(), 2);
    let mut s = Scenario::new(objects.clone(), objects, 88);
    s.advance_to_active_step(0, StepKind::Main);
    let first = put_onto_battlefield(&mut s, 0, name);
    let second = put_onto_battlefield(&mut s, 0, name);
    let first_card = card_of(&s, first);
    let second_card = card_of(&s, second);
    s.pass_priority();
    assert_eq!(s.action_space().kind, ActionSpaceKind::LegendRule);
    let index = s
        .action_space()
        .actions
        .iter()
        .position(
            |action| matches!(action, Action::SelectCard { object, .. } if *object == second_card),
        )
        .unwrap();
    s.step_action(index);
    assert_eq!(zone_of(&s, first_card), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, second_card), Some(ZoneType::Battlefield));
}

#[test]
fn tiger_dillo_needs_another_four_power_creature_to_be_an_attacker() {
    for enabled in [false, true] {
        let mut s = five_color_setup(&["Tiger-Dillo", "Gnarled Professor"]);
        let tiger = s.force_permanent_on_battlefield(0, "Tiger-Dillo");
        s.game_mut().state.permanents[tiger]
            .as_mut()
            .unwrap()
            .without_continuous_control = false;
        if enabled {
            let other = s.force_permanent_on_battlefield(0, "Gnarled Professor");
            s.game_mut().state.permanents[other]
                .as_mut()
                .unwrap()
                .without_continuous_control = false;
        }
        s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        s.pass_priority();
        s.pass_priority();
        let mut offered = false;
        for _ in 0..3 {
            if s.action_space().kind != ActionSpaceKind::DeclareAttacker {
                break;
            }
            offered |= s.action_space().actions.iter().any(|action| {
                matches!(
                    action,
                    Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == tiger
                )
            });
            s.decline_attack();
        }
        assert_eq!(offered, enabled);
    }
}

#[test]
fn tiger_dillo_blocking_needs_another_four_power_creature() {
    for enabled in [false, true] {
        let mut s = five_color_setup(&["Tiger-Dillo", "Gray Ogre", "Master Piandao"]);
        let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let tiger = s.force_permanent_on_battlefield(1, "Tiger-Dillo");
        if enabled {
            s.force_permanent_on_battlefield(1, "Master Piandao");
        }
        s.game_mut().state.permanents[attacker]
            .as_mut()
            .unwrap()
            .without_continuous_control = false;
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        s.declare_attack();
        s.advance_to_active_step(0, StepKind::DeclareBlockers);
        let mut offered = false;
        for _ in 0..2 {
            if s.action_space().kind != ActionSpaceKind::DeclareBlocker {
                break;
            }
            offered |= s.action_space().actions.iter().any(|a| matches!(a, Action::DeclareBlocker { blocker, attacker: Some(_), .. } if *blocker == tiger));
            s.decline_block();
        }
        assert_eq!(offered, enabled);
    }
}

#[test]
fn tiger_seal_taps_at_upkeep_and_untaps_on_second_draw() {
    let mut s = Scenario::new(
        deck(&[("Island", 24), ("Tiger-Seal", 16)]),
        deck(&[("Island", 40)]),
        19,
    );
    force_lands(&mut s, 0, "Island", 1);
    s.force_card_in_hand(0, "Tiger-Seal");
    s.advance_to_active_step(0, StepKind::Main);
    cast_and_resolve(&mut s);
    let seal = s.battlefield_permanents_named(0, "Tiger-Seal")[0];
    assert!(!permanent(&s, seal).tapped);

    // Next upkeep of its controller: "At the beginning of your upkeep, tap
    // this creature." (It does not fire on the opponent's upkeep.)
    s.advance_to_active_step(1, StepKind::Draw);
    assert!(
        !permanent(&s, seal).tapped,
        "opponent's upkeep must not tap it"
    );
    s.advance_to_active_step(0, StepKind::Draw);
    assert!(
        permanent(&s, seal).tapped,
        "should be tapped by its upkeep trigger"
    );

    // The draw-step draw was this turn's first card; the second draw untaps.
    assert_eq!(s.game().state.turn.history[0].cards_drawn, 1);
    s.game_mut().draw_cards(PlayerId(0), 1);
    resolve_until_priority(&mut s);
    assert!(!permanent(&s, seal).tapped, "second draw should untap");

    // A third draw the same turn does not trigger again (it stays untapped,
    // and no new trigger goes on the stack).
    s.game_mut().draw_cards(PlayerId(0), 1);
    s.pass_priority();
    assert!(s.game().state.stack_objects.is_empty());
    assert!(s.game().state.pending_triggers.is_empty());
}

#[test]
fn tolls_limits_triggers_while_mayhem_sees_opponent_sacrifices() {
    let mut s = five_color_setup(&["Tolls of War", "Mayhem Devil"]);
    play_and_settle(&mut s, "Tolls of War");
    play_and_settle(&mut s, "Mayhem Devil");
    let clue = permanent_named(&s, "Clue Token");
    activate_first(&mut s, clue);
    spend_colorless(&mut s);
    settle_targeting_opponent(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Ally Token").len(), 1);
    assert_eq!(s.game().state.players[1].life, 19);
    s.game_mut().create_token("token.clue", PlayerId(1));
    let opponent_clue = s.battlefield_permanents_named(1, "Clue Token")[0];
    // Give the other player priority through the ordinary pass.
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    activate_first(&mut s, opponent_clue);
    spend_colorless(&mut s);
    settle_targeting_opponent(&mut s);
    assert_eq!(s.game().state.players[1].life, 18);
    assert_eq!(s.battlefield_permanents_named(0, "Ally Token").len(), 1);
}

#[test]
fn tolls_fires_once_in_a_turn_and_resets_on_the_next_turn() {
    let mut s = five_color_setup(&["Tolls of War"]);
    play_and_settle(&mut s, "Tolls of War");
    let first = permanent_named(&s, "Clue Token");
    activate_first(&mut s, first);
    settle(&mut s);
    s.game_mut().create_token("token.clue", PlayerId(0));
    let second = permanent_named(&s, "Clue Token");
    activate_first(&mut s, second);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Ally Token").len(), 1);
    s.advance_to_active_step(1, managym::flow::turn::StepKind::Main);
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    s.set_player_mana_pool(0, "2");
    s.game_mut().create_token("token.clue", PlayerId(0));
    let third = permanent_named(&s, "Clue Token");
    activate_first(&mut s, third);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Ally Token").len(), 2);
}

#[test]
fn toph_enters_earthbends_and_counts_counters_on_lands() {
    let mut s = five_color_setup(&["Toph, the Blind Bandit"]);
    let land = s.force_permanent_on_battlefield(0, "Forest");
    cast(&mut s, "Toph, the Blind Bandit");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(land)));
    settle(&mut s);
    assert_eq!(counters(&s, land), 2);
    assert_eq!(
        s.game()
            .characteristics(permanent_named(&s, "Toph, the Blind Bandit"))
            .power,
        2
    );
}

#[test]
fn treetop_creates_one_white_ally_and_can_attack_immediately() {
    let mut s = five_color_setup(&["Treetop Freedom Fighters"]);
    cast(&mut s, "Treetop Freedom Fighters");
    settle(&mut s);
    let fighter = permanent_named(&s, "Treetop Freedom Fighters");
    let allies = s.battlefield_permanents_named(0, "Ally Token");
    assert_eq!(allies.len(), 1);
    assert_eq!(s.game().characteristics(allies[0]).pt(), (1, 1));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    choose(
        &mut s,
        |a| matches!(a,Action::DeclareAttacker { permanent,attack:Some(_),.. } if *permanent==fighter),
    );
    assert!(tapped(&s, fighter));
}

#[test]
fn true_ancestry_returns_only_a_current_permanent_card_and_can_decline() {
    for take in [false, true] {
        let mut s = five_color_setup(&["True Ancestry", "Lightning Strike"]);
        let land = library_card(&s, 0, "Forest");
        let instant = library_card(&s, 0, "Lightning Strike");
        let land = move_card(&mut s, land, ZoneType::Graveyard);
        move_card(&mut s, instant, ZoneType::Graveyard);
        let object = now(&s, land);
        cast(&mut s, "True Ancestry");
        assert_eq!(s.action_space().actions.len(), 2);
        if take {
            assert!(s.choose_target(Target::GraveyardCard(object)));
        } else {
            let index = s
                .action_space()
                .actions
                .iter()
                .position(|a| matches!(a, Action::Decline { .. }))
                .unwrap();
            s.step_action(index);
        }
        settle(&mut s);
        assert_eq!(
            zone_of(&s, land),
            Some(if take {
                ZoneType::Hand
            } else {
                ZoneType::Graveyard
            })
        );
        assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 1);
    }
}

#[test]
fn ancestry_does_not_follow_a_graveyard_target_into_a_new_incarnation() {
    let mut s = five_color_setup(&["True Ancestry"]);
    let land = library_card(&s, 0, "Forest");
    let land = move_card(&mut s, land, ZoneType::Graveyard);
    let old = now(&s, land);
    cast(&mut s, "True Ancestry");
    assert!(s.choose_target(Target::GraveyardCard(old)));
    let land = move_card(&mut s, land, ZoneType::Exile);
    let land = move_card(&mut s, land, ZoneType::Graveyard);
    assert_ne!(s.game().state.live(now(&s, land)), Some(old));
    settle(&mut s);
    assert_eq!(zone_of(&s, land), Some(ZoneType::Graveyard));
    assert!(
        s.battlefield_permanents_named(0, "Clue Token").is_empty(),
        "all targets illegal: the entire spell fails to resolve"
    );
}

#[test]
fn uncle_iroh_reduces_lesson_spells_without_reducing_ordinary_spells() {
    let mut s = five_color_setup(&["Uncle Iroh", "Abandon Attachments", "Lightning Strike"]);
    s.force_permanent_on_battlefield(0, "Uncle Iroh");
    let lesson = library_card(&s, 0, "Abandon Attachments");
    let ordinary = library_card(&s, 0, "Lightning Strike");
    let lesson = move_card(&mut s, lesson, ZoneType::Hand);
    let ordinary = move_card(&mut s, ordinary, ZoneType::Hand);
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a,Action::CastSpell{object,..} if *object==lesson)));
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a,Action::CastSpell{object,..} if *object==ordinary)));
}

// Release notes: tla/firebending #1–3 (CR 702.189a, 500.4)
#[test]
fn uncle_iroh_firebending_survives_steps_and_expires_after_combat() {
    let mut s = combat_priority_setup(&["Uncle Iroh", "Lightning Bolt"]);
    let iroh = s.force_permanent_on_battlefield(0, "Uncle Iroh");
    s.game_mut().state.permanents[iroh]
        .as_mut()
        .unwrap()
        .without_continuous_control = false;
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    choose(
        &mut s,
        |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == iroh),
    );
    pass_until(&mut s, ActionSpaceKind::Priority);
    settle(&mut s);
    assert_eq!(combat_red(&s), 1);
    let mountain = permanent_named(&s, "Mountain");
    s.force_card_in_hand(0, "Lightning Bolt");
    choose(
        &mut s,
        |a| matches!(a, Action::TapForMana { permanent, .. } if *permanent == mountain),
    );
    assert_eq!(pool(&s).total(), 2);
    s.advance_to_active_step(0, StepKind::CombatDamage);
    assert_eq!(pool(&s).total(), 1, "the Mountain's red emptied");
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    assert_eq!(combat_red(&s), 1, "still spendable after damage");
    let mut spend = s.clone();
    cast(&mut spend, "Lightning Bolt");
    target_opponent(&mut spend);
    settle(&mut spend);
    assert_eq!(spend.life(1), 13, "Iroh's combat damage and the Bolt");
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(combat_red(&s), 0);
}

#[test]
fn merchant_search_returns_the_exact_source_even_on_failure_to_find() {
    for search in [false, true] {
        let mut s = five_color_setup(&["Unlucky Cabbage Merchant"]);
        let merchant = play_and_settle(&mut s, "Unlucky Cabbage Merchant");
        let food = permanent_named(&s, "Food Token");
        s.set_player_mana_pool(0, "2");
        activate_first(&mut s, food);
        pass_until(&mut s, ActionSpaceKind::Modal);
        choose(
            &mut s,
            |a| matches!(a,Action::ChooseMode {mode,..} if *mode==usize::from(!search)),
        );
        if search {
            assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
            let owner = managym::agent::observation::Observation::for_player(s.game(), PlayerId(0));
            let other = managym::agent::observation::Observation::for_player(s.game(), PlayerId(1));
            assert!(owner
                .agent_cards
                .iter()
                .any(|c| c.zone == ZoneType::Library));
            assert!(other
                .opponent_cards
                .iter()
                .all(|c| c.zone != ZoneType::Library));
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        assert_eq!(
            zone_of(&s, merchant),
            Some(if search {
                ZoneType::Library
            } else {
                ZoneType::Battlefield
            })
        );
        assert_eq!(s.game().state.players[0].life, 23);
    }
}

#[test]
fn merchant_returns_to_its_owners_bottom_while_its_controller_shuffles() {
    let mut s = five_color_setup(&["Unlucky Cabbage Merchant"]);
    let source = s.force_permanent_on_battlefield(1, "Unlucky Cabbage Merchant");
    let merchant = s.game().state.permanents[source].as_ref().unwrap().object;
    // Model an earlier control change without changing physical ownership.
    s.game_mut().state.permanents[source]
        .as_mut()
        .unwrap()
        .controller = PlayerId(0);
    s.game_mut().create_token("token.food", PlayerId(0));
    let food = permanent_named(&s, "Food Token");
    s.set_player_mana_pool(0, "2");
    activate_first(&mut s, food);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    let merchant = now(&s, merchant);
    assert_eq!(
        s.game()
            .state
            .zones
            .zone_objects(ZoneType::Library, PlayerId(1))
            .iter()
            .next(),
        Some(&merchant)
    );
}

#[test]
fn merchant_successful_search_is_optional_and_returns_source_before_shuffle() {
    let mut s = five_color_setup(&["Unlucky Cabbage Merchant"]);
    cast(&mut s, "Unlucky Cabbage Merchant");
    settle(&mut s);
    let merchant = permanent_named(&s, "Unlucky Cabbage Merchant");
    let merchant_card = s.game().state.permanents[merchant].as_ref().unwrap().object;
    let food = permanent_named(&s, "Food Token");
    s.set_player_mana_pool(0, "2");
    activate(&mut s, food, 0);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
    let forest = library_card(&s, 0, "Forest");
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == forest),
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, merchant_card), Some(ZoneType::Library));
    let land = permanent_of(&s, forest).unwrap();
    assert!(tapped(&s, land));
    assert_eq!(s.life(0), 23);
    assert!(s.battlefield_permanents_named(0, "Food Token").is_empty());
}

#[test]
fn walltop_intervening_lesson_condition_is_checked_at_death_and_resolution() {
    for lesson_at_death in [false, true] {
        for remove_lesson in [false, true] {
            let mut s = five_color_setup(&["Walltop Sentries", "Firebending Lesson"]);
            let sentries = s.force_permanent_on_battlefield(0, "Walltop Sentries");
            let key = keywords(&s, sentries);
            assert!(key.has(Keyword::Reach) && key.has(Keyword::Deathtouch));
            let lesson = library_card(&s, 0, "Firebending Lesson");
            if lesson_at_death {
                move_card(&mut s, lesson, ZoneType::Graveyard);
            }
            let before = s.life(0);
            let source = s.game().state.permanents[sentries].as_ref().unwrap().object;
            move_card(&mut s, source, ZoneType::Graveyard);
            s.game_mut().scenario_refresh_priority().unwrap();
            assert_eq!(
                s.game().state.pending_triggers.len() + s.game().state.stack_objects.len(),
                usize::from(lesson_at_death)
            );
            // No retroactive trigger if the Lesson arrives after death. An
            // intervening-if trigger also checks again when it resolves.
            move_card(
                &mut s,
                lesson,
                if remove_lesson {
                    ZoneType::Exile
                } else {
                    ZoneType::Graveyard
                },
            );
            if !s.game().state.pending_triggers.is_empty() {
                s.pass_priority();
            }
            settle(&mut s);
            assert_eq!(
                s.life(0),
                before
                    + if lesson_at_death && !remove_lesson {
                        2
                    } else {
                        0
                    }
            );
        }
    }
}

#[test]
fn wandering_musicians_pump_all_own_creatures_for_the_turn() {
    let mut s = five_color_setup(&["Wandering Musicians", "Gray Ogre"]);
    let band = s.force_permanent_on_battlefield(0, "Wandering Musicians");
    let own = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let other = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut().state.permanents[band]
        .as_mut()
        .unwrap()
        .without_continuous_control = false;
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    choose(
        &mut s,
        |a| matches!(a,Action::DeclareAttacker{permanent,attack:Some(_),..} if *permanent==band),
    );
    // Decline the remaining fixture creature's attack.
    if s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        choose(&mut s, |a| {
            matches!(a, Action::DeclareAttacker { attack: None, .. })
        });
    }
    pass_until(&mut s, ActionSpaceKind::Priority);
    settle(&mut s);
    assert_eq!(s.game().characteristics(band).pt(), (3, 5));
    assert_eq!(s.game().characteristics(own).power, 3);
    assert_eq!(s.game().characteristics(other).power, 2);
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(own).power, 2);
}

#[test]
fn wartime_protestors_haste_grant_is_temporary_and_only_for_other_own_allies() {
    let mut s = five_color_setup(&["Wartime Protestors", "Gray Ogre", "Pretending Poxbearers"]);
    cast(&mut s, "Wartime Protestors");
    settle(&mut s);
    let protestors = permanent_named(&s, "Wartime Protestors");
    assert_eq!(counters(&s, protestors), 0);
    cast(&mut s, "Gray Ogre");
    settle(&mut s);
    let nonally = permanent_named(&s, "Gray Ogre");
    assert_eq!(counters(&s, nonally), 0);
    cast(&mut s, "Pretending Poxbearers");
    settle(&mut s);
    let ally = permanent_named(&s, "Pretending Poxbearers");
    assert_eq!(counters(&s, ally), 1);
    assert!(keywords(&s, ally).has(Keyword::Haste));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    let mut attackers = Vec::new();
    for _ in 0..3 {
        if s.action_space().kind != ActionSpaceKind::DeclareAttacker {
            break;
        }
        for action in &s.action_space().actions {
            if let Action::DeclareAttacker {
                permanent,
                attack: Some(_),
                ..
            } = action
            {
                attackers.push(*permanent);
            }
        }
        s.decline_attack();
    }
    assert!(attackers.contains(&protestors));
    assert!(attackers.contains(&ally));
    assert!(!attackers.contains(&nonally));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!keywords(&s, ally).has(Keyword::Haste));
    assert!(keywords(&s, protestors).has(Keyword::Haste));
    assert_eq!(counters(&s, ally), 1);
}

#[test]
fn wartime_granted_haste_enables_tap_cost_without_erasing_summoning_sickness() {
    let mut s = five_color_setup(&["Wartime Protestors", "Deserter's Disciple", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Wartime Protestors");
    let target = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Deserter's Disciple");
    settle(&mut s);
    let disciple = permanent_named(&s, "Deserter's Disciple");
    activate(&mut s, disciple, 0);
    assert!(s.choose_target(Target::Permanent(target)));
    settle(&mut s);
    assert!(tapped(&s, disciple));
    assert!(
        s.game().state.permanents[disciple]
            .as_ref()
            .unwrap()
            .without_continuous_control
    );
    s.advance_to_active_step(1, StepKind::Main);
    // Model an untap after the grant expires; age has not changed on an
    // opponent's turn, so the tap-symbol ability must again be unavailable.
    s.game_mut().state.permanents[disciple]
        .as_mut()
        .unwrap()
        .tapped = false;
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == disciple)));
}

#[test]
fn water_tribe_captain_pays_five_and_buffs_only_own_creatures_until_cleanup() {
    let mut s = five_color_setup(&["Water Tribe Captain", "Gray Ogre"]);
    let captain = s.force_permanent_on_battlefield(0, "Water Tribe Captain");
    let own = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let other = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "4");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == captain)));
    s.set_player_mana_pool(0, "5");
    activate(&mut s, captain, 0);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    settle(&mut s);
    assert_eq!(s.game().characteristics(captain).pt(), (4, 4));
    assert_eq!(s.game().characteristics(own).pt(), (3, 3));
    assert_eq!(s.game().characteristics(other).power, 2);
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(captain).power, 3);
    assert_eq!(s.game().characteristics(own).power, 2);
}

fn rallier_deck() -> BTreeMap<String, usize> {
    deck(&[
        ("Forest", 20),
        ("Water Tribe Rallier", 12),
        ("Badgermole Cub", 8),
    ])
}

// Release notes: tla/waterbend #5 (CR 701.67a, 302.6)
#[test]
fn waterbend_pays_entirely_with_creature_taps() {
    let mut s = Scenario::new(rallier_deck(), deck(&[("Plains", 40)]), 81);
    let rallier = s.force_permanent_on_battlefield(0, "Water Tribe Rallier");
    let mut creatures = vec![rallier];
    for _ in 0..4 {
        creatures.push(s.force_permanent_on_battlefield(0, "Water Tribe Rallier"));
    }
    clear_hand(&mut s, 0);
    s.advance_to_active_step(0, StepKind::Main);

    // The same activation needs all five waterbend contributions in either mode.
    let mut automatic = s.game().clone();
    automatic.mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let activation = automatic
        .action_space()
        .unwrap()
        .actions
        .iter()
        .position(|action| action.action_type() == ActionType::PriorityActivateAbility)
        .unwrap();
    automatic.step(activation).unwrap();
    assert_eq!(automatic.state.stack_objects.len(), 1);
    assert!(creatures
        .iter()
        .all(|id| automatic.state.permanents[*id].as_ref().unwrap().tapped));

    assert!(s.take_action_by_type(ActionType::PriorityActivateAbility));
    for expected_remaining in (0..5).rev() {
        let space = s.action_space().clone();
        assert_eq!(space.kind, ActionSpaceKind::Waterbend);
        let instruction = s.game().decision_context(PlayerId(0)).unwrap().instruction;
        assert!(
            instruction.contains("a creature or artifact tapped for waterbend"),
            "{instruction}"
        );
        // No mana available: only tap actions.
        assert!(space
            .actions
            .iter()
            .all(|action| action.action_type() == ActionType::TapForCost));
        assert!(s.take_action_by_type(ActionType::TapForCost));
        if expected_remaining > 0 {
            assert_eq!(s.action_space().kind, ActionSpaceKind::Waterbend);
        }
    }
    // All five creatures tapped; ability on the stack.
    for creature in &creatures {
        assert!(permanent(&s, *creature).tapped);
    }
    assert_eq!(s.game().state.stack_objects.len(), 1);
    s.pass_priority();
    s.pass_priority();

    // Look at the top four, may put a creature with power <= 3 into hand.
    let space = s.action_space().clone();
    assert_eq!(space.kind, ActionSpaceKind::LookAndSelect);
    assert_eq!(
        space.actions.last().map(Action::action_type),
        Some(ActionType::DeclineChoice),
        "the reveal is optional"
    );
    let top4: Vec<ObjectId> = library(&s, 0).iter().rev().take(4).copied().collect();
    // Selectable cards are exactly the creatures with power <= 3 among them.
    let selectable = space
        .actions
        .iter()
        .filter(|action| action.action_type() == ActionType::SelectCard)
        .count();
    let matching = top4
        .iter()
        .filter(|object| {
            let object = &s.game().state[**object];
            object.types.is_creature() && object.power.unwrap_or(0) <= 3
        })
        .count();
    assert_eq!(selectable, matching);

    if selectable > 0 {
        let hand_before = hand(&s, 0).len();
        assert!(s.take_action_by_type(ActionType::SelectCard));
        assert_eq!(hand(&s, 0).len(), hand_before + 1);
    } else {
        assert!(s.take_action_by_type(ActionType::DeclineChoice));
    }
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
}

#[test]
fn waterbend_taps_do_not_trigger_badgermole_cub() {
    let mut s = Scenario::new(rallier_deck(), deck(&[("Plains", 40)]), 82);
    let rallier = s.force_permanent_on_battlefield(0, "Water Tribe Rallier");
    let cub = s.force_permanent_on_battlefield(0, "Badgermole Cub");
    force_lands(&mut s, 0, "Forest", 3);
    clear_hand(&mut s, 0);
    s.advance_to_active_step(0, StepKind::Main);

    assert!(s.take_action_by_type(ActionType::PriorityActivateAbility));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Waterbend);
    // Two creature taps pay {2} without producing mana.
    assert!(s.choose_waterbend_tap(rallier));
    assert!(s.choose_waterbend_tap(cub));
    assert_eq!(
        s.game().state.players[0].mana_pool.total(),
        0,
        "waterbend is not tapping for mana"
    );
    // All three forests are still needed for the remaining {3}.
    assert!(s.take_action_by_type(ActionType::PayCost));
    let untapped_forests = s
        .battlefield_permanents_named(0, "Forest")
        .iter()
        .filter(|id| !permanent(&s, **id).tapped)
        .count();
    assert_eq!(untapped_forests, 0);
    assert_eq!(s.game().state.stack_objects.len(), 1);
}

#[test]
fn rallier_reveals_only_the_selected_card_and_can_decline() {
    for take in [false, true] {
        let mut s = five_color_setup(&["Water Tribe Rallier", "Gray Ogre", "Wall of Stone"]);
        let rallier = s.force_permanent_on_battlefield(0, "Water Tribe Rallier");
        let top = pin_top(&mut s, &["Forest", "Gray Ogre", "Wall of Stone", "Island"]);
        s.set_player_mana_pool(0, "5");
        activate(&mut s, rallier, 0);
        // Paying in mana is a deliberate waterbend choice.
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        assert!(s
            .action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::SelectCard { object, .. } if *object == top[1])));
        assert!(!s
            .action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::SelectCard { object, .. } if *object == top[0])));
        let other = Observation::for_player(s.game(), PlayerId(1));
        assert!(other
            .opponent_cards
            .iter()
            .all(|c| c.zone != ZoneType::Library));
        choose(&mut s, |a| {
            if take {
                matches!(a, Action::SelectCard { object, .. } if *object == top[1])
            } else {
                matches!(a, Action::Decline { .. })
            }
        });
        settle(&mut s);
        let other = Observation::for_player(s.game(), PlayerId(1));
        let definition = current_object(&s, top[1]).definition_id.0;
        assert_eq!(
            other
                .opponent
                .known_hand
                .get(&definition)
                .copied()
                .unwrap_or(0),
            u32::from(take)
        );
        assert_eq!(s.zone_size(0, ZoneType::Hand), usize::from(take));
        let library = s
            .game()
            .state
            .zones
            .zone_objects(ZoneType::Library, PlayerId(0));
        for id in &top {
            if !take || *id != top[1] {
                assert!(library
                    .iter()
                    .take(4 - usize::from(take))
                    .any(|object| object == id));
            }
        }
    }
}

/// Cast Waterbending Lesson with `names` in play, refill the pool, and stop at
/// its optional waterbend payment after it drew three cards.
fn lesson_payment(names: &[&str], pool: &str) -> (Scenario, ObjectId, usize) {
    lesson_payment_with(names, pool, |_| {})
}

fn lesson_payment_with(
    names: &[&str],
    pool: &str,
    before_resolve: impl FnOnce(&mut Scenario),
) -> (Scenario, ObjectId, usize) {
    let mut s = five_color_setup(names);
    for name in names.iter().filter(|name| **name != "Waterbending Lesson") {
        enter_and_settle(&mut s, name);
        if *name == "Great Divide Guide" {
            ready(&mut s, name);
        }
    }
    let before = s.zone_size(0, ZoneType::Hand);
    let spell = cast(&mut s, "Waterbending Lesson");
    if s.action_space().kind == ActionSpaceKind::PayOrNot {
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    }
    spend_colorless(&mut s);
    before_resolve(&mut s);
    s.set_player_mana_pool(0, pool);
    pass_until(&mut s, ActionSpaceKind::Waterbend);
    assert_eq!(s.zone_size(0, ZoneType::Hand), before + 3);
    (s, spell, before)
}

#[test]
fn waterbend_lesson_draws_before_optional_payment_and_taps_without_mana() {
    let mut s = five_color_setup(&[
        "Waterbending Lesson",
        "Hermitic Herbalist",
        "Prophetic Prism",
    ]);
    enter_and_settle(&mut s, "Hermitic Herbalist");
    enter_and_settle(&mut s, "Prophetic Prism");
    let before = s.game().state.zones.size(ZoneType::Hand, PlayerId(0));
    let spell = cast(&mut s, "Waterbending Lesson");
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Waterbend);
    assert_eq!(
        s.game().state.zones.size(ZoneType::Hand, PlayerId(0)),
        before + 3
    );
    assert_choice_contract(&s);
    for name in ["Hermitic Herbalist", "Prophetic Prism"] {
        let source = permanent_named(&s, name);
        choose(
            &mut s,
            |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == source),
        );
    }
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
    assert_eq!(
        s.game().state.zones.size(ZoneType::Hand, PlayerId(0)),
        before + 3
    );
}

#[test]
fn waterbend_cannot_partially_pay_then_discard() {
    let mut s = five_color_setup(&["Waterbending Lesson", "Prophetic Prism"]);
    enter_and_settle(&mut s, "Prophetic Prism");
    cast(&mut s, "Waterbending Lesson");
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Waterbend);
    s.set_player_mana_pool(0, "1");
    let prism = permanent_named(&s, "Prophetic Prism");
    choose(
        &mut s,
        |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == prism),
    );
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::Decline { .. })));
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
}

#[test]
fn optional_lesson_all_mana_mixed_and_all_taps_keep_the_same_continuation() {
    for taps in 0..=2 {
        let (mut s, spell, before) = lesson_payment(
            &[
                "Waterbending Lesson",
                "Prophetic Prism",
                "Hermitic Herbalist",
            ],
            ["2", "1", "0"][taps],
        );
        assert_choice_contract(&s);
        for name in ["Prophetic Prism", "Hermitic Herbalist"].iter().take(taps) {
            let source = permanent_named(&s, name);
            choose(
                &mut s,
                |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == source),
            );
            assert_choice_contract(&s);
        }
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        assert_eq!(s.zone_size(0, ZoneType::Hand), before + 3);
        assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
        assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    }
}

#[test]
fn optional_lesson_without_resources_only_declines_then_discards_one_drawn_card() {
    let (mut s, spell, before) = lesson_payment(&["Waterbending Lesson"], "0");
    assert_eq!(
        s.action_space().actions,
        vec![Action::Decline {
            player: PlayerId(0)
        }]
    );
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
    assert_choice_contract(&s);
    let other = managym::agent::observation::Observation::for_player(s.game(), PlayerId(1));
    assert!(!other
        .opponent_cards
        .iter()
        .any(|c| c.zone == ZoneType::Hand));
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    assert_eq!(s.zone_size(0, ZoneType::Hand), before + 2);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
}

#[test]
fn optional_lesson_does_not_offer_a_tap_without_a_complete_payment() {
    let (s, _, _) = lesson_payment(&["Waterbending Lesson", "Prophetic Prism"], "0");
    assert_eq!(
        s.action_space().actions,
        vec![Action::Decline {
            player: PlayerId(0)
        }]
    );
}

#[test]
fn committed_optional_payment_resumes_after_granted_chosen_color_mana() {
    let (mut s, spell, before) = lesson_payment(
        &[
            "Waterbending Lesson",
            "Great Divide Guide",
            "Prophetic Prism",
        ],
        "0",
    );
    // Mana abilities happen before waterbend taps (CR 608.2g / 601.2g-h).
    activate_named(&mut s, "Great Divide Guide", 0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    assert_choice_contract(&s);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 4, .. }));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Waterbend);
    assert_choice_contract(&s);
    let prism = permanent_named(&s, "Prophetic Prism");
    choose(
        &mut s,
        |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == prism),
    );
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::Decline { .. } | Action::ActivateAbility { .. })));
    assert_choice_contract(&s);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert_eq!(s.zone_size(0, ZoneType::Hand), before + 3);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
    for name in ["Prophetic Prism", "Great Divide Guide"] {
        assert!(
            s.game().state.permanents[permanent_named(&s, name)]
                .as_ref()
                .unwrap()
                .tapped
        );
    }
}

#[test]
fn optional_decline_retains_mana_activation_costs_and_chosen_output() {
    let (mut s, _, before) = lesson_payment(&["Waterbending Lesson", "Prophetic Prism"], "1");
    activate_named(&mut s, "Prophetic Prism", 0);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    assert_choice_contract(&s);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    assert_eq!(s.zone_size(0, ZoneType::Hand), before + 2);
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("U"));
    assert!(
        s.game().state.permanents[permanent_named(&s, "Prophetic Prism")]
            .as_ref()
            .unwrap()
            .tapped
    );
}

#[test]
fn waterbend_and_mana_floats_have_distinct_bonus_accounting() {
    use managym::state::{
        ability::Actor,
        card::{TriggeredManaAbility, TriggeredManaOutput},
        predicate::CardPredicate,
    };

    for with_artifact in [false, true] {
        let names = if with_artifact {
            vec![
                "Waterbending Lesson",
                "Hermitic Herbalist",
                "Prophetic Prism",
            ]
        } else {
            vec!["Waterbending Lesson", "Hermitic Herbalist"]
        };
        let mut s = five_color_setup(&names);
        for name in names.iter().filter(|name| **name != "Waterbending Lesson") {
            enter_and_settle(&mut s, name);
        }
        ready(&mut s, "Hermitic Herbalist");
        let herbalist = permanent_named(&s, "Hermitic Herbalist");
        let source_object = s.game().state.permanents[herbalist]
            .as_ref()
            .unwrap()
            .object;
        s.game_mut().state[source_object]
            .triggered_mana_abilities
            .push(TriggeredManaAbility {
                who: Actor::You,
                enchanted: false,
                predicate: CardPredicate::creature(),
                output: TriggeredManaOutput::Fixed(Mana::parse("G")),
            });
        s.set_player_mana_pool(0, "3U");
        cast(&mut s, "Waterbending Lesson");
        if s.action_space().kind == ActionSpaceKind::PayOrNot {
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        }
        s.set_player_mana_pool(0, "0");
        pass_until(&mut s, ActionSpaceKind::Waterbend);
        assert_eq!(
            s.action_space().actions.iter().any(
                |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == herbalist)
            ),
            with_artifact
        );
        if with_artifact {
            choose(
                &mut s,
                |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == herbalist),
            );
            assert_eq!(
                s.game().state.players[0].mana_pool.total(),
                0,
                "waterbend never fires a mana bonus"
            );
            let prism = permanent_named(&s, "Prophetic Prism");
            assert!(!s.action_space().actions.iter().any(
                |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == prism)
            ));
            choose(
                &mut s,
                |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == prism),
            );
        } else {
            activate_named(&mut s, "Hermitic Herbalist", 0);
            assert_eq!(
                s.game().state.players[0].mana_pool.total(),
                0,
                "the bonus waits for the ability to produce mana (CR 106.12a)"
            );
            choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
            assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("GU"));
        }
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    }
}

/// A waterbend paid as an effect resolves lists its taps to the payer as a
/// waterbend cost paid while casting does: Waterbending Lesson's "discard a
/// card unless you waterbend {2}".
#[test]
fn waterbending_lesson_resolution_payment_names_the_creature_tapped() {
    // Two helpers, so {2} is payable with an empty pool and the tap is offered.
    let mut s = five_color_setup(&["Waterbending Lesson", "Gray Ogre", "Hill Giant"]);
    for name in ["Gray Ogre", "Hill Giant"] {
        enter_and_settle(&mut s, name);
        ready(&mut s, name);
    }
    let ogre = permanent_named(&s, "Gray Ogre");
    s.set_player_mana_pool(0, "3U");
    cast(&mut s, "Waterbending Lesson");
    if s.action_space().kind == ActionSpaceKind::PayOrNot {
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    }
    s.set_player_mana_pool(0, "0");
    pass_until(&mut s, ActionSpaceKind::Waterbend);
    assert!(s
        .game()
        .decision_context(PlayerId(0))
        .unwrap()
        .paid
        .is_empty());
    choose(
        &mut s,
        |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == ogre),
    );
    let context = s.game().decision_context(PlayerId(0)).unwrap();
    assert_eq!(context.stage, "resolution_payment");
    let [paid] = context.paid.as_slice() else {
        panic!("one tap: {:?}", context.paid)
    };
    assert_eq!(paid.phrase, "tapped Gray Ogre to waterbend");
    assert_eq!(paid.object.as_ref().unwrap().label, "Gray Ogre");
}

/// A mana ability's own cost, paid inside Waterbending Lesson's resolving
/// payment, suspends a decision of its own before any waterbend tap
/// (CR 605.3a, CR 608.2g).
#[test]
fn a_mana_ability_paid_inside_a_waterbending_lesson_shows_its_own_cost() {
    let (mut s, _, _) = lesson_payment_with(
        &[
            "Waterbending Lesson",
            "Prophetic Prism",
            "Callous Inspector",
            "Tireless Provisioner",
        ],
        "0",
        |s| {
            s.game_mut().create_token("token.treasure", PlayerId(0));
        },
    );
    // The Prism's own {1} is a decision inside the Lesson's payment: its
    // context is the Prism's cost, with nothing of it paid yet (CR 605.3a).
    activate_named(&mut s, "Prophetic Prism", 0);
    assert_ne!(s.action_space().kind, ActionSpaceKind::Waterbend);
    let context = s.game().decision_context(PlayerId(0)).unwrap();
    assert_eq!(
        context
            .source
            .0
            .as_ref()
            .map(|source| source.label.as_str()),
        Some("Prophetic Prism")
    );
    assert!(context.paid.is_empty(), "{:?}", context.paid);
    // Paying Prism's {1} with the Treasure resumes the Lesson's payment, and
    // tapping Callous Inspector to waterbend records the tap and closes mana
    // abilities (CR 608.2g / 601.2g-h).
    activate_named(&mut s, "Treasure Token", 0);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 4, .. }));
    let creature = permanent_named(&s, "Callous Inspector");
    choose(
        &mut s,
        |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == creature),
    );
    let context = s.game().decision_context(PlayerId(0)).unwrap();
    let [paid] = context.paid.as_slice() else {
        panic!("one tap: {:?}", context.paid)
    };
    assert_eq!(paid.phrase, "tapped Callous Inspector to waterbend");
}

#[test]
fn committed_optional_payment_resumes_after_two_nested_mana_decisions() {
    let (mut s, lesson, drawn) = lesson_payment_with(
        &[
            "Waterbending Lesson",
            "Prophetic Prism",
            "Callous Inspector",
            "Tireless Provisioner",
        ],
        "0",
        |s| {
            s.game_mut().create_token("token.treasure", PlayerId(0));
        },
    );
    // Mana abilities happen before waterbend taps (CR 608.2g / 601.2g-h).
    activate_named(&mut s, "Prophetic Prism", 0);
    activate_named(&mut s, "Treasure Token", 0);
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "only the resolving Lesson is on the stack"
    );
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 4, .. }));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Waterbend);
    let creature = permanent_named(&s, "Callous Inspector");
    choose(
        &mut s,
        |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == creature),
    );
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::Decline { .. } | Action::ActivateAbility { .. })));
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert_eq!(s.zone_size(0, ZoneType::Hand), drawn + 3);
    assert_eq!(zone_of(&s, lesson), Some(ZoneType::Graveyard));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
}

/// "Costs {1} less for each Island you control" applies to the generic part
/// as the ability is activated.
#[test]
fn waterbending_scroll_draws_for_one_less_per_island() {
    let mut s = five_color_setup(&["Waterbending Scroll"]);
    let scroll = s.force_permanent_on_battlefield(0, "Waterbending Scroll");
    for _ in 0..4 {
        s.force_permanent_on_battlefield(0, "Island");
    }
    s.force_permanent_on_battlefield(1, "Island");
    for island in s.battlefield_permanents_named(0, "Island") {
        s.game_mut().state.permanents[island]
            .as_mut()
            .unwrap()
            .tapped = true;
    }
    s.set_player_mana_pool(0, "1");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, scroll));
    s.set_player_mana_pool(0, "2");
    let hand = s.zone_size(0, ZoneType::Hand);
    activate(&mut s, scroll, 0);
    assert_eq!(pool(&s).total(), 0);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
    assert!(s.game().state.permanents[scroll].as_ref().unwrap().tapped);
}

#[test]
fn white_lotus_hideout_restricts_to_lessons_and_shrines_and_filters_for_one() {
    let lesson_or_shrine = ManaRestriction::spell(["Lesson", "Shrine"]);
    let mut s = five_color_setup(&[
        "White Lotus Hideout",
        "Firebending Lesson",
        "Crescent Island Temple",
        "Lightning Bolt",
        "Gray Ogre",
    ]);
    s.allow_priority_floats();
    let hideout = s.force_permanent_on_battlefield(0, "White Lotus Hideout");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    assert_eq!(
        s.game().producible_mana(PlayerId(0)).mana,
        [0, 0, 0, 0, 0, 1]
    );
    s.set_player_mana_pool(0, "");
    activate(&mut s, hideout, 0);
    choose_mode(&mut s, 3);
    assert_eq!(
        pool(&s).restricted_of(&lesson_or_shrine),
        [0, 0, 0, 1, 0, 0]
    );
    let shrine = ManaCost {
        purpose: SpendingContext::cast(["Shrine"], []),
        ..ManaCost::parse("R")
    };
    assert!(pool(&s).can_pay(&shrine));
    assert!(!pool(&s).can_pay(&ManaCost {
        purpose: SpendingContext::ability(["Shrine"]),
        ..ManaCost::parse("1")
    }));
    let lesson = library_card(&s, 0, "Firebending Lesson");
    let strike = library_card(&s, 0, "Lightning Bolt");
    let lesson = move_card(&mut s, lesson, ZoneType::Hand);
    let strike = move_card(&mut s, strike, ZoneType::Hand);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, lesson));
    assert!(!can_cast(&s, strike));
    force_lands(&mut s, 0, "Island", 3);
    let temple = cast(&mut s, "Crescent Island Temple");
    settle(&mut s);
    assert_eq!(zone_of(&s, temple), Some(ZoneType::Battlefield));
    assert_eq!(pool(&s).total(), 0);

    let mut s = five_color_setup(&["White Lotus Hideout"]);
    s.allow_priority_floats();
    let hideout = s.force_permanent_on_battlefield(0, "White Lotus Hideout");
    s.set_player_mana_pool(0, "C");
    activate(&mut s, hideout, 1);
    choose_mode(&mut s, 1);
    assert_eq!(pool(&s).mana, [0, 1, 0, 0, 0, 0]);
    assert!(pool(&s).classes().is_empty());
}

#[test]
fn anthem_buffs_other_allies_only() {
    let mut s = Scenario::new(
        deck(&[
            ("Plains", 16),
            ("White Lotus Reinforcements", 8),
            ("Kyoshi Warriors", 8),
            ("Otter-Penguin", 8),
        ]),
        deck(&[("Plains", 24), ("Kyoshi Warriors", 16)]),
        321,
    );
    let anthem = s.force_permanent_on_battlefield(0, "White Lotus Reinforcements");
    let kyoshi = s.force_permanent_on_battlefield(0, "Kyoshi Warriors");
    let penguin = s.force_permanent_on_battlefield(0, "Otter-Penguin");
    let enemy_ally = s.force_permanent_on_battlefield(1, "Kyoshi Warriors");

    // Other Ally you control: 3/3 -> 4/4.
    assert_eq!(s.game().characteristics(kyoshi).pt(), (4, 4));
    // Not itself ("other").
    assert_eq!(s.game().characteristics(anthem).pt(), (2, 3));
    // Not a non-Ally.
    assert_eq!(s.game().characteristics(penguin).pt(), (2, 1));
    // Not an opponent's Ally.
    assert_eq!(s.game().characteristics(enemy_ally).pt(), (3, 3));
}

#[test]
fn two_anthems_buff_each_other_and_stack() {
    let mut s = Scenario::new(
        deck(&[
            ("Plains", 16),
            ("White Lotus Reinforcements", 12),
            ("Kyoshi Warriors", 12),
        ]),
        deck(&[("Plains", 40)]),
        322,
    );
    let a1 = s.force_permanent_on_battlefield(0, "White Lotus Reinforcements");
    let a2 = s.force_permanent_on_battlefield(0, "White Lotus Reinforcements");
    let kyoshi = s.force_permanent_on_battlefield(0, "Kyoshi Warriors");

    // Each anthem is an "other Ally" for the other one.
    assert_eq!(s.game().characteristics(a1).pt(), (3, 4));
    assert_eq!(s.game().characteristics(a2).pt(), (3, 4));
    // The Kyoshi gets both anthems: 3/3 -> 5/5.
    assert_eq!(s.game().characteristics(kyoshi).pt(), (5, 5));
}

#[test]
fn layers_compose_counters_anthem_and_until_eot() {
    let mut s = Scenario::new(
        deck(&[
            ("Plains", 12),
            ("White Lotus Reinforcements", 8),
            ("Kyoshi Warriors", 8),
            ("Yip Yip!", 12),
        ]),
        deck(&[("Plains", 40)]),
        324,
    );
    let _anthem = s.force_permanent_on_battlefield(0, "White Lotus Reinforcements");
    let kyoshi = s.force_permanent_on_battlefield(0, "Kyoshi Warriors");
    set_counters(&mut s, kyoshi, CounterKind::PlusOnePlusOne, 1);
    force_lands(&mut s, 0, "Plains", 1);
    clear_hand(&mut s, 0);
    s.force_card_in_hand(0, "Yip Yip!");
    s.advance_to_active_step(0, StepKind::Main);

    cast_only(&mut s);
    assert!(s.choose_target(Target::Permanent(kyoshi)));
    s.pass_priority();
    s.pass_priority();

    // 3/3 base + anthem (+1/+1) + counter (+1/+1) + Yip Yip (+2/+2) = 7/7.
    assert_eq!(s.game().characteristics(kyoshi).pt(), (7, 7));
    // Until-EOT part expires at cleanup; statics and counters persist.
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(s.game().characteristics(kyoshi).pt(), (5, 5));
}

#[test]
fn yip_yip_buffs_and_grants_flying_to_allies_only() {
    let mut s = Scenario::new(
        deck(&[
            ("Plains", 16),
            ("Yip Yip!", 12),
            ("Kyoshi Warriors", 6),
            ("Otter-Penguin", 6),
        ]),
        deck(&[("Plains", 40)]),
        371,
    );
    let kyoshi = s.force_permanent_on_battlefield(0, "Kyoshi Warriors");
    let penguin = s.force_permanent_on_battlefield(0, "Otter-Penguin");
    force_lands(&mut s, 0, "Plains", 2);
    clear_hand(&mut s, 0);
    force_new_card_in_hand(&mut s, 0, "Yip Yip!");
    force_new_card_in_hand(&mut s, 0, "Yip Yip!");
    s.advance_to_active_step(0, StepKind::Main);

    // On the Ally: +2/+2 and flying.
    cast_only(&mut s);
    assert!(s.choose_target(Target::Permanent(kyoshi)));
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.game().characteristics(kyoshi).pt(), (5, 5));
    assert!(keywords(&s, kyoshi).has(Keyword::Flying));

    // The granted keyword is agent-visible: the permanent entry and the
    // battlefield card entry both carry the layered keywords (flying, which
    // Kyoshi Warriors does not print).
    let obs = Observation::new(s.game(), &[]);
    let kyoshi_object_id = permanent(&s, kyoshi).id.0 as i32;
    let kyoshi_perm = obs
        .agent_permanents
        .iter()
        .chain(obs.opponent_permanents.iter())
        .find(|perm| perm.id == kyoshi_object_id)
        .expect("Kyoshi Warriors permanent should be observable");
    assert!(
        kyoshi_perm.keywords.has(Keyword::Flying),
        "granted flying must be encoded"
    );
    assert!(!kyoshi_perm.keywords.has(Keyword::Hexproof));
    let kyoshi_card = obs
        .object_records()
        .find(|object| object.name == "Kyoshi Warriors")
        .expect("Kyoshi Warriors card should be observable");
    assert!(
        kyoshi_card.keywords.has(Keyword::Flying),
        "battlefield card entry reads layered keywords"
    );

    // On the non-Ally: +2/+2 but no flying.
    cast_only(&mut s);
    assert!(s.choose_target(Target::Permanent(penguin)));
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.game().characteristics(penguin).pt(), (4, 3));
    assert!(!keywords(&s, penguin).has(Keyword::Flying));

    // Both wear off at cleanup.
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(s.game().characteristics(kyoshi).pt(), (3, 3));
    assert!(!keywords(&s, kyoshi).has(Keyword::Flying));
}

/// A filter cannot fund Yue by using the tap already owed to Yue herself.
/// One extra floating mana makes the same nested activation legal. The
/// filter is a mana ability, so it is asked before any waterbend tap
/// (CR 601.2g-h).
#[test]
fn yue_reserves_her_tap_through_nested_mana_payment() {
    for pool in ["1", "2"] {
        let mut s =
            five_color_unfunded_setup(&["Yue, the Moon Spirit", "Prophetic Prism", "Gray Ogre"]);
        let yue = s.force_permanent_on_battlefield(0, "Yue, the Moon Spirit");
        clear_summoning_sickness(&mut s, yue);
        let prism = s.force_permanent_on_battlefield(0, "Prophetic Prism");
        let helpers: Vec<_> = (0..3)
            .map(|_| s.force_permanent_on_battlefield(0, "Gray Ogre"))
            .collect();
        s.set_player_mana_pool(0, pool);
        s.game_mut().skip_trivial = true;
        activate(&mut s, yue, 0);
        assert!(!tapped(&s, yue), "Yue's tap is owed, not yet committed");
        let filter_offered = s.action_space().actions.iter().any(|a| {
            matches!(a, Action::ActivateAbility { permanent, ability_index: 0, .. } if *permanent == prism)
        });
        // {5}: after Prism's fee and output the pool is unchanged, Prism is
        // tapped and three helpers remain. Yue cannot pay twice.
        assert_eq!(filter_offered, pool == "2");
        if filter_offered {
            crate::support::play::command(
                &mut s,
                |a| matches!(a, Action::ActivateAbility { permanent, ability_index: 0, .. } if *permanent == prism),
            );
            assert!(tapped(&s, prism));
            assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("1"));
            crate::support::play::command(&mut s, |a| {
                matches!(a, Action::ChooseMode { mode: 4, .. })
            });
        }
        if !filter_offered {
            crate::support::play::command(
                &mut s,
                |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == prism),
            );
        }
        // The helper taps and payment left are sole actions, skipped
        // natively. No earlier tap is refunded on either continuation/fork.
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        assert!(tapped(&s, yue));
        assert!(tapped(&s, prism));
        assert!(helpers.iter().all(|helper| tapped(&s, *helper)));
        assert_eq!(s.game().state.players[0].mana_pool, Mana::default());
        assert_eq!(s.game().state.players[0].life, 20);
        assert_eq!(
            s.game().state.stack_objects.len(),
            0,
            "empty-hand Yue resolves through forced decisions"
        );
        assert_eq!(
            s.battlefield_permanents_named(0, "Prophetic Prism"),
            vec![prism]
        );
    }
}

/// The retained stall's Rumble Arena filter loses one of the five available
/// units. Its color choice cannot borrow the tap promised to Yue.
#[test]
fn yue_rejects_rumble_arena_filter_when_all_five_units_are_owed() {
    let mut s =
        five_color_unfunded_setup(&["Yue, the Moon Spirit", "Rumble Arena", "Knowledge Seeker"]);
    let yue = s.force_permanent_on_battlefield(0, "Yue, the Moon Spirit");
    clear_summoning_sickness(&mut s, yue);
    let arena = s.force_permanent_on_battlefield(0, "Rumble Arena");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    let mountain = s.force_permanent_on_battlefield(0, "Mountain");
    let seekers = [
        s.force_permanent_on_battlefield(0, "Knowledge Seeker"),
        s.force_permanent_on_battlefield(0, "Knowledge Seeker"),
    ];
    add_counters(&mut s, seekers[1], CounterKind::PlusOnePlusOne, 1);
    s.game_mut().skip_trivial = true;
    activate(&mut s, yue, 0);
    assert!(!s.action_space().actions.iter().any(|action| matches!(
        action,
        Action::ActivateAbility { permanent, ability_index: 0, .. } if *permanent == arena
    )));
    crate::support::play::command(
        &mut s,
        |action| matches!(action, Action::WaterbendTap { permanent, .. } if *permanent == seekers[0]),
    );
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    for permanent in [yue, arena, forest, mountain, seekers[0], seekers[1]] {
        assert!(tapped(&s, permanent));
    }
    assert_eq!(s.game().state.players[0].mana_pool, Mana::default());
    assert!(s.game().state.stack_objects.is_empty());
}

/// Yue's ability offers only noncreature spells from hand; the chosen spell
/// is cast for free after the ability finishes resolving.
#[test]
fn yue_casts_a_noncreature_spell_from_hand_for_free() {
    let mut s = five_color_setup(&["Yue, the Moon Spirit", "Lightning Strike", "Gray Ogre"]);
    let yue = s.force_permanent_on_battlefield(0, "Yue, the Moon Spirit");
    clear_summoning_sickness(&mut s, yue);
    let strike = library_card(&s, 0, "Lightning Strike");
    let ogre = library_card(&s, 0, "Gray Ogre");
    let strike = move_card(&mut s, strike, ZoneType::Hand);
    let ogre = move_card(&mut s, ogre, ZoneType::Hand);
    s.set_player_mana_pool(0, "5");
    activate(&mut s, yue, 0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Waterbend);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert!(s.game().state.permanents[yue].as_ref().unwrap().tapped);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    let offered: Vec<&Action> = s.action_space().actions.iter().collect();
    assert!(offered
        .iter()
        .any(|a| matches!(a, Action::SelectCard { object, .. } if *object == strike)));
    assert!(!offered
        .iter()
        .any(|a| matches!(a, Action::SelectCard { object, .. } if *object == ogre)));
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == strike),
    );
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    if s.action_space().kind == ActionSpaceKind::PayOrNot {
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    }
    assert_eq!(zone_of(&s, strike), Some(ZoneType::Stack));
    settle(&mut s);
    s.assert_life(1, 17);
}

#[test]
fn cr_401_5_yue_cast_keeps_the_next_top_hidden_through_sacrifice() {
    use managym::{
        decision::{Command, ObjectCandidateAddress},
        flow::event::GameEvent,
    };

    let mut s = five_color_setup(&[
        "Yue, the Moon Spirit",
        "Melek, Izzet Paragon",
        "Altar's Reap",
        "Darksteel Colossus",
    ]);
    let yue = s.force_permanent_on_battlefield(0, "Yue, the Moon Spirit");
    clear_summoning_sickness(&mut s, yue);
    s.force_permanent_on_battlefield(0, "Melek, Izzet Paragon");
    let colossus = s.force_permanent_on_battlefield(0, "Darksteel Colossus");
    let colossus = card_of(&s, colossus);
    let reap = move_to_hand(&mut s, "Altar's Reap");
    s.set_player_mana_pool(0, "5");
    activate(&mut s, yue, 0);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);

    let frame = s.game().semantic_decision_frame().unwrap();
    let index = s
        .action_space()
        .actions
        .iter()
        .position(|action| matches!(action, Action::SelectCard { object, .. } if *object == reap))
        .unwrap();
    let invalid = Command {
        command_id: "wrong-cast-object".into(),
        expected_revision: frame.revision,
        offer_id: frame.offers[index].id.0,
        object_preconditions: vec![ObjectCandidateAddress {
            decision_fingerprint: frame.fingerprint,
            offer_id: frame.offers[index].id.0,
            role: 0,
            candidate_id: u32::MAX,
        }],
    };
    let before = managym::search_state::witness(s.game());
    assert!(s.game_mut().execute_semantic_command(&invalid).is_err());
    assert_eq!(managym::search_state::witness(s.game()), before);
    assert_eq!(
        s.game().semantic_decision_frame().unwrap().revision,
        frame.revision
    );

    let select_reap =
        |a: &Action| matches!(a, Action::SelectCard { object, .. } if *object == reap);
    crate::support::play::command(&mut s, select_reap);
    s.game_mut().drain_events();
    let select_colossus =
        |a: &Action| matches!(a, Action::SelectCard { object, .. } if *object == colossus);
    crate::support::play::command(&mut s, select_colossus);

    let reap = stack_spell_card(&s, "Altar's Reap");
    let top = library_top(&s, 0);
    let definition = s.game().state[top].definition_id;
    let events = s.game_mut().drain_events();
    let cast = events
        .iter()
        .position(
            |event| matches!(event, GameEvent::SpellCast { object_id, .. } if *object_id == reap),
        )
        .unwrap();
    let revealed = events.iter().position(
        |event| matches!(event, GameEvent::CardRevealed { owner: PlayerId(0), definition: card } if *card == definition),
    ).unwrap();
    assert!(cast < revealed, "{events:?}");
}

#[test]
fn yue_offers_spew_flame_from_hand() {
    let mut s = five_color_setup(&[
        "Yue, the Moon Spirit",
        "Smaug, the Great Calamity",
        "Gray Ogre",
    ]);
    let yue = s.force_permanent_on_battlefield(0, "Yue, the Moon Spirit");
    clear_summoning_sickness(&mut s, yue);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let target = card_of(&s, ogre);
    let smaug = move_from_library(&mut s, 0, "Smaug, the Great Calamity", ZoneType::Hand);
    s.set_player_mana_pool(0, "5");
    activate(&mut s, yue, 0);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    resolve_top(&mut s);
    assert!(!has_action(
        &s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == smaug)
    ));
    choose(
        &mut s,
        |a| matches!(a, Action::CastSpell { object, profile: SpellProfile::Adventure, .. } if *object == smaug),
    );
    let context = s.game().decision_context(PlayerId(0)).unwrap();
    assert_eq!(context.stage, "targets");
    assert_eq!(context.source.0.unwrap().label, "Spew Flame");
    assert!(s
        .game()
        .continuation_frames(PlayerId(0))
        .iter()
        .any(|frame| frame.kind == 4 && frame.spell_profile == 1));
    assert!(s
        .game()
        .continuation_frames(PlayerId(1))
        .iter()
        .all(|frame| frame.spell_profile == 0));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, target), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, smaug), Some(ZoneType::Exile));
    s.set_player_mana_pool(0, "5RR");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, smaug));
}

#[test]
fn yuyan_rummage_may_be_declined_or_discard_then_draw() {
    for discard in [false, true] {
        let mut s = five_color_setup(&["Yuyan Archers", "Gray Ogre"]);
        let chosen = library_card(&s, 0, "Gray Ogre");
        let chosen = move_card(&mut s, chosen, ZoneType::Hand);
        cast(&mut s, "Yuyan Archers");
        spend_colorless(&mut s);
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        let top = *s
            .game()
            .state
            .zones
            .zone_objects(ZoneType::Library, PlayerId(0))
            .last()
            .unwrap();
        if discard {
            choose(
                &mut s,
                |a| matches!(a,Action::SelectCard { object,.. } if *object==chosen),
            );
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        assert_eq!(
            zone_of(&s, chosen),
            Some(if discard {
                ZoneType::Graveyard
            } else {
                ZoneType::Hand
            })
        );
        assert_eq!(
            zone_of(&s, top),
            Some(if discard {
                ZoneType::Hand
            } else {
                ZoneType::Library
            })
        );
        assert!(keywords(&s, permanent_named(&s, "Yuyan Archers")).has(Keyword::Reach));
    }
}

/// Put the library copy `card` on top of its owner's library.
fn put_on_top(s: &mut Scenario, object: ObjectId) {
    let object = move_card(s, object, ZoneType::Hand);
    move_card(s, object, ZoneType::Library);
}

/// Zuko's {3} exiles the top card; that exact card may be played this turn —
/// a land as the turn's land play, a spell for its own mana cost — and the
/// permission ends with the turn.
#[test]
fn zuko_exiles_the_top_card_and_may_play_it_this_turn() {
    let mut s = five_color_setup(&["Zuko, Exiled Prince", "Gray Ogre"]);
    let zuko = s.force_permanent_on_battlefield(0, "Zuko, Exiled Prince");
    let mountain = library_card(&s, 0, "Mountain");
    put_on_top(&mut s, mountain);
    activate(&mut s, zuko, 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, mountain), Some(ZoneType::Exile));
    let mountain = now(&s, mountain);
    choose(
        &mut s,
        |a| matches!(a, Action::PlayLand { object, .. } if *object == mountain),
    );
    assert_eq!(zone_of(&s, mountain), Some(ZoneType::Battlefield));

    let ogre = library_card(&s, 0, "Gray Ogre");
    put_on_top(&mut s, ogre);
    activate(&mut s, zuko, 0);
    settle(&mut s);
    // The played Mountain supplies {R}: {1} more is short of {2}{R}.
    s.set_player_mana_pool(0, "1");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, ogre));
    s.set_player_mana_pool(0, "2");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, ogre));
    let mut cast_branch = s.clone();
    cast_card(&mut cast_branch, ogre);
    settle(&mut cast_branch);
    assert_eq!(zone_of(&cast_branch, ogre), Some(ZoneType::Battlefield));
    assert_eq!(pool(&cast_branch).total(), 0);

    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    s.set_player_mana_pool(0, "2R");
    assert!(!castable(&mut s, ogre), "permission does not change timing");

    // Unplayed, the card stays exiled without permission after the turn.
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "20RRRR");
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Exile));
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, ogre));
}

/// Zuko exiles the known top card after a scry kept two on top: the rest
/// of its owner's known order shifts up one rather than being forgotten,
/// and determinizing for the owner keeps the next card in place. Debug
/// builds check every library fact after each move.
#[test]
fn zuko_exiling_a_scried_top_card_keeps_the_next_known_position() {
    use crate::support::play::cast_profile;
    use managym::state::card::SpellProfile;
    let mut s = five_color_setup(&["Zuko, Exiled Prince", "Bilbo Baggins, Burglar", "Gray Ogre"]);
    let zuko = s.force_permanent_on_battlefield(0, "Zuko, Exiled Prince");
    let glance = move_from_library(&mut s, 0, "Bilbo Baggins, Burglar", ZoneType::Hand);
    let top = pin_top(&mut s, &["Mountain", "Gray Ogre"]);
    cast_profile(&mut s, glance, SpellProfile::Adventure);
    pass_until(&mut s, ActionSpaceKind::Scry);
    while s.action_space().kind == ActionSpaceKind::Scry {
        choose(&mut s, |a| {
            matches!(
                a,
                Action::ScryCard {
                    to_bottom: false,
                    ..
                }
            )
        });
    }
    settle(&mut s);
    let definition =
        |s: &Scenario, object: ObjectId| s.game().state[now(s, object)].definition_id.0;
    let known = |s: &Scenario| {
        Observation::for_player(s.game(), PlayerId(0))
            .agent
            .known_library
    };
    assert_eq!(
        known(&s),
        BTreeMap::from([(0, definition(&s, top[0])), (1, definition(&s, top[1]))])
    );

    activate(&mut s, zuko, 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Exile));
    assert_eq!(known(&s), BTreeMap::from([(0, definition(&s, top[1]))]));
    for seed in 0..8 {
        let mut game = s.game().clone();
        game.determinize(PlayerId(0), seed).unwrap();
        assert_eq!(
            game.state
                .zones
                .top(ZoneType::Library, PlayerId(0))
                .map(|top| game.state[top].definition_id.0),
            Some(definition(&s, top[1]))
        );
    }
}

/// Zuko's Conviction returns a creature card from your graveyard to hand, or,
/// kicked, puts it onto the battlefield tapped. Noncreature cards are not
/// targets.
#[test]
fn zukos_conviction_returns_a_creature_to_hand_or_kicked_onto_the_battlefield() {
    for kicked in [false, true] {
        let mut s = five_color_setup(&["Zuko's Conviction", "Gray Ogre", "Lightning Strike"]);
        let ogre = move_from_library(&mut s, 0, "Gray Ogre", ZoneType::Graveyard);
        let strike = move_from_library(&mut s, 0, "Lightning Strike", ZoneType::Graveyard);
        cast(&mut s, "Zuko's Conviction");
        assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
        if kicked {
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        let targets = offered_targets(&s);
        assert!(!targets
            .iter()
            .any(|t| matches!(t, Target::GraveyardCard(o) if *o == strike)));
        choose(&mut s, |a| {
            matches!(a, Action::ChooseTarget { target: Target::GraveyardCard(o), .. }
                if *o == ogre)
        });
        settle(&mut s);
        if kicked {
            assert_eq!(zone_of(&s, ogre), Some(ZoneType::Battlefield));
            let id = s.battlefield_permanents_named(0, "Gray Ogre")[0];
            assert!(s.game().state.permanents[id].as_ref().unwrap().tapped);
        } else {
            assert_eq!(zone_of(&s, ogre), Some(ZoneType::Hand));
        }
    }
}

#[test]
fn zuko_exiles_and_gives_clue_to_the_targets_current_controller() {
    let mut s = five_color_setup(&["Zuko's Exile", "Gnarled Professor"]);
    let victim = s.force_permanent_on_battlefield(1, "Gnarled Professor");
    let object = s.game().state.permanents[victim].as_ref().unwrap().object;
    cast(&mut s, "Zuko's Exile");
    assert!(s.choose_target(Target::Permanent(victim)));
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Exile));
    assert_eq!(s.battlefield_permanents_named(1, "Clue Token").len(), 1);
    assert!(s.battlefield_permanents_named(0, "Clue Token").is_empty());
}

#[test]
fn elemental_new_decisions_replay_reject_stale_commands_and_restore_exact_forks() {
    let mut s = five_color_setup(&["Azula Always Lies", "Gnarled Professor"]);
    let target = s.force_permanent_on_battlefield(0, "Gnarled Professor");
    cast(&mut s, "Azula Always Lies");
    assert_choice_contract(&s);
    choose_mode(&mut s, 0);
    assert_choice_contract(&s);
    choose_mode(&mut s, 1);
    assert_choice_contract(&s);
    assert!(s.choose_target(Target::Permanent(target)));
    assert_choice_contract(&s);

    let mut s = five_color_setup(&["Gather the White Lotus"]);
    cast(&mut s, "Gather the White Lotus");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Scry);
    assert_choice_contract(&s);
    s.step_action(0);
    assert_choice_contract(&s);

    let mut s = five_color_setup(&["Ostrich-Horse"]);
    pin_top(&mut s, &["Forest", "Island", "Plains"]);
    cast(&mut s, "Ostrich-Horse");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_choice_contract(&s);

    let mut s = five_color_setup(&["True Ancestry"]);
    let land = library_card(&s, 0, "Forest");
    move_card(&mut s, land, ZoneType::Graveyard);
    cast(&mut s, "True Ancestry");
    assert_choice_contract(&s);
}

#[test]
fn corrected_card_characteristics_match_oracle() {
    let s = Scenario::new(
        deck(&[
            ("Water Tribe Rallier", 2),
            ("Allies at Last", 2),
            ("Firebending Lesson", 2),
            ("It'll Quench Ya!", 2),
            ("Badgermole Cub", 2),
            ("Suki, Kyoshi Warrior", 2),
        ]),
        deck(&[("Plains", 40)]),
        381,
    );
    let object = |name: &str| {
        s.game()
            .state
            .objects
            .iter()
            .find(|object| object.name == name)
            .unwrap_or_else(|| panic!("{name} missing"))
            .clone()
    };

    let rallier = object("Water Tribe Rallier");
    assert_eq!(rallier.mana_cost.as_ref().unwrap().mana_value, 2);
    assert_eq!((rallier.power, rallier.toughness), (Some(2), Some(2)));
    assert!(rallier.has_subtype("Soldier"));

    let allies = object("Allies at Last");
    assert_eq!(allies.mana_cost.as_ref().unwrap().mana_value, 3);
    assert!(allies.types.is_instant());

    let lesson = object("Firebending Lesson");
    assert_eq!(lesson.mana_cost.as_ref().unwrap().mana_value, 1);
    assert!(lesson.types.is_instant());
    assert_eq!(lesson.optional_cost().unwrap().mana_value, 4);
    assert!(lesson.has_subtype("Lesson"));

    assert!(object("It'll Quench Ya!").has_subtype("Lesson"));

    let cub = object("Badgermole Cub");
    assert_eq!((cub.power, cub.toughness), (Some(2), Some(2)));
    assert_eq!(cub.abilities.len(), 1, "earthbend ETB registered");

    let suki = object("Suki, Kyoshi Warrior");
    assert!(suki.supertypes.iter().any(|s| s == "legendary"));
    assert_eq!(suki.toughness, Some(4));
    assert!(suki.pt_cda().is_some());
}

#[test]
fn required_fixed_token_templates_have_the_printed_sizes_and_keyword_effects() {
    let mut s = five_color_setup(&["Abandon Attachments"]);
    for (key, name, power, toughness, flying) in [
        ("token.ally", "Ally Token", 1, 1, false),
        ("token.spirit", "Spirit Token", 1, 1, false),
        ("token.dragon", "Dragon Token", 4, 4, true),
        ("token.monk", "Monk Token", 1, 1, false),
        ("token.soldier", "Soldier Token", 2, 2, false),
        ("token.bear", "Bear Token", 4, 4, false),
        ("token.ballistic_boulder", "Ballistic Boulder", 2, 1, true),
    ] {
        s.game_mut().create_token(key, PlayerId(0));
        let token = permanent_named(&s, name);
        assert_eq!(
            s.game().characteristics(token).pt(),
            (power, toughness),
            "{name}"
        );
        assert_eq!(keywords(&s, token).has(Keyword::Flying), flying, "{name}");
    }
    let monk = permanent_named(&s, "Monk Token");
    cast(&mut s, "Abandon Attachments");
    settle(&mut s);
    assert_eq!(s.game().characteristics(monk).pt(), (2, 2));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(monk).power, 1);
}

#[test]
fn qualified_fliers_evade_ground_and_vigilant_attackers_remain_untapped() {
    for (name, flying, vigilant) in [
        ("Momo, Friendly Flier", true, false),
        ("First-Time Flyer", true, false),
        ("Messenger Hawk", true, false),
        ("Knowledge Seeker", false, true),
        ("Tiger-Seal", false, true),
        ("White Lotus Reinforcements", false, true),
    ] {
        let mut s = five_color_setup(&[name, "Gray Ogre"]);
        let attacker = s.force_permanent_on_battlefield(0, name);
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        s.game_mut().state.permanents[attacker]
            .as_mut()
            .unwrap()
            .without_continuous_control = false;
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        s.declare_attack();
        assert_eq!(tapped(&s, attacker), !vigilant, "{name}");
        s.advance_to_active_step(0, StepKind::DeclareBlockers);
        assert_eq!(s.action_space().actions.iter().any(|a| matches!(a, Action::DeclareBlocker { attacker: Some(id), .. } if *id == attacker)), !flying, "{name}");
    }
}

#[test]
fn printed_trample_first_strike_lifelink_and_menace_affect_combat() {
    for name in [
        "Earth King's Lieutenant",
        "Master Piandao",
        "Foggy Swamp Spirit Keeper",
        "Callous Inspector",
    ] {
        let mut s = five_color_setup(&[name, "Gray Ogre"]);
        let attacker = s.force_permanent_on_battlefield(0, name);
        let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
        s.game_mut().state.permanents[attacker]
            .as_mut()
            .unwrap()
            .without_continuous_control = false;
        if name == "Earth King's Lieutenant" {
            set_counters(&mut s, attacker, CounterKind::PlusOnePlusOne, 3);
        }
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        s.declare_attack();
        s.advance_to_active_step(0, StepKind::DeclareBlockers);
        if name == "Callous Inspector" {
            assert!(
                !s.action_space().actions.iter().any(|a| matches!(
                    a,
                    Action::DeclareBlocker { attacker: Some(id), .. } if *id == attacker
                )),
                "lone Gray Ogre should not be offered a block against menace Callous Inspector"
            );
        } else {
            s.declare_block();
        }
        s.advance_to_active_step(0, StepKind::EndOfCombat);
        match name {
            "Earth King's Lieutenant" => assert_eq!(s.life(1), 18),
            "Master Piandao" => {
                assert!(s.game().state.permanents[blocker].is_none());
                assert_eq!(
                    s.game().state.permanents[attacker].as_ref().unwrap().damage,
                    0
                );
            }
            "Foggy Swamp Spirit Keeper" => assert_eq!(s.life(0), 22),
            "Callous Inspector" => {
                assert_eq!(s.life(1), 19);
                assert!(s.game().state.permanents[attacker].is_some());
            }
            _ => unreachable!(),
        }
    }
}

#[test]
fn artifact_enchantment_removal_covers_both_types_and_excludes_lands() {
    for removal in [
        "Zuko's Exile",
        "Origin of Metalbending",
        "Curious Farm Animals",
    ] {
        for enchantment in [false, true] {
            let mut s = five_color_setup(&[removal, "Tolls of War"]);
            let target = if enchantment {
                s.force_permanent_on_battlefield(1, "Tolls of War")
            } else {
                s.game_mut().create_token("token.clue", PlayerId(1));
                s.battlefield_permanents_named(1, "Clue Token")[0]
            };
            let land = s.force_permanent_on_battlefield(1, "Forest");
            let target_card = s.game().state.permanents[target].as_ref().unwrap().object;
            if removal == "Curious Farm Animals" {
                let source = s.force_permanent_on_battlefield(0, removal);
                activate(&mut s, source, 0);
            } else {
                cast(&mut s, removal);
                if removal == "Origin of Metalbending" {
                    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
                }
            }
            assert!(!s.choose_target(Target::Permanent(land)));
            assert!(s.choose_target(Target::Permanent(target)));
            settle(&mut s);
            assert!(s.game().state.permanents[target].is_none());
            if enchantment {
                assert_eq!(
                    zone_of(&s, target_card),
                    Some(if removal == "Zuko's Exile" {
                        ZoneType::Exile
                    } else {
                        ZoneType::Graveyard
                    })
                );
            }
            if removal == "Zuko's Exile" {
                assert_eq!(s.battlefield_permanents_named(1, "Clue Token").len(), 1);
            }
            if removal == "Curious Farm Animals" {
                assert_eq!(s.life(0), 23);
            }
        }
    }
}

#[test]
fn cleanup_sba_grants_priority_and_then_repeats_mandatory_discard() {
    let mut s = ur_lessons_setup();
    let land = put_onto_battlefield(&mut s, 0, "Island");
    let object = card_of(&s, land);
    // A 0/0 animated land survives only while its until-end-of-turn buff lasts.
    animate(&mut s, land);
    until_end_of_turn(
        &mut s,
        land,
        Modification::ModifyPt {
            power: 0,
            toughness: 1,
        },
    );
    s.game_mut().draw_cards(PlayerId(0), 4);
    s.advance_to_active_step(0, StepKind::End);
    resolve_top(&mut s);
    while s.action_space().kind == ActionSpaceKind::Discard {
        s.step_action(0);
    }
    assert_eq!(s.zone_size(0, ZoneType::Hand), 7);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
    assert_eq!(s.game().state.turn.current_step_kind(), StepKind::Cleanup);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);

    // CR 514.3a: cards drawn during exceptional cleanup priority must be
    // discarded in a new cleanup step before the next turn starts.
    let turn = s.game().state.turn.turn_number;
    s.game_mut().draw_cards(PlayerId(0), 2);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
    assert_eq!(s.game().state.turn.turn_number, turn);
    while s.action_space().kind == ActionSpaceKind::Discard {
        s.step_action(0);
    }
    assert_eq!(s.zone_size(0, ZoneType::Hand), 7);
    assert!(s.game().state.turn.turn_number > turn);
}

#[test]
fn revised_forty_card_deck_completes_and_replays_every_command_exactly() {
    let semantic = authored_setup("two_deck").unwrap();
    let mut ur = semantic
        .player_config("UR candidate", "ur_lessons")
        .unwrap();
    for (name, n) in [
        ("It'll Quench Ya!", 2),
        ("First-Time Flyer", 2),
        ("Pop Quiz", 1),
        ("Igneous Inspiration", 1),
    ] {
        *ur.deck.main.get_mut(name).unwrap() -= n;
    }
    ur.deck.main.retain(|_, n| *n > 0);
    for (name, n) in [
        ("Combustion Technique", 2),
        ("Proft's Eidetic Memory", 1),
        ("Gran-Gran", 1),
        ("Accumulate Wisdom", 1),
    ] {
        *ur.deck.main.entry(name.into()).or_default() += n;
    }
    assert_eq!(ur.deck.main.values().sum::<usize>(), 40);
    let gw = semantic.player_config("GW", "gw_allies").unwrap();
    for seed in 0..4 {
        for reverse in [false, true] {
            let configs = if reverse {
                vec![gw.clone(), ur.clone()]
            } else {
                vec![ur.clone(), gw.clone()]
            };
            let mut game = Game::new(configs.clone(), seed, true);
            let mut replay = Game::new(configs, seed, true);
            for step in 0..20_000_u64 {
                if game.is_game_over() {
                    break;
                }
                let frame = game.semantic_decision_frame().unwrap();
                let i = ((step
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(seed + 1)) as usize)
                    % frame.offers.len();
                let command = Command {
                    command_id: format!("etu88-{step}"),
                    expected_revision: frame.revision,
                    offer_id: frame.offers[i].id.0,
                    object_preconditions: vec![],
                };
                game.execute_semantic_command(&command).unwrap();
                replay.execute_semantic_command(&command).unwrap();
                assert_eq!(
                    game.state.deterministic_hash(),
                    replay.state.deterministic_hash()
                );
                assert_eq!(
                    serde_json::to_value(&game.state.events).unwrap(),
                    serde_json::to_value(&replay.state.events).unwrap()
                );
                assert_eq!(
                    Observation::new(&game, &[]).to_json(),
                    Observation::new(&replay, &[]).to_json()
                );
            }
            assert!(game.is_game_over(), "seed {seed}, reverse {reverse}");
        }
    }
}

/// Attack with player 0's `attackers` from main phase 1, declining the rest,
/// and resolve every attack trigger: target choices take `target` when given,
/// other choices their first offered option.
fn attack_and_settle(s: &mut Scenario, attackers: &[PermanentId], target: Option<Target>) {
    for attacker in attackers {
        clear_summoning_sickness(s, *attacker);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        let index = s.action_space().actions.iter().position(|action| {
            matches!(action, Action::DeclareAttacker { permanent, attack: Some(_), .. }
                if attackers.contains(permanent))
        });
        match index {
            Some(index) => s.step_action(index),
            None => s.decline_attack(),
        }
    }
    for _ in 0..60 {
        match (s.action_space().kind, target) {
            (ActionSpaceKind::ChooseTarget, Some(target)) => assert!(s.choose_target(target)),
            (ActionSpaceKind::Priority, _) if s.game().state.stack_objects.is_empty() => return,
            (ActionSpaceKind::Priority, _) => s.pass_priority(),
            _ => s.step_action(0),
        }
    }
    panic!("attack triggers did not settle");
}

fn combat_red(s: &Scenario) -> u16 {
    s.game().state.players[0]
        .mana_pool
        .expiry_total(managym::state::mana::ManaExpiry::EndOfCombat)
}

/// Sacrifice player 0's `victim` to Weaponize the Monsters' "{2}, Sacrifice
/// a creature" and resolve everything.
fn sacrifice_to_weaponize(s: &mut Scenario, victim: PermanentId) {
    let object = card_of(s, victim);
    s.set_player_mana_pool(0, "2");
    let weapon = match s.battlefield_permanents_named(0, "Weaponize the Monsters")[..] {
        [weapon] => weapon,
        _ => s.force_permanent_on_battlefield(0, "Weaponize the Monsters"),
    };
    s.game_mut().scenario_refresh_priority().unwrap();
    activate_first(s, weapon);
    target_opponent(s);
    select_card(s, object);
    settle(s);
}

#[test]
fn azula_on_the_hunt_firebends_two_then_loses_life_for_a_clue_on_attack() {
    let mut s = five_color_setup(&["Azula, On the Hunt"]);
    let azula = s.force_permanent_on_battlefield(0, "Azula, On the Hunt");
    attack_and_settle(&mut s, &[azula], None);
    assert_eq!(combat_red(&s), 2);
    assert_eq!(s.game().state.players[0].life, 19, "life loss, not damage");
    assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 1);
}

#[test]
fn vindictive_warden_pings_each_opponent_and_firebends_one() {
    let mut s = five_color_setup(&["Vindictive Warden"]);
    let warden = s.force_permanent_on_battlefield(0, "Vindictive Warden");
    assert!(keywords(&s, warden).has(Keyword::Menace));
    s.set_player_mana_pool(0, "3");
    activate(&mut s, warden, 0);
    settle(&mut s);
    assert_eq!(s.game().state.players[1].life, 19);
    assert_eq!(s.game().state.players[0].life, 20);
    attack_and_settle(&mut s, &[warden], None);
    assert_eq!(combat_red(&s), 1);
}

/// Firebending X reads the creature's power as the trigger resolves, so a
/// pump before attacking adds more red.
#[test]
fn firebending_student_adds_red_equal_to_its_current_power() {
    let mut s = five_color_setup(&["Firebending Student"]);
    let student = s.force_permanent_on_battlefield(0, "Firebending Student");
    let affected = s.game().affected_permanent(student).unwrap();
    s.game_mut().apply_continuous(
        None,
        PlayerId(0),
        [affected],
        Modification::ModifyPt {
            power: 2,
            toughness: 0,
        },
        EffectDuration::EndOfTurn,
    );
    attack_and_settle(&mut s, &[student], None);
    assert_eq!(combat_red(&s), 3);
}

#[test]
fn sun_warriors_firebend_for_each_creature_and_make_allies() {
    let mut s = five_color_setup(&["Sun Warriors", "Gray Ogre"]);
    let warriors = s.force_permanent_on_battlefield(0, "Sun Warriors");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "5");
    activate(&mut s, warriors, 0);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Ally Token").len(), 1);
    attack_and_settle(&mut s, &[warriors], None);
    assert_eq!(combat_red(&s), 3, "Sun Warriors, Gray Ogre and the Ally");
}

#[test]
fn master_pakku_makes_its_target_mill_one_card_per_lesson_in_your_graveyard() {
    let mut s = five_color_setup(&["Master Pakku", "Firebending Lesson"]);
    plant_in_graveyard(&mut s, 0, "Firebending Lesson");
    plant_in_graveyard(&mut s, 0, "Firebending Lesson");
    let pakku = s.force_permanent_on_battlefield(0, "Master Pakku");
    let library = s.zone_size(1, ZoneType::Library);
    attack_and_settle(&mut s, &[pakku], Some(Target::Player(PlayerId(1))));
    assert_eq!(s.zone_size(1, ZoneType::Library), library - 2);
    assert_eq!(s.zone_size(1, ZoneType::Graveyard), 2);
}

/// Unlike a fight, only the first target deals damage.
#[test]
fn rocky_rebuke_deals_one_sided_power_damage() {
    let mut s = five_color_setup(&["Rocky Rebuke", "Craw Wurm", "Gray Ogre"]);
    let wurm = s.force_permanent_on_battlefield(0, "Craw Wurm");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Rocky Rebuke");
    assert!(!offered_targets(&s).contains(&Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(wurm)));
    assert!(!offered_targets(&s).contains(&Target::Permanent(wurm)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_none());
    assert_eq!(permanent(&s, wurm).damage, 0);
}

#[test]
fn pirate_peddlers_grow_when_you_sacrifice_another_permanent() {
    let mut s = five_color_setup(&["Pirate Peddlers", "Gray Ogre", "Weaponize the Monsters"]);
    let peddlers = s.force_permanent_on_battlefield(0, "Pirate Peddlers");
    assert!(keywords(&s, peddlers).has(Keyword::Deathtouch));
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    sacrifice_to_weaponize(&mut s, ogre);
    assert_eq!(counters(&s, peddlers), 1);
}

#[test]
fn zhao_ruthless_admiral_pumps_your_team_when_you_sacrifice_another_permanent() {
    let mut s = five_color_setup(&[
        "Zhao, Ruthless Admiral",
        "Gray Ogre",
        "Weaponize the Monsters",
    ]);
    let zhao = s.force_permanent_on_battlefield(0, "Zhao, Ruthless Admiral");
    let ogres = [
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
    ];
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    sacrifice_to_weaponize(&mut s, ogres[0]);
    assert_eq!(s.game().characteristics(zhao).power, 4);
    assert_eq!(s.game().characteristics(ogres[1]).power, 3);
    assert_eq!(s.game().characteristics(theirs).power, 2);
    attack_and_settle(&mut s, &[zhao], None);
    assert_eq!(combat_red(&s), 2);

    // Its own sacrifice is not "another permanent".
    let mut s = five_color_setup(&[
        "Zhao, Ruthless Admiral",
        "Gray Ogre",
        "Weaponize the Monsters",
    ]);
    let zhao = s.force_permanent_on_battlefield(0, "Zhao, Ruthless Admiral");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    sacrifice_to_weaponize(&mut s, zhao);
    assert_eq!(s.game().characteristics(ogre).power, 2);
}

/// Shrines count themselves as they enter; "another Shrine" triggers for each
/// Shrine already in play.
#[test]
fn the_spirit_oasis_draws_per_shrine_then_one_per_later_shrine() {
    let mut s = five_color_setup(&["The Spirit Oasis", "Northern Air Temple"]);
    s.force_permanent_on_battlefield(0, "Northern Air Temple");
    let hand = s.zone_size(0, ZoneType::Hand);
    play_and_settle(&mut s, "The Spirit Oasis");
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 2);
    play_and_settle(&mut s, "Northern Air Temple");
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 3);
}

#[test]
fn northern_air_temple_drains_per_shrine_then_one_per_later_shrine() {
    let mut s = five_color_setup(&["Northern Air Temple", "The Spirit Oasis"]);
    s.force_permanent_on_battlefield(0, "The Spirit Oasis");
    play_and_settle(&mut s, "Northern Air Temple");
    assert_eq!(s.game().state.players[1].life, 18);
    assert_eq!(s.game().state.players[0].life, 22);
    play_and_settle(&mut s, "The Spirit Oasis");
    assert_eq!(s.game().state.players[1].life, 17);
    assert_eq!(s.game().state.players[0].life, 23);
}

#[test]
fn southern_air_temple_counters_each_creature_per_shrine_then_one_per_later_shrine() {
    let mut s = five_color_setup(&["Southern Air Temple", "The Spirit Oasis", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "The Spirit Oasis");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    play_and_settle(&mut s, "Southern Air Temple");
    assert_eq!(counters(&s, ogre), 2);
    assert_eq!(counters(&s, theirs), 0);
    play_and_settle(&mut s, "The Spirit Oasis");
    assert_eq!(counters(&s, ogre), 3);
}

#[test]
fn crescent_island_temple_makes_a_prowess_monk_per_shrine_then_one_per_later_shrine() {
    let mut s = five_color_setup(&["Crescent Island Temple", "The Spirit Oasis"]);
    s.force_permanent_on_battlefield(0, "The Spirit Oasis");
    play_and_settle(&mut s, "Crescent Island Temple");
    assert_eq!(s.battlefield_permanents_named(0, "Monk Token").len(), 2);
    play_and_settle(&mut s, "The Spirit Oasis");
    assert_eq!(s.battlefield_permanents_named(0, "Monk Token").len(), 3);
}

#[test]
fn kyoshi_island_plaza_searches_up_to_one_basic_per_shrine_then_one_per_later_shrine() {
    let mut s = five_color_setup(&["Kyoshi Island Plaza", "The Spirit Oasis"]);
    s.force_permanent_on_battlefield(0, "The Spirit Oasis");
    let lands = |s: &Scenario| {
        ["Plains", "Island", "Swamp", "Mountain", "Forest"]
            .into_iter()
            .flat_map(|name| s.battlefield_permanents_named(0, name))
            .collect::<Vec<_>>()
    };
    let before = lands(&s);
    cast(&mut s, "Kyoshi Island Plaza");
    for _ in 0..40 {
        match s.action_space().kind {
            ActionSpaceKind::Priority if s.game().state.stack_objects.is_empty() => break,
            ActionSpaceKind::Priority => s.pass_priority(),
            _ => s.step_action(0),
        }
    }
    let after = lands(&s);
    assert_eq!(after.len(), before.len() + 2);
    assert!(after
        .iter()
        .filter(|id| !before.contains(id))
        .all(|id| tapped(&s, *id)));
}

#[test]
fn kyoshi_island_plaza_still_searches_and_shuffles_with_zero_shrines() {
    let mut s = five_color_unfunded_setup(&["Kyoshi Island Plaza"]);
    s.set_player_mana_pool(0, "3G");
    let card = cast(&mut s, "Kyoshi Island Plaza");
    resolve_top(&mut s);
    assert!(matches!(
        s.game().state.stack_objects.last(),
        Some(StackObject::TriggeredAbility(_))
    ));
    move_card(&mut s, card, ZoneType::Graveyard);
    let before = library(&s, 0).to_vec();
    assert!(!s.game().state.turn.history[0].searched_library);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    let after = library(&s, 0);
    assert!(s.game().state.turn.history[0].searched_library);
    assert_eq!(after.len(), before.len(), "no land left the library");
    assert_ne!(after, before, "the library was shuffled");
}

/// Dragonfly Swarm's ward {1} answers an opponent's activated ability, not
/// only spells.
#[test]
fn dragonfly_swarm_ward_counters_an_opponents_ability_unless_paid() {
    let mut s = five_color_setup(&["Dragonfly Swarm", "Weaponize the Monsters", "Gray Ogre"]);
    let swarm = s.force_permanent_on_battlefield(0, "Dragonfly Swarm");
    let weapon = s.force_permanent_on_battlefield(1, "Weaponize the Monsters");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre = card_of(&s, ogre);
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "2");
    activate_first(&mut s, weapon);
    assert!(s.choose_target(Target::Permanent(swarm)));
    select_card(&mut s, ogre);
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert!(s.game().state.stack_objects.is_empty());
    assert!(s.game().state.permanents[swarm].is_some());
}

/// The waterbend {5} is required: two blue alone cannot cast it, while five
/// tapped creatures pay the rest. It enters with flying and ward and scries 2.
#[test]
fn benevolent_river_spirit_requires_waterbend_five_and_scries_on_entry() {
    let mut s = five_color_unfunded_setup(&["Benevolent River Spirit", "Gray Ogre", "Craw Wurm"]);
    let spirit = move_to_hand(&mut s, "Benevolent River Spirit");
    s.set_player_mana_pool(0, "UU");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, spirit));

    let ogres: Vec<PermanentId> = [
        "Gray Ogre",
        "Gray Ogre",
        "Gray Ogre",
        "Gray Ogre",
        "Craw Wurm",
    ]
    .into_iter()
    .map(|name| s.force_permanent_on_battlefield(0, name))
    .collect();
    s.set_player_mana_pool(0, "UU");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        can_cast(&s, spirit),
        "summoning-sick creatures help waterbend"
    );
    cast_card(&mut s, spirit);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Waterbend);
    for ogre in &ogres {
        choose(
            &mut s,
            |a| matches!(a, Action::WaterbendTap { permanent, .. } if permanent == ogre),
        );
    }
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    resolve_top(&mut s);
    pass_until(&mut s, ActionSpaceKind::Scry);
    settle(&mut s);
    let permanent = permanent_named(&s, "Benevolent River Spirit");
    assert!(keywords(&s, permanent).has(Keyword::Flying));
    assert!(current_object(&s, spirit).ward().is_some());
}

#[test]
fn benevolent_river_spirit_combines_islands_and_artifacts_for_its_cost() {
    let artifacts = ["Prophetic Prism", "Swiftfoot Boots", "Crystal Barricade"];
    let mut names = artifacts.to_vec();
    names.push("Benevolent River Spirit");
    let mut s = five_color_unfunded_setup(&names);
    s.game_mut().skip_trivial = true;
    let helpers = artifacts.map(|name| s.force_permanent_on_battlefield(0, name));
    force_lands(&mut s, 0, "Island", 4);
    let lands = s.battlefield_permanents_named(0, "Island");
    cast(&mut s, "Benevolent River Spirit");
    for helper in helpers {
        if s.action_space().kind == ActionSpaceKind::Waterbend {
            assert!(s.choose_waterbend_tap(helper));
        }
        assert!(tapped(&s, helper));
    }
    if s.action_space().kind == ActionSpaceKind::Waterbend {
        choose(&mut s, |action| matches!(action, Action::PayCost { .. }));
    }
    settle(&mut s);
    let spirit = permanent_named(&s, "Benevolent River Spirit");
    assert!(!tapped(&s, spirit));
    assert!(lands.into_iter().all(|land| tapped(&s, land)));
}

/// "They" is the caster, whichever player that is; creature spells do not
/// trigger it.
#[test]
fn mai_scornful_striker_makes_each_noncreature_caster_lose_two() {
    let mut s = five_color_setup(&["Mai, Scornful Striker", "Rocky Rebuke", "Gray Ogre"]);
    let mai = s.force_permanent_on_battlefield(0, "Mai, Scornful Striker");
    assert!(keywords(&s, mai).has(Keyword::FirstStrike));
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Rocky Rebuke");
    assert!(s.choose_target(Target::Permanent(mai)));
    assert!(s.choose_target(Target::Permanent(theirs)));
    settle(&mut s);
    assert_eq!(s.game().state.players[0].life, 18);
    assert_eq!(s.game().state.players[1].life, 20);

    cast(&mut s, "Gray Ogre");
    settle(&mut s);
    assert_eq!(s.game().state.players[0].life, 18, "a creature spell");

    s.advance_to_active_step(1, StepKind::Main);
    let rebuke = force_new_card_in_hand(&mut s, 1, "Rocky Rebuke");
    let ogre = permanent_named(&s, "Gray Ogre");
    let attacker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(1, "1G");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, rebuke);
    assert!(s.choose_target(Target::Permanent(attacker)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().state.players[1].life, 18);
    assert_eq!(s.game().state.players[0].life, 18);
}

#[test]
fn sokka_lateral_strategist_draws_only_when_attacking_with_another_creature() {
    let mut s = five_color_setup(&["Sokka, Lateral Strategist", "Gray Ogre"]);
    let sokka = s.force_permanent_on_battlefield(0, "Sokka, Lateral Strategist");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let hand = s.zone_size(0, ZoneType::Hand);
    attack_and_settle(&mut s, &[sokka], None);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand, "the Ogre stays home");
    assert!(!tapped(&s, sokka), "vigilance");

    let mut s = five_color_setup(&["Sokka, Lateral Strategist", "Gray Ogre"]);
    let sokka = s.force_permanent_on_battlefield(0, "Sokka, Lateral Strategist");
    let ogre_too = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let hand = s.zone_size(0, ZoneType::Hand);
    attack_and_settle(&mut s, &[sokka, ogre_too], None);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
}

/// The Bear arrives on entry; the attack search counts the attacking
/// creatures with power 4 or greater.
#[test]
fn the_earth_king_makes_a_bear_and_ramps_once_per_large_attacker() {
    let mut s = five_color_setup(&["The Earth King", "Craw Wurm"]);
    play_and_settle(&mut s, "The Earth King");
    let bear = s.battlefield_permanents_named(0, "Bear Token")[0];
    assert_eq!(s.game().characteristics(bear).pt(), (4, 4));
    let king = permanent_named(&s, "The Earth King");
    let wurm = s.force_permanent_on_battlefield(0, "Craw Wurm");
    let lands = |s: &Scenario| {
        ["Plains", "Island", "Swamp", "Mountain", "Forest"]
            .into_iter()
            .flat_map(|name| s.battlefield_permanents_named(0, name))
            .count()
    };
    let before = lands(&s);
    clear_summoning_sickness(&mut s, bear);
    attack_and_settle(&mut s, &[king, bear, wurm], None);
    assert_eq!(
        lands(&s),
        before + 2,
        "Bear and Craw Wurm, not the 2/2 King"
    );
}

/// The search counts the creatures with power 4 or greater that attacked when
/// the ability triggered; one dying in response still counts, and the
/// smaller attackers never did.
#[test]
fn the_earth_king_counts_attackers_when_the_ability_triggers() {
    let mut s = five_color_setup(&[
        "The Earth King",
        "Craw Wurm",
        "Gray Ogre",
        "Hero's Downfall",
    ]);
    s.force_card_in_hand(1, "Hero's Downfall");
    play_and_settle(&mut s, "The Earth King");
    let king = permanent_named(&s, "The Earth King");
    let bear = s.battlefield_permanents_named(0, "Bear Token")[0];
    let wurm = s.force_permanent_on_battlefield(0, "Craw Wurm");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let lands = |s: &Scenario| {
        ["Plains", "Island", "Swamp", "Mountain", "Forest"]
            .into_iter()
            .flat_map(|name| s.battlefield_permanents_named(0, name))
            .count()
    };
    let before = lands(&s);
    for attacker in [king, bear, wurm, ogre] {
        clear_summoning_sickness(&mut s, attacker);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    declare_attackers(&mut s, &[king, bear, wurm, ogre]);
    assert_eq!(s.game().state.stack_objects.len(), 1, "one batch trigger");
    s.pass_priority();
    s.set_player_mana_pool(1, "1BB");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_only(&mut s);
    assert!(s.choose_target(Target::Permanent(wurm)));
    for _ in 0..80 {
        if s.game().state.stack_objects.is_empty()
            && s.action_space().kind == ActionSpaceKind::Priority
        {
            break;
        }
        match s.action_space().kind {
            ActionSpaceKind::Priority => s.pass_priority(),
            _ => s.step_action(0),
        }
    }
    assert!(s.battlefield_permanents_named(0, "Craw Wurm").is_empty());
    assert_eq!(
        lands(&s),
        before + 2,
        "the dead Craw Wurm and the Bear counted, not the King or Ogre"
    );
}

// Release notes: tla/exhaust #1 (CR 702.177a)
#[test]
fn bitter_work_draws_for_a_large_attacker_and_exhausts_into_earthbend_four() {
    let mut s = five_color_setup(&["Bitter Work", "Craw Wurm", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Bitter Work");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let hand = s.zone_size(0, ZoneType::Hand);
    attack_and_settle(&mut s, &[ogre], None);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand, "power 2");

    let mut s = five_color_setup(&["Bitter Work", "Craw Wurm", "Forest"]);
    let work = s.force_permanent_on_battlefield(0, "Bitter Work");
    let wurm = s.force_permanent_on_battlefield(0, "Craw Wurm");
    let second = s.force_permanent_on_battlefield(0, "Craw Wurm");
    let hand = s.zone_size(0, ZoneType::Hand);
    attack_and_settle(&mut s, &[wurm, second], None);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);

    s.advance_to_active_step(0, StepKind::PostcombatMain);
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    s.set_player_mana_pool(0, "4");
    activate(&mut s, work, 0);
    assert!(s.choose_target(Target::Permanent(forest)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(forest).pt(), (4, 4));
    s.set_player_mana_pool(0, "4");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, work), "exhausted");

    let mut s = five_color_setup(&["Bitter Work", "Forest"]);
    let work = s.force_permanent_on_battlefield(0, "Bitter Work");
    s.force_permanent_on_battlefield(0, "Forest");
    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();
    s.set_player_mana_pool(0, "4");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, work), "only during your turn");
}

#[test]
fn how_to_start_a_riot_grants_menace_and_pumps_the_target_players_creatures() {
    let mut s = five_color_setup(&["How to Start a Riot", "Gray Ogre"]);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let other = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "How to Start a Riot");
    assert!(s.choose_target(Target::Permanent(theirs)));
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    settle(&mut s);
    assert!(keywords(&s, theirs).has(Keyword::Menace));
    assert!(!keywords(&s, mine).has(Keyword::Menace));
    assert_eq!(s.game().characteristics(mine).pt(), (4, 2));
    assert_eq!(s.game().characteristics(other).pt(), (4, 2));
    assert_eq!(s.game().characteristics(theirs).pt(), (2, 2));
}

#[test]
fn bumi_bash_deals_land_count_damage_or_destroys_a_land_creature_or_nonbasic_land() {
    let mut s = five_color_setup(&["Bumi Bash", "Craw Wurm", "North Pole Gates"]);
    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Forest");
    }
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    cast(&mut s, "Bumi Bash");
    choose_mode(&mut s, 0);
    assert!(s.choose_target(Target::Permanent(wurm)));
    settle(&mut s);
    assert_eq!(permanent(&s, wurm).damage, 3);

    let gates = s.force_permanent_on_battlefield(1, "North Pole Gates");
    let basic = s.force_permanent_on_battlefield(1, "Island");
    cast(&mut s, "Bumi Bash");
    choose_mode(&mut s, 1);
    let targets = offered_targets(&s);
    assert!(targets.contains(&Target::Permanent(gates)));
    assert!(!targets.contains(&Target::Permanent(basic)));
    assert!(!targets.contains(&Target::Permanent(wurm)));
    assert!(s.choose_target(Target::Permanent(gates)));
    settle(&mut s);
    assert!(s.game().state.permanents[gates].is_none());
}

/// Raid reads whether you declared attackers this turn as the creature enters.
#[test]
fn fire_nation_raider_makes_a_clue_only_after_you_attacked() {
    let mut s = five_color_setup(&["Fire Nation Raider", "Gray Ogre"]);
    enter_and_settle(&mut s, "Fire Nation Raider");
    assert!(s.battlefield_permanents_named(0, "Clue Token").is_empty());

    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    attack_and_settle(&mut s, &[ogre], None);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    enter_and_settle(&mut s, "Fire Nation Raider");
    assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 1);
}

/// Raid asks only whether you attacked with a creature this turn: two
/// attackers give one Clue, and the attacker need not still be on the
/// battlefield.
#[test]
fn raid_counts_the_whole_turn_even_after_the_attackers_are_gone() {
    let mut s = five_color_setup(&["Fire Nation Raider", "Gray Ogre"]);
    let first = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let second = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let first_card = card_of(&s, first);
    let second_card = card_of(&s, second);
    attack_and_settle(&mut s, &[first, second], None);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    move_card(&mut s, first_card, ZoneType::Graveyard);
    move_card(&mut s, second_card, ZoneType::Graveyard);
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
    enter_and_settle(&mut s, "Fire Nation Raider");
    assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 1);
}

/// The end-step trigger exists only after a raid; it targets another
/// creature or Vehicle you control.
#[test]
fn fire_nation_engineer_counters_another_creature_or_vehicle_after_you_attacked() {
    let mut s = five_color_setup(&["Fire Nation Engineer", "Gray Ogre", "War Balloon"]);
    let engineer = s.force_permanent_on_battlefield(0, "Fire Nation Engineer");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let balloon = s.force_permanent_on_battlefield(0, "War Balloon");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::End);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);

    s.advance_to_active_step(0, StepKind::Main);
    attack_and_settle(&mut s, &[ogre], None);
    let land = s.force_permanent_on_battlefield(0, "Island");
    animate(&mut s, land);
    set_counters(&mut s, land, CounterKind::PlusOnePlusOne, 2);
    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    let targets = offered_targets(&s);
    assert!(targets.contains(&Target::Permanent(ogre)));
    assert!(
        targets.contains(&Target::Permanent(balloon)),
        "a noncreature Vehicle"
    );
    assert!(
        targets.contains(&Target::Permanent(land)),
        "an earthbent land matches the creature alternative"
    );
    assert!(!targets.contains(&Target::Permanent(engineer)), "another");
    assert!(!targets.contains(&Target::Permanent(theirs)), "you control");
    assert!(s.choose_target(Target::Permanent(land)));
    settle(&mut s);
    assert_eq!(counters(&s, land), 3);
    assert_eq!(counters(&s, balloon), 0);
}

#[test]
fn cruel_administrator_enters_with_a_counter_after_a_raid_and_makes_soldiers() {
    let mut s = five_color_setup(&["Cruel Administrator", "Gray Ogre"]);
    enter_and_settle(&mut s, "Cruel Administrator");
    let first = permanent_named(&s, "Cruel Administrator");
    assert_eq!(counters(&s, first), 0);

    attack_and_settle(&mut s, &[first], None);
    let soldiers = s.battlefield_permanents_named(0, "Soldier Token");
    assert_eq!(soldiers.len(), 1);
    assert!(
        !permanent(&s, soldiers[0]).attacking,
        "created, not attacking"
    );
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    enter_and_settle(&mut s, "Cruel Administrator");
    let second = s
        .battlefield_permanents_named(0, "Cruel Administrator")
        .into_iter()
        .find(|id| *id != first)
        .unwrap();
    assert_eq!(counters(&s, second), 1);
    assert_eq!(s.game().characteristics(second).pt(), (6, 5));
}

/// Damage marked this turn decides the Clue after the creature has left.
#[test]
fn sold_out_exiles_and_makes_a_clue_only_for_a_creature_dealt_damage_this_turn() {
    let mut s = five_color_setup(&["Sold Out", "Gray Ogre", "Craw Wurm", "Rocky Rebuke"]);
    let undamaged = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let undamaged_card = card_of(&s, undamaged);
    cast(&mut s, "Sold Out");
    assert!(s.choose_target(Target::Permanent(undamaged)));
    settle(&mut s);
    assert_eq!(zone_of(&s, undamaged_card), Some(ZoneType::Exile));
    assert!(s.battlefield_permanents_named(0, "Clue Token").is_empty());

    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let wurm_card = card_of(&s, wurm);
    cast(&mut s, "Rocky Rebuke");
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(wurm)));
    settle(&mut s);
    assert!(permanent(&s, wurm).history.taken_this_turn());
    cast(&mut s, "Sold Out");
    assert!(s.choose_target(Target::Permanent(wurm)));
    settle(&mut s);
    assert_eq!(zone_of(&s, wurm_card), Some(ZoneType::Exile));
    assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 1);
}

/// The flag is turn history, not marked damage: it lasts until cleanup.
#[test]
fn a_permanent_dealt_damage_this_turn_keeps_the_fact_until_cleanup() {
    let mut s = five_color_setup(&["Gray Ogre", "Craw Wurm", "Rocky Rebuke"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    cast(&mut s, "Rocky Rebuke");
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(wurm)));
    settle(&mut s);
    assert!(permanent(&s, wurm).history.taken_this_turn());
    assert!(!permanent(&s, ogre).history.taken_this_turn());
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(!permanent(&s, wurm).history.taken_this_turn());
}

#[test]
fn obsessive_pursuit_drains_you_for_clues_on_entry_and_upkeep() {
    let mut s = five_color_setup(&["Obsessive Pursuit"]);
    enter_and_settle(&mut s, "Obsessive Pursuit");
    assert_eq!(s.game().state.players[0].life, 19);
    assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 1);
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().state.players[0].life, 19, "your upkeep only");
    s.advance_to_active_step(0, StepKind::Draw);
    assert_eq!(s.game().state.players[0].life, 18);
    assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 2);
}

/// X counts this turn's sacrifices as the attack trigger resolves; three or
/// more also grant lifelink.
#[test]
fn obsessive_pursuit_counters_an_attacker_per_sacrifice_this_turn() {
    for (sacrifices, lifelink) in [(1, false), (3, true)] {
        let mut s = five_color_setup(&[
            "Obsessive Pursuit",
            "Gray Ogre",
            "Hill Giant",
            "Weaponize the Monsters",
        ]);
        s.force_permanent_on_battlefield(0, "Obsessive Pursuit");
        let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
        for _ in 0..sacrifices {
            let victim = s.force_permanent_on_battlefield(0, "Hill Giant");
            sacrifice_to_weaponize(&mut s, victim);
        }
        assert_eq!(
            s.game().state.turn.history[0].permanents_sacrificed,
            sacrifices
        );
        attack_and_settle(&mut s, &[attacker], Some(Target::Permanent(attacker)));
        assert_eq!(counters(&s, attacker), sacrifices as i32);
        assert_eq!(
            keywords(&s, attacker).has(Keyword::Lifelink),
            lifelink,
            "{sacrifices}"
        );
    }
}

#[test]
fn earth_rumble_wrestlers_grow_with_a_land_creature_or_a_land_entry_this_turn() {
    let mut s = five_color_setup(&["Earth Rumble Wrestlers", "Earthbending Lesson", "Forest"]);
    let wrestlers = s.force_permanent_on_battlefield(0, "Earth Rumble Wrestlers");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    assert!(keywords(&s, wrestlers).has(Keyword::Reach));
    assert_eq!(s.game().characteristics(wrestlers).pt(), (3, 4));
    assert!(!observed_keywords(&s, wrestlers).has(Keyword::Trample));

    cast(&mut s, "Earthbending Lesson");
    assert!(s.choose_target(Target::Permanent(forest)));
    settle(&mut s);
    assert_eq!(
        s.game().characteristics(wrestlers).pt(),
        (4, 4),
        "a land creature"
    );
    assert!(observed_keywords(&s, wrestlers).has(Keyword::Trample));

    let mut s = five_color_setup(&["Earth Rumble Wrestlers", "Forest"]);
    let wrestlers = s.force_permanent_on_battlefield(0, "Earth Rumble Wrestlers");
    play_and_settle(&mut s, "Forest");
    assert_eq!(
        s.game().characteristics(wrestlers).pt(),
        (4, 4),
        "a land entered"
    );
    assert!(observed_keywords(&s, wrestlers).has(Keyword::Trample));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(
        s.game().characteristics(wrestlers).pt(),
        (3, 4),
        "a new turn"
    );
    assert!(!observed_keywords(&s, wrestlers).has(Keyword::Trample));
}

#[test]
fn earth_rumble_wrestlers_read_the_type_as_the_permanent_entered() {
    for (name, new_type, expected_power) in [
        ("Forest", CardType::Artifact, 4),
        ("Gray Ogre", CardType::Land, 3),
    ] {
        let mut s = five_color_setup(&["Earth Rumble Wrestlers", name]);
        let wrestlers = s.force_permanent_on_battlefield(0, "Earth Rumble Wrestlers");
        let entrant = enter_and_settle(&mut s, name);
        let entrant = s.game().lookup_current_permanent(entrant).unwrap();
        until_end_of_turn(
            &mut s,
            entrant,
            Modification::SetTypes {
                types: vec![new_type],
                subtypes: Vec::new(),
            },
        );
        assert_eq!(
            s.game().characteristics(wrestlers).pt(),
            (expected_power, 4),
            "{name}"
        );
    }
}

/// Attack with player 0's `attackers`, let player 1 decline to block, and
/// settle combat damage and its triggers with default choices.
fn hit_and_settle(s: &mut Scenario, attackers: &[PermanentId]) {
    attack_and_settle(s, attackers, None);
    s.advance_to_step(StepKind::PostcombatMain);
    settle(s);
}

/// One trigger per creature that connects; the fourth quest counter draws.
#[test]
fn waterbender_ascension_counts_each_connecting_creature_and_draws_at_four() {
    let mut s = five_color_setup(&["Waterbender Ascension", "Gray Ogre"]);
    let ascension = s.force_permanent_on_battlefield(0, "Waterbender Ascension");
    let ogres = [
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
    ];
    let hand = s.zone_size(0, ZoneType::Hand);
    hit_and_settle(&mut s, &ogres);
    assert_eq!(counters_of(&s, ascension, CounterKind::Quest), 2);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand, "below four: no draw");

    let mut s = five_color_setup(&["Waterbender Ascension", "Gray Ogre"]);
    let ascension = s.force_permanent_on_battlefield(0, "Waterbender Ascension");
    set_counters(&mut s, ascension, CounterKind::Quest, 3);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let hand = s.zone_size(0, ZoneType::Hand);
    hit_and_settle(&mut s, &[ogre]);
    assert_eq!(counters_of(&s, ascension, CounterKind::Quest), 4);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
}

#[test]
fn waterbender_ascension_waterbends_a_creature_unblockable() {
    let mut s = five_color_setup(&["Waterbender Ascension", "Gray Ogre"]);
    let ascension = s.force_permanent_on_battlefield(0, "Waterbender Ascension");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let helper = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "3");
    activate(&mut s, ascension, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Waterbend);
    assert!(s.choose_waterbend_tap(helper));
    assert!(s.take_action_by_type(ActionType::PayCost));
    settle(&mut s);
    assert!(s.game().cant_be_blocked(ogre));
}

/// Entry pumps the team; any number of connecting Allies draw one card, and
/// a non-Ally connecting draws none.
#[test]
fn invasion_tactics_pumps_on_entry_and_draws_once_for_connecting_allies() {
    let mut s = five_color_setup(&["Invasion Tactics", "Earth Kingdom Jailer", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    enter_and_settle(&mut s, "Invasion Tactics");
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 4));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(
        s.game().characteristics(ogre).pt(),
        (2, 2),
        "until end of turn"
    );

    let mut s = five_color_setup(&["Invasion Tactics", "Earth Kingdom Jailer", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Invasion Tactics");
    let allies = [
        s.force_permanent_on_battlefield(0, "Earth Kingdom Jailer"),
        s.force_permanent_on_battlefield(0, "Earth Kingdom Jailer"),
    ];
    let hand = s.zone_size(0, ZoneType::Hand);
    hit_and_settle(&mut s, &allies);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);

    let mut s = five_color_setup(&["Invasion Tactics", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Invasion Tactics");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let hand = s.zone_size(0, ZoneType::Hand);
    hit_and_settle(&mut s, &[ogre]);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand);
}

/// Appa airbends any number of other nonland permanents you control (lands
/// and Appa are not offered); casting one from exile makes an Ally, casting
/// from hand does not.
#[test]
fn appa_airbends_any_number_and_makes_an_ally_for_casts_from_exile() {
    let mut s = five_color_setup(&["Appa, Steadfast Guardian", "Gray Ogre"]);
    let ogres = [
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
    ];
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    let ogre_cards = ogres.map(|ogre| card_of(&s, ogre));
    cast(&mut s, "Appa, Steadfast Guardian");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let offered = crate::support::inspect::offered_targets_with_aliases(&s);
    assert!(!offered.contains(&Target::Permanent(forest)));
    assert_eq!(offered.len(), 2, "only the two Ogres: {offered:?}");
    for ogre in ogres {
        assert!(s.choose_target(Target::Permanent(ogre)));
    }
    settle(&mut s);
    for object in ogre_cards {
        assert_eq!(zone_of(&s, object), Some(ZoneType::Exile));
    }

    s.set_player_mana_pool(0, "2");
    cast_card(&mut s, ogre_cards[0]);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Ally Token").len(), 1);
    s.set_player_mana_pool(0, "2R");
    cast(&mut s, "Gray Ogre");
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Ally Token").len(),
        1,
        "from hand"
    );
}

/// A cast from exile and an entry from exile each counter every creature
/// you control; Zuko's firebending adds his current power in red.
#[test]
fn fire_lord_zuko_counters_the_team_for_exile_casts_and_entries() {
    let mut s = five_color_setup(&["Fire Lord Zuko", "Gray Ogre"]);
    let zuko = s.force_permanent_on_battlefield(0, "Fire Lord Zuko");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let exiled = find_owned_card_off_battlefield(&s, 0, "Gray Ogre");
    let exiled = move_card(&mut s, exiled, ZoneType::Exile);
    let exiled = move_card(&mut s, exiled, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    settle(&mut s);
    let entered = permanent_of(&s, exiled).unwrap();
    for creature in [zuko, ogre, entered] {
        assert_eq!(counters(&s, creature), 1, "entry from exile");
    }

    let in_hand = find_owned_card_off_battlefield(&s, 0, "Gray Ogre");
    let in_hand = move_card(&mut s, in_hand, ZoneType::Hand);
    s.set_player_mana_pool(0, "2R");
    cast_card(&mut s, in_hand);
    settle(&mut s);
    assert_eq!(counters(&s, zuko), 1, "a cast from hand adds nothing");

    attack_and_settle(&mut s, &[zuko], None);
    assert_eq!(combat_red(&s), 3, "firebending X = power 3");
}

/// The entry trigger reads the X Wan Shi Tong was cast with: X counters and
/// half X cards rounded down; put onto the battlefield uncast, X is 0.
#[test]
fn wan_shi_tong_enters_with_x_counters_and_draws_half_x() {
    let mut s = five_color_unfunded_setup(&["Wan Shi Tong, Librarian"]);
    s.set_player_mana_pool(0, "UU3");
    let object = cast(&mut s, "Wan Shi Tong, Librarian");
    choose_mode(&mut s, 3);
    let hand = s.zone_size(0, ZoneType::Hand);
    settle(&mut s);
    let wan = permanent_of(&s, object).unwrap();
    assert_eq!(counters(&s, wan), 3);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1, "half of 3");
    assert!(keywords(&s, wan).has(Keyword::Vigilance) && keywords(&s, wan).has(Keyword::Flying));

    let mut s = five_color_unfunded_setup(&["Wan Shi Tong, Librarian"]);
    let hand = s.zone_size(0, ZoneType::Hand);
    enter_and_settle(&mut s, "Wan Shi Tong, Librarian");
    let wan = permanent_named(&s, "Wan Shi Tong, Librarian");
    assert_eq!(counters(&s, wan), 0);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand);
}

/// Submit an unavailable X with a current binding, so rejection cannot be
/// attributed to a stale command. The witness covers costs, zones, pending
/// decisions, events, RNG, legal offers and both viewers' observations.
fn assert_unavailable_wan_x_unchanged(s: &mut Scenario, values: &[usize]) {
    let offers = s.game().decision_surface().unwrap();
    let command = offers
        .decode(&DecisionSubmission {
            offer_id: offers.projection().offers[0].id,
        })
        .unwrap();
    let AtomicCommand::SearchAction { binding, .. } = command;
    let player = s.action_space().player.unwrap();
    let before = witness(s.game());
    for &mode in values {
        let command = AtomicCommand::SearchAction {
            binding,
            action: Action::ChooseMode { player, mode },
        };
        assert!(
            matches!(
                s.game_mut().apply_atomic_command(&command),
                Err(DecisionSurfaceError::StaleOrIllegal(_))
            ),
            "unavailable X={mode} must reject"
        );
        assert_eq!(witness(s.game()), before, "X={mode} changed the game");
    }
}

/// Seven untapped basics with no floating mana pay {X}{U}{U} only for X<=5.
/// Every offered X completes payment; direct larger values leave the decision
/// intact and spend neither mana nor lands.
#[test]
fn wan_shi_tong_rejects_unpayable_x_without_changing_state() {
    let mut s = five_color_unfunded_setup(&["Wan Shi Tong, Librarian"]);
    force_lands(&mut s, 0, "Island", 3);
    force_lands(&mut s, 0, "Forest", 3);
    force_lands(&mut s, 0, "Mountain", 1);
    let object = cast(&mut s, "Wan Shi Tong, Librarian");
    assert_eq!(pool(&s).total(), 0);
    let lands: Vec<_> = ["Island", "Forest", "Mountain"]
        .into_iter()
        .flat_map(|name| s.battlefield_permanents_named(0, name))
        .collect();
    assert_eq!(lands.len(), 7);
    assert!(lands.iter().all(|land| !tapped(&s, *land)));
    let values: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .map(|action| match action {
            Action::ChooseMode { mode, .. } => *mode,
            other => panic!("expected X announcement, got {other:?}"),
        })
        .collect();
    assert_eq!(values, (0..=5).collect::<Vec<_>>());
    assert_unavailable_wan_x_unchanged(&mut s, &[6, 255, usize::MAX]);
    let root = s.game().clone();
    let hand = s.zone_size(0, ZoneType::Hand);
    for x in values {
        *s.game_mut() = root.clone();
        choose_mode(&mut s, x);
        settle(&mut s);
        let wan = permanent_of(&s, object).unwrap();
        assert_eq!(counters(&s, wan), x as i32);
        // Wan Shi Tong left the hand as it was announced (CR 601.2a).
        assert_eq!(s.zone_size(0, ZoneType::Hand), hand + x / 2);
        assert_eq!(
            lands.iter().filter(|land| tapped(&s, **land)).count(),
            x + 2
        );
        assert_eq!(pool(&s).total(), 0);
        assert!(!s.game().is_game_over());
    }
}

/// CR 107.3b: airbend's {2} replaces {X}{U}{U}; X is zero, not free.
// Release notes: tla/airbend #3 (CR 107.3b)
#[test]
fn wan_shi_tong_airbend_fixes_x_to_zero_and_pays_two() {
    let mut s = five_color_unfunded_setup(&["Wan Shi Tong, Librarian", "Glider Staff"]);
    let wan = s.force_permanent_on_battlefield(0, "Wan Shi Tong, Librarian");
    let object = card_of(&s, wan);
    s.set_player_mana_pool(0, "2W");
    cast(&mut s, "Glider Staff");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(wan)));
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Exile));

    s.set_player_mana_pool(0, "2");
    let hand = s.zone_size(0, ZoneType::Hand);
    cast_card(&mut s, object);
    assert_ne!(
        s.action_space().kind,
        ActionSpaceKind::Modal,
        "no X announcement"
    );
    assert_unavailable_wan_x_unchanged(&mut s, &[1, 6, 255]);
    settle(&mut s);
    let wan = permanent_of(&s, object).unwrap();
    assert_eq!(counters(&s, wan), 0);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand, "X zero draws nothing");
    assert_eq!(pool(&s).total(), 0, "the alternative cost was paid");
    assert!(!s.game().is_game_over());
}

/// Paying the printed cost with any type of mana still pays for X.
#[test]
fn wan_shi_tong_any_type_mana_preserves_payable_x() {
    let mut s = five_color_unfunded_setup(&["Wan Shi Tong, Librarian", "Azula, Cunning Usurper"]);
    let wan = s.force_permanent_on_battlefield(1, "Wan Shi Tong, Librarian");
    let object = card_of(&s, wan);
    s.set_player_mana_pool(0, "2UBB");
    cast(&mut s, "Azula, Cunning Usurper");
    advance_targeting_opponent(&mut s, ActionSpaceKind::LookAndSelect);
    choose(
        &mut s,
        |action| matches!(action, Action::SelectCard { object: chosen, .. } if *chosen == object),
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Exile));

    s.set_player_mana_pool(0, "7");
    let hand = s.zone_size(0, ZoneType::Hand);
    cast_card(&mut s, object);
    let values: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .map(|action| match action {
            Action::ChooseMode { mode, .. } => *mode,
            other => panic!("expected X announcement, got {other:?}"),
        })
        .collect();
    assert_eq!(values, (0..=5).collect::<Vec<_>>());
    assert_unavailable_wan_x_unchanged(&mut s, &[6, 255, usize::MAX]);
    choose_mode(&mut s, 5);
    settle(&mut s);
    let wan = permanent_of(&s, object).unwrap();
    assert_eq!(counters(&s, wan), 5);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 2);
    assert_eq!(pool(&s).total(), 0);
}

/// An opponent's search, even landcycling, grows Wan Shi Tong and draws;
/// your own search does not.
#[test]
fn wan_shi_tong_grows_and_draws_when_an_opponent_searches() {
    let mut s = five_color_setup(&["Wan Shi Tong, Librarian", "Saber-Tooth Moose-Lion"]);
    let wan = s.force_permanent_on_battlefield(0, "Wan Shi Tong, Librarian");
    let own = move_from_library(&mut s, 0, "Saber-Tooth Moose-Lion", ZoneType::Hand);
    s.set_player_mana_pool(0, "2");
    activate_card(&mut s, own, 0);
    settle(&mut s);
    assert_eq!(counters(&s, wan), 0, "your own search");

    let theirs = move_from_library(&mut s, 1, "Saber-Tooth Moose-Lion", ZoneType::Hand);
    s.advance_to_active_step(1, StepKind::Main);
    let hand = s.zone_size(0, ZoneType::Hand);
    s.set_player_mana_pool(1, "2");
    activate_card(&mut s, theirs, 0);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert!(
        s.game()
            .state
            .stack_objects
            .iter()
            .all(|object| !matches!(object, StackObject::TriggeredAbility(_))),
        "Wan Shi Tong hasn't gone on the stack while the search is resolving"
    );
    assert_eq!(counters(&s, wan), 0);
    let forest = offered_cards(&s)[0];
    select_card(&mut s, forest);
    assert_eq!(zone_of(&s, forest), Some(ZoneType::Hand));
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [StackObject::TriggeredAbility(_)]
    ));
    resolve_top(&mut s);
    assert_eq!(counters(&s, wan), 1);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
}

/// Searching an opponent's library (The Rise of Sozin) is not their search:
/// Wan Shi Tong stays put whoever controls him.
#[test]
fn wan_shi_tong_ignores_searches_of_an_opponents_library() {
    for owner in [0, 1] {
        let mut s =
            five_color_setup(&["The Rise of Sozin", "Wan Shi Tong, Librarian", "Gray Ogre"]);
        enter_saga(&mut s, "The Rise of Sozin");
        let wan = s.force_permanent_on_battlefield(owner, "Wan Shi Tong, Librarian");
        next_main_phase(&mut s);
        target_opponent(&mut s);
        pass_until(&mut s, ActionSpaceKind::Modal);
        sozin_name(&mut s, "Gray Ogre");
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        settle(&mut s);
        assert_eq!(counters(&s, wan), 0, "player 0 searched player 1's library");
    }
}

/// Declare player 0's `attackers` and pass priority until a decision other
/// than priority (the first attack trigger's choice).
fn attack_until_decision(s: &mut Scenario, attackers: &[PermanentId]) {
    for attacker in attackers {
        clear_summoning_sickness(s, *attacker);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        let index = s.action_space().actions.iter().position(|action| {
            matches!(action, Action::DeclareAttacker { permanent, attack: Some(_), .. }
                if attackers.contains(permanent))
        });
        match index {
            Some(index) => s.step_action(index),
            None => s.decline_attack(),
        }
    }
    for _ in 0..20 {
        if s.action_space().kind != ActionSpaceKind::Priority {
            return;
        }
        s.pass_priority();
    }
    panic!("no decision followed the attack");
}

/// Sacrificing another creature draws and grows the merchant; declining does
/// neither, and the merchant itself is never a candidate.
#[test]
fn beetle_headed_merchants_may_sacrifice_another_to_draw_and_grow() {
    let mut s = five_color_setup(&["Beetle-Headed Merchants", "Gray Ogre"]);
    let merchants = s.force_permanent_on_battlefield(0, "Beetle-Headed Merchants");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let hand = s.zone_size(0, ZoneType::Hand);
    attack_until_decision(&mut s, &[merchants]);
    assert_eq!(offered_cards(&s), vec![card_of(&s, ogre)]);
    assert!(has_action(&s, |a| matches!(a, Action::Decline { .. })));
    let ogre_card = card_of(&s, ogre);
    select_card(&mut s, ogre_card);
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_none(), "sacrificed");
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
    assert_eq!(counters(&s, merchants), 1);

    let mut s = five_color_setup(&["Beetle-Headed Merchants", "Gray Ogre"]);
    let merchants = s.force_permanent_on_battlefield(0, "Beetle-Headed Merchants");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let hand = s.zone_size(0, ZoneType::Hand);
    attack_until_decision(&mut s, &[merchants]);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_some());
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand);
    assert_eq!(counters(&s, merchants), 0);
}

/// The chosen creature is tapped either way; only a sacrifice stuns it.
#[test]
fn vengeful_villagers_tap_the_target_and_stun_it_after_a_sacrifice() {
    for sacrifice in [true, false] {
        let mut s = five_color_setup(&["Vengeful Villagers", "Gray Ogre"]);
        let villagers = s.force_permanent_on_battlefield(0, "Vengeful Villagers");
        let fodder = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
        attack_until_decision(&mut s, &[villagers]);
        assert_eq!(offered_targets(&s), vec![Target::Permanent(victim)]);
        assert!(s.choose_target(Target::Permanent(victim)));
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        assert!(offered_cards(&s).contains(&card_of(&s, villagers)));
        if sacrifice {
            let fodder = card_of(&s, fodder);
            select_card(&mut s, fodder);
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        assert!(tapped(&s, victim));
        assert_eq!(
            counters_of(&s, victim, CounterKind::Stun),
            i32::from(sacrifice)
        );
    }
}

/// The end-step counter needs Katara tapped as the step begins (the
/// intervening "if" keeps the ability off the stack otherwise) and still
/// tapped as it resolves.
#[test]
fn katara_bending_prodigy_grows_at_end_step_only_while_tapped() {
    let mut s = five_color_setup(&["Katara, Bending Prodigy"]);
    let katara = s.force_permanent_on_battlefield(0, "Katara, Bending Prodigy");
    s.advance_to_active_step(0, StepKind::End);
    assert!(
        s.game().state.stack_objects.is_empty(),
        "untapped: no trigger"
    );
    assert_eq!(counters(&s, katara), 0);

    let mut s = five_color_setup(&["Katara, Bending Prodigy"]);
    let katara = s.force_permanent_on_battlefield(0, "Katara, Bending Prodigy");
    s.game_mut().state.permanents[katara]
        .as_mut()
        .unwrap()
        .tapped = true;
    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    s.game_mut().state.permanents[katara]
        .as_mut()
        .unwrap()
        .tapped = false;
    settle(&mut s);
    assert_eq!(counters(&s, katara), 0, "untapped before resolution");

    let mut s = five_color_setup(&["Katara, Bending Prodigy"]);
    let katara = s.force_permanent_on_battlefield(0, "Katara, Bending Prodigy");
    s.game_mut().state.permanents[katara]
        .as_mut()
        .unwrap()
        .tapped = true;
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(counters(&s, katara), 1);
}

#[test]
fn katara_bending_prodigy_waterbends_six_to_draw() {
    let mut s = five_color_setup(&["Katara, Bending Prodigy", "Gray Ogre"]);
    let katara = s.force_permanent_on_battlefield(0, "Katara, Bending Prodigy");
    let helpers: Vec<_> = (0..2)
        .map(|_| s.force_permanent_on_battlefield(0, "Gray Ogre"))
        .collect();
    s.set_player_mana_pool(0, "4");
    let hand = s.zone_size(0, ZoneType::Hand);
    activate(&mut s, katara, 0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Waterbend);
    for helper in helpers {
        assert!(s.choose_waterbend_tap(helper));
    }
    assert!(s.take_action_by_type(ActionType::PayCost));
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
}

/// Entry offers only Lessons, Sagas and Shrines among the top five; casting
/// one counters another creature you control, never Guru Pathik.
#[test]
fn guru_pathik_finds_a_lesson_or_shrine_and_grows_another_creature_on_casting_one() {
    let mut s = five_color_setup(&[
        "Guru Pathik",
        "Gray Ogre",
        "Northern Air Temple",
        "Seismic Sense",
    ]);
    let top = pin_top(
        &mut s,
        &[
            "Gray Ogre",
            "Northern Air Temple",
            "Gray Ogre",
            "Seismic Sense",
            "Gray Ogre",
        ],
    );
    enter_battlefield(&mut s, "Guru Pathik");
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let mut offered = offered_cards(&s);
    offered.sort();
    let mut expected = vec![top[1], top[3]];
    expected.sort();
    assert_eq!(offered, expected);
    select_card(&mut s, top[1]);
    settle(&mut s);
    assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Hand));

    let mut s = five_color_setup(&["Guru Pathik", "Gray Ogre", "Seismic Sense"]);
    let guru = s.force_permanent_on_battlefield(0, "Guru Pathik");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "G");
    cast(&mut s, "Seismic Sense");
    assert_eq!(offered_targets(&s), vec![Target::Permanent(ogre)]);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(counters(&s, ogre), 1);
    assert_eq!(counters(&s, guru), 0);
}

/// Another creature or a land dying counters a creature you control; a land
/// creature triggers once, and an opponent's creature not at all.
#[test]
fn long_feng_counters_a_creature_when_another_creature_or_a_land_dies() {
    let mut s = five_color_setup(&["Long Feng, Grand Secretariat", "Gray Ogre"]);
    let long_feng = s.force_permanent_on_battlefield(0, "Long Feng, Grand Secretariat");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let swamp = s.force_permanent_on_battlefield(0, "Swamp");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");

    let theirs_card = card_of(&s, theirs);
    move_card(&mut s, theirs_card, ZoneType::Graveyard);
    assert!(s.game().state.pending_triggers.is_empty(), "not yours");

    let swamp_card = card_of(&s, swamp);
    animate(&mut s, swamp);
    move_card(&mut s, swamp_card, ZoneType::Graveyard);
    assert_eq!(
        s.game().state.pending_triggers.len(),
        1,
        "a land creature once"
    );
    resolve_until_target(&mut s);
    assert!(s.choose_target(Target::Permanent(long_feng)));
    settle(&mut s);
    assert_eq!(counters(&s, long_feng), 1);

    let ogre_card = card_of(&s, ogre);
    move_card(&mut s, ogre_card, ZoneType::Graveyard);
    resolve_until_target(&mut s);
    assert_eq!(offered_targets(&s), vec![Target::Permanent(long_feng)]);
    assert!(s.choose_target(Target::Permanent(long_feng)));
    settle(&mut s);
    assert_eq!(counters(&s, long_feng), 2);
}

/// Refresh priority after a forced zone move and stop at the trigger's
/// target choice.
fn resolve_until_target(s: &mut Scenario) {
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(s, ActionSpaceKind::ChooseTarget);
}

/// Ward—waterbend {4}: the opponent may pay by tapping their own artifacts
/// and creatures, or decline and have their ability countered.
#[test]
fn the_unagi_wards_with_a_waterbend_the_opponent_may_pay_by_tapping() {
    for pay in [true, false] {
        let mut s = five_color_setup(&[
            "The Unagi of Kyoshi Island",
            "Weaponize the Monsters",
            "Gray Ogre",
        ]);
        let unagi = s.force_permanent_on_battlefield(0, "The Unagi of Kyoshi Island");
        let weapon = s.force_permanent_on_battlefield(1, "Weaponize the Monsters");
        let fodder = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let fodder = card_of(&s, fodder);
        let helpers: Vec<_> = (0..3)
            .map(|_| s.force_permanent_on_battlefield(1, "Gray Ogre"))
            .collect();
        s.advance_to_active_step(1, StepKind::Main);
        s.set_player_mana_pool(1, "3");
        activate_first(&mut s, weapon);
        assert!(s.choose_target(Target::Permanent(unagi)));
        select_card(&mut s, fodder);
        pass_until(&mut s, ActionSpaceKind::Waterbend);
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        if pay {
            for helper in &helpers {
                assert!(s.choose_waterbend_tap(*helper));
            }
            assert!(s.take_action_by_type(ActionType::PayCost));
            settle(&mut s);
            assert_eq!(permanent(&s, unagi).damage, 2, "paid: the ability resolves");
            assert!(helpers.iter().all(|helper| tapped(&s, *helper)));
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
            settle(&mut s);
            assert_eq!(permanent(&s, unagi).damage, 0, "countered");
        }
    }
}

/// Only an opponent's second draw in a turn draws you two cards.
#[test]
fn the_unagi_draws_two_when_an_opponent_draws_their_second_card() {
    let mut s = five_color_setup(&["The Unagi of Kyoshi Island"]);
    s.force_permanent_on_battlefield(0, "The Unagi of Kyoshi Island");
    s.advance_to_active_step(0, StepKind::Main);
    let hand = s.zone_size(0, ZoneType::Hand);
    s.game_mut().draw_cards(PlayerId(0), 2);
    resolve_until_priority(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 2, "your own draws");

    s.game_mut().draw_cards(PlayerId(1), 1);
    resolve_until_priority(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 2, "their first draw");
    s.game_mut().draw_cards(PlayerId(1), 2);
    resolve_until_priority(&mut s);
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        hand + 4,
        "two of yours, then two"
    );
}

/// Its own earthbend puts two counters: gain 2 the first time. A later
/// placement the same turn can't trigger it again; declining keeps the
/// option for the next placement.
#[test]
fn earth_kingdom_general_gains_that_much_life_once_each_turn() {
    let mut s = five_color_setup(&["Earth Kingdom General", "Guru Pathik", "Seismic Sense"]);
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    let life = s.game().state.players[0].life;
    enter_battlefield(&mut s, "Earth Kingdom General");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(forest)));
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert!(s.take_action_by_type(ActionType::PayCost));
    settle(&mut s);
    assert_eq!(counters(&s, forest), 2);
    assert_eq!(s.game().state.players[0].life, life + 2);
    let general = s.battlefield_permanents_named(0, "Earth Kingdom General")[0];
    assert_eq!(
        observed(&s, general).once_each_turn_used,
        1,
        "observed spent"
    );

    let guru = s.force_permanent_on_battlefield(0, "Guru Pathik");
    s.set_player_mana_pool(0, "G");
    cast(&mut s, "Seismic Sense");
    assert!(s.choose_target(Target::Permanent(forest)));
    settle(&mut s);
    assert_eq!(counters(&s, forest), 3);
    assert_eq!(s.game().state.players[0].life, life + 2, "used this turn");
    assert_eq!(counters(&s, guru), 0);

    let mut s = five_color_setup(&[
        "Earth Kingdom General",
        "Guru Pathik",
        "Seismic Sense",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Earth Kingdom General");
    s.force_permanent_on_battlefield(0, "Guru Pathik");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let life = s.game().state.players[0].life;
    for gain in [false, true] {
        s.set_player_mana_pool(0, "G");
        cast(&mut s, "Seismic Sense");
        assert!(s.choose_target(Target::Permanent(ogre)));
        pass_until(&mut s, ActionSpaceKind::PayOrNot);
        if gain {
            assert!(s.take_action_by_type(ActionType::PayCost));
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
    }
    assert_eq!(
        s.game().state.players[0].life,
        life + 1,
        "declining kept it"
    );
}

/// Activate the Planetarium and finish its scry 2 keeping both cards on top.
fn planetarium_scry(s: &mut Scenario, planetarium: PermanentId) {
    s.set_player_mana_pool(0, "1");
    activate(s, planetarium, 0);
    pay_rest(s);
    pass_until(s, ActionSpaceKind::Scry);
    while s.action_space().kind == ActionSpaceKind::Scry {
        s.step_action(0);
    }
}

/// After a scry, the top card may be cast for free once each turn; a land
/// on top offers nothing and spends nothing, and declining keeps the option.
#[test]
fn planetarium_casts_the_top_card_free_after_a_scry_once_each_turn() {
    let mut s = five_color_setup(&["Planetarium of Wan Shi Tong", "Gray Ogre", "Hill Giant"]);
    let planetarium = s.force_permanent_on_battlefield(0, "Planetarium of Wan Shi Tong");
    let top = pin_top(&mut s, &["Gray Ogre", "Hill Giant", "Gray Ogre"]);
    planetarium_scry(&mut s, planetarium);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(offered_cards(&s), vec![top[0]]);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(library_top(&s, 0), top[0], "declined: it stays on top");
    s.set_player_mana_pool(0, "2R");
    assert!(!castable(&mut s, top[0]), "the resolution window is closed");

    clear_summoning_sickness(&mut s, planetarium);
    s.game_mut().state.permanents[planetarium]
        .as_mut()
        .unwrap()
        .tapped = false;
    planetarium_scry(&mut s, planetarium);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let giant = s.game().state[top[1]].definition_id.0;
    let owner = Observation::for_player(s.game(), PlayerId(0));
    assert_eq!(owner.agent.known_library.get(&1), Some(&giant));
    select_card(&mut s, top[0]);
    settle(&mut s);
    let owner = Observation::for_player(s.game(), PlayerId(0));
    let opponent = Observation::for_player(s.game(), PlayerId(1));
    assert_eq!(owner.agent.known_library.get(&0), Some(&giant));
    assert!(opponent.opponent.known_library.is_empty());
    assert_eq!(
        zone_of(&s, top[0]),
        Some(ZoneType::Battlefield),
        "cast free"
    );

    s.game_mut().state.permanents[planetarium]
        .as_mut()
        .unwrap()
        .tapped = false;
    planetarium_scry(&mut s, planetarium);
    assert!(
        s.game().state.stack_objects.is_empty(),
        "a later scry doesn't put Planetarium's ability on the stack"
    );
    settle(&mut s);
    assert_eq!(library_top(&s, 0), top[1], "used this turn");

    let mut s = five_color_setup(&["Planetarium of Wan Shi Tong", "Gray Ogre"]);
    let planetarium = s.force_permanent_on_battlefield(0, "Planetarium of Wan Shi Tong");
    let top = pin_top(&mut s, &["Forest", "Gray Ogre"]);
    planetarium_scry(&mut s, planetarium);
    settle(&mut s);
    assert_eq!(library_top(&s, 0), top[0], "a land is not cast");
    let used = &s.game().state.turn.ability_uses_this_turn;
    assert!(used.is_empty(), "nothing spent");
}

#[test]
fn planetarium_kicked_lesson_on_opponents_turn() {
    let mut s = five_color_unfunded_setup(&[
        "Planetarium of Wan Shi Tong",
        "Hermitic Herbalist",
        "Aang's Journey",
    ]);
    let planetarium = s.force_permanent_on_battlefield(0, "Planetarium of Wan Shi Tong");
    let herbalist = s.force_permanent_on_battlefield(0, "Hermitic Herbalist");
    clear_summoning_sickness(&mut s, herbalist);
    s.allow_priority_floats();
    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();
    let lesson = pin_top(&mut s, &["Aang's Journey"])[0];
    planetarium_scry(&mut s, planetarium);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, lesson);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert_eq!(s.game().state.priority.holder, PlayerId(1));
    activate(&mut s, herbalist, 1);
    choose_mode(&mut s, 0);
    assert!(tapped(&s, herbalist));

    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    let spell = top_spell(&s);
    assert_eq!(spell.cast_from, Some(ZoneType::Library));
    assert!(spell.kicked);
}

/// Paying {1} as Ty Lee attacks triggers a reflexive ability whose target is
/// chosen then; that creature can't block. Declining triggers nothing.
#[test]
fn ty_lee_artful_acrobat_pays_one_so_a_creature_cant_block() {
    for pay in [true, false] {
        let mut s = five_color_setup(&["Ty Lee, Artful Acrobat", "Gray Ogre"]);
        let ty_lee = s.force_permanent_on_battlefield(0, "Ty Lee, Artful Acrobat");
        let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
        s.force_permanent_on_battlefield(0, "Mountain");
        attack_until_decision(&mut s, &[ty_lee]);
        assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);

        if !pay {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
            settle(&mut s);
            assert!(cant_block_sources(&s, blocker).is_empty());
            continue;
        }
        assert!(s.take_action_by_type(ActionType::PayCost));
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(offered_targets(&s).contains(&Target::Permanent(ty_lee)));
        assert!(s.choose_target(Target::Permanent(blocker)));
        let obs = Observation::for_player(s.game(), PlayerId(0));
        let text = obs
            .stack_objects
            .last()
            .unwrap()
            .description
            .as_deref()
            .unwrap();
        assert!(text.starts_with("Ty Lee, Artful Acrobat — "), "{text}");
        assert!(!text.contains("delayed ability"), "{text}");
        settle(&mut s);
        assert_eq!(cant_block_sources(&s, blocker), [None]);
        s.advance_to_active_step(0, StepKind::DeclareBlockers);
        assert!(!has_action(&s, |a| matches!(a,
            Action::DeclareBlocker { blocker: b, attacker: Some(_), .. } if *b == blocker)));
    }
}

/// Other creatures get +1/+0. Another permanent leaving during your turn
/// makes one Ally, once each turn; not during the opponent's turn.
#[test]
fn suki_courageous_rescuer_makes_an_ally_once_when_another_permanent_leaves_on_your_turn() {
    let mut s = five_color_setup(&["Suki, Courageous Rescuer", "Gray Ogre"]);
    let suki = s.force_permanent_on_battlefield(0, "Suki, Courageous Rescuer");
    let ogres: Vec<_> = (0..3)
        .map(|_| s.force_permanent_on_battlefield(0, "Gray Ogre"))
        .collect();
    assert_eq!(s.game().characteristics(ogres[0]).pt(), (3, 2));
    assert_eq!(
        s.game().characteristics(suki).pt(),
        (2, 4),
        "other creatures"
    );
    s.advance_to_active_step(1, StepKind::Main);
    let ogre = card_of(&s, ogres[0]);
    move_card(&mut s, ogre, ZoneType::Graveyard);
    resolve_until_priority(&mut s);
    assert!(
        s.battlefield_permanents_named(0, "Ally Token").is_empty(),
        "their turn"
    );

    s.advance_to_active_step(0, StepKind::Main);
    for ogre in &ogres[1..] {
        let object = card_of(&s, *ogre);
        move_card(&mut s, object, ZoneType::Hand);
        resolve_until_priority(&mut s);
    }
    assert_eq!(
        s.battlefield_permanents_named(0, "Ally Token").len(),
        1,
        "once each turn"
    );
}

fn offered_modes(s: &Scenario) -> Vec<usize> {
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    s.action_space()
        .actions
        .iter()
        .filter_map(|action| match action {
            Action::ChooseMode { mode, .. } => Some(*mode),
            _ => None,
        })
        .collect()
}

/// Momo's mode is chosen as its leave trigger is put on the stack; the
/// counter mode is offered only with a creature to target, and its target
/// is chosen right after.
#[test]
fn momo_chooses_its_mode_when_the_leave_trigger_is_put_on_the_stack() {
    let mut s = five_color_setup(&["Momo, Playful Pet", "Gray Ogre"]);
    let momo = s.force_permanent_on_battlefield(0, "Momo, Playful Pet");
    let momo = card_of(&s, momo);
    move_card(&mut s, momo, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::Modal);
    assert_eq!(offered_modes(&s), vec![0, 2], "no creature for the counter");
    assert!(
        s.game().state.stack_objects.is_empty(),
        "not yet on the stack"
    );
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Food Token").len(), 1);

    let mut s = five_color_setup(&["Momo, Playful Pet", "Gray Ogre"]);
    let momo = s.force_permanent_on_battlefield(0, "Momo, Playful Pet");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let momo = card_of(&s, momo);
    move_card(&mut s, momo, ZoneType::Hand);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::Modal);
    assert_eq!(offered_modes(&s), vec![0, 1, 2]);
    choose_mode(&mut s, 1);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(counters(&s, ogre), 1);
}

/// Entering or attacking, Appa grants flying or airbends another nonland
/// permanent you control, chosen with its target as the trigger is placed.
#[test]
fn appa_loyal_sky_bison_grants_flying_or_airbends_another_permanent() {
    let mut s = five_color_setup(&["Appa, Loyal Sky Bison", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    enter_battlefield(&mut s, "Appa, Loyal Sky Bison");
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(s.game().characteristics(ogre).keywords.has(Keyword::Flying));

    let appa = s.battlefield_permanents_named(0, "Appa, Loyal Sky Bison")[0];
    let ogre_card = card_of(&s, ogre);
    attack_until_decision(&mut s, &[appa]);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    choose_mode(&mut s, 1);
    assert_eq!(
        offered_targets(&s),
        vec![Target::Permanent(ogre)],
        "another"
    );
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Exile));
}

/// A dying nonland creature earthbends X, its power as it last existed; a
/// land creature dying earthbends nothing.
#[test]
fn beifongs_bounty_hunters_earthbend_by_the_dead_creatures_last_power() {
    let mut s = five_color_setup(&["Beifong's Bounty Hunters", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Beifong's Bounty Hunters");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::ModifyPt {
            power: 1,
            toughness: 0,
        },
    );
    let ogre = card_of(&s, ogre);
    move_card(&mut s, ogre, ZoneType::Graveyard);
    resolve_until_target(&mut s);
    assert!(s.choose_target(Target::Permanent(forest)));
    settle(&mut s);
    assert_eq!(counters(&s, forest), 3, "pumped power 3");

    let forest_card = card_of(&s, forest);
    move_card(&mut s, forest_card, ZoneType::Graveyard);
    resolve_until_priority(&mut s);
    let lands = s.battlefield_permanents_named(0, "Forest");
    assert!(
        lands.iter().all(|land| counters(&s, *land) == 0),
        "a land creature earthbends nothing"
    );
}

/// Hei Bai grows by sacrificing another permanent and hands its counters to
/// a creature you control as it leaves.
#[test]
fn hei_bai_feeds_on_a_sacrifice_and_passes_its_counters_on_when_it_leaves() {
    let mut s = five_color_setup(&["Hei Bai, Spirit of Balance", "Gray Ogre"]);
    let fodder = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let heir = s.force_permanent_on_battlefield(0, "Gray Ogre");
    enter_battlefield(&mut s, "Hei Bai, Spirit of Balance");
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let hei_bai = s.battlefield_permanents_named(0, "Hei Bai, Spirit of Balance")[0];
    assert!(
        !offered_cards(&s).contains(&card_of(&s, hei_bai)),
        "another"
    );
    let fodder = card_of(&s, fodder);
    select_card(&mut s, fodder);
    settle(&mut s);
    assert_eq!(counters(&s, hei_bai), 2);

    let hei_bai_card = card_of(&s, hei_bai);
    move_card(&mut s, hei_bai_card, ZoneType::Hand);
    resolve_until_target(&mut s);
    assert_eq!(offered_targets(&s), vec![Target::Permanent(heir)]);
    assert!(s.choose_target(Target::Permanent(heir)));
    settle(&mut s);
    assert_eq!(counters(&s, heir), 2);
}

/// Hei Bai hands over a copy of every counter kind it had (not just +1/+1),
/// -1/-1 counters included, which can kill the recipient; a Buzzard-Wasp
/// Colony targeted by it gets counters from both abilities.
#[test]
fn hei_bai_copies_every_counter_kind_and_a_colony_recipient_receives_both_triggers() {
    let mut s = five_color_setup(&[
        "Hei Bai, Spirit of Balance",
        "Gray Ogre",
        "Buzzard-Wasp Colony",
    ]);
    let heir = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let hei_bai = s.force_permanent_on_battlefield(0, "Hei Bai, Spirit of Balance");
    set_counters(&mut s, hei_bai, CounterKind::PlusOnePlusOne, 2);
    set_counters(&mut s, hei_bai, CounterKind::Stun, 3);
    let hei_bai_card = card_of(&s, hei_bai);
    move_card(&mut s, hei_bai_card, ZoneType::Hand);
    resolve_until_target(&mut s);
    assert!(s.choose_target(Target::Permanent(heir)));
    settle(&mut s);
    assert_eq!(counters_of(&s, heir, CounterKind::PlusOnePlusOne), 2);
    assert_eq!(counters_of(&s, heir, CounterKind::Stun), 3, "every kind");

    // -1/-1 counters are carried over and can kill the recipient.
    let mut s = five_color_setup(&["Hei Bai, Spirit of Balance", "Gray Ogre"]);
    let victim = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let victim_card = card_of(&s, victim);
    let hei_bai = s.force_permanent_on_battlefield(0, "Hei Bai, Spirit of Balance");
    set_counters(&mut s, hei_bai, CounterKind::MinusOneMinusOne, 2);
    let hei_bai_card = card_of(&s, hei_bai);
    move_card(&mut s, hei_bai_card, ZoneType::Hand);
    resolve_until_target(&mut s);
    assert!(s.choose_target(Target::Permanent(victim)));
    settle(&mut s);
    assert_eq!(zone_of(&s, victim_card), Some(ZoneType::Graveyard));

    // Dying with a Colony in play: the Colony copies the counters itself and
    // also receives Hei Bai's copy when targeted.
    let mut s = five_color_setup(&[
        "Hei Bai, Spirit of Balance",
        "Buzzard-Wasp Colony",
        "Lightning Strike",
    ]);
    let colony = s.force_permanent_on_battlefield(0, "Buzzard-Wasp Colony");
    let hei_bai = s.force_permanent_on_battlefield(0, "Hei Bai, Spirit of Balance");
    set_counters(&mut s, hei_bai, CounterKind::Stun, 2);
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(hei_bai)));
    choose_mode(&mut s, 0);
    resolve_until_target(&mut s);
    assert!(s.choose_target(Target::Permanent(colony)));
    settle(&mut s);
    assert_eq!(
        counters_of(&s, colony, CounterKind::Stun),
        4,
        "both abilities"
    );
}

/// Entry airbends up to one creature; each creature you control entering
/// adds a quest counter; at four the end step blinks a creature you control,
/// which returns as a new object without its counters.
#[test]
fn airbender_ascension_airbends_counts_creatures_and_blinks_at_four() {
    let mut s = five_color_setup(&["Airbender Ascension", "Gray Ogre"]);
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let theirs_card = card_of(&s, theirs);
    enter_battlefield(&mut s, "Airbender Ascension");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(theirs)));
    settle(&mut s);
    assert_eq!(zone_of(&s, theirs_card), Some(ZoneType::Exile));
    let ascension = s.battlefield_permanents_named(0, "Airbender Ascension")[0];
    enter_battlefield(&mut s, "Gray Ogre");
    resolve_until_priority(&mut s);
    assert_eq!(counters_of(&s, ascension, CounterKind::Quest), 1);

    s.advance_to_active_step(0, StepKind::End);
    assert!(s.game().state.stack_objects.is_empty(), "below four");

    let mut s = five_color_setup(&["Airbender Ascension", "Gray Ogre"]);
    let ascension = s.force_permanent_on_battlefield(0, "Airbender Ascension");
    set_counters(&mut s, ascension, CounterKind::Quest, 4);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    let ogre_card = card_of(&s, ogre);
    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let returned = permanent_of(&s, ogre_card).expect("returned");
    assert_eq!(counters(&s, returned), 0, "a new object");
    assert_eq!(
        counters_of(&s, ascension, CounterKind::Quest),
        5,
        "its return is a creature entering"
    );
}

/// Entry earthbends then fetches a tapped basic; a land entering adds a
/// quest counter, and from the fourth a reflexive trigger counters a
/// creature and gives it trample.
#[test]
fn earthbender_ascension_earthbends_fetches_and_rewards_landfall_at_four() {
    let mut s = five_color_setup(&["Earthbender Ascension", "Gray Ogre"]);
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    enter_battlefield(&mut s, "Earthbender Ascension");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(forest)));
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let land = offered_cards(&s)[0];
    select_card(&mut s, land);
    settle(&mut s);
    assert_eq!(counters(&s, forest), 2);
    let fetched = permanent_of(&s, land).expect("fetched");
    assert!(tapped(&s, fetched));
    let ascension = s.battlefield_permanents_named(0, "Earthbender Ascension")[0];
    assert_eq!(
        counters_of(&s, ascension, CounterKind::Quest),
        1,
        "landfall"
    );

    set_counters(&mut s, ascension, CounterKind::Quest, 3);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    enter_battlefield(&mut s, "Plains");
    resolve_until_target(&mut s);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(counters_of(&s, ascension, CounterKind::Quest), 4);
    assert_eq!(counters(&s, ogre), 1);
    assert!(s
        .game()
        .characteristics(ogre)
        .keywords
        .has(Keyword::Trample));
}

/// Ward countering an ability announces GameEvent::AbilityCountered with the
/// ability, its source, its controller and the countering source, and no
/// spell is countered.
#[test]
fn countering_an_ability_emits_ability_countered() {
    let mut s = five_color_setup(&["Dragonfly Swarm", "Weaponize the Monsters", "Gray Ogre"]);
    let swarm = s.force_permanent_on_battlefield(0, "Dragonfly Swarm");
    let weapon = s.force_permanent_on_battlefield(1, "Weaponize the Monsters");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre = card_of(&s, ogre);
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "2");
    activate_first(&mut s, weapon);
    assert!(s.choose_target(Target::Permanent(swarm)));
    select_card(&mut s, ogre);
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    s.drain_events();
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    let events = s.drain_events();
    let countered = events.iter().find_map(|event| match event {
        GameEvent::AbilityCountered {
            source_object,
            controller,
            by,
            ..
        } => Some((*source_object, *controller, *by)),
        _ => None,
    });
    assert_eq!(
        countered,
        Some((
            Some(card_of(&s, weapon)),
            PlayerId(1),
            Some(card_of(&s, swarm))
        ))
    );
    assert!(!events
        .iter()
        .any(|event| matches!(event, GameEvent::SpellCountered { .. })));
}

/// Its prowess and each Ally's granted prowess trigger on a noncreature
/// spell, as does the Ally token it makes; other Allies have menace.
#[test]
fn sokka_tenacious_tactician_gives_allies_menace_and_prowess_and_makes_allies() {
    let mut s = five_color_setup(&["Sokka, Tenacious Tactician", "Yip Yip!", "Gray Ogre"]);
    let sokka = s.force_permanent_on_battlefield(0, "Sokka, Tenacious Tactician");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().create_token("token.ally", PlayerId(0));
    let ally = s.battlefield_permanents_named(0, "Ally Token")[0];
    assert!(keywords(&s, sokka).has(Keyword::Menace));
    assert!(
        s.game().characteristics(ally).keywords.has(Keyword::Menace),
        "granted"
    );
    assert!(
        !s.game().characteristics(ogre).keywords.has(Keyword::Menace),
        "not an Ally"
    );

    cast(&mut s, "Yip Yip!");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(sokka).pt(), (4, 4));
    assert_eq!(
        s.game().characteristics(ally).pt(),
        (2, 2),
        "granted prowess"
    );
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 4), "Yip Yip! only");
    assert_eq!(s.battlefield_permanents_named(0, "Ally Token").len(), 2);

    cast(&mut s, "Gray Ogre");
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Ally Token").len(),
        2,
        "a creature spell"
    );
}

/// An Ally's triggered abilities, printed or granted, trigger twice under
/// Katara; a non-Ally's trigger once.
#[test]
fn katara_the_fearless_makes_ally_triggers_trigger_an_additional_time() {
    let mut s = five_color_setup(&[
        "Katara, the Fearless",
        "Sokka, Tenacious Tactician",
        "Yip Yip!",
    ]);
    let katara = s.force_permanent_on_battlefield(0, "Katara, the Fearless");
    let sokka = s.force_permanent_on_battlefield(0, "Sokka, Tenacious Tactician");
    s.game_mut().create_token("token.monk", PlayerId(0));
    let monk = s.battlefield_permanents_named(0, "Monk Token")[0];
    cast(&mut s, "Yip Yip!");
    assert!(s.choose_target(Target::Permanent(katara)));
    settle(&mut s);
    assert_eq!(
        s.game().characteristics(sokka).pt(),
        (5, 5),
        "its prowess twice"
    );
    assert_eq!(
        s.game().characteristics(katara).pt(),
        (7, 7),
        "Yip Yip! and granted prowess twice"
    );
    assert_eq!(s.battlefield_permanents_named(0, "Ally Token").len(), 2);
    assert_eq!(
        s.game().characteristics(monk).pt(),
        (2, 2),
        "not an Ally: once"
    );
}

/// Entering and attacking each exile up to one card from any graveyard; a
/// creature card makes a Clue. Your second draw each turn drains 1.
#[test]
fn raven_eagle_exiles_graveyard_cards_clues_creatures_and_drains_on_your_second_draw() {
    let mut s = five_color_setup(&["Raven Eagle", "Gray Ogre", "Lightning Strike"]);
    let ogre = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    let ogre_object = now(&s, ogre);
    let strike = plant_in_graveyard(&mut s, 0, "Lightning Strike");
    let strike_object = now(&s, strike);
    enter_battlefield(&mut s, "Raven Eagle");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::GraveyardCard(ogre_object)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Exile));
    assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 1);

    let eagle = permanent_named(&s, "Raven Eagle");
    attack_and_settle(&mut s, &[eagle], Some(Target::GraveyardCard(strike_object)));
    assert_eq!(zone_of(&s, strike), Some(ZoneType::Exile));
    assert_eq!(
        s.battlefield_permanents_named(0, "Clue Token").len(),
        1,
        "not a creature card"
    );

    let (mine, theirs) = (s.life(0), s.life(1));
    s.game_mut().draw_cards(PlayerId(0), 2);
    resolve_until_priority(&mut s);
    assert_eq!((s.life(0), s.life(1)), (mine + 1, theirs - 1));
}

/// Entering or attacking without a chosen graveyard target leaves Raven Eagle
/// untouched, exiles nothing, and makes no Clue.
#[test]
fn raven_eagle_without_a_chosen_target_leaves_itself_alone() {
    for with_graveyard_card in [false, true] {
        let mut s = five_color_setup(&["Raven Eagle", "Gray Ogre"]);
        let ogre = with_graveyard_card.then(|| plant_in_graveyard(&mut s, 1, "Gray Ogre"));
        enter_battlefield(&mut s, "Raven Eagle");
        if with_graveyard_card {
            pass_until(&mut s, ActionSpaceKind::ChooseTarget);
            assert!(s.take_action_by_type(ActionType::DeclineChoice));
        }
        settle(&mut s);
        let eagle = permanent_named(&s, "Raven Eagle");
        clear_summoning_sickness(&mut s, eagle);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, eagle);
        if with_graveyard_card {
            pass_until(&mut s, ActionSpaceKind::ChooseTarget);
            assert!(s.take_action_by_type(ActionType::DeclineChoice));
        }
        settle(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(0, "Raven Eagle"),
            vec![eagle]
        );
        if let Some(ogre) = ogre {
            assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
        }
        s.assert_zone_size(0, ZoneType::Exile, 0);
        s.assert_zone_size(1, ZoneType::Exile, 0);
        assert!(s.battlefield_permanents_named(0, "Clue Token").is_empty());
    }
}

/// From the graveyard, your second draw offers {B} to return it with a
/// finality counter; dying again exiles it.
#[test]
fn wolfbat_returns_from_your_graveyard_on_your_second_draw_with_a_finality_counter() {
    let mut s = five_color_setup(&["Wolfbat", "Lightning Strike"]);
    let wolfbat = plant_in_graveyard(&mut s, 0, "Wolfbat");
    s.advance_to_active_step(0, StepKind::Main);
    s.game_mut().draw_cards(PlayerId(0), 1);
    resolve_until_priority(&mut s);
    assert_eq!(
        zone_of(&s, wolfbat),
        Some(ZoneType::Graveyard),
        "first draw"
    );
    s.game_mut().draw_cards(PlayerId(0), 1);
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert!(s.take_action_by_type(ActionType::PayCost));
    settle(&mut s);
    let returned = permanent_of(&s, wolfbat).expect("returned");
    assert_eq!(counters_of(&s, returned, CounterKind::Finality), 1);

    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(returned)));
    settle(&mut s);
    assert_eq!(zone_of(&s, wolfbat), Some(ZoneType::Exile), "finality");
}

/// The chosen creature dying this turn earthbends 4; one that dies on a
/// later turn does nothing.
#[test]
fn fatal_fissure_earthbends_four_when_that_creature_dies_this_turn() {
    let mut s = five_color_setup(&["Fatal Fissure", "Lightning Strike", "Gray Ogre"]);
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Fatal Fissure");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(forest)));
    settle(&mut s);
    assert_eq!(counters(&s, forest), 4);
    assert_eq!(s.game().characteristics(forest).pt(), (4, 4));

    let mut s = five_color_setup(&["Fatal Fissure", "Lightning Strike", "Gray Ogre"]);
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Fatal Fissure");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(s.game().state.delayed_triggers.is_empty(), "this turn only");
    s.set_player_mana_pool(0, "1R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(counters(&s, forest), 0);
}

/// Attacking makes a Ballistic Boulder tapped and attacking, sacrificed at
/// the next end step; the Trebuchet itself has defender.
#[test]
fn fire_navy_trebuchet_attacks_with_a_boulder_sacrificed_at_end_step() {
    let mut s = five_color_setup(&["Fire Navy Trebuchet", "Gray Ogre"]);
    let trebuchet = s.force_permanent_on_battlefield(0, "Fire Navy Trebuchet");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, trebuchet);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert!(!s.action_space().actions.iter().any(|action| matches!(
        action,
        Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == trebuchet
    )));
    let mut s = five_color_setup(&["Fire Navy Trebuchet", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Fire Navy Trebuchet");
    let ogre_too = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let _ = ogre;
    let life = s.life(1);
    attack_and_settle(&mut s, &[ogre_too], None);
    let boulder = s.battlefield_permanents_named(0, "Ballistic Boulder")[0];
    assert!(tapped(&s, boulder));
    assert!(permanent(&s, boulder).attacking);
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(s.life(1), life - 4, "the Ogre and the Boulder hit");
    assert!(s
        .battlefield_permanents_named(0, "Ballistic Boulder")
        .is_empty());
}

/// All creatures get -2/-2. Paying the waterbend also gains 1 life for each
/// creature that dies this turn.
#[test]
fn ruinous_waterbending_shrinks_everything_and_kicked_gains_life_per_death() {
    let mut s = five_color_setup(&["Ruinous Waterbending", "Gray Ogre", "Craw Wurm"]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    s.set_player_mana_pool(0, "1BB");
    let life = s.life(0);
    cast(&mut s, "Ruinous Waterbending");
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    assert_eq!(s.game().characteristics(wurm).pt(), (4, 2));
    assert_eq!(s.life(0), life, "unpaid");

    let mut s = five_color_setup(&[
        "Ruinous Waterbending",
        "Gray Ogre",
        "Craw Wurm",
        "Lightning Strike",
    ]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    s.set_player_mana_pool(0, "4BBB");
    let life = s.life(0);
    cast(&mut s, "Ruinous Waterbending");
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    if s.action_space().kind == ActionSpaceKind::Waterbend {
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    }
    settle(&mut s);
    assert_eq!(s.life(0), life + 2, "both Ogres");
    s.set_player_mana_pool(0, "1R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(wurm)));
    settle(&mut s);
    assert_eq!(s.life(0), life + 3, "the Wurm too");
}

/// Its controller chooses: take damage equal to Combustion Man's power, or
/// lose the permanent.
#[test]
fn combustion_man_destroys_unless_the_controller_takes_damage_equal_to_his_power() {
    for take_damage in [true, false] {
        let mut s = five_color_setup(&["Combustion Man", "Gray Ogre"]);
        let man = s.force_permanent_on_battlefield(0, "Combustion Man");
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        clear_summoning_sickness(&mut s, man);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        choose(
            &mut s,
            |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == man),
        );
        while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
            s.decline_attack();
        }
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(ogre)));
        pass_until(&mut s, ActionSpaceKind::PayOrNot);
        assert_eq!(s.action_space().player, Some(PlayerId(1)), "its controller");
        let life = s.life(1);
        if take_damage {
            assert!(s.take_action_by_type(ActionType::PayCost));
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        resolve_until_priority(&mut s);
        if take_damage {
            assert_eq!(s.life(1), life - 4);
            assert!(permanent(&s, ogre).object == card_of(&s, ogre));
        } else {
            assert_eq!(s.life(1), life);
            assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
        }
    }
}

/// The land's controller may search for a tapped basic; you draw either way.
#[test]
fn price_of_freedom_destroys_a_land_its_controller_may_replace_and_you_draw() {
    for search in [true, false] {
        let mut s = five_color_setup(&["Price of Freedom"]);
        let mountain = s.force_permanent_on_battlefield(1, "Mountain");
        let library_before = library(&s, 1);
        let lands = s.battlefield_permanents_named(1, "Plains").len();
        let hand = s.zone_size(0, ZoneType::Hand);
        cast(&mut s, "Price of Freedom");
        assert!(s.choose_target(Target::Permanent(mountain)));
        spend_colorless(&mut s);
        pass_until(&mut s, ActionSpaceKind::PayOrNot);
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        if search {
            assert!(s.take_action_by_type(ActionType::PayCost));
            assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
            assert_eq!(s.action_space().player, Some(PlayerId(1)), "their library");
            let plains = offered_cards(&s)
                .into_iter()
                .find(|object| s.game().state[*object].name == "Plains")
                .unwrap();
            select_card(&mut s, plains);
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        assert!(s.battlefield_permanents_named(1, "Mountain").is_empty());
        let plains = s.battlefield_permanents_named(1, "Plains");
        assert_eq!(plains.len(), lands + usize::from(search));
        if search {
            assert!(plains.iter().any(|id| tapped(&s, *id)));
        } else {
            assert_eq!(library(&s, 1), library_before, "declining doesn't shuffle");
        }
        assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1, "you draw");
    }
}

/// Entering may sacrifice for a card; another creature of yours dying with
/// counters passes them on, one without counters does not trigger.
#[test]
fn buzzard_wasp_colony_sacrifices_for_a_card_and_inherits_counters() {
    let mut s = five_color_setup(&["Buzzard-Wasp Colony", "Gray Ogre", "Lightning Strike"]);
    let fodder = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let fodder_card = card_of(&s, fodder);
    let hand = s.zone_size(0, ZoneType::Hand);
    enter_battlefield(&mut s, "Buzzard-Wasp Colony");
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, fodder_card);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
    let colony = permanent_named(&s, "Buzzard-Wasp Colony");

    let plain = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(plain)));
    settle(&mut s);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(counters(&s, colony), 0, "no counters, no trigger");

    let marked = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, marked, CounterKind::PlusOnePlusOne, 1);
    set_counters(&mut s, marked, CounterKind::Stun, 2);
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(marked)));
    settle(&mut s);
    assert_eq!(counters(&s, colony), 1);
    assert_eq!(counters_of(&s, colony, CounterKind::Stun), 2);
}

/// Two Colonies each put every kind of counter the dying creature had onto
/// themselves (copied, not moved), including -1/-1 counters.
#[test]
fn buzzard_wasp_colonies_each_copy_every_counter_kind_including_minus_counters() {
    let mut s = five_color_setup(&["Buzzard-Wasp Colony", "Gray Ogre", "Lightning Strike"]);
    let first = s.force_permanent_on_battlefield(0, "Buzzard-Wasp Colony");
    let second = s.force_permanent_on_battlefield(0, "Buzzard-Wasp Colony");
    assert_ne!(first, second);
    let marked = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, marked, CounterKind::PlusOnePlusOne, 1);
    set_counters(&mut s, marked, CounterKind::Stun, 2);
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(marked)));
    settle(&mut s);
    for colony in [first, second] {
        assert_eq!(counters_of(&s, colony, CounterKind::PlusOnePlusOne), 1);
        assert_eq!(counters_of(&s, colony, CounterKind::Stun), 2);
    }

    let cursed = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, cursed, CounterKind::MinusOneMinusOne, 1);
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(cursed)));
    settle(&mut s);
    for colony in [first, second] {
        // The copied -1/-1 counter cancels the Colony's +1/+1 counter (CR 704.5q).
        assert_eq!(
            counters_of(&s, colony, CounterKind::PlusOnePlusOne),
            0,
            "-1/-1 counters are copied too"
        );
        assert_eq!(counters_of(&s, colony, CounterKind::MinusOneMinusOne), 0);
    }
}

/// The active player keeps power 4 or less, then the other; everything
/// else is sacrificed.
#[test]
fn destined_confrontation_each_player_keeps_total_power_four() {
    let mut s = five_color_setup(&["Destined Confrontation", "Gray Ogre", "Craw Wurm"]);
    let mine = [
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
    ];
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Destined Confrontation");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    // A Command at each chooser's stop forks to the same state as acting
    // on the original (the suspended walk hashes and projects alike).
    let object = card_of(&s, mine[0]);
    let (mut s, _) = crate::support::play::command(
        &mut s,
        |action| matches!(action, Action::SelectCard { object: o, .. } if *o == object),
    );
    let object = card_of(&s, mine[1]);
    select_card(&mut s, object);
    assert_eq!(
        s.action_space().player,
        Some(PlayerId(1)),
        "a third Ogre would exceed 4"
    );
    let offered = offered_cards(&s);
    assert!(!offered.contains(&card_of(&s, wurm)), "power 6");
    let object = card_of(&s, theirs);
    let (mut s, _) = crate::support::play::command(
        &mut s,
        |action| matches!(action, Action::SelectCard { object: o, .. } if *o == object),
    );
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 2);
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre"), vec![theirs]);
    assert!(s.battlefield_permanents_named(1, "Craw Wurm").is_empty());
}

#[test]
fn destined_confrontation_sacrifices_the_unchosen_creatures() {
    let mut s = combat_priority_setup(&["Destined Confrontation", "Gray Ogre", "Hill Giant"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let keep = [0, 1].map(|seat| s.force_permanent_on_battlefield(seat, "Gray Ogre"));
    let sacrifice = [0, 1].map(|seat| s.force_permanent_on_battlefield(seat, "Hill Giant"));
    let discarded = sacrifice.map(|permanent| card_of(&s, permanent));
    cast(&mut s, "Destined Confrontation");
    for (seat, creature) in keep.into_iter().enumerate() {
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        assert_eq!(s.action_space().player, Some(PlayerId(seat)));
        let object = card_of(&s, creature);
        select_card(&mut s, object);
    }
    settle(&mut s);
    for (seat, card) in discarded.into_iter().enumerate() {
        assert_eq!(
            s.battlefield_permanents_named(seat, "Gray Ogre"),
            [keep[seat]]
        );
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    }
}

/// The budget is the signed total of the picks so far: after negative-power
/// Loot, Craw Wurm fits (-2 + 6 = 4). Finishing after Loot sacrifices the
/// Wurm; either way the opponent chooses before anything is sacrificed.
#[test]
fn destined_confrontation_counts_negative_power_toward_the_budget() {
    let mut s = five_color_setup(&[
        "Destined Confrontation",
        "Loot, the Anomaly",
        "Craw Wurm",
        "Gray Ogre",
    ]);
    let loot = s.force_permanent_on_battlefield(0, "Loot, the Anomaly");
    let wurm = s.force_permanent_on_battlefield(0, "Craw Wurm");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Destined Confrontation");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    let wurm_card = card_of(&s, wurm);
    assert!(!offered_cards(&s).contains(&wurm_card), "6 alone exceeds 4");
    let loot_card = card_of(&s, loot);
    select_card(&mut s, loot_card);
    assert!(offered_cards(&s).contains(&wurm_card), "-2 makes room");

    let mut finished = s.clone();
    assert!(finished.take_action_by_type(ActionType::DeclineChoice));
    assert_eq!(finished.action_space().player, Some(PlayerId(1)));
    let object = card_of(&finished, theirs);
    select_card(&mut finished, object);
    settle(&mut finished);
    assert_eq!(
        finished.battlefield_permanents_named(0, "Loot, the Anomaly"),
        vec![loot]
    );
    assert!(finished
        .battlefield_permanents_named(0, "Craw Wurm")
        .is_empty());

    let (fork, _) = crate::support::play::command(
        &mut s,
        |action| matches!(action, Action::SelectCard { object, .. } if *object == wurm_card),
    );
    for mut s in [s, fork] {
        assert_eq!(
            s.action_space().player,
            Some(PlayerId(1)),
            "opponent chooses next"
        );
        assert_eq!(s.battlefield_permanents_named(0, "Craw Wurm"), vec![wurm]);
        let object = card_of(&s, theirs);
        select_card(&mut s, object);
        settle(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(0, "Loot, the Anomaly"),
            vec![loot]
        );
        assert_eq!(s.battlefield_permanents_named(0, "Craw Wurm"), vec![wurm]);
        assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre"), vec![theirs]);
    }
}

/// Entering taps up to one creature, which stays tapped through its
/// controller's untap steps only while you control Ty Lee.
#[test]
fn ty_lee_chi_blocker_locks_a_creature_down_while_you_control_her() {
    let mut s = five_color_setup(&["Ty Lee, Chi Blocker", "Gray Ogre", "Lightning Strike"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_battlefield(&mut s, "Ty Lee, Chi Blocker");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(tapped(&s, ogre));
    let ty_lee = permanent_named(&s, "Ty Lee, Chi Blocker");
    let exact = s.game().permanent_object(ty_lee).unwrap();
    let shared = managym::agent::shared_effects::project(s.game());
    let lock = shared
        .iter()
        .find(|record| record.effect.duration == "WhileYouControlSource")
        .unwrap();
    let source = lock.source.as_ref().unwrap();
    assert_eq!(source.incarnation, Some(exact.generation()));
    assert_eq!(
        source.object_id,
        Some(s.game().state.permanents[ty_lee].as_ref().unwrap().id.0 as i32)
    );
    assert_eq!(lock.members.len(), 1);

    s.advance_to_active_step(1, StepKind::Main);
    assert!(tapped(&s, ogre), "its untap step skips it");

    s.advance_to_active_step(0, StepKind::Main);
    let ty_lee = permanent_named(&s, "Ty Lee, Chi Blocker");
    s.set_player_mana_pool(0, "1R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(ty_lee)));
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!tapped(&s, ogre), "Ty Lee is gone");
    assert!(managym::agent::shared_effects::project(s.game())
        .iter()
        .all(|record| record.effect != lock.effect));
}

/// Tapping it on entry destroys a creature with power 4 or less; {1} strips
/// hexproof and indestructible from your opponents' permanents.
#[test]
fn the_fire_nation_drill_taps_to_destroy_and_strips_protection() {
    let mut s = five_color_setup(&["The Fire Nation Drill", "Gray Ogre", "Craw Wurm"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Craw Wurm");
    enter_battlefield(&mut s, "The Fire Nation Drill");
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert!(s.take_action_by_type(ActionType::PayCost));
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let wurm = s.battlefield_permanents_named(1, "Craw Wurm")[0];
    assert!(
        !offered_targets(&s).contains(&Target::Permanent(wurm)),
        "power 6"
    );
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    let drill = permanent_named(&s, "The Fire Nation Drill");
    assert!(tapped(&s, drill));

    until_end_of_turn(
        &mut s,
        wurm,
        Modification::AddKeywords(Keywords::of(&[Keyword::Hexproof, Keyword::Indestructible])),
    );
    activate(&mut s, drill, 0);
    settle(&mut s);
    let wurm_keywords = s.game().characteristics(wurm).keywords;
    assert!(!wurm_keywords.has(Keyword::Hexproof) && !wurm_keywords.has(Keyword::Indestructible));
}

#[test]
fn the_fire_nation_drill_strips_a_snapshot_and_exposes_lethal_marked_damage() {
    let mut s = five_color_unfunded_setup(&[
        "The Fire Nation Drill",
        "The Walls of Ba Sing Se",
        "Gray Ogre",
        "Lightning Bolt",
        "Sphinx of the Final Word",
    ]);
    let drill = s.force_permanent_on_battlefield(0, "The Fire Nation Drill");
    s.force_permanent_on_battlefield(1, "The Walls of Ba Sing Se");
    let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let victim_card = card_of(&s, victim);
    let gains_later = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "R");
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(victim)));
    settle(&mut s);
    assert_eq!(permanent(&s, victim).damage, 3);

    s.set_player_mana_pool(0, "2");
    activate(&mut s, drill, 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, victim_card), Some(ZoneType::Graveyard));
    let newcomer = s.force_permanent_on_battlefield(1, "Sphinx of the Final Word");
    let protection = Keywords::of(&[Keyword::Hexproof, Keyword::Indestructible]);
    until_end_of_turn(&mut s, gains_later, Modification::AddKeywords(protection));
    for permanent in [gains_later, newcomer] {
        assert!(keywords(&s, permanent).has(Keyword::Hexproof));
        assert!(keywords(&s, permanent).has(Keyword::Indestructible));
    }
    activate(&mut s, drill, 0);
    settle(&mut s);
    for permanent in [gains_later, newcomer] {
        assert!(!keywords(&s, permanent).has(Keyword::Hexproof));
        assert!(!keywords(&s, permanent).has(Keyword::Indestructible));
    }
}

/// One or more fliers attacking loot; a nonland discard counters a creature
/// you control, a land discard does not.
#[test]
fn teo_spirited_glider_loots_and_counters_on_a_nonland_discard() {
    for (discard, rewarded) in [("Gray Ogre", true), ("Forest", false)] {
        let mut s = five_color_setup(&["Teo, Spirited Glider", "Gray Ogre"]);
        let teo = s.force_permanent_on_battlefield(0, "Teo, Spirited Glider");
        clear_hand(&mut s, 0);
        let object = force_new_card_in_hand(&mut s, 0, discard);
        clear_summoning_sickness(&mut s, teo);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        choose(
            &mut s,
            |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == teo),
        );
        while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
            s.decline_attack();
        }
        pass_until(&mut s, ActionSpaceKind::Discard);
        select_card(&mut s, object);
        if rewarded {
            pass_until(&mut s, ActionSpaceKind::ChooseTarget);
            assert!(s.choose_target(Target::Permanent(teo)));
        }
        resolve_until_priority(&mut s);
        assert_eq!(counters(&s, teo), i32::from(rewarded), "{discard}");
    }
}

/// Entering may discard to return an instant or sorcery; each spell you cast
/// earthbends 1, with another counter for a Lesson.
#[test]
fn toph_hardheaded_teacher_rebuys_a_spell_and_earthbends_on_each_cast() {
    let mut s = five_color_setup(&[
        "Toph, Hardheaded Teacher",
        "Lightning Strike",
        "Gray Ogre",
        "Yip Yip!",
    ]);
    let strike = plant_in_graveyard(&mut s, 0, "Lightning Strike");
    let fodder = move_to_hand(&mut s, "Gray Ogre");
    enter_battlefield(&mut s, "Toph, Hardheaded Teacher");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let object = now(&s, strike);
    assert!(s.choose_target(Target::GraveyardCard(object)));
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, fodder);
    settle(&mut s);
    assert_eq!(zone_of(&s, strike), Some(ZoneType::Hand));

    let forest = s.force_permanent_on_battlefield(0, "Forest");
    let toph = permanent_named(&s, "Toph, Hardheaded Teacher");
    cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(forest)));
    settle(&mut s);
    assert_eq!(counters(&s, forest), 1, "not a Lesson");
    cast(&mut s, "Yip Yip!");
    assert!(s.choose_target(Target::Permanent(toph)));
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(forest)));
    settle(&mut s);
    assert_eq!(counters(&s, forest), 3, "a Lesson adds one more");
}

/// Sacrificing another permanent grows it; when it dies, exiling it returns
/// a creature card with mana value up to its last power.
#[test]
fn sandbender_scavengers_grows_on_sacrifice_and_reanimates_within_its_power() {
    let mut s = five_color_setup(&[
        "Sandbender Scavengers",
        "Gray Ogre",
        "Craw Wurm",
        "Lightning Strike",
    ]);
    let scavengers = s.force_permanent_on_battlefield(0, "Sandbender Scavengers");
    let clue = s
        .game_mut()
        .create_token("token.clue", PlayerId(0))
        .unwrap();
    activate(&mut s, clue, 0);
    settle(&mut s);
    assert_eq!(counters(&s, scavengers), 1, "the Clue was sacrificed");
    let ogre_card = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let wurm = plant_in_graveyard(&mut s, 0, "Craw Wurm");
    set_counters(&mut s, scavengers, CounterKind::PlusOnePlusOne, 2);
    let scavengers_card = card_of(&s, scavengers);

    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(scavengers)));
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert!(s.take_action_by_type(ActionType::PayCost));
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let ogre_object = now(&s, ogre_card);
    let wurm_object = now(&s, wurm);
    let offered = offered_targets(&s);
    assert!(
        offered.contains(&Target::GraveyardCard(ogre_object)),
        "3 ≤ 3"
    );
    assert!(
        !offered.contains(&Target::GraveyardCard(wurm_object)),
        "mana value 6"
    );
    assert!(s.choose_target(Target::GraveyardCard(ogre_object)));
    settle(&mut s);
    assert_eq!(zone_of(&s, scavengers_card), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Battlefield));
}

/// Earthbend 2; then up to one creature you control fights a creature an
/// opponent controls.
#[test]
fn earth_rumble_earthbends_then_your_creature_fights_theirs() {
    let mut s = five_color_setup(&["Earth Rumble", "Craw Wurm", "Gray Ogre"]);
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    let wurm = s.force_permanent_on_battlefield(0, "Craw Wurm");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Earth Rumble");
    assert!(s.choose_target(Target::Permanent(forest)));
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(wurm)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    for (departed, remained) in [(wurm, ogre), (ogre, wurm)] {
        let mut branch = s.clone();
        move_card(&mut branch, card_of(&s, departed), ZoneType::Hand);
        branch.game_mut().scenario_refresh_priority().unwrap();
        branch.drain_events();
        settle(&mut branch);
        assert_eq!(permanent(&branch, remained).damage, 0);
        assert!(!branch
            .drain_events()
            .iter()
            .any(|e| matches!(e, GameEvent::DamageDealt { .. })));
        assert_eq!(counters(&branch, forest), 2, "earthbend already happened");
    }
    settle(&mut s);
    assert_eq!(counters(&s, forest), 2);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    assert_eq!(permanent(&s, wurm).damage, 2);
}

/// Unkicked: the creature can't block and you get a Clue. Kicked: you also
/// control it, untapped and hasty, until end of turn.
#[test]
fn jet_s_brainwashing_stops_a_blocker_and_kicked_steals_it_for_the_turn() {
    let mut s = five_color_setup(&["Jet's Brainwashing", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Jet's Brainwashing");
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(cant_block_sources(&s, ogre), [None]);
    assert_eq!(permanent(&s, ogre).controller, PlayerId(1));
    assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 1);

    let mut s = five_color_setup(&["Jet's Brainwashing", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    cast(&mut s, "Jet's Brainwashing");
    assert!(s.take_action_by_type(ActionType::PayCost));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(permanent(&s, ogre).controller, PlayerId(0));
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre"), vec![ogre]);
    assert!(!tapped(&s, ogre));
    assert!(s.game().characteristics(ogre).keywords.has(Keyword::Haste));
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(
        permanent(&s, ogre).controller,
        PlayerId(1),
        "returned at cleanup"
    );
}

#[test]
fn iroh_tea_master_targets_before_choosing_and_needs_both_targets() {
    for invalid in [None, Some("opponent"), Some("permanent")] {
        let mut s =
            five_color_unfunded_setup(&["Iroh, Tea Master", "Gray Ogre", "Crystal Barricade"]);
        s.force_permanent_on_battlefield(0, "Iroh, Tea Master");
        let gift = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let gift_card = card_of(&s, gift);
        s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert_eq!(offered_targets(&s), vec![Target::Player(PlayerId(1))]);
        target_opponent(&mut s);
        assert!(s.choose_target(Target::Permanent(gift)));
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        match invalid {
            Some("opponent") => {
                s.force_permanent_on_battlefield(1, "Crystal Barricade");
            }
            Some("permanent") => {
                move_card(&mut s, gift_card, ZoneType::Graveyard);
            }
            _ => {}
        }
        resolve_top(&mut s);
        if invalid.is_none() {
            assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        assert_eq!(
            s.action_space().kind,
            ActionSpaceKind::Priority,
            "{invalid:?}"
        );
        if invalid != Some("permanent") {
            assert_eq!(permanent(&s, gift).controller, PlayerId(0));
        }
        assert!(s.battlefield_permanents_named(0, "Ally Token").is_empty());
    }
}

/// Entering makes a Food. At your combat you may give a permanent you
/// control to the opponent; then an Ally token gets a counter per permanent
/// you own that they control.
#[test]
fn iroh_tea_master_gives_a_permanent_away_for_a_grown_ally() {
    let mut s = five_color_setup(&["Iroh, Tea Master", "Gray Ogre"]);
    play_and_settle(&mut s, "Iroh, Tea Master");
    let food = s.battlefield_permanents_named(0, "Food Token")[0];
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    target_opponent(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(food)));
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert!(s.take_action_by_type(ActionType::PayCost));
    resolve_until_priority(&mut s);
    assert_eq!(permanent(&s, food).controller, PlayerId(1));
    let ally = s.battlefield_permanents_named(0, "Ally Token")[0];
    assert_eq!(counters(&s, ally), 1);
    assert_eq!(s.game().characteristics(ally).pt(), (2, 2));
}

/// Each first main phase you lose 2 and take a mode not chosen before; the
/// last sends Zuko to the opponent, where a new object starts fresh.
#[test]
fn zuko_conflicted_takes_each_mode_once_then_switches_sides() {
    let mut s = five_color_setup(&["Zuko, Conflicted"]);
    let zuko = s.force_permanent_on_battlefield(0, "Zuko, Conflicted");
    let zuko_card = card_of(&s, zuko);
    let life = s.life(0);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Upkeep);
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::Modal,
        "Zuko's modes".into(),
    );
    assert_eq!(offered_modes(&s), vec![0, 1, 2, 3]);
    choose_mode(&mut s, 1);
    resolve_until_priority(&mut s);
    assert_eq!(counters(&s, zuko), 1);
    assert_eq!(s.life(0), life - 2);

    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Upkeep);
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::Modal,
        "Zuko's modes".into(),
    );
    assert_eq!(
        offered_modes(&s),
        vec![0, 2, 3],
        "the counter mode was chosen"
    );
    choose_mode(&mut s, 3);
    resolve_until_priority(&mut s);
    let moved = permanent_of(&s, zuko_card).expect("returned");
    assert_eq!(permanent(&s, moved).controller, PlayerId(1));
    assert_eq!(counters(&s, moved), 0, "a new object");
    let theirs = s.life(1);
    s.advance_to_active_step(1, StepKind::Upkeep);
    pass_until(&mut s, ActionSpaceKind::Modal);
    assert_eq!(s.current_step(), StepKind::Main);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert_eq!(offered_modes(&s), vec![0, 1, 2, 3]);
    choose_mode(&mut s, 1);
    resolve_until_priority(&mut s);
    assert_eq!(counters(&s, moved), 1);
    assert_eq!(s.life(1), theirs - 2);
}

#[test]
fn zuko_conflicted_stays_dead_if_destroyed_in_response_to_exile_mode() {
    let mut s = five_color_setup(&["Zuko, Conflicted"]);
    let zuko = s.force_permanent_on_battlefield(0, "Zuko, Conflicted");
    let card = card_of(&s, zuko);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Upkeep);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 3);
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [StackObject::TriggeredAbility(_)]
    ));

    let life = s.life(0);
    move_card(&mut s, card, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(s.life(0), life - 2, "the ability still resolves");
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

/// Bumi chooses up to as many modes as Lesson cards in your graveyard.
#[test]
fn bumi_chooses_up_to_one_mode_per_lesson_in_your_graveyard() {
    let mut s = five_color_setup(&["Bumi, King of Three Trials"]);
    let bumi = enter_battlefield(&mut s, "Bumi, King of Three Trials");
    s.pass_priority();
    for viewer in [PlayerId(0), PlayerId(1)] {
        let obs = managym::agent::observation::Observation::for_player(s.game(), viewer);
        let row = obs.stack_objects.last().expect("Bumi's enter trigger");
        assert!(row
            .description
            .as_deref()
            .unwrap()
            .ends_with("no modes chosen"));
    }
    settle(&mut s);
    assert_eq!(counters(&s, bumi), 0);

    let mut s = five_color_setup(&["Bumi, King of Three Trials", "Yip Yip!"]);
    plant_in_graveyard(&mut s, 0, "Yip Yip!");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    enter_battlefield(&mut s, "Bumi, King of Three Trials");
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    settle(&mut s);
    let bumi = permanent_named(&s, "Bumi, King of Three Trials");
    assert_eq!(counters(&s, bumi), 3, "one Lesson: one mode");
    assert_eq!(counters(&s, forest), 0);

    let mut s = five_color_setup(&["Bumi, King of Three Trials", "Yip Yip!", "Price of Freedom"]);
    plant_in_graveyard(&mut s, 0, "Yip Yip!");
    plant_in_graveyard(&mut s, 0, "Price of Freedom");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    enter_battlefield(&mut s, "Bumi, King of Three Trials");
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::ChooseMode { mode: 0, .. })));
    choose_mode(&mut s, 2);
    assert_eq!(
        s.action_space().kind,
        ActionSpaceKind::ChooseTarget,
        "two chosen"
    );
    assert!(s.choose_target(Target::Permanent(forest)));
    settle(&mut s);
    let bumi = permanent_named(&s, "Bumi, King of Three Trials");
    assert_eq!(counters(&s, bumi), 3);
    assert_eq!(counters(&s, forest), 3);
}

/// Two chosen modes are no catalog mode: while Bumi's trigger targets, its
/// frame carries the chosen program, and its text and stack row name the
/// modes it will run rather than the whole modal rule (CR 700.2b).
#[test]
fn bumi_two_chosen_modes_project_as_the_program_while_targeting() {
    let mut s = five_color_setup(&["Bumi, King of Three Trials", "Yip Yip!", "Price of Freedom"]);
    plant_in_graveyard(&mut s, 0, "Yip Yip!");
    plant_in_graveyard(&mut s, 0, "Price of Freedom");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    enter_battlefield(&mut s, "Bumi, King of Three Trials");
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 1);
    choose_mode(&mut s, 2);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    let frames = s.game().continuation_frames(PlayerId(0));
    let frame = frames
        .iter()
        .find(|frame| frame.kind == 8)
        .expect("the placing trigger's frame");
    assert_eq!(frame.mode, None, "two modes are not one catalog mode");
    let program = frame
        .program_description
        .as_deref()
        .expect("chosen program");
    assert!(program.contains("Scry 3"), "{program}");
    assert!(program.contains("arthbend"), "{program}");
    assert!(!program.contains("Choose up to"), "{program}");
    let context = s.game().decision_context(PlayerId(0)).expect("targeting");
    assert!(
        !context.instruction.contains("Choose up to"),
        "{}",
        context.instruction
    );

    assert!(s.choose_target(Target::Player(PlayerId(0))));
    assert!(s.choose_target(Target::Permanent(forest)));
    let observation = Observation::for_player(s.game(), PlayerId(0));
    let row = observation
        .stack_objects
        .iter()
        .find(|row| row.kind == managym::agent::observation::StackObjectKindData::TriggeredAbility)
        .expect("Bumi's trigger on the stack");
    assert_eq!(row.chosen_mode, None);
    let description = row.description.as_deref().expect("described");
    assert!(description.contains("Scry 3"), "{description}");
    assert!(!description.contains("Choose up to"), "{description}");
}

#[test]
fn redirect_lightning_rechecks_legal_replacements_without_changing_an_unreplaceable_target() {
    for legal_replacement in [false, true] {
        let mut s =
            five_color_unfunded_setup(&["Redirect Lightning", "Bilbo's Deadly Slice", "Gray Ogre"]);
        let original = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let replacement = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let illegal = s.force_permanent_on_battlefield(1, "Gray Ogre");
        s.set_player_mana_pool(0, "1BB");
        let slice = cast(&mut s, "Bilbo's Deadly Slice");
        assert!(s.choose_target(Target::Permanent(original)));
        spend_colorless(&mut s);
        s.set_player_mana_pool(0, "2R");
        cast(&mut s, "Redirect Lightning");
        choose_mode(&mut s, 0);
        assert!(s.choose_target(Target::StackSpell(now(&s, slice))));
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        assert_eq!(
            s.game().state.stack_objects[0].targets(),
            &[Target::Permanent(original)]
        );
        let original_card = card_of(&s, original);
        move_card(&mut s, original_card, ZoneType::Graveyard);
        for id in [illegal, replacement] {
            if id == illegal || !legal_replacement {
                until_end_of_turn(
                    &mut s,
                    id,
                    Modification::AddKeywords(Keywords::of(&[Keyword::Hexproof])),
                );
            }
        }
        resolve_top(&mut s);
        if legal_replacement {
            assert_eq!(offered_targets(&s), vec![Target::Permanent(replacement)]);
            assert!(!has_action(&s, |a| matches!(a, Action::Decline { .. })));
            assert!(s.choose_target(Target::Permanent(replacement)));
        }
        let expected = if legal_replacement {
            replacement
        } else {
            original
        };
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        assert_eq!(
            top_spell(&s).answers.chosen,
            vec![Target::Permanent(expected)]
        );
        settle(&mut s);
        assert_eq!(
            s.game().state.permanents[replacement].is_none(),
            legal_replacement
        );
        assert!(s.game().state.permanents[illegal].is_some());
    }
}

#[test]
fn redirect_lightning_counts_chosen_slots_not_distinct_or_still_legal_targets() {
    for repeated in [false, true] {
        let mut s = five_color_unfunded_setup(&["Redirect Lightning", "Dai Li Agents"]);
        let first = s.force_permanent_on_battlefield(0, "Forest");
        let second = s.force_permanent_on_battlefield(0, "Island");
        let redirect = move_to_hand(&mut s, "Redirect Lightning");
        s.set_player_mana_pool(0, "R");
        put_onto_battlefield(&mut s, 0, "Dai Li Agents");
        s.game_mut().scenario_refresh_priority().unwrap();
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(first)));
        assert!(s.choose_target(Target::Permanent(if repeated { first } else { second })));
        assert_eq!(
            s.game().state.stack_objects.last().unwrap().targets().len(),
            2
        );
        if !repeated {
            let second = card_of(&s, second);
            move_card(&mut s, second, ZoneType::Graveyard);
        }
        assert!(!castable(&mut s, redirect));
        settle(&mut s);
        assert_eq!(counters(&s, first), if repeated { 2 } else { 1 });
    }
}

/// Paying 5 life (or {2}) moves a single-target spell to another legal
/// target.
#[test]
fn redirect_lightning_moves_a_spell_to_another_target() {
    for pay_mana in [false, true] {
        let mut s = five_color_setup(&["Redirect Lightning", "Lightning Strike", "Gray Ogre"]);
        let first = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let second = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let strike = cast(&mut s, "Lightning Strike");
        assert!(s.choose_target(Target::Permanent(first)));
        spend_colorless(&mut s);
        let life = s.life(0);
        cast(&mut s, "Redirect Lightning");
        // Pay 5 life or pay {2}, announced before targets (CR 601.2b).
        choose_mode(&mut s, usize::from(pay_mana));
        assert!(s.choose_target(Target::StackSpell(now(&s, strike))));
        assert_eq!(s.life(0), if pay_mana { life } else { life - 5 });
        spend_colorless(&mut s);
        // The life is part of what was paid, beside the mana.
        let Some(StackObject::Spell(redirect)) = s.game().state.stack_objects.last() else {
            panic!("Redirect Lightning is on the stack")
        };
        assert_eq!(redirect.spent.life(), if pay_mana { 0 } else { 5 });
        assert_eq!(redirect.spent.total(), if pay_mana { 3 } else { 1 });
        resolve_top(&mut s);
        assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
        assert!(
            !offered_targets(&s).contains(&Target::Permanent(first)),
            "a new target"
        );
        assert!(s.choose_target(Target::Permanent(second)));
        settle(&mut s);
        assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre"), vec![first]);
    }
}

/// Exhaust counters Jeong Jeong; the next Lesson cast this turn is copied,
/// and the copy may take a new target.
#[test]
fn jeong_jeong_copies_your_next_lesson_this_turn() {
    let mut s = five_color_setup(&["Jeong Jeong, the Deserter", "Yip Yip!", "Gray Ogre"]);
    let jeong = s.force_permanent_on_battlefield(0, "Jeong Jeong, the Deserter");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    activate(&mut s, jeong, 0);
    settle(&mut s);
    assert_eq!(counters(&s, jeong), 1);
    let graveyard = s.zone_size(0, ZoneType::Graveyard);
    cast(&mut s, "Yip Yip!");
    assert!(s.choose_target(Target::Permanent(jeong)));
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(
        s.choose_target(Target::Permanent(ogre)),
        "the copy's new target"
    );
    settle(&mut s);
    assert_eq!(s.game().characteristics(jeong).pt(), (5, 6));
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 4));
    assert_eq!(
        s.zone_size(0, ZoneType::Graveyard),
        graveyard + 1,
        "the copy ceased to exist"
    );
    assert!(s.game().state.delayed_triggers.is_empty(), "next cast only");
}

/// Entering makes a firebending Soldier. Each attack trigger of a creature
/// you control adds a quest counter; from four you may copy the ability.
#[test]
fn firebender_ascension_counts_attack_triggers_and_copies_them_at_four() {
    let mut s = five_color_setup(&["Firebender Ascension"]);
    enter_and_settle(&mut s, "Firebender Ascension");
    let ascension = permanent_named(&s, "Firebender Ascension");
    let soldier = s.battlefield_permanents_named(0, "Soldier Token")[0];
    set_counters(&mut s, ascension, CounterKind::Quest, 3);
    clear_summoning_sickness(&mut s, soldier);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    choose(
        &mut s,
        |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == soldier),
    );
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        s.decline_attack();
    }
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert_eq!(counters_of(&s, ascension, CounterKind::Quest), 4);
    assert!(s.take_action_by_type(ActionType::PayCost));
    resolve_until_priority(&mut s);
    assert_eq!(
        s.game().state.players[0]
            .mana_pool
            .class_of(&managym::state::mana::ManaClass::from(
                managym::state::mana::ManaExpiry::EndOfCombat
            ),)[Color::Red as usize],
        2,
        "firebending and its copy"
    );
}

/// The enchanted creature gets +1/+1 per creature card in your graveyard and
/// is an Avatar; when it dies, mill its power, return the Aura to hand and a
/// milled creature card to the battlefield.
#[test]
fn avatar_destiny_grows_with_your_graveyard_and_returns_when_its_creature_dies() {
    let mut s = five_color_setup(&[
        "Avatar Destiny",
        "Gray Ogre",
        "Craw Wurm",
        "Lightning Strike",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    plant_in_graveyard(&mut s, 0, "Craw Wurm");
    let aura = cast(&mut s, "Avatar Destiny");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 4));
    assert!(s
        .game()
        .characteristics(ogre)
        .added_subtypes
        .iter()
        .any(|subtype| subtype == "Avatar"));

    let milled = pin_top(&mut s, &["Craw Wurm", "Forest", "Forest", "Forest"]);
    s.game_mut().state.permanents[ogre].as_mut().unwrap().damage = 1;
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    for object in &milled {
        assert_eq!(
            zone_of(&s, *object),
            Some(ZoneType::Graveyard),
            "mills its power, 4"
        );
    }
    select_card(&mut s, milled[0]);
    settle(&mut s);
    assert_eq!(zone_of(&s, aura), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, milled[0]), Some(ZoneType::Battlefield));
}

/// Nonbasic lands enter tapped; with a conqueror counter they are Mountains
/// that only tap for {R}.
#[test]
fn zhao_taps_nonbasic_lands_and_makes_them_mountains_once_he_conquers() {
    let mut s = five_color_unfunded_setup(&[
        "Zhao, the Moon Slayer",
        "Abandoned Air Temple",
        "Jet's Brainwashing",
    ]);
    let zhao = s.force_permanent_on_battlefield(0, "Zhao, the Moon Slayer");
    s.force_permanent_on_battlefield(0, "Forest");
    let temple = enter_battlefield(&mut s, "Abandoned Air Temple");
    settle(&mut s);
    assert!(tapped(&s, temple), "a nonbasic land enters tapped");
    let forest = enter_battlefield(&mut s, "Forest");
    assert!(!tapped(&s, forest));
    s.game_mut().state.permanents[temple]
        .as_mut()
        .unwrap()
        .tapped = false;
    let red = force_new_card_in_hand(&mut s, 0, "Jet's Brainwashing");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, red), "the temple taps for {{W}}");

    s.set_player_mana_pool(0, "7");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, zhao, 0);
    settle(&mut s);
    assert_eq!(counters_of(&s, zhao, CounterKind::Conqueror), 1);
    assert!(s.game().characteristics(temple).abilities_lost);
    assert!(s
        .game()
        .characteristics(temple)
        .added_subtypes
        .iter()
        .any(|subtype| subtype == "Mountain"));
    assert!(can_cast(&s, red), "a Mountain taps for {{R}}");
    cast_card(&mut s, red);
    if s.action_space().kind == ActionSpaceKind::PayOrNot {
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    assert!(s.choose_target(Target::Permanent(zhao)));
    if s.action_space().kind == ActionSpaceKind::PayOrNot {
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    }
    assert!(tapped(&s, temple), "paid with the Mountain");
    assert!(
        !s.game().characteristics(forest).abilities_lost,
        "basic lands keep theirs"
    );
}

/// CR 614.12 and 305.7: with Zhao's Mountain effect active, the entering
/// land has no printed replacement ability. Zhao still makes it enter tapped.
#[test]
fn zhao_removes_dark_depths_ice_counter_ability_before_entry() {
    for loses_abilities in [false, true] {
        let mut s = five_color_unfunded_setup(&["Zhao, the Moon Slayer", "Dark Depths"]);
        let zhao = s.force_permanent_on_battlefield(1, "Zhao, the Moon Slayer");
        set_counters(&mut s, zhao, CounterKind::Conqueror, 1);
        if loses_abilities {
            // Layer 6 removes "nonbasic lands enter tapped" after layer 4
            // has already made the land a Mountain.
            until_end_of_turn(&mut s, zhao, Modification::LoseAllAbilities);
        }
        let depths = play_land(&mut s, "Dark Depths");
        assert_eq!(tapped(&s, depths), !loses_abilities);
        assert!(s.game().characteristics(depths).has_subtype("Mountain"));
        assert_eq!(counters_of(&s, depths, CounterKind::Ice), 0);
    }
}

/// CR 614.12 and 613.1f: a static ability that removes every creature's
/// abilities (Humility style) also removes an entering creature's own
/// "enters with a counter" replacement, so a 0/0 enters with none and dies.
#[test]
fn ability_loss_over_all_creatures_removes_an_entering_counter_replacement() {
    use managym::state::{
        card::{CardType, StaticContinuous, StaticScope},
        predicate::CardPredicate,
    };
    for loses_abilities in [false, true] {
        let mut s = five_color_setup(&["Gray Ogre", "Mossborn Hydra"]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        if loses_abilities {
            let ogre = card_of(&s, ogre);
            s.game_mut().state[ogre]
                .statics
                .push(StaticAbility::Continuous(StaticContinuous {
                    scope: StaticScope::all(CardPredicate {
                        card_type: Some(CardType::Creature),
                        ..Default::default()
                    }),
                    condition: None,
                    characteristic_defining: false,
                    modifications: vec![Modification::LoseAllAbilities],
                }));
        }
        let hydra = play_and_settle(&mut s, "Mossborn Hydra");
        if loses_abilities {
            assert_eq!(zone_of(&s, hydra), Some(ZoneType::Graveyard));
        } else {
            assert_eq!(zone_of(&s, hydra), Some(ZoneType::Battlefield));
            let hydra = permanent_of(&s, hydra).expect("hydra on the battlefield");
            assert_eq!(counters_of(&s, hydra, CounterKind::PlusOnePlusOne), 1);
        }
    }
}

#[test]
fn zhao_taps_a_modal_land_played_on_its_back_face() {
    let mut s = five_color_unfunded_setup(&["Zhao, the Moon Slayer", "Tidal Errand"]);
    s.force_permanent_on_battlefield(1, "Zhao, the Moon Slayer");
    let haven = play_land(&mut s, "Tidal Errand");
    assert_eq!(s.game().characteristics(haven).name, "Tidal Haven");
    assert!(tapped(&s, haven));
}

/// Land-type effects follow counters and departure independently in each fork;
/// layer-6 ability loss cannot erase a type effect already applied in layer 4.
#[test]
fn zhao_land_type_candidates_follow_state_and_fork_changes() {
    let mut s = five_color_unfunded_setup(&["Zhao, the Moon Slayer", "Abandoned Air Temple"]);
    let temple = s.force_permanent_on_battlefield(0, "Abandoned Air Temple");
    assert!(!s.game().characteristics(temple).has_subtype("Mountain"));
    let zhao = s.force_permanent_on_battlefield(0, "Zhao, the Moon Slayer");
    assert!(!s.game().characteristics(temple).has_subtype("Mountain"));
    set_counters(&mut s, zhao, CounterKind::Conqueror, 1);
    assert!(s.game().characteristics(temple).has_subtype("Mountain"));

    let mut fork = s.game().clone();
    let affected = fork.affected_permanent(zhao).unwrap();
    fork.apply_continuous(
        None,
        PlayerId(0),
        [affected],
        Modification::LoseAllAbilities,
        EffectDuration::EndOfTurn,
    );
    assert!(fork.characteristics(zhao).abilities_lost);
    assert!(!s.game().characteristics(zhao).abilities_lost);
    assert!(fork.characteristics(temple).has_subtype("Mountain"));
    let zhao_card = card_of(&s, zhao);
    let zhao_card = fork.move_object(zhao_card, ZoneType::Exile);
    assert!(!fork.characteristics(temple).has_subtype("Mountain"));
    assert!(s.game().characteristics(temple).has_subtype("Mountain"));

    set_counters(&mut s, zhao, CounterKind::Conqueror, 0);
    assert!(!s.game().characteristics(temple).has_subtype("Mountain"));
    set_counters(&mut s, zhao, CounterKind::Conqueror, 1);
    assert!(s.game().characteristics(temple).has_subtype("Mountain"));
    move_card(&mut s, zhao_card, ZoneType::Exile);
    assert!(!s.game().characteristics(temple).has_subtype("Mountain"));
}

/// Tapping an Ally exiles a card from a graveyard with the Rioter; when it
/// attacks, an Ally spell you own exiled with it may be cast, paying its
/// costs.
#[test]
fn boiling_rock_rioter_exiles_with_itself_and_casts_your_exiled_allies() {
    let mut s = five_color_setup(&[
        "Boiling Rock Rioter",
        "Ty Lee, Chi Blocker",
        "Act of Treason",
    ]);
    let rioter = s.force_permanent_on_battlefield(0, "Boiling Rock Rioter");
    let ally = s
        .game_mut()
        .create_token("token.ally", PlayerId(0))
        .unwrap();
    let ty_lee = plant_in_graveyard(&mut s, 0, "Ty Lee, Chi Blocker");
    let theirs = plant_in_graveyard(&mut s, 1, "Ty Lee, Chi Blocker");
    assert!(
        permanent(&s, ally).without_continuous_control
            && permanent(&s, rioter).without_continuous_control
    );
    for (object_id, payer) in [(ty_lee, ally), (theirs, rioter)] {
        let object = now(&s, object_id);
        activate(&mut s, rioter, 0);
        assert!(s.choose_target(Target::GraveyardCard(object)));
        assert_eq!(
            s.action_space().kind,
            ActionSpaceKind::LookAndSelect,
            "tap an Ally"
        );
        let payer_card = card_of(&s, payer);
        select_card(&mut s, payer_card);
        settle(&mut s);
        assert!(tapped(&s, payer));
        assert_eq!(zone_of(&s, object_id), Some(ZoneType::Exile));
        s.game_mut().state.permanents[payer]
            .as_mut()
            .unwrap()
            .tapped = false;
    }
    assert_eq!(s.game().state.exile_links.len(), 2);

    let mut stolen = s.clone();
    stolen.advance_to_active_step(1, StepKind::Main);
    let treason = force_new_card_in_hand(&mut stolen, 1, "Act of Treason");
    stolen.set_player_mana_pool(1, "2R");
    cast_card(&mut stolen, treason);
    assert!(stolen.choose_target(Target::Permanent(rioter)));
    spend_colorless(&mut stolen);
    resolve_top(&mut stolen);
    assert_eq!(permanent(&stolen, rioter).controller, PlayerId(1));

    clear_summoning_sickness(&mut s, rioter);
    for (mut game, caster, yours, other) in [(s, 0, ty_lee, theirs), (stolen, 1, theirs, ty_lee)] {
        game.advance_to_active_step(caster, StepKind::DeclareAttackers);
        attack_with(&mut game, rioter);
        // Ty Lee's {2}{U} is paid as she is cast.
        game.set_player_mana_pool(caster, "2U");
        game.advance_until(
            |s| s.action_space().kind == ActionSpaceKind::LookAndSelect,
            "the Rioter's cast offer".into(),
        );
        let yours = now(&game, yours);
        assert_eq!(offered_cards(&game), vec![yours], "only an Ally you own");
        crate::support::inspect::assert_execution_tokens(
            &game,
            &[
                (TokenKind::Text, "cast owner"),
                (TokenKind::Variant, "Actor::You"),
            ],
        );
        select_card(&mut game, yours);
        settle(&mut game);
        assert_eq!(zone_of(&game, yours), Some(ZoneType::Battlefield));
        assert_eq!(zone_of(&game, other), Some(ZoneType::Exile));
    }
}

#[test]
fn boiling_rock_rioter_departed_graveyard_target() {
    let mut s = five_color_setup(&["Boiling Rock Rioter", "Gray Ogre"]);
    let rioter = s.force_permanent_on_battlefield(0, "Boiling Rock Rioter");
    let ally = s
        .game_mut()
        .create_token("token.ally", PlayerId(0))
        .unwrap();
    let graveyard_object = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    let target = Target::GraveyardCard(graveyard_object);
    let target_id = s.game().state[graveyard_object].id.0 as i32;
    s.game_mut().enable_presentation();

    for payer in [ally, rioter] {
        activate(&mut s, rioter, 0);
        assert!(s.choose_target(target));
        let payer = card_of(&s, payer);
        select_card(&mut s, payer);
        assert_eq!(top_activation(&s).answers.chosen, [target]);
    }
    let [bottom, top] = s.game().state.stack_objects.as_slice() else {
        panic!("both activations should be on the stack");
    };
    let (bottom, top) = (bottom.id(), top.id());
    let check_views = |s: &Scenario, stack: &[i32], live: bool| {
        for viewer in [PlayerId(0), PlayerId(1)] {
            let obs = Observation::for_player(s.game(), viewer);
            let ids: Vec<_> = obs
                .stack_objects
                .iter()
                .map(|entry| entry.stack_object_id)
                .collect();
            assert_eq!(ids, stack);
            for entry in &obs.stack_objects {
                assert_eq!(entry.targets.len(), usize::from(live));
                if live {
                    assert_eq!(entry.targets[0].card_id, Some(target_id));
                }
            }
            let rows = InputRows::read(&obs, &ObservationEncoderConfig::default()).unwrap();
            assert_eq!(rows.count("stack"), stack.len());
            let target_joins: Vec<_> = rows
                .rows("relations")
                .into_iter()
                .filter(|row| row[relation::KIND] == 2.0)
                .map(|row| row[relation::REFERENCE])
                .collect();
            assert_eq!(
                target_joins.len(),
                stack.len(),
                "v11 keeps the announced clauses"
            );
            for join in target_joins {
                if live {
                    assert!(join > 0.0, "v11 joins the live target");
                } else {
                    assert_eq!(join, 0.0, "v11 does not join the departed target");
                }
            }
        }
    };
    check_views(&s, &[top.0 as i32, bottom.0 as i32], true);

    resolve_top(&mut s);
    assert_eq!(zone_of(&s, graveyard_object), Some(ZoneType::Exile));
    assert!(s.game().state.object(graveyard_object).is_err());
    assert_eq!(top_activation(&s).id, bottom);
    assert_eq!(
        top_activation(&s).answers.chosen,
        [target],
        "rules retain the exact target"
    );

    check_views(&s, &[bottom.0 as i32], false);

    resolve_top(&mut s);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(zone_of(&s, graveyard_object), Some(ZoneType::Exile));
    assert_eq!(s.game().state.exile_links.len(), 1);
    let facts = s.game().presentation_facts(PlayerId(0));
    assert!(facts.iter().any(|fact| fact.lines.iter().any(|line| {
        matches!(line.kind, PresentationKind::AbilityResolved { stack, .. } if stack.0 == u64::from(top.0))
    })));
    assert!(facts.iter().any(|fact| {
        fact.rule == Some(PresentationRule::IllegalTargets)
            && fact.lines.iter().any(|line| {
                matches!(line.kind, PresentationKind::Countered { stack } if stack.0 == u64::from(bottom.0))
            })
    }));
}

#[test]
fn boiling_rock_rioter_pays_for_the_only_eligible_ally_with_firebending() {
    let mut s = five_color_unfunded_setup(&[
        "Boiling Rock Rioter",
        "Earth Kingdom Protectors",
        "Avatar Enthusiasts",
        "Gray Ogre",
        "Glider Kids",
    ]);
    s.game_mut().skip_trivial = true;
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.allow_priority_floats();
    let plains = [(); 2].map(|_| s.force_permanent_on_battlefield(0, "Plains"));
    let rioter = s.force_permanent_on_battlefield(0, "Boiling Rock Rioter");
    clear_summoning_sickness(&mut s, rioter);
    let eligible = plant_in_graveyard(&mut s, 0, "Avatar Enthusiasts");
    let non_ally = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let not_owned = plant_in_graveyard(&mut s, 1, "Glider Kids");
    for card in [eligible, non_ally, not_owned] {
        let payer = s.force_permanent_on_battlefield(0, "Earth Kingdom Protectors");
        activate(&mut s, rioter, 0);
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::GraveyardCard(now(&s, card))));
        }
        let payer_card = card_of(&s, payer);
        select_card(&mut s, payer_card);
        settle(&mut s);
        assert!(tapped(&s, payer));
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    }

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, rioter);
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    let cast_trigger = offer_labels(&s)
        .iter()
        .position(|label| label.contains("exile"))
        .expect("put the linked cast trigger on the stack first");
    s.step_action(cast_trigger);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(offered_cards(&s), [now(&s, eligible)]);
    select_card(&mut s, eligible);
    settle(&mut s);
    assert!(plains.into_iter().all(|land| tapped(&s, land)));
    assert_eq!(zone_of(&s, eligible), Some(ZoneType::Battlefield));
    for card in [non_ally, not_owned] {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    }
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 17);
}

// ---------------------------------------------------------------------------
// T6: Sagas (CR 715) and transforming double-faced cards (CR 712).

/// Reach player 0's next precombat main phase, where the lore counter goes on.
fn next_main_phase(s: &mut Scenario) {
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
}

/// Put player 0's Saga onto the battlefield and resolve chapter I.
fn enter_saga(s: &mut Scenario, name: &str) -> PermanentId {
    let saga = put_onto_battlefield(s, 0, name);
    s.game_mut().scenario_refresh_priority().unwrap();
    resolve_everything(s);
    saga
}

/// Put player 0's Saga onto the battlefield at its last chapter and play
/// through it, so it returns transformed; the back face's permanent.
fn transformed_saga(s: &mut Scenario, name: &str) -> PermanentId {
    let saga = enter_saga(s, name);
    let object = card_of(s, saga);
    if let Some(saga) = permanent_of(s, object) {
        set_counters(s, saga, CounterKind::Lore, 2);
    }
    next_main_phase(s);
    settle(s);
    assert!(
        current_object(s, object).is_transformed(),
        "{name} transformed"
    );
    permanent_of(s, object).unwrap()
}

/// I mills three and makes a Food as the Saga enters; II puts a counter on
/// each of up to two creatures after the next draw step; III draws only with
/// a creature or Lesson card in the graveyard, then the Saga is sacrificed.
#[test]
fn leaves_from_the_vine_reads_one_chapter_per_lore_counter_then_is_sacrificed() {
    let mut s = five_color_setup(&["Leaves from the Vine", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let saga_card = cast(&mut s, "Leaves from the Vine");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let saga = permanent_of(&s, saga_card).expect("on the battlefield");
    assert_eq!(
        counters_of(&s, saga, CounterKind::Lore),
        1,
        "enters with one"
    );
    let library_before = s.zone_size(0, ZoneType::Library);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Library), library_before - 3);
    assert_eq!(s.battlefield_permanents_named(0, "Food Token").len(), 1);

    next_main_phase(&mut s);
    assert_eq!(counters_of(&s, saga, CounterKind::Lore), 2);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);

    // III: no creature or Lesson card in the graveyard means no draw.
    for object in s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Graveyard, PlayerId(0))
        .to_vec()
    {
        move_card(&mut s, object, ZoneType::Exile);
    }
    next_main_phase(&mut s);
    let hand_before = s.zone_size(0, ZoneType::Hand);
    settle(&mut s);
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        hand_before,
        "nothing to draw for"
    );
    assert_eq!(
        zone_of(&s, saga_card),
        Some(ZoneType::Graveyard),
        "sacrificed after III"
    );
    assert_eq!(
        s.game().state.turn.history[0].permanents_sacrificed,
        1,
        "CR 715.4 sacrifices it"
    );
}

/// Chapter II is one placement event even when each target needs an ordering choice.
#[test]
fn leaves_from_the_vine_counter_choices_keep_both_targets_in_one_event() {
    let mut s = five_color_setup(&[
        "Leaves from the Vine",
        "Gray Ogre",
        "Caradora, Heart of Alacria",
        "Doubling Season",
    ]);
    let creatures = [
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
    ];
    enter_saga(&mut s, "Leaves from the Vine");
    // Sources enter after chapter I, so this witness isolates the real chapter
    // II's simultaneous placement from Doubling Season's entry-lore behavior.
    s.force_permanent_on_battlefield(0, "Caradora, Heart of Alacria");
    s.force_permanent_on_battlefield(0, "Doubling Season");
    next_main_phase(&mut s);
    for creature in creatures {
        assert!(s.choose_target(Target::Permanent(creature)));
    }
    pass_until(&mut s, ActionSpaceKind::Modal);
    let root = s.game().clone();
    for (mode, expected) in [(0, 4), (1, 3)] {
        let mut game = root.clone();
        for index in 0..2 {
            for creature in creatures {
                assert_eq!(
                    game.state.permanents[creature]
                        .as_ref()
                        .unwrap()
                        .counter_count(CounterKind::PlusOnePlusOne),
                    0,
                    "no placement commits before both objects' choices finish"
                );
            }
            let frame = game.semantic_decision_frame().unwrap();
            let action = game.action_space().unwrap().actions.iter().position(|action| {
                matches!(action, Action::ChooseMode { mode: candidate, .. } if *candidate == mode)
            }).unwrap();
            let command = Command {
                command_id: format!("leaves-counter-{mode}-{index}"),
                expected_revision: frame.revision,
                offer_id: frame.offers[action].id.0,
                object_preconditions: vec![],
            };
            let mut replay = game.clone();
            game.execute_semantic_command(&command).unwrap();
            replay.execute_semantic_command(&command).unwrap();
            assert_eq!(witness(&game), witness(&replay));
            let after = witness(&game);
            assert!(game.execute_semantic_command(&command).is_err());
            assert_eq!(witness(&game), after);
        }
        for creature in creatures {
            assert_eq!(
                game.state.permanents[creature]
                    .as_ref()
                    .unwrap()
                    .counter_count(CounterKind::PlusOnePlusOne),
                expected
            );
            assert_eq!(game.state.events.iter().filter(|event| matches!(event,
                GameEvent::CountersPut { permanent, kind: CounterKind::PlusOnePlusOne, count, .. }
                if *permanent == creature && *count == expected
            )).count(), 1);
        }
    }
}

/// With a creature card in the graveyard, chapter III draws.
#[test]
fn leaves_from_the_vine_draws_on_its_last_chapter_with_a_creature_card_in_the_graveyard() {
    let mut s = five_color_setup(&["Leaves from the Vine", "Gray Ogre"]);
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let saga = put_onto_battlefield(&mut s, 0, "Leaves from the Vine");
    set_counters(&mut s, saga, CounterKind::Lore, 2);
    s.game_mut().scenario_refresh_priority().unwrap();
    settle(&mut s);
    next_main_phase(&mut s);
    let hand_before = s.zone_size(0, ZoneType::Hand);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand_before + 1);
}

/// The Saga stays until its last chapter ability has left the stack
/// (CR 715.4), even when a fourth lore counter arrives meanwhile.
#[test]
fn the_cave_of_two_lovers_is_sacrificed_only_after_its_final_chapter_resolves() {
    let mut s = five_color_setup(&["The Cave of Two Lovers", "Mountain"]);
    let land = s.force_permanent_on_battlefield(0, "Mountain");
    let cave_card = cast(&mut s, "The Cave of Two Lovers");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Ally Token").len(),
        2,
        "I: two Allies"
    );
    let cave = permanent_of(&s, cave_card).unwrap();

    next_main_phase(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    // II: the search offers Mountains (Cave is the other subtype it accepts).
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let mountain = offered_cards(&s)[0];
    assert_eq!(s.game().state[mountain].name, "Mountain");
    select_card(&mut s, mountain);
    settle(&mut s);
    assert_eq!(zone_of(&s, mountain), Some(ZoneType::Hand));

    next_main_phase(&mut s);
    assert_eq!(counters_of(&s, cave, CounterKind::Lore), 3);
    assert_eq!(
        s.action_space().kind,
        ActionSpaceKind::ChooseTarget,
        "III: earthbend"
    );
    // Chapter III is on the stack with its target chosen; the Saga waits.
    assert!(s.choose_target(Target::Permanent(land)));
    assert_eq!(zone_of(&s, cave_card), Some(ZoneType::Battlefield));
    set_counters(&mut s, cave, CounterKind::Lore, 4);
    s.pass_priority();
    s.pass_priority();
    assert_eq!(counters_of(&s, land, CounterKind::PlusOnePlusOne), 3);
    assert_eq!(zone_of(&s, cave_card), Some(ZoneType::Graveyard));
}

#[test]
fn single_faced_copies_of_avatar_sagas_exile_without_returning_transformed() {
    for saga in [
        "The Legend of Kuruk",
        "The Legend of Kyoshi",
        "The Legend of Roku",
        "The Legend of Yangchen",
    ] {
        let mut s = five_color_setup(&["Clone", saga]);
        let original = enter_saga(&mut s, saga);
        until_end_of_turn(&mut s, original, Modification::BecomeCreature);
        until_end_of_turn(
            &mut s,
            original,
            Modification::SetBasePt {
                power: Some(2),
                toughness: Some(2),
            },
        );
        s.set_player_mana_pool(0, "3U");
        let clone = crate::support::play::cast_clone_as(&mut s, original);
        let copy = permanent_of(&s, clone).expect("Clone is on the battlefield");
        assert_eq!(current_object(&s, clone).name, saga);
        assert_eq!(counters_of(&s, copy, CounterKind::Lore), 1);
        set_counters(&mut s, copy, CounterKind::Lore, 2);

        next_main_phase(&mut s);
        settle(&mut s);
        assert_eq!(zone_of(&s, clone), Some(ZoneType::Exile), "{saga}");
        assert_eq!(current_object(&s, clone).name, "Clone");
        assert!(s.game().state.permanents[original].is_some());
    }
}

/// I and II scry then draw; III exiles the Saga and returns it as Avatar
/// Kuruk, a new object with the back face's characteristics.
#[test]
fn the_legend_of_kuruk_returns_transformed_as_avatar_kuruk() {
    let mut s = five_color_setup(&["The Legend of Kuruk"]);
    let saga = put_onto_battlefield(&mut s, 0, "The Legend of Kuruk");
    let object = card_of(&s, saga);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::Scry);
    let hand_before = s.zone_size(0, ZoneType::Hand);
    settle(&mut s);
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        hand_before + 1,
        "I: scry 2, draw"
    );
    set_counters(&mut s, saga, CounterKind::Lore, 2);

    next_main_phase(&mut s);
    settle(&mut s);
    let kuruk_card = object;
    assert_eq!(zone_of(&s, kuruk_card), Some(ZoneType::Battlefield));
    let kuruk = permanent_of(&s, kuruk_card).unwrap();
    assert_ne!(kuruk, saga, "a new object (CR 400.7)");
    let back = current_object(&s, kuruk_card);
    assert!(back.is_transformed());
    assert_eq!(back.name, "Avatar Kuruk");
    let characteristics = s.game().characteristics(kuruk);
    assert!(characteristics.is_creature());
    assert_eq!((characteristics.power, characteristics.toughness), (4, 3));
    assert_eq!(
        counters_of(&s, kuruk, CounterKind::Lore),
        0,
        "no lore: not a Saga"
    );
    assert_eq!(
        s.game().state.turn.history[0].permanents_sacrificed,
        0,
        "the creature is not sacrificed"
    );

    // Leaving the battlefield turns it front face up (CR 712.6a).
    let kuruk_card = move_card(&mut s, kuruk_card, ZoneType::Hand);
    assert!(!s.game().state[kuruk_card].is_transformed());
    assert_eq!(s.game().state[kuruk_card].name, "The Legend of Kuruk");
}

/// A nonmodal double-faced card has its front face's mana value on every
/// zone and face, and only the face that is up counts on the battlefield.
#[test]
fn the_legend_of_kuruk_keeps_front_mana_value_and_front_characteristics_off_the_battlefield() {
    let mut s = five_color_setup(&["The Legend of Kuruk"]);
    let saga = put_onto_battlefield(&mut s, 0, "The Legend of Kuruk");
    let card = card_of(&s, saga);
    let front_value = s.game().state[card].mana_value_with_x(0);
    assert_eq!(front_value, 4, "front face {{2}}{{U}}{{U}}");
    assert!(!current_object(&s, card).is_transformed());
    set_counters(&mut s, saga, CounterKind::Lore, 2);
    s.game_mut().scenario_refresh_priority().unwrap();
    next_main_phase(&mut s);
    settle(&mut s);
    let kuruk = permanent_of(&s, card).unwrap();
    assert!(current_object(&s, card).is_transformed());
    assert_eq!(s.game().characteristics(kuruk).name, "Avatar Kuruk");
    assert!(s.game().characteristics(kuruk).is_creature());
    assert_eq!(
        current_object(&s, card).mana_value_with_x(0),
        front_value,
        "back face up still has the front face's mana value"
    );

    let card = move_card(&mut s, card, ZoneType::Graveyard);
    assert_eq!(s.game().state[card].name, "The Legend of Kuruk");
    assert!(!s.game().state[card].is_transformed());
    assert_eq!(s.game().state[card].mana_value_with_x(0), front_value);
}

/// Avatar Kuruk makes a Spirit for each spell its controller casts, and its
/// exhaust waterbend grants an extra turn after this one (CR 500.7).
#[test]
fn avatar_kuruk_makes_spirits_and_takes_an_extra_turn() {
    let mut s = five_color_setup(&["The Legend of Kuruk", "Gray Ogre"]);
    let kuruk = transformed_saga(&mut s, "The Legend of Kuruk");
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    cast(&mut s, "Gray Ogre");
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Spirit Token").len(), 1);

    s.set_player_mana_pool(0, "20");
    activate(&mut s, kuruk, 0);
    settle(&mut s);
    assert_eq!(
        s.game().state.turn.extra_turns,
        vec![managym::flow::turn::ExtraTurn::plain(PlayerId(0))]
    );
    let turn = s.game().state.turn.turn_number;
    s.advance_until(
        |sc| sc.game().state.turn.turn_number == turn + 1,
        "the next turn begins".into(),
    );
    assert_eq!(s.active_player(), 0, "the extra turn is player 0's");
    s.advance_until(
        |sc| sc.game().state.turn.turn_number == turn + 2,
        "the turn after the extra turn begins".into(),
    );
    assert_eq!(s.active_player(), 1, "then the opponent's turn resumes");
    assert!(!offers_ability(&mut s, kuruk, 0), "exhaust: only once");
}

/// I draws the greatest power among your creatures; II earthbends a land by
/// your hand size and makes it an Island; Avatar Kyoshi gives lands trample
/// and hexproof and taps for that greatest power of one color.
#[test]
fn kyoshi_chapter_one_reads_greatest_power_at_resolution_and_draws_at_least_zero() {
    for power in [-1, 0, 3] {
        let mut s = five_color_unfunded_setup(&["The Legend of Kyoshi", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.set_player_mana_pool(0, "4GG");
        cast(&mut s, "The Legend of Kyoshi");
        resolve_top(&mut s);
        assert!(matches!(
            s.game().state.stack_objects.last(),
            Some(StackObject::TriggeredAbility(_))
        ));
        let hand_before = s.zone_size(0, ZoneType::Hand);
        until_end_of_turn(&mut s, ogre, Modification::pump(power - 2, 0));
        resolve_top(&mut s);
        assert_eq!(
            s.zone_size(0, ZoneType::Hand) - hand_before,
            power.max(0) as usize
        );
    }
}

#[test]
fn the_legend_of_kyoshi_draws_by_power_earthbends_by_hand_size_and_returns_as_avatar_kyoshi() {
    let mut s = five_color_setup(&["The Legend of Kyoshi", "Craw Wurm"]);
    s.allow_priority_floats();
    s.force_permanent_on_battlefield(0, "Craw Wurm"); // 6/4
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    let hand_before = s.zone_size(0, ZoneType::Hand);
    let saga = enter_saga(&mut s, "The Legend of Kyoshi");
    let object = card_of(&s, saga);
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        hand_before + 6,
        "I: draws 6"
    );

    next_main_phase(&mut s);
    let hand = s.zone_size(0, ZoneType::Hand) as i32;
    assert!(s.choose_target(Target::Permanent(forest)));
    settle(&mut s);
    assert_eq!(counters_of(&s, forest, CounterKind::PlusOnePlusOne), hand);
    let forest_view = s.game().characteristics(forest);
    assert!(forest_view.is_creature());
    assert!(forest_view.added_subtypes.iter().any(|t| t == "Island"));

    next_main_phase(&mut s);
    settle(&mut s);
    let kyoshi = permanent_of(&s, object).unwrap();
    assert_eq!(current_object(&s, object).name, "Avatar Kyoshi");
    let land = s.game().characteristics(forest);
    assert!(
        land.keywords.has(Keyword::Trample) && land.keywords.has(Keyword::Hexproof),
        "lands have both"
    );
    let board = s.game().permanent_details(PlayerId(0));
    let grants = board[&permanent(&s, forest).id.0]
        .keyword_grants
        .as_ref()
        .unwrap();
    for keyword in ["trample", "hexproof"] {
        assert_eq!(grants[keyword].source.as_deref(), Some("Avatar Kyoshi"));
    }
    clear_summoning_sickness(&mut s, kyoshi);
    s.set_player_mana_pool(0, "");
    activate(&mut s, kyoshi, 0);
    assert_eq!(
        s.action_space().kind,
        ActionSpaceKind::Modal,
        "choose a color"
    );
    choose_mode(&mut s, 4);
    let greatest = s.game().characteristics(forest).power.max(6);
    assert_eq!(
        s.game().state.players[0].mana_pool.mana[4] as i32,
        greatest,
        "X is the greatest power: the earthbent Forest's or Craw Wurm's"
    );
}

#[test]
fn avatar_kyoshi_taps_for_mana_without_the_stack_even_at_nonpositive_power() {
    for power in [-1, 0, 5] {
        let mut s = five_color_unfunded_setup(&["The Legend of Kyoshi"]);
        s.allow_priority_floats();
        let kyoshi = transformed_saga(&mut s, "The Legend of Kyoshi");
        clear_summoning_sickness(&mut s, kyoshi);
        until_end_of_turn(&mut s, kyoshi, Modification::pump(power - 5, 0));
        assert_eq!(s.game().characteristics(kyoshi).power, power);
        activate(&mut s, kyoshi, 0);
        assert!(s.game().state.stack_objects.is_empty());
        if power > 0 {
            choose_mode(&mut s, 2);
        } else {
            settle(&mut s);
        }
        assert!(tapped(&s, kyoshi));
        assert!(s.game().state.stack_objects.is_empty());
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        assert_eq!(
            *pool(&s),
            if power > 0 {
                Mana::parse("BBBBB")
            } else {
                Mana::default()
            }
        );
    }
}

/// Whether a permission to play this exact exiled card stands.
fn may_play_exiled(s: &Scenario, object_id: ObjectId) -> bool {
    let object = s.game().state.live(now(s, object_id));
    s.game()
        .state
        .cast_permissions
        .grants
        .iter()
        .any(|grant| Some(grant.object) == object)
}

/// I exiles three cards its controller may play through their next turn,
/// not after; II adds one mana of any color; Avatar Roku makes Dragons.
#[test]
fn the_legend_of_roku_lets_its_exiled_cards_be_played_through_your_next_turn() {
    let mut s = five_color_setup(&["The Legend of Roku"]);
    let library = library(&s, 0);
    let top = library[library.len() - 3..].to_vec();
    let saga = enter_saga(&mut s, "The Legend of Roku");
    let object = card_of(&s, saga);
    for exiled in &top {
        assert_eq!(zone_of(&s, *exiled), Some(ZoneType::Exile));
        assert!(may_play_exiled(&s, *exiled));
    }
    // The opponent's turn and the controller's next turn keep the grants.
    s.advance_to_active_step(1, StepKind::End);
    assert!(may_play_exiled(&s, top[0]), "through the next turn");
    s.advance_to_active_step(0, StepKind::Main);
    // II: one mana of any color, chosen as it resolves.
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 3);
    assert_eq!(s.game().state.players[0].mana_pool.mana[3], 1, "red");
    assert!(may_play_exiled(&s, top[0]));
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(!may_play_exiled(&s, top[0]), "ended with that turn");

    next_main_phase(&mut s);
    settle(&mut s);
    let roku = permanent_of(&s, object).unwrap();
    assert_eq!(current_object(&s, object).name, "Avatar Roku");
    s.set_player_mana_pool(0, "8");
    activate(&mut s, roku, 0);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Dragon Token").len(), 1);
}

/// The Waterskin untaps normally, and a controller-untap lock only stops that untap.
#[test]
fn benders_waterskin_untaps_during_the_other_players_untap_step() {
    let mut s =
        five_color_unfunded_setup(&["Bender's Waterskin", "Puppet Crafting", "Starlight Snare"]);
    let skin = s.force_permanent_on_battlefield(1, "Bender's Waterskin");
    s.game_mut().state.permanents[skin].as_mut().unwrap().tapped = true;
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(!tapped(&s, skin), "untapped in the controller's untap step");

    s.advance_to_active_step(0, StepKind::Main);
    enchant(&mut s, "Puppet Crafting", "1G", skin);
    enchant(&mut s, "Starlight Snare", "2U", skin);
    assert!(tapped(&s, skin));
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(
        tapped(&s, skin),
        "Starlight Snare stops the controller's untap"
    );
    s.advance_to_active_step(0, StepKind::Upkeep);
    assert!(!tapped(&s, skin), "untapped in the opponent's untap step");
}

/// Aang, Swift Savior airbends a spell off the stack as he enters (its owner
/// may recast it for {2}), and Waterbend {8} transforms the same permanent:
/// Aang and La keep the counters and put one on each tapped creature as
/// they attack.
#[test]
fn aang_swift_savior_airbends_a_spell_and_transforms_into_aang_and_la() {
    let mut s = five_color_setup(&["Aang, Swift Savior", "Lightning Bolt", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    // A spell on the stack; Aang is flashed in on top of it.
    let bolt = cast(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    let aang_card = cast(&mut s, "Aang, Swift Savior");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(offered_targets(&s).contains(&Target::StackSpell(now(&s, bolt))));
    assert!(s.choose_target(Target::StackSpell(now(&s, bolt))));
    settle(&mut s);
    assert_eq!(
        zone_of(&s, bolt),
        Some(ZoneType::Exile),
        "airbent off the stack"
    );
    assert!(may_play_exiled(&s, bolt));
    s.assert_life(1, 20);

    let aang = permanent_of(&s, aang_card).unwrap();
    set_counters(&mut s, aang, CounterKind::PlusOnePlusOne, 1);
    s.set_player_mana_pool(0, "8");
    activate(&mut s, aang, 0);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert_eq!(permanent_of(&s, aang_card), Some(aang), "same object");
    assert_eq!(
        current_object(&s, aang_card).name,
        "Aang and La, Ocean's Fury"
    );
    assert_eq!(
        counters_of(&s, aang, CounterKind::PlusOnePlusOne),
        1,
        "kept its counter"
    );
    let view = s.game().characteristics(aang);
    assert!(
        view.keywords.has(Keyword::Reach)
            && view.keywords.has(Keyword::Trample)
            && !view.keywords.has(Keyword::Flying)
    );
    assert_eq!((view.power, view.toughness), (6, 6));

    clear_summoning_sickness(&mut s, aang);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, aang);
    settle(&mut s);
    assert_eq!(
        counters_of(&s, aang, CounterKind::PlusOnePlusOne),
        2,
        "tapped as it attacked"
    );
    assert_eq!(
        counters_of(&s, ogre, CounterKind::PlusOnePlusOne),
        0,
        "untapped"
    );
}

#[test]
fn aang_swift_savior_entry_trigger_can_be_redirected_after_transforming() {
    let mut s = five_color_setup(&["Aang, Swift Savior", "Redirect Lightning", "Gray Ogre"]);
    let first = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let second = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let aang_card = cast(&mut s, "Aang, Swift Savior");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(first)));
    let trigger = s.game().state.stack_objects.last().unwrap().as_target();

    // Transform while the front face's entry trigger is still on the stack.
    let aang = permanent_of(&s, aang_card).unwrap();
    s.set_player_mana_pool(0, "8");
    activate(&mut s, aang, 0);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    resolve_top(&mut s);
    assert!(current_object(&s, aang_card).is_transformed());

    s.set_player_mana_pool(0, "3R");
    cast(&mut s, "Redirect Lightning");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(trigger));
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(!offered_targets(&s).contains(&Target::Permanent(first)));
    assert!(s.choose_target(Target::Permanent(second)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card_of(&s, first)), Some(ZoneType::Battlefield));
    assert!(s.game().state.permanents[second].is_none());
}

/// Each mode copies a creature on its side with its own exceptions: not
/// legendary, a 4/4 Hero or a 2/2 Coward. A copy of a transformed permanent
/// shows the face that's up and is transformed itself (CR 707.8a).
#[test]
fn ember_island_production_copies_either_side_with_its_exceptions() {
    let mut s = five_color_setup(&[
        "Ember Island Production",
        "The Legend of Kuruk",
        "Gray Ogre",
    ]);
    let kuruk = transformed_saga(&mut s, "The Legend of Kuruk");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    cast(&mut s, "Ember Island Production");
    choose_mode(&mut s, 0);
    assert!(
        !offered_targets(&s).contains(&Target::Permanent(ogre)),
        "yours only"
    );
    assert!(s.choose_target(Target::Permanent(kuruk)));
    settle(&mut s);
    let copies = s.battlefield_permanents_named(0, "Avatar Kuruk");
    let token = *copies.iter().find(|id| **id != kuruk).expect("a copy");
    let object = &s.game().state[card_of(&s, token)];
    assert!(
        object.kind() == ObjectKind::Token && object.is_transformed(),
        "the face that's up, transformed"
    );
    assert!(!object.supertypes.iter().any(|t| t == "Legendary"));
    assert!(object.has_subtype("Hero") && object.has_subtype("Avatar"));
    let view = s.game().characteristics(token);
    assert_eq!((view.power, view.toughness), (4, 4));
    assert_eq!(
        s.battlefield_permanents_named(0, "Avatar Kuruk").len(),
        2,
        "not legendary: no legend rule"
    );

    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    cast(&mut s, "Ember Island Production");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let coward = s.battlefield_permanents_named(0, "Gray Ogre")[0];
    assert!(s.game().state[card_of(&s, coward)].has_subtype("Coward"));
    assert_eq!(s.game().characteristics(coward).power, 2);

    // Copy effects' exceptions are themselves copiable.
    s.set_player_mana_pool(0, "3UU");
    cast(&mut s, "Ember Island Production");
    choose_mode(&mut s, 0);
    assert!(s.choose_target(Target::Permanent(coward)));
    settle(&mut s);
    let twice = s
        .battlefield_permanents_named(0, "Gray Ogre")
        .into_iter()
        .find(|id| *id != coward)
        .expect("the copy of a copy");
    let values = current_object(&s, card_of(&s, twice));
    assert!(
        values.has_subtype("Ogre") && values.has_subtype("Coward") && values.has_subtype("Hero")
    );
    assert!(!values.supertypes.iter().any(|t| t == "Legendary"));

    // A token from a create-token effect has no card to copy.
    s.game_mut().create_token("token.monk", PlayerId(0));
    let monk = s.battlefield_permanents_named(0, "Monk Token")[0];
    s.set_player_mana_pool(0, "3UU");
    cast(&mut s, "Ember Island Production");
    choose_mode(&mut s, 0);
    assert!(s.choose_target(Target::Permanent(monk)));
    settle(&mut s);
    let twin = s
        .battlefield_permanents_named(0, "Monk Token")
        .into_iter()
        .find(|id| *id != monk)
        .expect("the copy of a created token");
    let view = s.game().characteristics(twin);
    assert_eq!(view.pt(), (4, 4));
    let values = current_object(&s, card_of(&s, twin));
    assert!(values.has_subtype("Monk") && values.has_subtype("Hero"));
    assert_eq!(
        values.abilities.len(),
        current_object(&s, card_of(&s, monk)).abilities.len()
    );
    assert!(values.mana_cost.is_none());
}

/// Waiving the printed mana cost leaves additional waterbend X payable.
#[test]
fn foggy_swamp_visions_free_cast_still_announces_and_pays_additional_x() {
    let mut s = five_color_unfunded_setup(&[
        "Foggy Swamp Visions",
        "Planetarium of Wan Shi Tong",
        "Gray Ogre",
    ]);
    let planetarium = s.force_permanent_on_battlefield(0, "Planetarium of Wan Shi Tong");
    let payer = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let target = library_card(&s, 1, "Gray Ogre");
    move_card(&mut s, target, ZoneType::Graveyard);
    let top = pin_top(&mut s, &["Foggy Swamp Visions"]);
    planetarium_scry(&mut s, planetarium);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, top[0]);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    choose_mode(&mut s, 1);
    let target = offered_targets(&s).into_iter().next().unwrap();
    assert!(s.choose_target(target));
    settle(&mut s);
    assert!(tapped(&s, payer), "additional waterbend X was paid");
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 2);
    assert_eq!(pool(&s).total(), 0, "only the printed mana cost was waived");
}

/// Waterbend X exiles X creature cards from any graveyards, copies each one
/// exiled, and sacrifices the copies at the next end step.
#[test]
fn foggy_swamp_visions_copies_the_exiled_creature_cards_until_the_end_step() {
    let mut s = five_color_unfunded_setup(&["Foggy Swamp Visions", "Gray Ogre", "Craw Wurm"]);
    let mine = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let theirs = plant_in_graveyard(&mut s, 1, "Craw Wurm");
    s.set_player_mana_pool(0, "BBB2");
    cast(&mut s, "Foggy Swamp Visions");
    choose_mode(&mut s, 2);
    for object_id in [mine, theirs] {
        let object = now(&s, object_id);
        assert!(s.choose_target(Target::GraveyardCard(object)));
    }
    if s.action_space().kind == ActionSpaceKind::Waterbend {
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    }
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, mine), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, theirs), Some(ZoneType::Exile));
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
    assert_eq!(s.battlefield_permanents_named(0, "Craw Wurm").len(), 1);
    let remembered: Vec<_> = s
        .game()
        .state
        .delayed_triggers
        .iter()
        .flat_map(|trigger| trigger.remembered.iter().map(|binding| binding.object))
        .collect();
    assert_eq!(remembered.len(), 2);
    assert_ne!(
        remembered[0], remembered[1],
        "each target iteration captured its own token"
    );
    for name in ["Gray Ogre", "Craw Wurm"] {
        let token = s.battlefield_permanents_named(0, name)[0];
        assert!(remembered.contains(&s.game().permanent_object(token).unwrap()));
    }
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
    assert!(s.battlefield_permanents_named(0, "Craw Wurm").is_empty());
    assert_eq!(s.game().state.turn.history[0].permanents_sacrificed, 2);
}

/// Foggy Swamp Visions' tokens copy exactly the exiled printed cards: enters
/// triggers and "enters with" counters work, and an {X} in the mana cost is 0.
#[test]
fn foggy_swamp_visions_copies_are_exact_printed_copies_with_x_zero() {
    let mut s = five_color_unfunded_setup(&[
        "Foggy Swamp Visions",
        "Forecasting Fortune Teller",
        "Mossborn Hydra",
        "Guiding Hydra",
    ]);
    let ids = [
        plant_in_graveyard(&mut s, 0, "Forecasting Fortune Teller"),
        plant_in_graveyard(&mut s, 0, "Mossborn Hydra"),
        plant_in_graveyard(&mut s, 0, "Guiding Hydra"),
    ];
    s.set_player_mana_pool(0, "BBB3");
    cast(&mut s, "Foggy Swamp Visions");
    choose_mode(&mut s, 3);
    for object_id in ids {
        let object = now(&s, object_id);
        assert!(s.choose_target(Target::GraveyardCard(object)));
    }
    if s.action_space().kind == ActionSpaceKind::Waterbend {
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    }
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Clue Token").len(),
        1,
        "the copied enters trigger fired"
    );
    let hydra = s.battlefield_permanents_named(0, "Mossborn Hydra");
    assert_eq!(hydra.len(), 1);
    assert_eq!(counters_of(&s, hydra[0], CounterKind::PlusOnePlusOne), 1);
    assert!(
        s.battlefield_permanents_named(0, "Guiding Hydra")
            .is_empty(),
        "X is 0 for the copy, so it enters with no counters and dies as a 0/0"
    );
}

/// Bumi earthbends 4 as he enters; his combat damage untaps your lands and
/// adds a combat phase after this one in which only land creatures attack.
#[test]
fn bumi_unleashed_adds_a_land_creature_only_combat_phase() {
    let mut s = five_color_setup(&["Bumi, Unleashed", "Gray Ogre"]);
    let land = s.force_permanent_on_battlefield(0, "Mountain");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let bumi_card = cast(&mut s, "Bumi, Unleashed");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(land)));
    settle(&mut s);
    assert_eq!(counters_of(&s, land, CounterKind::PlusOnePlusOne), 4);
    let bumi = permanent_of(&s, bumi_card).unwrap();
    clear_summoning_sickness(&mut s, bumi);
    s.game_mut().state.permanents[land].as_mut().unwrap().tapped = true;

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, bumi);
    s.advance_until(
        |sc| !sc.game().state.turn.additional_combats.is_empty(),
        "Bumi's combat damage trigger resolves".into(),
    );
    settle(&mut s);
    assert!(!tapped(&s, land), "untapped all lands");
    s.advance_until(
        |sc| {
            sc.current_step() == StepKind::DeclareAttackers
                && sc.game().state.turn.combat_attackers.is_some()
        },
        "the additional combat's declare attackers step".into(),
    );
    let schedule = s.game().state.turn.public_schedule();
    assert!(schedule.additional_combats.is_empty());
    assert_eq!(
        schedule.current_combat.unwrap().attackers.as_deref(),
        Some("land creatures")
    );
    assert_eq!(s.active_player(), 0);
    let offered: Vec<PermanentId> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::DeclareAttacker {
                permanent,
                attack: Some(_),
                ..
            } => Some(*permanent),
            _ => None,
        })
        .collect();
    assert!(offered.contains(&land), "the land creature may attack");
    assert!(!offered.contains(&ogre), "Gray Ogre may not");
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert!(s.game().state.turn.combat_attackers.is_none());
}

/// Aang, at the Crossroads may put a creature card with mana value 4 or less
/// from the top five onto the battlefield; when another creature you control
/// leaves, he transforms at the next upkeep into Aang, Destined Savior, whose
/// land creatures have vigilance and who earthbends 2 at your combat.
#[test]
fn aang_at_the_crossroads_finds_a_creature_and_transforms_at_the_next_upkeep() {
    let mut s = five_color_setup(&["Aang, at the Crossroads", "Gray Ogre", "Craw Wurm"]);
    let land = s.force_permanent_on_battlefield(0, "Forest");
    let top = pin_top(&mut s, &["Gray Ogre", "Craw Wurm"]);
    let aang_card = cast(&mut s, "Aang, at the Crossroads");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let offered = offered_cards(&s);
    let (ogre, wurm) = if s.game().state[top[0]].name == "Gray Ogre" {
        (top[0], top[1])
    } else {
        (top[1], top[0])
    };
    assert!(
        offered.contains(&ogre) && !offered.contains(&wurm),
        "mana value 4 or less"
    );
    select_card(&mut s, ogre);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, wurm), Some(ZoneType::Library));

    move_card(&mut s, ogre, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    settle(&mut s);
    assert!(
        !current_object(&s, aang_card).is_transformed(),
        "waits for the upkeep"
    );
    s.advance_to_active_step(1, StepKind::Upkeep);
    settle(&mut s);
    let aang = permanent_of(&s, aang_card).unwrap();
    assert_eq!(current_object(&s, aang_card).name, "Aang, Destined Savior");

    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(s.choose_target(Target::Permanent(land)));
    settle(&mut s);
    assert_eq!(counters_of(&s, land, CounterKind::PlusOnePlusOne), 2);
    assert!(
        keywords(&s, land).has(Keyword::Vigilance),
        "a land creature you control"
    );
    assert!(!keywords(&s, aang).has(Keyword::Vigilance), "not a land");
}

/// I: you, then the opponent, may each choose one of the opponent's
/// permanents with mana value 3 or greater; both are exiled. II: you may
/// have the opponent draw three to draw three yourself. Avatar Yangchen
/// airbends on your second spell each turn.
#[test]
fn the_legend_of_yangchen_exiles_chosen_permanents_and_airbends_on_the_second_spell() {
    let mut s = five_color_setup(&[
        "The Legend of Yangchen",
        "Craw Wurm",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm"); // mana value 6
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre"); // mana value 3
    let small = s.force_permanent_on_battlefield(1, "Forest");
    let saga = put_onto_battlefield(&mut s, 0, "The Legend of Yangchen");
    let object = card_of(&s, saga);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(
        s.action_space().player,
        Some(PlayerId(0)),
        "starting with you"
    );
    let offered = offered_cards(&s);
    assert!(
        !offered.contains(&card_of(&s, small)),
        "mana value 3 or greater"
    );
    let wurm_card = card_of(&s, wurm);
    select_card(&mut s, wurm_card);
    assert_eq!(
        s.action_space().player,
        Some(PlayerId(1)),
        "then the opponent"
    );
    assert!(
        !offered_cards(&s).contains(&card_of(&s, wurm)),
        "already chosen"
    );
    let ogre_card = card_of(&s, ogre);
    assert_eq!(
        zone_of(&s, wurm_card),
        Some(ZoneType::Battlefield),
        "no exile during selection"
    );
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Battlefield));
    select_card(&mut s, ogre_card);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Exile));
    assert_eq!(s.battlefield_permanents_named(1, "Craw Wurm").len(), 0);

    next_main_phase(&mut s);
    assert_eq!(offered_targets(&s), vec![Target::Player(PlayerId(1))]);
    target_opponent(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    let (mine, theirs) = (
        s.zone_size(0, ZoneType::Hand),
        s.zone_size(1, ZoneType::Hand),
    );
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), mine + 3);
    assert_eq!(s.zone_size(1, ZoneType::Hand), theirs + 3);

    next_main_phase(&mut s);
    settle(&mut s);
    assert_eq!(current_object(&s, object).name, "Avatar Yangchen");
    let target = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "RR");
    cast(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    settle(&mut s);
    assert!(
        s.game().state.pending_triggers.is_empty(),
        "first spell: nothing"
    );
    cast(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let target_card = card_of(&s, target);
    assert!(s.choose_target(Target::Permanent(target)));
    settle(&mut s);
    assert_eq!(zone_of(&s, target_card), Some(ZoneType::Exile), "airbent");
}

/// While Fire Lord Azula attacks, each spell its controller casts is copied
/// (the copy may keep its targets); before she attacks, nothing is.
#[test]
fn fire_lord_azula_copies_spells_cast_while_she_attacks() {
    let mut s = five_color_setup(&["Fire Lord Azula", "Lightning Bolt"]);
    let azula = s.force_permanent_on_battlefield(0, "Fire Lord Azula");
    clear_summoning_sickness(&mut s, azula);
    cast(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    assert!(
        s.game().state.pending_triggers.is_empty(),
        "not attacking yet"
    );
    settle(&mut s);
    s.assert_life(1, 17);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, azula);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.game_mut().state.players[0]
        .mana_pool
        .add(&Mana::parse("R"), None);
    cast(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    // Spend firebending mana before regular red; both expiries are offered.
    spend_named(&mut s, |label| {
        label == "Spend {R} (expires at end of combat)"
    });
    let mut expected = Mana::parse("R");
    expected.add(&Mana::parse("R").with_expiry(ManaExpiry::EndOfCombat));
    assert_eq!(s.game().state.players[0].mana_pool, expected);
    // The copy keeps the opponent as its target.
    for _ in 0..10 {
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            if has_action(&s, |a| matches!(a, Action::Decline { .. })) {
                choose(&mut s, |a| matches!(a, Action::Decline { .. }));
            } else {
                target_opponent(&mut s);
            }
        } else if s.game().state.stack_objects.is_empty() {
            break;
        } else {
            s.pass_priority();
        }
    }
    s.assert_life(1, 11);
    let copies: Vec<ObjectId> = s
        .game()
        .state
        .latest_objects()
        .filter(|(_, object)| object.kind() == ObjectKind::Copy)
        .map(|(id, _)| id)
        .collect();
    assert_eq!(
        copies.len(),
        1,
        "the copy is a copy of a spell, not a token"
    );
    assert_eq!(
        zone_of(&s, copies[0]),
        None,
        "it ceased to exist off the stack (CR 704.5e)"
    );
}

/// I destroys all creatures; II names a card and exiles up to four with
/// that name from the opponent's graveyard, hand and library; Fire Lord
/// Sozin's combat damage returns creature cards from that player's
/// graveyard for their total mana value.
#[test]
fn the_rise_of_sozin_destroys_names_and_reanimates_as_fire_lord_sozin() {
    let mut s = five_color_setup(&["The Rise of Sozin", "Gray Ogre", "Wind Drake", "Craw Wurm"]);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let (mine_card, theirs_card) = (card_of(&s, mine), card_of(&s, theirs));
    let saga = enter_saga(&mut s, "The Rise of Sozin");
    let object_id = card_of(&s, saga);
    assert_eq!(zone_of(&s, mine_card), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, theirs_card), Some(ZoneType::Graveyard));

    s.force_card_in_hand(1, "Gray Ogre");
    next_main_phase(&mut s);
    assert_eq!(offered_targets(&s), vec![Target::Player(PlayerId(1))]);
    target_opponent(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    // Every card name in the world, offered as at most 64 balanced groups.
    let groups = s.action_space().actions.len();
    assert!((2..=64).contains(&groups), "naming groups: {groups}");
    sozin_name(&mut s, "Gray Ogre");
    for _ in 0..4 {
        choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    }
    settle(&mut s);
    let exiled = |s: &Scenario| {
        s.game()
            .state
            .zones
            .zone_objects(ZoneType::Exile, PlayerId(1))
            .iter()
            .filter(|c| s.game().state[**c].name == "Gray Ogre")
            .count()
    };
    assert_eq!(exiled(&s), 4, "up to four, from hand and library");

    next_main_phase(&mut s);
    settle(&mut s);
    let sozin = permanent_of(&s, object_id).unwrap();
    assert_eq!(current_object(&s, object_id).name, "Fire Lord Sozin");
    clear_summoning_sickness(&mut s, sozin);
    force_lands(&mut s, 0, "Forest", 4);
    force_lands(&mut s, 0, "Island", 4);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, sozin);
    s.advance_until(
        |sc| sc.action_space().kind == ActionSpaceKind::Modal,
        "the combat damage trigger offers X before any targets".into(),
    );
    s.set_player_mana_pool(0, "6");
    choose_mode(&mut s, 6);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    spend_colorless(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    let object = now(&s, theirs_card);
    assert!(
        !offered_targets(&s).contains(&Target::GraveyardCard(now(&s, mine_card))),
        "that player's graveyard only"
    );
    assert!(s.choose_target(Target::GraveyardCard(object)));
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    assert_eq!(
        s.action_space().kind,
        ActionSpaceKind::Priority,
        "reflexive trigger has its own response window"
    );
    assert_eq!(zone_of(&s, theirs_card), Some(ZoneType::Graveyard));
    settle(&mut s);
    assert_eq!(zone_of(&s, theirs_card), Some(ZoneType::Battlefield));
    let wurm = permanent_of(&s, theirs_card).unwrap();
    assert_eq!(
        permanent(&s, wurm).controller,
        PlayerId(0),
        "under your control"
    );
}

#[test]
fn fire_lord_sozin_targets_any_number_of_zero_value_creatures_even_at_the_cap() {
    let mut s = five_color_unfunded_setup(&[
        "The Rise of Sozin",
        "Gray Ogre",
        "Wind Drake",
        "Craw Wurm",
        "Dryad Arbor",
    ]);
    s.allow_priority_floats();
    let sozin = transformed_saga(&mut s, "The Rise of Sozin");
    clear_summoning_sickness(&mut s, sozin);
    let targets = ["Gray Ogre", "Wind Drake", "Dryad Arbor", "Dryad Arbor"]
        .map(|name| move_from_library(&mut s, 1, name, ZoneType::Graveyard));
    let too_much = move_from_library(&mut s, 1, "Craw Wurm", ZoneType::Graveyard);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, sozin);
    force_lands(&mut s, 0, "Forest", 4);
    force_lands(&mut s, 0, "Island", 4);
    pass_until(&mut s, ActionSpaceKind::Modal);
    s.set_player_mana_pool(0, "6");
    choose_mode(&mut s, 6);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    spend_colorless(&mut s);
    for (index, card) in targets.into_iter().enumerate() {
        if index > 0 {
            assert!(!offered_targets(&s).contains(&Target::GraveyardCard(too_much)));
        }
        assert!(s.choose_target(Target::GraveyardCard(card)));
    }
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    settle(&mut s);
    for card in targets {
        let permanent_id = permanent_of(&s, card).expect("target returned");
        assert_eq!(permanent(&s, permanent_id).controller, PlayerId(0));
    }
    assert_eq!(zone_of(&s, too_much), Some(ZoneType::Graveyard));
}

#[test]
fn avatar_aang_counts_real_bends_before_entering_and_triggers_when_firebending_resolves() {
    let mut s = five_color_unfunded_setup(&[
        "Avatar Aang",
        "Aang's Iceberg",
        "Airbending Lesson",
        "Earthbending Lesson",
        "Fire Nation Cadets",
        "Gray Ogre",
    ]);
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    let iceberg = s.force_permanent_on_battlefield(0, "Aang's Iceberg");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let cadets = s.force_permanent_on_battlefield(0, "Fire Nation Cadets");
    clear_summoning_sickness(&mut s, cadets);

    s.set_player_mana_pool(0, "3");
    activate(&mut s, iceberg, 0);
    assert!(s.take_action_by_type(ActionType::PayCost));
    settle(&mut s);
    assert!(!tapped(&s, cadets));

    s.set_player_mana_pool(0, "2W");
    cast(&mut s, "Airbending Lesson");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);

    s.set_player_mana_pool(0, "2G");
    cast(&mut s, "Earthbending Lesson");
    assert!(s.choose_target(Target::Permanent(forest)));
    settle(&mut s);

    s.set_player_mana_pool(0, "WURG");
    let aang = cast(&mut s, "Avatar Aang");
    settle(&mut s);
    let hand_before = hand(&s, 0).len();
    declare_attackers(&mut s, &[cadets]);
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "only firebending is on the stack"
    );
    assert_eq!(combat_red(&s), 0);
    assert_eq!(hand(&s, 0).len(), hand_before);
    assert!(!current_object(&s, aang).is_transformed());

    resolve_top(&mut s);
    assert_eq!(combat_red(&s), 2);
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "bending now triggers Aang"
    );
    assert_eq!(hand(&s, 0).len(), hand_before);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), hand_before + 1);
    assert!(current_object(&s, aang).is_transformed());
}

#[test]
fn avatar_aang_triggers_when_waterbend_is_paid_with_mana_or_taps() {
    for tap in [false, true] {
        let mut s = five_color_unfunded_setup(&["Avatar Aang", "Aang's Iceberg", "Gray Ogre"]);
        let aang = s.force_permanent_on_battlefield(0, "Avatar Aang");
        let iceberg = s.force_permanent_on_battlefield(0, "Aang's Iceberg");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let other = s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.set_player_mana_pool(0, if tap { "0" } else { "3" });
        let hand_before = hand(&s, 0).len();
        activate(&mut s, iceberg, 0);
        if tap {
            for helper in [aang, ogre, other] {
                assert!(s.choose_waterbend_tap(helper));
            }
        } else {
            assert!(s.take_action_by_type(ActionType::PayCost));
        }
        assert_eq!(s.game().state.stack_objects.len(), 2);
        resolve_top(&mut s);
        assert_eq!(hand(&s, 0).len(), hand_before + 1);
        assert_eq!(tapped(&s, ogre), tap);
    }
}

/// Each bending draws a card; once all four are done this turn Avatar Aang
/// transforms. Aang, Master of Elements makes spells cost {W}{U}{B}{R}{G}
/// less (reducing generic too), and at each upkeep may transform back for
/// 4 life, four cards, four counters and 4 damage to each opponent.
#[test]
fn avatar_aang_draws_on_each_bending_and_transforms_after_all_four() {
    let mut s = five_color_setup(&["Avatar Aang", "Aang's Iceberg", "Gray Ogre"]);
    let aang = s.force_permanent_on_battlefield(0, "Avatar Aang");
    let aang_card = card_of(&s, aang);
    let iceberg = s.force_permanent_on_battlefield(0, "Aang's Iceberg");
    // Earth, fire and air already this turn; waterbending completes all four.
    s.game_mut().state.turn.history[0].bent = 0b1110;
    s.set_player_mana_pool(0, "3");
    let hand = s.zone_size(0, ZoneType::Hand);
    activate(&mut s, iceberg, 0);
    if s.action_space().kind == ActionSpaceKind::Waterbend {
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    }
    resolve_everything(&mut s);
    assert_eq!(s.game().state.turn.history[0].bent, 0b1111);
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        hand + 1,
        "draws for the waterbend"
    );
    assert_eq!(s.game().state[aang_card].name, "Aang, Master of Elements");

    s.set_player_mana_pool(0, "");
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    assert!(
        castable(&mut s, ogre),
        "{{2}}{{R}} less {{W}}{{U}}{{B}}{{R}}{{G}} is free"
    );

    s.advance_to_active_step(1, StepKind::Upkeep);
    pass_until(&mut s, ActionSpaceKind::Modal);
    let (life, hand) = (s.life(0), s.zone_size(0, ZoneType::Hand));
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(s.game().state[aang_card].name, "Avatar Aang");
    assert_eq!(s.life(0), life + 4);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 4);
    assert_eq!(counters_of(&s, aang, CounterKind::PlusOnePlusOne), 4);
    s.assert_life(1, 16);
}

/// A source's own costs are part of the one receipt (CR 602.2b, 601.2h):
/// Airship Engine Room's "{4}, {T}, Sacrifice this land" records the land as
/// tapped and as sacrificed, and Koh's "Pay 1 life" is the life the
/// activation paid.
#[test]
fn a_sources_own_tap_sacrifice_and_life_are_on_its_activation_receipt() {
    let mut s = five_color_setup(&["Airship Engine Room", "Koh, the Face Stealer"]);
    let room = s.force_permanent_on_battlefield(0, "Airship Engine Room");
    let room_object = card_of(&s, room);
    s.set_player_mana_pool(0, "4");
    activate(&mut s, room, 0);
    let ability = top_activation(&s);
    assert_eq!(
        ability.paid.contributions(),
        [How::Tapped, How::Sacrificed].map(|how| Contribution {
            object: room_object,
            how,
            toward: Toward::Printed,
            // The source's own costs are paid after its mana.
            after_mana: 4,
        })
    );
    assert_eq!((ability.paid.total(), ability.paid.life()), (4, 0));
    assert!(s.game().state.permanents[room].is_none());
    let context = s.game().decision_context(PlayerId(0)).unwrap();
    // The stack frame already says whose ability it is and what it costs, so
    // it does not repeat the source's own payment.
    assert!(
        !context
            .pending
            .iter()
            .any(|line| line.starts_with("Paid with:")),
        "{:?}",
        context.pending
    );
    settle(&mut s);

    let koh = s.force_permanent_on_battlefield(0, "Koh, the Face Stealer");
    let life = s.life(0);
    activate(&mut s, koh, 0);
    let ability = top_activation(&s);
    assert_eq!(ability.paid.life(), 1);
    assert!(ability.paid.contributions().is_empty());
    assert_eq!(s.life(0), life - 1);
    let context = s.game().decision_context(PlayerId(0)).unwrap();
    assert!(
        context.pending.iter().any(|line| line == "Life paid: 1."),
        "{:?}",
        context.pending
    );
}

/// Koh exiles a creature as it enters and may exile each other nontoken
/// creature that dies; paying 1 life chooses one of those cards, and Koh has
/// the last chosen card's activated and triggered abilities.
#[test]
fn koh_the_face_stealer_takes_the_abilities_of_the_last_chosen_card() {
    let mut s = five_color_setup(&["Koh, the Face Stealer", "Turtle-Duck", "Gray Ogre"]);
    let duck = s.force_permanent_on_battlefield(1, "Turtle-Duck");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let (duck_card, ogre_card) = (card_of(&s, duck), card_of(&s, ogre));
    let koh_card = cast(&mut s, "Koh, the Face Stealer");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(duck)));
    settle(&mut s);
    assert_eq!(zone_of(&s, duck_card), Some(ZoneType::Exile));
    let koh = permanent_of(&s, koh_card).unwrap();

    let ogre_card = move_card(&mut s, ogre_card, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(
        zone_of(&s, ogre_card),
        Some(ZoneType::Exile),
        "exiled with Koh"
    );

    assert!(!offers_ability(&mut s, koh, 1), "nothing chosen yet");
    activate(&mut s, koh, 0);
    pass_until(&mut s, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().actions.len(), 2, "both exiled cards");
    // Modes follow the exile links: Turtle-Duck first.
    choose_mode(&mut s, 0);
    settle(&mut s);
    s.assert_life(0, 19);
    assert!(offers_ability(&mut s, koh, 1), "Turtle-Duck's ability");
    activate(&mut s, koh, 1);
    settle(&mut s);
    let view = s.game().characteristics(koh);
    assert_eq!(view.power, 4);
    assert!(view.keywords.has(Keyword::Trample));

    activate(&mut s, koh, 0);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 1);
    settle(&mut s);
    assert!(
        !offers_ability(&mut s, koh, 1),
        "the last chosen card has none"
    );
}

/// Koh's chosen card's triggered abilities trigger from Koh: with Fire Lord
/// Azula chosen, Koh firebends 2 as he attacks.
#[test]
fn koh_the_face_stealer_has_the_chosen_cards_triggered_abilities() {
    let mut s = five_color_setup(&["Koh, the Face Stealer", "Fire Lord Azula"]);
    let koh = koh_inherits(&mut s, "Fire Lord Azula");
    clear_summoning_sickness(&mut s, koh);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, koh);
    settle(&mut s);
    assert_eq!(
        s.game().state.players[0]
            .mana_pool
            .class_of(&managym::state::mana::ManaClass::from(
                managym::state::mana::ManaExpiry::EndOfCombat
            ),)[3],
        2,
        "Azula's firebending 2, from Koh"
    );
}

#[test]
fn koh_the_face_stealer_keeps_the_donor_slot_through_a_stack_copy_and_resolution() {
    let mut s = five_color_setup(&[
        "Koh, the Face Stealer",
        "Hei Bai, Spirit of Balance",
        "Firebender Ascension",
        "Gray Ogre",
    ]);
    let donor = find_owned_card(&s, 1, "Hei Bai, Spirit of Balance");
    let donor = s.game().state[donor].definition_id;
    let koh = koh_inherits(&mut s, "Hei Bai, Spirit of Balance");
    let koh_object = card_of(&s, koh);
    let koh_definition = s.game().state[koh_object].definition_id;
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ascension = s.force_permanent_on_battlefield(0, "Firebender Ascension");
    set_counters(&mut s, ascension, CounterKind::Quest, 3);

    attack_until_decision(&mut s, &[koh]);
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    assert!(s.take_action_by_type(ActionType::PayCost));
    let entries = &s.game().state.stack_objects;
    let pair = entries
        .iter()
        .filter_map(|entry| match entry {
            StackObject::TriggeredAbility(t) if t.source_object() == Some(koh_object) => Some(t),
            _ => None,
        })
        .collect::<Vec<_>>();
    let [original, copy] = pair.as_slice() else {
        panic!("expected Koh's inherited ability and a copy");
    };
    assert_ne!(original.id, copy.id);
    assert_eq!(original.ability_key(), copy.ability_key());
    for t in pair {
        assert_eq!(t.source_definition_id, Some(koh_definition));
        assert_eq!(t.controller, PlayerId(0));
        assert_eq!(t.ability_index, 1);
        assert_eq!(t.inherited_from, Some(donor));
    }

    for viewer in [PlayerId(0), PlayerId(1)] {
        let obs = Observation::for_player(s.game(), viewer);
        for (row, frame) in obs
            .stack_objects
            .iter()
            .zip(&obs.continuation)
            .filter(|(_, f)| f.source.definition == Some(koh_definition.0))
        {
            assert!(
                row.description
                    .as_deref()
                    .unwrap()
                    .starts_with("Koh, the Face Stealer — Whenever this attacks"),
                "{:?}",
                row.description
            );
            assert_eq!(frame.ability, Some(1));
            assert_eq!(frame.inherited_from.unwrap().definition, Some(donor.0));
            assert!(frame.program.is_empty(), "single catalog slot is enough");
        }
    }

    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let obs = Observation::for_player(s.game(), PlayerId(0));
    let frame = obs.continuation.iter().find(|f| f.kind == 5).unwrap();
    assert_eq!(frame.ability, Some(1));
    assert_eq!(frame.inherited_from.unwrap().definition, Some(donor.0));
    let ogre = card_of(&s, ogre);
    select_card(&mut s, ogre);
    settle(&mut s);
    assert_eq!(counters(&s, koh), 2);
}

#[test]
fn koh_the_face_stealer_keeps_independent_resolution_counts_for_each_grant() {
    let mut s = five_color_setup(&[
        "Koh, the Face Stealer",
        "South Pole Voyager",
        "Venom Connoisseur",
    ]);
    let koh = koh_inherits(&mut s, "South Pole Voyager");
    let venom = s.force_permanent_on_battlefield(1, "Venom Connoisseur");
    let venom = card_of(&s, venom);
    let ally_trigger = |s: &mut Scenario, count| {
        s.game_mut()
            .create_token("token.ally", PlayerId(0))
            .unwrap();
        s.advance_until(
            |s| !s.game().state.stack_objects.is_empty(),
            "Koh's inherited trigger on the stack".into(),
        );
        let obs = Observation::for_player(s.game(), PlayerId(0));
        assert_eq!(
            obs.stack_objects.first().unwrap().ability_resolutions,
            count
        );
        settle(s);
    };

    let hand_before = s.zone_size(0, ZoneType::Hand);
    ally_trigger(&mut s, 0);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand_before);
    ally_trigger(&mut s, 1);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand_before + 1);

    let venom = move_card(&mut s, venom, ZoneType::Graveyard);
    s.advance_until(
        |s| !s.game().state.stack_objects.is_empty(),
        "Koh's death trigger on the stack".into(),
    );
    let obs = Observation::for_player(s.game(), PlayerId(0));
    let printed = obs.continuation.iter().find(|f| f.kind == 3).unwrap();
    assert_eq!(printed.inherited_from, None, "Koh's own death trigger");
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, venom), Some(ZoneType::Exile));

    activate(&mut s, koh, 0);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 1);
    settle(&mut s);
    ally_trigger(&mut s, 0);
    let allies = s.battlefield_permanents_named(0, "Ally Token");
    assert!(!keywords(&s, allies[0]).has(Keyword::Deathtouch));
    ally_trigger(&mut s, 1);
    assert!(keywords(&s, allies[0]).has(Keyword::Deathtouch));
    assert!(observed(&s, koh).ability_resolutions.is_empty());
    let counts = &s.game().state.turn.ability_resolutions_this_turn;
    assert_eq!(counts.len(), 2);
    assert!(counts
        .iter()
        .all(|(key, count)| matches!(key.set, AbilitySet::Acquired(_)) && count == 2));
}

#[test]
fn koh_the_face_stealer_projects_inherited_damage_from_olivias_attendants() {
    let mut s = five_color_setup(&["Koh, the Face Stealer", "Olivia's Attendants"]);
    let koh = koh_inherits(&mut s, "Olivia's Attendants");
    s.set_player_mana_pool(0, "2R");
    activate(&mut s, koh, 1);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let obs = Observation::for_player(s.game(), PlayerId(1));
    let frame = obs.continuation.iter().find(|f| f.kind == 3).unwrap();
    assert_eq!(frame.trigger_damage, 1);
    assert!(frame.inherited_from.is_some());
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Blood Token").len(), 1);
}

#[test]
fn koh_the_face_stealer_spends_earth_kingdom_generals_allowance_per_grant() {
    let mut s = five_color_setup(&[
        "Koh, the Face Stealer",
        "Earth Kingdom General",
        "Guru Pathik",
        "Gray Ogre",
        "Seismic Sense",
    ]);
    let koh = koh_inherits(&mut s, "Earth Kingdom General");
    s.force_permanent_on_battlefield(0, "Guru Pathik");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let put_counter = |s: &mut Scenario| {
        let before = counters(s, ogre);
        s.set_player_mana_pool(0, "G");
        cast(s, "Seismic Sense");
        assert!(s.choose_target(Target::Permanent(ogre)));
        resolve_top(s);
        assert_eq!(counters(s, ogre), before + 1);
    };
    let general_triggered = |s: &Scenario| {
        matches!(s.game().state.stack_objects.last(),
            Some(StackObject::TriggeredAbility(t)) if t.ability_index == 1 && t.inherited_from.is_some()
        )
    };

    let life = s.life(0);
    put_counter(&mut s);
    assert!(general_triggered(&s));
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert!(s.take_action_by_type(ActionType::PayCost));
    settle(&mut s);
    s.assert_life(0, life + 1);
    assert_eq!(observed(&s, koh).once_each_turn_used, 1);

    put_counter(&mut s);
    // Only Seismic Sense remains. The spent grant no longer triggers (CR 603.2h).
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [StackObject::Spell(_)]
    ));
    settle(&mut s);
    s.assert_life(0, life + 1);

    activate(&mut s, koh, 0);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    settle(&mut s);
    put_counter(&mut s);
    assert!(general_triggered(&s));
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert!(s.take_action_by_type(ActionType::PayCost));
    settle(&mut s);
    s.assert_life(0, life + 1); // Paid one life to re-choose, gained one life.
    let used = &s.game().state.turn.ability_uses_this_turn;
    assert_eq!(used.len(), 2);
    assert!(used
        .keys()
        .all(|key| matches!(key.set, AbilitySet::Acquired(_)) && key.slot.index() == 1));
}

fn assert_koh_stacked_mode(s: &Scenario, mode: usize) {
    for viewer in [PlayerId(0), PlayerId(1)] {
        let obs = Observation::for_player(s.game(), viewer);
        let row = obs.stack_objects.last().expect("Koh's trigger");
        assert_eq!(row.chosen_mode, Some(mode));
        let text = row.description.as_deref().unwrap();
        assert!(text.contains("Koh, the Face Stealer"), "{text}");
        assert!(
            text.contains(&format!("chosen mode {}", mode + 1)),
            "{text}"
        );
        assert_eq!(
            obs.continuation.iter().find(|f| f.kind == 3).unwrap().mode,
            Some(mode)
        );
    }
}

#[test]
fn koh_the_face_stealer_resolves_inherited_modal_triggers() {
    let mut s = five_color_setup(&[
        "Koh, the Face Stealer",
        "Appa, Loyal Sky Bison",
        "Gray Ogre",
    ]);
    let koh = koh_inherits(&mut s, "Appa, Loyal Sky Bison");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    attack_until_decision(&mut s, &[koh]);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    assert!(s.game().state.stack_objects.is_empty());

    let obs = Observation::for_player(s.game(), PlayerId(0));
    let placing = obs
        .continuation
        .iter()
        .find(|frame| frame.kind == 8)
        .unwrap();
    let donor = find_owned_card_off_battlefield(&s, 1, "Appa, Loyal Sky Bison");
    assert_eq!(
        placing.inherited_from.unwrap().definition,
        Some(s.game().state[donor].definition_id.0)
    );
    assert_eq!(placing.ability, Some(1));
    assert!(
        placing.program.is_empty(),
        "unchosen modes remain readable in the donor catalog"
    );

    let mut flying = s.clone();
    choose_mode(&mut flying, 0);
    assert_eq!(flying.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(flying.choose_target(Target::Permanent(ogre)));
    assert_koh_stacked_mode(&flying, 0);
    settle(&mut flying);
    assert!(flying
        .game()
        .characteristics(ogre)
        .keywords
        .has(Keyword::Flying));
    assert_eq!(zone_of(&flying, ogre_card), Some(ZoneType::Battlefield));

    choose_mode(&mut s, 1);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert_eq!(offered_targets(&s), vec![Target::Permanent(ogre)]);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert_koh_stacked_mode(&s, 1);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Exile));
}

#[test]
fn koh_the_face_stealer_chooses_momos_mode_after_leaving() {
    let mut s = five_color_setup(&["Koh, the Face Stealer", "Momo, Playful Pet", "Gray Ogre"]);
    let koh = koh_inherits(&mut s, "Momo, Playful Pet");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let koh_card = card_of(&s, koh);
    move_card(&mut s, koh_card, ZoneType::Hand);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 1);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert_eq!(offered_targets(&s), vec![Target::Permanent(ogre)]);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert_koh_stacked_mode(&s, 1);
    settle(&mut s);
    assert_eq!(counters(&s, ogre), 1);
}

#[test]
fn koh_the_face_stealer_remembers_zukos_chosen_modes_across_turns() {
    let mut s = five_color_setup(&["Koh, the Face Stealer", "Zuko, Conflicted"]);
    let koh = koh_inherits(&mut s, "Zuko, Conflicted");
    let starting_life = s.life(0);
    for (expected, mode) in [(&[0, 1, 2, 3][..], 1), (&[0, 2, 3][..], 0)] {
        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::Upkeep);
        pass_until(&mut s, ActionSpaceKind::Modal);
        assert_eq!(offered_modes(&s), expected);
        choose_mode(&mut s, mode);
        assert_koh_stacked_mode(&s, mode);
        settle(&mut s);
        assert_eq!(counters(&s, koh), 1);
    }
    s.assert_life(0, starting_life - 4);
}

#[test]
fn koh_the_face_stealer_places_fire_nation_engineers_raid_target() {
    let mut s = five_color_setup(&[
        "Koh, the Face Stealer",
        "Fire Nation Engineer",
        "Gray Ogre",
        "War Balloon",
    ]);
    let koh = koh_inherits(&mut s, "Fire Nation Engineer");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let balloon = s.force_permanent_on_battlefield(0, "War Balloon");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let mut quiet = s.clone();
    quiet.advance_to_active_step(0, StepKind::End);
    assert_eq!(quiet.action_space().kind, ActionSpaceKind::Priority);
    assert!(quiet.game().state.stack_objects.is_empty());

    attack_and_settle(&mut s, &[ogre], None);
    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    let targets = offered_targets(&s);
    assert_eq!(targets.len(), 2);
    assert!(targets.contains(&Target::Permanent(ogre)));
    assert!(targets.contains(&Target::Permanent(balloon)));
    assert!(!targets.contains(&Target::Permanent(koh)), "another");
    assert!(!targets.contains(&Target::Permanent(theirs)), "you control");
    assert!(s.choose_target(Target::Permanent(balloon)));
    settle(&mut s);
    assert_eq!(counters(&s, balloon), 1);
    assert_eq!(counters(&s, ogre), 0);
}

#[test]
fn koh_the_face_stealer_keeps_wardens_intervening_if_with_its_modes() {
    let mut s = five_color_setup(&["Koh, the Face Stealer", "Wardens of the Cycle", "Gray Ogre"]);
    koh_inherits(&mut s, "Wardens of the Cycle");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let mut quiet = s.clone();
    quiet.advance_to_active_step(0, StepKind::End);
    assert_eq!(quiet.action_space().kind, ActionSpaceKind::Priority);
    assert!(quiet.game().state.stack_objects.is_empty());

    let ogre_card = card_of(&s, ogre);
    move_card(&mut s, ogre_card, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 1);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    assert_koh_stacked_mode(&s, 0);
    let obs = Observation::for_player(s.game(), PlayerId(0));
    let text = obs.stack_objects[0].description.as_deref().unwrap();
    assert!(text.contains("if a creature died this turn"), "{text}");

    // Morbid cannot stop holding during a real turn. Clear the fixture's
    // death history on one fork to exercise the inherited resolution check.
    let mut condition_fails = s.clone();
    for seat in &mut condition_fails.game_mut().state.turn.history {
        seat.creatures_died = 0;
    }
    let life = s.life(0);
    settle(&mut s);
    settle(&mut condition_fails);
    s.assert_life(0, life + 2);
    condition_fails.assert_life(0, life);
}

// ---------------------------------------------------------------------------
// T6: faces against copies, the stack and repeated transforms.

/// A token copy stays a token with its exceptions on either face (CR 707.8a):
/// transforming it keeps both, and it ceases to exist when it dies.
#[test]
fn a_token_copy_of_a_double_faced_creature_keeps_being_a_token_on_either_face() {
    let mut s = five_color_setup(&["Ember Island Production", "Aang, Swift Savior"]);
    let aang = s.force_permanent_on_battlefield(0, "Aang, Swift Savior");
    cast(&mut s, "Ember Island Production");
    choose_mode(&mut s, 0);
    assert!(s.choose_target(Target::Permanent(aang)));
    settle(&mut s);
    let copies = s.battlefield_permanents_named(0, "Aang, Swift Savior");
    let token = *copies.iter().find(|id| **id != aang).expect("a copy");
    let token_card = card_of(&s, token);
    s.set_player_mana_pool(0, "8");
    activate(&mut s, token, 0);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    let object = &s.game().state[token_card];
    assert_eq!(object.name, "Aang and La, Ocean's Fury");
    assert!(
        object.kind() == ObjectKind::Token,
        "the back face of a token is a token"
    );
    assert!(object.has_subtype("Hero"), "exceptions apply to each face");
    assert!(!object.supertypes.iter().any(|t| t == "Legendary"));
    assert_eq!(s.game().characteristics(token).power, 4);

    let token_card = move_card(&mut s, token_card, ZoneType::Graveyard);
    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(
        s.game().state.objects.provenance(token_card).unwrap().2,
        ObjectKind::Token
    );
    assert_eq!(zone_of(&s, token_card), None, "a token ceases to exist");
}

/// Two creatures leaving make two delayed triggers; only the first transforms
/// Aang (CR 701.27f), so he doesn't flip back.
#[test]
fn aang_at_the_crossroads_transforms_once_for_two_delayed_triggers() {
    let mut s = five_color_setup(&["Aang, at the Crossroads", "Gray Ogre"]);
    let aang = s.force_permanent_on_battlefield(0, "Aang, at the Crossroads");
    let aang_card = card_of(&s, aang);
    for _ in 0..2 {
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let ogre_card = card_of(&s, ogre);
        move_card(&mut s, ogre_card, ZoneType::Graveyard);
    }
    s.game_mut().scenario_refresh_priority().unwrap();
    resolve_everything(&mut s);
    assert_eq!(s.game().state.delayed_triggers.len(), 2);
    s.advance_to_active_step(1, StepKind::Upkeep);
    resolve_everything(&mut s);
    assert_eq!(s.game().state[aang_card].name, "Aang, Destined Savior");
}

/// An ability on the stack keeps the face it came from: Aang's enter trigger
/// still airbends after he transforms in response, and a second waterbend
/// activation already on the stack doesn't flip him back.
#[test]
fn abilities_on_the_stack_keep_the_face_they_came_from() {
    let mut s = five_color_setup(&["Aang, Swift Savior", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    let aang_card = cast(&mut s, "Aang, Swift Savior");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(ogre)));
    let aang = permanent_of(&s, aang_card).unwrap();
    s.set_player_mana_pool(0, "16");
    for _ in 0..2 {
        activate(&mut s, aang, 0);
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    }
    settle(&mut s);
    assert_eq!(
        current_object(&s, aang_card).name,
        "Aang and La, Ocean's Fury"
    );
    assert_eq!(
        zone_of(&s, ogre_card),
        Some(ZoneType::Exile),
        "the front's trigger"
    );
}

/// A copy of a permanent spell resolves into a token (CR 707.10f).
#[test]
fn fire_lord_azula_copies_a_permanent_spell_into_a_token() {
    let mut s = five_color_setup(&[
        "Fire Lord Azula",
        "Invasion Reinforcements",
        "Doubling Season",
    ]);
    s.force_permanent_on_battlefield(0, "Doubling Season");
    let azula = s.force_permanent_on_battlefield(0, "Fire Lord Azula");
    clear_summoning_sickness(&mut s, azula);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, azula);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.set_player_mana_pool(0, "1W");
    cast(&mut s, "Invasion Reinforcements");
    spend_colorless(&mut s);
    resolve_top(&mut s); // Azula's trigger puts the copy above the original.
    let pending = s.game().state.stack_objects.clone();
    assert_eq!(pending.len(), 2);
    let before = witness(s.game());
    let mut fork = s.clone();
    for branch in [&mut fork, &mut s] {
        assert_eq!(witness(branch.game()), before);
        resolve_top(branch);
        let copies = branch.battlefield_permanents_named(0, "Invasion Reinforcements");
        assert_eq!(copies.len(), 1);
        let id = copies[0];
        assert_eq!(
            branch.game().state[card_of(branch, id)].kind(),
            ObjectKind::Token
        );
        let face = branch.game().characteristics(id);
        assert_eq!(face.pt(), (1, 1));
        assert!(face.keywords.has(Keyword::Flash));
        assert_eq!(face.creature_types.listed(), ["Ally", "Human", "Warrior"]);
        assert_eq!(branch.game().state.stack_objects[0], pending[0]);
        assert!(matches!(
            &branch.game().state.stack_objects[..],
            [StackObject::Spell(_), StackObject::TriggeredAbility(_)]
        ));
    }
    assert_eq!(witness(s.game()), witness(fork.game()));
    resolve_everything(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Invasion Reinforcements")
            .len(),
        2
    );
    assert_eq!(s.battlefield_permanents_named(0, "Ally Token").len(), 4);
}

/// Earthbend 0 with an empty hand: the 0/0 land dies and still returns
/// tapped (CR 701.66a).
#[test]
fn the_legend_of_kyoshi_earthbend_zero_still_returns_the_land() {
    let mut s = five_color_setup(&["The Legend of Kyoshi"]);
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    let forest_card = card_of(&s, forest);
    enter_saga(&mut s, "The Legend of Kyoshi");
    next_main_phase(&mut s);
    clear_hand(&mut s, 0);
    assert!(s.choose_target(Target::Permanent(forest)));
    resolve_everything(&mut s);
    let returned = permanent_of(&s, forest_card).expect("returned");
    assert_ne!(returned, forest);
    assert!(tapped(&s, returned));
}

/// "X target creature cards" means exactly X: X can't exceed the cards there
/// are, and no fewer than X may be chosen.
#[test]
fn foggy_swamp_visions_targets_exactly_x() {
    let mut s = five_color_unfunded_setup(&["Foggy Swamp Visions", "Gray Ogre"]);
    let first = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "BBB9");
    cast(&mut s, "Foggy Swamp Visions");
    let offered: Vec<usize> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::ChooseMode { mode, .. } => Some(*mode),
            _ => None,
        })
        .collect();
    assert_eq!(offered, vec![0, 1, 2], "at most the two cards there are");
    choose_mode(&mut s, 2);
    let object = now(&s, first);
    assert!(s.choose_target(Target::GraveyardCard(object)));
    assert!(
        !has_action(&s, |a| matches!(a, Action::Decline { .. })),
        "one target is not X = 2"
    );
}

/// Reach Sozin's untargeted combat-hit trigger's resolution, with eight
/// untapped lands available for X. Graveyard fixtures are planted afterward.
fn sozin_payment_setup() -> Scenario {
    let mut s = five_color_setup(&["The Rise of Sozin", "Gray Ogre", "Wind Drake", "Craw Wurm"]);
    let sozin = transformed_saga(&mut s, "The Rise of Sozin");
    clear_summoning_sickness(&mut s, sozin);
    force_lands(&mut s, 0, "Forest", 4);
    force_lands(&mut s, 0, "Island", 4);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, sozin);
    s.advance_until(
        |sc| sc.action_space().kind == ActionSpaceKind::Modal,
        "Sozin offers optional X".into(),
    );
    let [StackObject::TriggeredAbility(trigger)] = s.game().state.stack_objects.as_slice() else {
        panic!("Sozin's original trigger stays on the stack during the choice")
    };
    assert_eq!(trigger.source_ref(), Some(permanent(&s, sozin).object));
    assert!(s
        .game()
        .state
        .suspended_decision
        .as_ref()
        .unwrap()
        .frame
        .targets
        .is_empty());
    s
}

#[test]
fn fire_lord_sozin_payment_precedes_targets_and_caps_their_total() {
    for reverse in [false, true] {
        let mut s = sozin_payment_setup();
        let a = plant_in_graveyard(&mut s, 1, "Gray Ogre");
        let b = plant_in_graveyard(&mut s, 1, "Wind Drake");
        let expensive = plant_in_graveyard(&mut s, 1, "Craw Wurm");
        let mine = plant_in_graveyard(&mut s, 0, "Gray Ogre");
        let land = plant_in_graveyard(&mut s, 1, "Forest");
        let target = |s: &Scenario, object| Target::GraveyardCard(now(s, object));
        choose_mode(&mut s, 6);
        assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
        assert!(offered_targets(&s).contains(&target(&s, expensive)));
        assert!(!offered_targets(&s).contains(&target(&s, mine)));
        assert!(!offered_targets(&s).contains(&target(&s, land)));
        let (first, second) = if reverse { (b, a) } else { (a, b) };
        assert!(s.choose_target(target(&s, first)));
        assert!(
            !offered_targets(&s).contains(&target(&s, expensive)),
            "3+6 exceeds paid 6"
        );
        assert!(
            !offered_targets(&s).contains(&target(&s, first)),
            "distinct targets"
        );
        assert!(s.choose_target(target(&s, second)));
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        assert_eq!(
            s.game().state.stack_objects.len(),
            1,
            "separate reflexive trigger"
        );
        let observation = Observation::for_player(s.game(), PlayerId(0));
        assert_eq!(observation.continuation[0].x, 6, "paid X stays observable");
        // A target leaves during the response window. Only the remaining
        // legal target returns; payment is not refunded or recomputed.
        let first = move_card(&mut s, first, ZoneType::Exile);
        let view = Observation::for_player(s.game(), PlayerId(0));
        assert_eq!(view.stack_objects[0].targets.len(), 1);
        settle(&mut s);
        assert_eq!(zone_of(&s, first), Some(ZoneType::Exile));
        assert_eq!(zone_of(&s, second), Some(ZoneType::Battlefield));
        assert_eq!(zone_of(&s, expensive), Some(ZoneType::Graveyard));
    }
}

#[test]
fn fire_lord_sozin_declining_and_zero_payment_are_distinct() {
    let mut s = sozin_payment_setup();
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert!(
        s.game().state.stack_objects.is_empty(),
        "declining creates no reflexive trigger"
    );
    let mut s = sozin_payment_setup();
    let nonzero = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    choose_mode(&mut s, 0);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "paying zero still triggers, with zero targets"
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, nonzero), Some(ZoneType::Graveyard));
}

/// Name a card through the ordinary group prompts, then the leaf prompt. Each
/// prompt fits the fresh policy input; groups span sorted names.
fn sozin_name(s: &mut Scenario, name: &str) {
    loop {
        let observation = Observation::for_player(s.game(), PlayerId(0));
        managym::agent::observation_rows::InputRows::read(&observation, &Default::default())
            .expect("every naming prompt fits the fresh policy input");
        let descriptions = observation
            .action_space
            .actions
            .iter()
            .map(|a| a.description.clone().unwrap_or_default());
        if let Some(index) = descriptions
            .clone()
            .position(|description| description == format!("Name {name}"))
        {
            s.step_action(index);
            return;
        }
        let group = descriptions
            .clone()
            .position(|description| {
                description
                    .strip_prefix("Names ")
                    .and_then(|span| span.split_once(" through "))
                    .is_some_and(|(first, last)| first <= name && name <= last)
            })
            .expect("unrestricted card name");
        s.step_action(group);
    }
}

#[test]
fn the_rise_of_sozin_search_chooses_zero_through_four_across_zones_privately() {
    for count in 0..=4 {
        let mut s = five_color_setup(&["The Rise of Sozin", "Craw Wurm"]);
        enter_saga(&mut s, "The Rise of Sozin");
        next_main_phase(&mut s);
        target_opponent(&mut s);
        pass_until(&mut s, ActionSpaceKind::Modal);
        let battlefield = s.force_permanent_on_battlefield(1, "Forest");
        let field_card = card_of(&s, battlefield);
        let grave = plant_in_graveyard(&mut s, 1, "Forest");
        let hand = move_from_library(&mut s, 1, "Forest", ZoneType::Hand);
        let other = move_from_library(&mut s, 1, "Craw Wurm", ZoneType::Hand);
        let remaining: Vec<_> = library(&s, 1)
            .iter()
            .copied()
            .filter(|c| s.game().state[*c].name == "Forest")
            .collect();
        let choices = [remaining[0], grave, hand, remaining[1]];
        sozin_name(&mut s, "Forest");
        s.game()
            .semantic_observation(PlayerId(0))
            .expect("search permission admits a viewer-safe semantic observation");
        let nonacting = Observation::for_player(s.game(), PlayerId(1));
        assert!(
            !nonacting
                .agent_cards
                .iter()
                .any(|c| c.zone == ZoneType::Library),
            "search does not reveal the owner's library to its owner"
        );
        let seen = Observation::for_player(s.game(), PlayerId(0));
        assert!(
            seen.opponent_cards
                .iter()
                .any(|c| c.id == s.game().state[other].id.0 as i32),
            "searcher sees searched hand, even nonmatches"
        );
        let offered = offered_cards(&s);
        assert!(!offered.contains(&other));
        assert!(!offered.contains(&field_card));
        assert!(offered.len() > 4 && choices.iter().all(|card| offered.contains(card)));
        let mut fork = s.game().clone();
        fork.determinize(PlayerId(0), 19).unwrap();
        assert_eq!(
            fork.state.zones.zone_of(hand),
            Some(ZoneType::Hand),
            "visible searched hand stays fixed in search"
        );
        let constraints =
            managym::possible_worlds::HiddenHandConstraints::for_viewer(s.game(), PlayerId(0));
        let materialized = constraints
            .materialize_hand(s.game(), &constraints.known_hand, 21)
            .expect("visible searched cards remain exact in possible worlds");
        assert_eq!(
            materialized
                .state
                .zones
                .zone_objects(ZoneType::Library, PlayerId(1))
                .to_vec(),
            library(&s, 1)
        );
        for &object in choices.iter().take(count) {
            select_card(&mut s, object);
        }
        if count < 4 {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        } else {
            assert_eq!(
                s.action_space().kind,
                ActionSpaceKind::Priority,
                "no fifth pick"
            );
        }
        settle(&mut s);
        for (index, &object) in choices.iter().enumerate() {
            assert_eq!(zone_of(&s, object) == Some(ZoneType::Exile), index < count);
        }
        assert_eq!(zone_of(&s, field_card), Some(ZoneType::Battlefield));
        let after = Observation::for_player(s.game(), PlayerId(0));
        assert_eq!(
            after
                .opponent
                .known_hand
                .get(&s.game().state[other].definition_id.0),
            Some(&1),
            "inspected hand knowledge survives the search"
        );
        assert!(
            !after
                .opponent_cards
                .iter()
                .any(|c| c.id == s.game().state[other].id.0 as i32),
            "search visibility ends with resolution"
        );
    }
}

#[test]
fn the_rise_of_sozin_may_name_a_back_face_with_no_matches() {
    let mut s = five_color_setup(&["The Rise of Sozin"]);
    enter_saga(&mut s, "The Rise of Sozin");
    next_main_phase(&mut s);
    target_opponent(&mut s);
    pass_until(&mut s, ActionSpaceKind::Modal);
    sozin_name(&mut s, "Fire Lord Sozin");
    assert!(offered_cards(&s).is_empty());
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert!(s.game().state.suspended_decision.is_none());
}

#[test]
fn the_rise_of_sozin_can_name_a_card_never_seen_this_game() {
    let mut s = Scenario::new(
        deck(&[("The Rise of Sozin", 4), ("Swamp", 36)]),
        deck(&[("Gray Ogre", 4), ("Mountain", 36)]),
        161,
    );
    s.advance_to_active_step(0, StepKind::Main);
    enter_saga(&mut s, "The Rise of Sozin");
    next_main_phase(&mut s);
    target_opponent(&mut s);
    pass_until(&mut s, ActionSpaceKind::Modal);
    let hidden = library_card(&s, 1, "Gray Ogre");
    let before = Observation::for_player(s.game(), PlayerId(0));
    assert!(before
        .opponent_cards
        .iter()
        .all(|card| card.name != "Gray Ogre"));
    sozin_name(&mut s, "Gray Ogre");
    assert!(offered_cards(&s).contains(&hidden));
    select_card(&mut s, hidden);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, hidden), Some(ZoneType::Exile));
}

#[test]
fn the_rise_of_sozin_may_name_a_prepare_inset_but_not_exile_its_base_card() {
    let mut s = five_color_setup(&["The Rise of Sozin", "Diviner of Victory"]);
    let diviner = force_new_card_in_hand(&mut s, 1, "Diviner of Victory");
    enter_saga(&mut s, "The Rise of Sozin");
    next_main_phase(&mut s);
    target_opponent(&mut s);
    pass_until(&mut s, ActionSpaceKind::Modal);

    let mut base_name = s.clone();
    sozin_name(&mut base_name, "Diviner of Victory");
    assert!(offered_cards(&base_name).contains(&diviner));

    sozin_name(&mut s, "Unwind History");
    assert!(offered_cards(&s).is_empty());
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert!(s.game().state.suspended_decision.is_none());
    assert_eq!(zone_of(&s, diviner), Some(ZoneType::Hand));
}

#[test]
fn aang_swift_savior_does_not_transform_again_after_an_intervening_round_trip() {
    let mut s = five_color_setup(&["Aang, Swift Savior"]);
    let aang = s.force_permanent_on_battlefield(0, "Aang, Swift Savior");
    let object = card_of(&s, aang);
    s.set_player_mana_pool(0, "8");
    activate(&mut s, aang, 0);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    s.game_mut()
        .transform_permanent(aang, TransformCause::Instruction);
    s.game_mut()
        .transform_permanent(aang, TransformCause::Instruction);
    assert_eq!(s.game().state[object].name, "Aang, Swift Savior");
    settle(&mut s);
    assert_eq!(
        s.game().state[object].name,
        "Aang, Swift Savior",
        "same face does not mean unchanged since activation"
    );
    assert_eq!(
        Observation::for_player(s.game(), PlayerId(0))
            .agent_permanents
            .iter()
            .find(|p| p.id == permanent(&s, aang).id.0 as i32)
            .unwrap()
            .transforms,
        2
    );
}

fn koh_inherits(s: &mut Scenario, name: &str) -> PermanentId {
    let victim = s.force_permanent_on_battlefield(1, name);
    let object = cast(s, "Koh, the Face Stealer");
    spend_colorless(s);
    resolve_top(s);
    assert!(s.choose_target(Target::Permanent(victim)));
    settle(s);
    let koh = permanent_of(s, object).unwrap();
    activate(s, koh, 0);
    pass_until(s, ActionSpaceKind::Modal);
    choose_mode(s, 0);
    settle(s);
    koh
}

#[test]
fn koh_inherited_activation_survives_departure() {
    let mut s = five_color_setup(&["Koh, the Face Stealer", "Spectral Sailor"]);
    let koh = koh_inherits(&mut s, "Spectral Sailor");
    s.set_player_mana_pool(0, "3U");
    activate(&mut s, koh, 1);
    let object = card_of(&s, koh);
    let hand = s.zone_size(0, ZoneType::Hand);
    move_card(&mut s, object, ZoneType::Exile);
    settle(&mut s);
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        hand + 1,
        "the inherited ability exists independently of Koh"
    );
}

#[test]
fn koh_inherited_death_trigger_uses_last_known_abilities() {
    let mut s = five_color_setup(&["Koh, the Face Stealer", "Eyetwitch"]);
    let koh = koh_inherits(&mut s, "Eyetwitch");
    let object = card_of(&s, koh);
    move_card(&mut s, object, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::Learn);
    assert_eq!(
        s.action_space().kind,
        ActionSpaceKind::Learn,
        "Koh had Eyetwitch's death trigger immediately before dying"
    );
}

#[test]
fn koh_departed_once_each_turn_trigger_stays_in_program_vocabulary() {
    use managym::state::ability::Ability;

    let mut s = five_color_setup(&["Koh, the Face Stealer", "Suki, Courageous Rescuer"]);
    let koh = koh_inherits(&mut s, "Suki, Courageous Rescuer");
    let object = card_of(&s, koh);
    // Make the same resolving frame read Koh's LKI after he leaves.
    s.game_mut().state[object]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            effects: vec![
                Effect::exile(ObjectSelector::This),
                Effect::may_discard(1, Vec::new()),
            ],
            ..Default::default()
        });
    move_to_hand(&mut s, "Plains");
    activate(&mut s, koh, 1);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Exile));
    let lki = s.game().object_lki(object).expect("departed Koh");
    assert!(lki.granted_abilities.iter().any(|trigger| {
        let Ability::Triggered { condition, .. } = &trigger.ability;
        trigger.acquired.is_some() && condition.once_each_turn()
    }));

    let observation = Observation::for_player(s.game(), PlayerId(0));
    let marker = (
        TokenKind::Text as u16,
        name_value("last known characteristics"),
    );
    let program = &observation
        .continuation
        .iter()
        .find(|frame| frame.effect_execution.contains(&marker))
        .expect("suspended frame retains Koh's last known characteristics")
        .effect_execution;
    assert!(program.contains(&(
        TokenKind::Variant as u16,
        name_value("TriggerCondition::OnceEachTurn"),
    )));
    // Grant identity belongs to the rules state, not the program vocabulary.
    for forbidden in [
        (1, 0x15d1e4cc), // /PublicId
        (1, 0x1a65bcdc), // /PermanentId
        (1, 0x1e2e1716), // PermanentId
        (1, 0x7069dc33), // PublicId
        (2, 0x169280b1), // timestamp
        (2, 0x274966b7), // grantor
        (2, 0x463aa4fe), // static_slot
        (2, 0x4d7d0f4e), // ability_index
    ] {
        assert!(!program.contains(&forbidden), "leaked {forbidden:?}");
    }
    let missing = missing_program_tokens(program);
    assert!(missing.is_empty(), "unregistered LKI tokens: {missing:?}");
}

/// CR 607.5: Koh inheriting Boiling Rock Rioter acquires both linked abilities
/// through one effect, so cards exiled by the inherited activated ability are
/// castable via the inherited attack trigger, hidden from Koh's printed choice,
/// and unreachable after Koh re-chooses Boiling Rock Rioter (a new grant).
#[test]
fn koh_inherits_boiling_rock_rioter_linked_exile_pair_under_cr_607_5() {
    let mut s = five_color_setup(&[
        "Koh, the Face Stealer",
        "Boiling Rock Rioter",
        "Ty Lee, Chi Blocker",
    ]);
    let koh = koh_inherits(&mut s, "Boiling Rock Rioter");
    let ally = s
        .game_mut()
        .create_token("token.ally", PlayerId(0))
        .unwrap();
    let ty_lee_first = plant_in_graveyard(&mut s, 0, "Ty Lee, Chi Blocker");
    let ty_lee_second = plant_in_graveyard(&mut s, 0, "Ty Lee, Chi Blocker");

    let exile_with_inherited_rioter = |s: &mut Scenario, target_card: ObjectId| {
        s.game_mut().state.permanents[ally].as_mut().unwrap().tapped = false;
        let target = now(s, target_card);
        activate(s, koh, 1);
        assert!(s.choose_target(Target::GraveyardCard(target)));
        assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
        let payer_card = card_of(s, ally);
        select_card(s, payer_card);
        settle(s);
        assert_eq!(zone_of(s, target_card), Some(ZoneType::Exile));
    };

    // Exile the first Ty Lee through Koh's inherited Rioter ability.
    exile_with_inherited_rioter(&mut s, ty_lee_first);

    // Attack with Koh: the inherited attack trigger pairs with the inherited
    // exile and offers casting Ty Lee.
    clear_summoning_sickness(&mut s, koh);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, koh);
    s.set_player_mana_pool(0, "2U");
    s.advance_until(
        |s| {
            s.action_space().kind == ActionSpaceKind::LookAndSelect
                && offered_cards(s).contains(&now(s, ty_lee_first))
        },
        "inherited Rioter attack trigger offers casting Ty Lee".into(),
    );
    let ty_lee_exiled = now(&s, ty_lee_first);
    assert_eq!(offered_cards(&s), vec![ty_lee_exiled]);
    select_card(&mut s, ty_lee_exiled);
    settle(&mut s);
    assert_eq!(
        zone_of(&s, ty_lee_first),
        Some(ZoneType::Battlefield),
        "CR 607.5: inherited linked attack trigger casts Ally exiled by inherited activated ability"
    );

    // Back in main phase: exile a second Ty Lee via the inherited Rioter ability.
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    exile_with_inherited_rioter(&mut s, ty_lee_second);

    // Koh's printed "choose a creature card exiled with Koh" ability lists ONLY
    // Boiling Rock Rioter, NOT Ty Lee exiled by the inherited ability.
    activate(&mut s, koh, 0);
    pass_until(&mut s, ActionSpaceKind::Modal);
    assert_eq!(
        s.action_space().actions.len(),
        1,
        "CR 607.5: Koh's printed linked choice must not see cards exiled by an inherited ability"
    );
    // Re-choosing Boiling Rock Rioter creates a new acquiring effect (new grant key).
    choose_mode(&mut s, 0);
    settle(&mut s);

    // On the next attack, the re-acquired Rioter trigger cannot reach the prior
    // grant's exiled Ty Lee.
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.game_mut().state.permanents[koh].as_mut().unwrap().tapped = false;
    s.set_player_mana_pool(0, "2U");
    attack_with(&mut s, koh);
    settle(&mut s);
    assert_eq!(
        zone_of(&s, ty_lee_second),
        Some(ZoneType::Exile),
        "CR 607.5: re-choosing creates a new acquiring effect that cannot cast old grant's exiles"
    );
}

#[test]
fn foggy_swamp_visions_waits_for_its_controllers_next_end_step() {
    let mut s = five_color_setup(&["Foggy Swamp Visions", "Gray Ogre"]);
    let grave = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    cast(&mut s, "Foggy Swamp Visions");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::GraveyardCard(now(&s, grave))));
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    let token = s.battlefield_permanents_named(0, "Gray Ogre")[0];
    // Controlled turn clock: the next end step belongs to the opponent.
    // The created delayed instruction must retain the caster's own-turn condition.
    s.game_mut().state.turn.active_player = PlayerId(1);
    s.advance_to_active_step(1, StepKind::End);
    settle(&mut s);
    assert!(s.game().state.permanents[token].is_some());
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert!(s.game().state.permanents[token].is_none());
}

#[test]
fn suki_hybrid_cost_accepts_any_green_white_combination() {
    let name = "Suki, Kyoshi Warrior";
    let mut root = five_color_unfunded_setup(&[name]);
    let suki = force_new_card_in_hand(&mut root, 0, name);
    let printed = &root.game().state[suki];
    assert_eq!(printed.mana_cost.as_ref().unwrap().mana_value, 4);
    assert_eq!(printed.colors(), [Color::Green, Color::White].into());

    for pool in ["3G", "3W", "4"] {
        let mut s = root.clone();
        s.set_player_mana_pool(0, pool);
        assert!(!castable(&mut s, suki), "unexpected cast with {pool}");
    }

    for pool in ["2GG", "2WW", "2GW"] {
        let mut s = root.clone();
        s.set_player_mana_pool(0, pool);
        cast_card(&mut s, suki);
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority, "{pool}");
        assert_eq!(top_spell(&s).spent.amounts(), Mana::parse(pool).mana);
        assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    }

    // CR 601.2h: only a real choice about what to spend needs an offer.
    for (halves, spent, left) in [
        (["G", "G"], "2GG", "WW"),
        (["G", "W"], "2GW", "GW"),
        (["W", "W"], "2WW", "GG"),
    ] {
        let mut s = root.clone();
        s.set_player_mana_pool(0, "2GGWW");
        cast_card(&mut s, suki);
        for color in halves {
            spend_named(&mut s, |label| {
                label.starts_with(&format!("Spend {{{color}}}"))
            });
        }
        spend_colorless(&mut s);
        assert_eq!(top_spell(&s).spent.amounts(), Mana::parse(spent).mana);
        assert_eq!(s.game().state.players[0].mana_pool, Mana::parse(left));
    }
}

#[test]
fn suki_cda_power_applies_in_hand_library_graveyard_exile_stack_and_outside() {
    let mut s = five_color_unfunded_setup(&["Suki, Kyoshi Warrior", "Gray Ogre"]);
    let suki = library_card(&s, 0, "Suki, Kyoshi Warrior");
    assert_eq!(s.game().object_pt(suki).0, 0);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    for zone in [
        ZoneType::Library,
        ZoneType::Hand,
        ZoneType::Graveyard,
        ZoneType::Exile,
    ] {
        s.game_mut().state.place_object(suki, PlayerId(0), zone);
        assert_eq!(s.game().object_pt(suki).0, 2, "{zone:?}");
        if zone != ZoneType::Library {
            let obs = Observation::for_player(s.game(), PlayerId(0));
            let row = obs
                .agent_cards
                .iter()
                .find(|c| c.id == s.game().state[suki].id.0 as i32)
                .unwrap();
            assert_eq!(row.power, 2, "{zone:?}");
        }
    }
    s.game_mut()
        .state
        .place_object(suki, PlayerId(0), ZoneType::Hand);
    s.set_player_mana_pool(0, "2GG");
    cast_card(&mut s, suki);
    let suki = now(&s, suki);
    assert_eq!(s.game().object_pt(suki).0, 2);
    // A control-changing effect changes the spell's "you", not its owner.
    if let managym::state::stack_object::StackObject::Spell(spell) =
        s.game_mut().state.stack_objects.last_mut().unwrap()
    {
        spell.controller = PlayerId(1);
    } else {
        panic!("Suki spell expected");
    }
    let suki = now(&s, suki);
    assert_eq!(s.game().object_pt(suki).0, 1);

    let outside = Scenario::with_sideboards(
        deck(&[("Plains", 40)]),
        deck(&[("Plains", 40)]),
        deck(&[("Suki, Kyoshi Warrior", 1)]),
        deck(&[]),
        239,
    );
    let card = outside.game().state.players[0].sideboard[0];
    assert_eq!(
        outside
            .game()
            .object_pt(outside.game().state.object_of(card))
            .0,
        0
    );
}

#[test]
fn water_tribe_rallier_filters_library_using_sukis_current_cda_power() {
    for creatures in [3, 4] {
        let mut s = five_color_setup(&["Water Tribe Rallier", "Suki, Kyoshi Warrior", "Gray Ogre"]);
        let rallier = s.force_permanent_on_battlefield(0, "Water Tribe Rallier");
        for _ in 1..creatures {
            s.force_permanent_on_battlefield(0, "Gray Ogre");
        }
        let top = pin_top(
            &mut s,
            &["Suki, Kyoshi Warrior", "Forest", "Island", "Mountain"],
        );
        s.set_player_mana_pool(0, "5");
        activate(&mut s, rallier, 0);
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        if creatures > 3 {
            // Suki's power is 4, so no looked-at card qualifies and the
            // whole look goes to the bottom without a choice.
            settle(&mut s);
            assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Library));
            assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
            continue;
        }
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        let obs = Observation::for_player(s.game(), PlayerId(0));
        assert_eq!(
            obs.agent_cards
                .iter()
                .find(|c| c.id == s.game().state[top[0]].id.0 as i32)
                .unwrap()
                .power,
            creatures
        );
        assert!(offered_cards(&s).contains(&top[0]));
        assert_choice_contract(&s);
        select_card(&mut s, top[0]);
        assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Hand));
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    }
}

#[test]
fn cat_gator_any_target_removes_loyalty_or_defense_and_gains_life() {
    use managym::state::card::{CardType, CardTypes};
    for (card_type, counter) in [
        (CardType::Planeswalker, CounterKind::Loyalty),
        (CardType::Battle, CounterKind::Defense),
    ] {
        let mut s = five_color_setup(&["Cat-Gator", "Wall of Stone"]);
        let victim = s.force_permanent_on_battlefield(1, "Wall of Stone");
        let object = card_of(&s, victim);
        s.game_mut().state[object].types = CardTypes::new([card_type]);
        set_counters(&mut s, victim, counter, 5);
        force_lands(&mut s, 0, "Swamp", 2);
        cast(&mut s, "Cat-Gator");
        spend_colorless(&mut s);
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(victim)));
        settle(&mut s);
        assert_eq!(counters_of(&s, victim, counter), 3);
        assert_eq!(
            s.game().state.permanents[victim].as_ref().unwrap().damage,
            0
        );
        assert_eq!(s.life(0), 22);
    }
}

#[test]
fn suki_loses_its_cda_with_its_abilities_and_recovers_it_after_returning_to_hand() {
    let mut s = five_color_setup(&["Suki, Kyoshi Warrior", "Gray Ogre", "Boomerang Basics"]);
    let suki = s.force_permanent_on_battlefield(0, "Suki, Kyoshi Warrior");
    let object = card_of(&s, suki);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert_eq!(s.game().object_pt(object).0, 2);
    until_end_of_turn(&mut s, suki, Modification::LoseAllAbilities);
    assert_eq!(s.game().object_pt(object).0, 0);
    cast(&mut s, "Boomerang Basics");
    assert!(s.choose_target(Target::Permanent(suki)));
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Hand));
    assert_eq!(s.game().object_pt(now(&s, object)).0, 1);
}

fn bloodbending_setup(caster: usize, paid: bool) -> Scenario {
    let mut s = five_color_setup(&[
        "Secret of Bloodbending",
        "Gray Ogre",
        "Craw Wurm",
        "Accumulate Wisdom",
        "Lightning Strike",
        "Pop Quiz",
        "Sozin's Comet",
    ]);
    cast_bloodbending(&mut s, caster, paid);
    s
}

fn cast_bloodbending(s: &mut Scenario, caster: usize, paid: bool) {
    s.advance_to_active_step(caster, StepKind::Main);
    s.set_player_mana_pool(caster, "10UUUU");
    let object = force_new_card_in_hand(s, caster, "Secret of Bloodbending");
    cast_card(s, object);
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    choose(s, |a| {
        if paid {
            matches!(a, Action::PayCost { .. })
        } else {
            matches!(a, Action::Decline { .. })
        }
    });
    assert!(s.choose_target(Target::Player(PlayerId(1 - caster))));
    if paid {
        assert_eq!(s.action_space().kind, ActionSpaceKind::Waterbend);
        choose(s, |a| matches!(a, Action::PayCost { .. }));
    }
    settle(s);
    assert_eq!(zone_of(s, object), Some(ZoneType::Exile));
    assert_eq!(s.game().state.turn.player_controls.len(), 1);
    assert!(!s.game().state.turn.player_controls[0].active);
}

#[test]
fn cr_724_4_turn_controller_inspects_hand_and_face_down_permanent() {
    let mut s = bloodbending_setup(0, true);
    let card = force_new_card_in_hand(&mut s, 1, "Lightning Strike");
    let hidden = library_card(&s, 1, "Gray Ogre");
    let face = s.game().state[hidden].definition_id.0 as i32;
    let manifested = s.game_mut().manifest(hidden, PlayerId(1));
    let id = s.game().lookup_current_permanent(manifested).unwrap();
    let id = permanent(&s, id).id.0 as i32;
    let check_visibility = |s: &Scenario, can_see| {
        let observation = Observation::for_player(s.game(), PlayerId(0));
        let row = observation
            .opponent_permanents
            .iter()
            .find(|p| p.id == id)
            .unwrap();
        assert!(row.face_down);
        assert_eq!(row.registry_key, if can_see { face } else { -1 });
        assert_eq!(
            observation
                .opponent_cards
                .iter()
                .any(|c| c.zone == ZoneType::Hand && c.name == "Lightning Strike"),
            can_see
        );
        assert_eq!(zone_of(s, card), Some(ZoneType::Hand));
    };
    check_visibility(&s, false);
    s.advance_to_active_step(1, StepKind::Upkeep);
    check_visibility(&s, true);
    let wisdom = force_new_card_in_hand(&mut s, 1, "Accumulate Wisdom");
    s.set_player_mana_pool(1, "1U");
    cast_card(&mut s, wisdom);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let library_cards: Vec<_> = offered_cards(&s)
        .into_iter()
        .map(|object| s.game().state[object].id.0 as i32)
        .collect();
    assert_eq!(library_cards.len(), 3);
    let viewer = Observation::for_player(s.game(), PlayerId(0));
    assert!(library_cards.iter().all(|id| viewer
        .opponent_cards
        .iter()
        .any(|card| { card.zone == ZoneType::Library && card.id == *id })));
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::Upkeep);
    check_visibility(&s, false);
}

#[test]
fn cr_724_5_turn_controller_chooses_spells_targets_and_resolution_choices() {
    let mut s = five_color_setup(&[
        "Secret of Bloodbending",
        "Lightning Strike",
        "Accumulate Wisdom",
        "Fire Nation Cadets",
        "Aang, the Last Airbender",
    ]);
    cast_bloodbending(&mut s, 0, true);
    let cadets = s.force_permanent_on_battlefield(1, "Fire Nation Cadets");
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "1R");
    let strike = force_new_card_in_hand(&mut s, 1, "Lightning Strike");
    assert_eq!(s.game().agent_player(), PlayerId(0));
    cast_card(&mut s, strike);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert_eq!(top_spell(&s).controller, PlayerId(1));
    resolve_top(&mut s);
    s.assert_life(1, 17);
    assert_eq!(zone_of(&s, strike), Some(ZoneType::Graveyard));

    s.set_player_mana_pool(1, "1U");
    let wisdom = force_new_card_in_hand(&mut s, 1, "Accumulate Wisdom");
    cast_card(&mut s, wisdom);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    let chosen = offered_cards(&s)[0];
    select_card(&mut s, chosen);
    settle(&mut s);
    assert!(hand(&s, 1).contains(&now(&s, chosen)));

    assert_eq!(permanent(&s, cadets).controller, PlayerId(1));
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    s.set_player_mana_pool(1, "2");
    activate(&mut s, cadets, 0);
    assert_eq!(top_activation(&s).controller, PlayerId(1));
    settle(&mut s);
    assert_eq!(s.game().characteristics(cadets).power, 2);

    let aang = force_new_card_in_hand(&mut s, 1, "Aang, the Last Airbender");
    s.set_player_mana_pool(1, "3W");
    cast_card(&mut s, aang);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert!(s.choose_target(Target::Permanent(cadets)));
    let Some(StackObject::TriggeredAbility(trigger)) = s.game().state.stack_objects.last() else {
        panic!("Aang's airbend trigger");
    };
    assert_eq!(trigger.controller, PlayerId(1));
    settle(&mut s);
    assert!(s.game().state.permanents[cadets].is_none());
}

#[test]
fn cr_724_5_turn_controller_selects_attackers_defenders_and_damage() {
    use managym::flow::combat::AttackTarget;
    const JACE: &str = "The Theorist, Jace Beleren";
    let mut s = five_color_setup(&[
        "Secret of Bloodbending",
        "War Mammoth",
        "Gray Ogre",
        "Hill Giant",
        "Llanowar Elves",
        JACE,
    ]);
    cast_bloodbending(&mut s, 0, true);
    let jace = s.force_permanent_on_battlefield(0, JACE);
    set_counters(&mut s, jace, CounterKind::Loyalty, 3);
    let defender = card_of(&s, jace);
    let blocker = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let mammoth = s.force_permanent_on_battlefield(1, "War Mammoth");
    let player_attacker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let stays = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    let declarations = [
        (mammoth, Some(AttackTarget::Permanent(defender))),
        (player_attacker, Some(AttackTarget::Player(PlayerId(0)))),
        (stays, None),
    ];
    for _ in declarations {
        assert_eq!(s.action_space().player, Some(PlayerId(0)));
        choose(&mut s, |a| {
            matches!(a, Action::DeclareAttacker { player: PlayerId(1), permanent, attack }
                if declarations.contains(&(*permanent, *attack)))
        });
    }
    s.advance_to_active_step(1, StepKind::DeclareBlockers);
    choose(&mut s, |a| {
        matches!(a,
            Action::DeclareBlocker { blocker: b, attacker: Some(a), .. } if *b == blocker && *a == mammoth
        )
    });
    pass_until(&mut s, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    choose_mode(&mut s, 2);
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 2);
    assert!(!tapped(&s, stays));
    s.assert_life(0, 18);
}

#[test]
fn cr_724_5a_discard_cost_uses_the_controlled_players_hand() {
    let mut s = five_color_setup(&[
        "Secret of Bloodbending",
        "Thrill of Possibility",
        "Gray Ogre",
    ]);
    cast_bloodbending(&mut s, 0, true);
    s.advance_to_active_step(1, StepKind::Main);
    clear_hand(&mut s, 1);
    let controller_card = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let controlled_card = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    let spell = force_new_card_in_hand(&mut s, 1, "Thrill of Possibility");
    s.set_player_mana_pool(1, "1R");
    cast_card(&mut s, spell);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert_eq!(offered_cards(&s), [controlled_card]);
    select_card(&mut s, controlled_card);
    assert_eq!(zone_of(&s, controlled_card), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, controller_card), Some(ZoneType::Hand));
    assert_eq!(top_spell(&s).controller, PlayerId(1));
}

#[test]
fn secret_of_bloodbending_waits_through_a_skipped_combat() {
    let mut s = five_color_setup(&["Secret of Bloodbending", "Empty City Ruse", "Gray Ogre"]);
    cast_bloodbending(&mut s, 0, false);
    s.set_player_mana_pool(0, "W");
    cast(&mut s, "Empty City Ruse");
    target_opponent(&mut s);
    settle(&mut s);

    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let next_turn = s.game().state.turn.turn_number + 1;
    s.advance_to_active_step(1, StepKind::PostcombatMain);
    assert_eq!(s.game().state.turn.turn_number, next_turn);
    assert_eq!(s.game().state.turn.history[1].combat_phases, 0);
    assert_eq!(s.game().decision_controller(PlayerId(1)), PlayerId(1));
    assert_eq!(s.game().state.turn.player_controls.len(), 1);
    assert!(!s.game().state.turn.player_controls[0].active);

    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    assert_eq!(s.game().state.turn.turn_number, next_turn + 2);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    choose(&mut s, |a| {
        matches!(a, Action::DeclareAttacker { player: PlayerId(1), permanent, attack: Some(_) }
            if *permanent == ogre)
    });
    s.advance_to_active_step(1, StepKind::PostcombatMain);
    assert_eq!(s.game().decision_controller(PlayerId(1)), PlayerId(1));
    assert!(s.game().state.turn.player_controls.is_empty());
}

#[test]
fn secret_of_bloodbending_controls_only_the_next_combat_in_either_seat() {
    for caster in [0, 1] {
        let victim = 1 - caster;
        let mut s = bloodbending_setup(caster, false);
        let ogre = s.force_permanent_on_battlefield(victim, "Gray Ogre");
        clear_summoning_sickness(&mut s, ogre);
        force_new_card_in_hand(&mut s, victim, "Lightning Strike");
        s.advance_to_active_step(victim, StepKind::Main);
        assert_eq!(
            s.game().decision_controller(PlayerId(victim)),
            PlayerId(victim)
        );
        s.advance_to_active_step(victim, StepKind::BeginningOfCombat);
        assert_eq!(s.game().active_player(), PlayerId(victim));
        assert_eq!(s.game().agent_player(), PlayerId(caster));
        assert_eq!(
            s.game().semantic_decision_frame().unwrap().actor,
            caster as u8
        );
        let controller = Observation::for_player(s.game(), PlayerId(caster));
        assert!(controller
            .opponent_cards
            .iter()
            .any(|object| object.zone == ZoneType::Hand && object.name == "Lightning Strike"));
        assert!(s
            .game()
            .semantic_observation(PlayerId(victim))
            .unwrap()
            .decision
            .is_none());
        assert!(s
            .game()
            .decision_context(PlayerId(caster))
            .unwrap()
            .instruction
            .contains("chooses for"));
        assert_eq!(permanent(&s, ogre).controller, PlayerId(victim));
        s.advance_to_active_step(victim, StepKind::DeclareAttackers);
        assert_eq!(s.action_space().player, Some(PlayerId(caster)));
        assert_eq!(
            s.action_space()
                .actions
                .first()
                .map(|action| action.player()),
            Some(PlayerId(victim))
        );
        assert_eq!(
            s.game().semantic_decision_frame().unwrap().actor,
            caster as u8
        );
        choose(&mut s, |a| {
            matches!(
                a,
                Action::DeclareAttacker {
                    attack: Some(_),
                    ..
                }
            )
        });
        s.advance_to_active_step(victim, StepKind::PostcombatMain);
        assert_eq!(
            s.game().decision_controller(PlayerId(victim)),
            PlayerId(victim)
        );
        assert!(s.game().state.turn.player_controls.is_empty());
        let after = Observation::for_player(s.game(), PlayerId(caster));
        assert!(!after
            .opponent_cards
            .iter()
            .any(|object| object.zone == ZoneType::Hand));
        assert!(
            !after.opponent.known_hand.is_empty(),
            "inspected hand remains known by definition"
        );
    }
}

/// Interrupt the controlled combat, then draw during cleanup priority.
/// Both discard decisions still belong to the player whose turn it is.
#[test]
fn secret_of_bloodbending_control_during_time_stop_and_repeated_cleanup() {
    let cast_time_stop = |s: &mut Scenario| {
        s.pass_priority();
        s.set_player_mana_pool(0, "4UU");
        cast(s, "Time Stop");
        resolve_top(s);
    };
    for paid in [false, true] {
        let mut s = five_color_setup(&[
            "Secret of Bloodbending",
            "Time Stop",
            "Curious Farm Animals",
            "Humble Defector",
        ]);
        cast_bloodbending(&mut s, 0, paid);
        s.advance_to_active_step(1, StepKind::BeginningOfCombat);
        assert_eq!(s.action_space().player, Some(PlayerId(0)));
        let animals = s.force_permanent_on_battlefield(1, "Curious Farm Animals");
        until_end_of_turn(
            &mut s,
            animals,
            Modification::ModifyPt {
                power: 1,
                toughness: 1,
            },
        );
        set_counters(&mut s, animals, CounterKind::MinusOneMinusOne, 1);
        let defector = s.force_permanent_on_battlefield(1, "Humble Defector");
        clear_summoning_sickness(&mut s, defector);
        clear_hand(&mut s, 1);
        s.game_mut().draw_cards(PlayerId(1), 8);
        s.drain_events();
        cast_time_stop(&mut s);

        let assert_cleanup_discard = |s: &Scenario| {
            let chooser = if paid { PlayerId(0) } else { PlayerId(1) };
            assert_eq!(s.current_step(), StepKind::Cleanup);
            assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
            assert_eq!(s.action_space().player, Some(chooser));
        };
        assert_cleanup_discard(&s);
        s.step_action(0);
        assert!(s.game().state.permanents[animals].is_none());
        assert_eq!(s.game().state.stack_objects.len(), 1);
        activate(&mut s, defector, 0);
        assert!(s.choose_target(Target::Player(PlayerId(0))));
        resolve_top(&mut s);
        if paid {
            // Ending the turn again during cleanup exiles the death trigger.
            cast_time_stop(&mut s);
        } else {
            resolve_top(&mut s);
            resolve_top(&mut s); // both players pass on an empty stack
        }
        assert_cleanup_discard(&s);
        let steps: Vec<_> = s
            .drain_events()
            .into_iter()
            .filter_map(|event| match event {
                GameEvent::StepStarted { step } => Some(step),
                _ => None,
            })
            .collect();
        assert_eq!(steps, [StepKind::Cleanup, StepKind::Cleanup]);
        assert_eq!(s.life(1), if paid { 20 } else { 23 });
        s.step_action(0);
        s.step_action(0);
        assert_eq!(s.active_player(), 0);
        assert!(s.game().state.turn.player_controls.is_empty());
    }
}

#[test]
fn secret_of_bloodbending_paid_controls_the_whole_next_turn_and_own_decisions() {
    for caster in [0, 1] {
        let victim = 1 - caster;
        let mut s = bloodbending_setup(caster, true);
        s.advance_to_active_step(victim, StepKind::Upkeep);
        assert_eq!(s.game().active_player(), PlayerId(victim));
        assert_eq!(
            s.game().decision_controller(PlayerId(victim)),
            PlayerId(caster)
        );
        assert_eq!(
            s.game().semantic_decision_frame().unwrap().actor,
            caster as u8
        );
        s.pass_priority();
        assert_eq!(s.action_space().player, Some(PlayerId(caster)));
        assert!(s
            .action_space()
            .actions
            .iter()
            .all(|a| a.player() == PlayerId(caster)));
        assert_eq!(
            s.game().semantic_decision_frame().unwrap().actor,
            caster as u8
        );
        s.advance_to_active_step(victim, StepKind::PostcombatMain);
        assert_eq!(
            s.game().decision_controller(PlayerId(victim)),
            PlayerId(caster)
        );
        s.advance_to_active_step(victim, StepKind::End);
        assert_eq!(
            s.game().decision_controller(PlayerId(victim)),
            PlayerId(caster)
        );
        s.advance_to_active_step(caster, StepKind::Upkeep);
        assert!(s.game().state.turn.player_controls.is_empty());
        assert_eq!(
            s.game().decision_controller(PlayerId(victim)),
            PlayerId(victim)
        );
    }
}

#[test]
fn secret_of_bloodbending_delegated_spell_uses_victims_mana_and_replays_atomically() {
    let mut s = bloodbending_setup(0, true);
    s.advance_to_active_step(1, StepKind::Main);
    let object = force_new_card_in_hand(&mut s, 1, "Accumulate Wisdom");
    s.set_player_mana_pool(0, "10UUUU");
    s.set_player_mana_pool(1, "");
    assert!(
        !castable(&mut s, object),
        "controller cannot pay victim's cost"
    );
    s.set_player_mana_pool(1, "1U");
    s.game_mut().scenario_refresh_priority().unwrap();
    let frame = s.game().semantic_decision_frame().unwrap();
    let action = s.action_space().actions.iter().position(|action| matches!(action, Action::CastSpell { object: selected, .. } if *selected == object)).unwrap();
    let command = Command {
        command_id: "delegated-cast".into(),
        expected_revision: frame.revision,
        offer_id: frame.offers[action].id.0,
        object_preconditions: vec![],
    };
    let mut replay = s.game().clone();
    s.game_mut().execute_semantic_command(&command).unwrap();
    replay.execute_semantic_command(&command).unwrap();
    assert_eq!(
        s.game().state.deterministic_hash(),
        replay.state.deterministic_hash()
    );
    let hash = s.game().state.deterministic_hash();
    assert!(s.game_mut().execute_semantic_command(&command).is_err());
    assert_eq!(s.game().state.deterministic_hash(), hash);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 14);
    assert_eq!(s.game().state.players[1].mana_pool.total(), 0);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(s.game().agent_player(), PlayerId(0));
    let controller = Observation::for_player(s.game(), PlayerId(0));
    assert_eq!(
        controller
            .opponent_cards
            .iter()
            .filter(|c| c.zone == ZoneType::Library)
            .count(),
        3
    );
    let victim = Observation::for_player(s.game(), PlayerId(1));
    assert!(victim.action_space.actions.is_empty());
    assert!(!victim
        .opponent_cards
        .iter()
        .any(|c| c.zone == ZoneType::Hand));
    let before = s.game().semantic_observation(PlayerId(0)).unwrap().identity;
    let mut sampled = s.game().clone();
    sampled.determinize(PlayerId(0), 31).unwrap();
    assert_eq!(
        sampled.semantic_observation(PlayerId(0)).unwrap().identity,
        before
    );
    let space = PossibleWorldSpace::for_viewer(s.game(), PlayerId(0));
    assert_eq!(space.worlds().len(), 1);
    let materialized = space.materialize(s.game(), &space.worlds()[0], 37).unwrap();
    assert_eq!(
        materialized
            .semantic_observation(PlayerId(0))
            .unwrap()
            .identity,
        before
    );

    settle(&mut s);
    let strike = force_new_card_in_hand(&mut s, 0, "Lightning Strike");
    s.set_player_mana_pool(0, "");
    s.set_player_mana_pool(1, "1R");
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert!(
        !castable(&mut s, strike),
        "the victim can't pay the controller's cost"
    );
    s.set_player_mana_pool(0, "1R");
    cast_card(&mut s, strike);
    target_opponent(&mut s);
    assert_eq!(top_spell(&s).controller, PlayerId(0));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    assert_eq!(s.game().state.players[1].mana_pool.total(), 2);
}

#[test]
fn secret_of_bloodbending_waterbend_taps_only_the_casters_helpers() {
    let mut s = five_color_setup(&["Secret of Bloodbending", "Gray Ogre", "Craw Wurm"]);
    let helpers: Vec<_> = ["Gray Ogre", "Craw Wurm"]
        .into_iter()
        .flat_map(|name| [name; 4])
        .map(|name| s.force_permanent_on_battlefield(0, name))
        .collect();
    let opponent = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "2UUUU");
    let object = cast(&mut s, "Secret of Bloodbending");
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    for helper in helpers {
        assert!(!has_action(
            &s,
            |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == opponent)
        ));
        choose(
            &mut s,
            |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == helper),
        );
    }
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Exile));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    assert!(!tapped(&s, opponent));
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(s.game().agent_player(), PlayerId(0));
}

#[test]
fn secret_of_bloodbending_control_does_not_extend_into_an_extra_combat() {
    let mut s = bloodbending_setup(0, false);
    s.advance_to_active_step(1, StepKind::BeginningOfCombat);
    s.game_mut()
        .state
        .turn
        .additional_combats
        .push(managym::flow::turn::AdditionalCombat {
            attackers: None,
            followed_by_main: false,
            after_main: false,
        });
    s.advance_to_active_step(1, StepKind::EndOfCombat);
    s.advance_to_active_step(1, StepKind::BeginningOfCombat);
    assert!(s.game().state.turn.player_controls.is_empty());
    assert_eq!(s.game().agent_player(), PlayerId(1));
}

#[test]
fn secret_of_bloodbending_cannot_inspect_private_sideboards_or_take_outside_cards() {
    let main = deck(&[
        ("Island", 30),
        ("Secret of Bloodbending", 4),
        ("Pop Quiz", 4),
    ]);
    let mut s = Scenario::with_sideboards(
        main.clone(),
        main,
        deck(&[("It'll Quench Ya!", 1)]),
        deck(&[("Accumulate Wisdom", 1)]),
        161,
    );
    s.game_mut().state.disclosure = managym::state::player::DecklistDisclosure::Closed;
    s.advance_to_active_step(0, StepKind::Main);
    clear_hand(&mut s, 0);
    clear_hand(&mut s, 1);
    cast_bloodbending(&mut s, 0, true);
    s.advance_to_active_step(1, StepKind::Main);
    let object = force_new_card_in_hand(&mut s, 1, "Pop Quiz");
    s.set_player_mana_pool(1, "2U");
    cast_card(&mut s, object);
    pass_until(&mut s, ActionSpaceKind::Learn);
    assert_eq!(s.game().agent_player(), PlayerId(0));
    let obs = Observation::for_player(s.game(), PlayerId(0));
    assert_eq!(obs.agent_sideboard.len(), 1);
    assert_eq!(obs.agent_sideboard[0].name, "It'll Quench Ya!");
    assert!(obs.opponent.sideboard_counts.is_none());
    assert!(!has_action(&s, |a| matches!(
        a,
        Action::LearnTakeLesson { .. }
    )));
    assert!(has_action(&s, |a| matches!(a, Action::LearnDiscard { .. })));
    assert!(has_action(&s, |a| matches!(a, Action::Decline { .. })));
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    s.advance_to_active_step(0, StepKind::Upkeep);
    s.advance_to_active_step(1, StepKind::Main);
    let object = force_new_card_in_hand(&mut s, 1, "Pop Quiz");
    s.set_player_mana_pool(1, "2U");
    cast_card(&mut s, object);
    pass_until(&mut s, ActionSpaceKind::Learn);
    assert!(has_action(&s, |a| matches!(
        a,
        Action::LearnTakeLesson { .. }
    )));
}

#[test]
fn secret_of_bloodbending_foretold_cards_are_visible_only_during_control() {
    let mut s = bloodbending_setup(0, true);
    s.advance_to_active_step(1, StepKind::Main);
    let object = force_new_card_in_hand(&mut s, 1, "Sozin's Comet");
    s.set_player_mana_pool(1, "2");
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(
        &mut s,
        |a| matches!(a, Action::Foretell { object: selected, .. } if *selected == object),
    );
    let id = current_object(&s, object).id.0 as i32;
    let obs = Observation::for_player(s.game(), PlayerId(0));
    assert!(obs
        .opponent_cards
        .iter()
        .any(|c| c.id == id && c.zone == ZoneType::Exile));
    let mut sampled = s.game().clone();
    sampled.determinize(PlayerId(0), 17).unwrap();
    assert_eq!(
        sampled.semantic_observation(PlayerId(0)).unwrap().identity,
        s.game().semantic_observation(PlayerId(0)).unwrap().identity
    );
    s.advance_to_active_step(0, StepKind::Upkeep);
    assert!(!Observation::for_player(s.game(), PlayerId(0))
        .opponent_cards
        .iter()
        .any(|c| c.id == id));
    assert!(Observation::for_player(s.game(), PlayerId(1))
        .agent_cards
        .iter()
        .any(|c| c.id == id));
}

#[test]
fn secret_of_bloodbending_overlap_resolves_the_chooser_once_and_latest_control_wins() {
    use managym::flow::turn::PlayerControl;
    use managym::state::ability::PlayerControlDuration;
    for caster in 0..2 {
        let victim = 1 - caster;
        let mut s = bloodbending_setup(caster, true);
        s.advance_to_active_step(victim, StepKind::Main);
        // A second active control of the chooser must not remap this decision
        // transitively. The authority is the latest effect on its subject.
        s.game_mut().state.turn.player_controls.push(PlayerControl {
            player: PlayerId(caster),
            controller: PlayerId(victim),
            duration: PlayerControlDuration::NextTurn,
            active: true,
        });
        s.game_mut().scenario_refresh_priority().unwrap();
        assert_eq!(
            s.action_space()
                .actions
                .first()
                .map(|action| action.player()),
            Some(PlayerId(victim))
        );
        assert_eq!(s.action_space().player, Some(PlayerId(caster)));
        assert_eq!(s.game().agent_player(), PlayerId(caster));
        assert_eq!(
            s.game().semantic_decision_frame().unwrap().actor,
            caster as u8
        );
        assert_eq!(
            s.game().decision_surface().unwrap().projection().actor,
            caster as u8
        );
        assert!(!Observation::for_player(s.game(), PlayerId(caster))
            .action_space
            .actions
            .is_empty());
        assert!(Observation::for_player(s.game(), PlayerId(victim))
            .action_space
            .actions
            .is_empty());
        // Taking back control does not erase the older record; its ordering
        // and effective status remain visible until their durations expire.
        s.game_mut().state.turn.player_controls.push(PlayerControl {
            player: PlayerId(victim),
            controller: PlayerId(victim),
            duration: PlayerControlDuration::NextTurn,
            active: true,
        });
        s.game_mut().scenario_refresh_priority().unwrap();
        assert_eq!(s.action_space().player, Some(PlayerId(victim)));
        let controls = s.game().player_control_views();
        assert!(!controls[0].effective);
        assert!(controls[2].effective);
        assert_eq!(
            s.game().semantic_decision_frame().unwrap().actor,
            victim as u8
        );
    }
}

#[test]
fn secret_of_bloodbending_uses_the_next_extra_turn_without_controlling_the_following_turn() {
    let mut s = bloodbending_setup(0, true);
    s.game_mut()
        .state
        .turn
        .extra_turns
        .push(managym::flow::turn::ExtraTurn::plain(PlayerId(1)));
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(s.game().agent_player(), PlayerId(0));
    assert!(s.game().player_control_views()[0].effective);
    let controlled_turn = s.game().state.turn.turn_number;
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(s.game().state.turn.turn_number > controlled_turn);
    assert_eq!(s.game().active_player(), PlayerId(1));
    assert_eq!(s.game().agent_player(), PlayerId(1));
    assert!(s.game().player_control_views().is_empty());
}

#[test]
fn fire_navy_trebuchet_delayed_sacrifice_outlives_source_and_uses_any_end_step() {
    let mut s = five_color_setup(&["Fire Navy Trebuchet", "Gray Ogre"]);
    let trebuchet = s.force_permanent_on_battlefield(0, "Fire Navy Trebuchet");
    let source = card_of(&s, trebuchet);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    attack_and_settle(&mut s, &[ogre], None);
    let boulder = s.battlefield_permanents_named(0, "Ballistic Boulder")[0];
    assert_eq!(
        s.game().state.delayed_triggers[0].remembered[0].object,
        s.game().permanent_object(boulder).unwrap()
    );
    s.advance_to_active_step(0, StepKind::Main);
    move_card(&mut s, source, ZoneType::Graveyard);
    // Controlled clock isolates any-player timing from the usual own-turn attack.
    s.game_mut().state.turn.active_player = PlayerId(1);
    s.advance_to_active_step(1, StepKind::End);
    settle(&mut s);
    assert!(s.game().state.permanents[boulder].is_none());
    assert!(s.game().state.delayed_triggers.is_empty());
}

/// The attack occurrence owns the departed incarnation's last power, even if
/// the physical source returns before the opponent answers its question.
#[test]
fn combustion_man_uses_departed_source_power_across_a_choice_and_reentry() {
    let mut s = five_color_setup(&["Combustion Man", "Gray Ogre"]);
    let man = s.force_permanent_on_battlefield(0, "Combustion Man");
    let source = card_of(&s, man);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let affected = s.game().affected_permanent(man).unwrap();
    s.game_mut().apply_continuous(
        None,
        PlayerId(0),
        [affected],
        Modification::ModifyPt {
            power: 3,
            toughness: 0,
        },
        EffectDuration::EndOfTurn,
    );
    clear_summoning_sickness(&mut s, man);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    choose(&mut s, |action| {
        matches!(action,
        Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == man)
    });
    if s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        s.decline_attack();
    }
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    let source = move_card(&mut s, source, ZoneType::Graveyard);
    let source = move_card(&mut s, source, ZoneType::Battlefield);
    let returned = permanent_of(&s, source).unwrap();
    assert_ne!(returned, man);
    assert_eq!(s.game().characteristics(returned).power, 4);
    let mut replay = s.game().clone();
    let index = s
        .action_space()
        .actions
        .iter()
        .position(|action| matches!(action, Action::PayCost { .. }))
        .unwrap();
    let frame = s.game().semantic_decision_frame().unwrap();
    let command = Command {
        command_id: "departed-power".into(),
        expected_revision: frame.revision,
        offer_id: frame.offers[index].id.0,
        object_preconditions: vec![],
    };
    s.game_mut().execute_semantic_command(&command).unwrap();
    replay.execute_semantic_command(&command).unwrap();
    assert_eq!(
        s.life(1),
        13,
        "last-known power was seven, returned power is four"
    );
    assert_eq!(
        s.game().state.deterministic_hash(),
        replay.state.deterministic_hash()
    );
}

#[test]
fn cruel_administrator_entry_raid_reads_the_entering_controller() {
    for attacked in [PlayerId(0), PlayerId(1)] {
        let mut s = five_color_setup(&["Cruel Administrator"]);
        let object = cast(&mut s, "Cruel Administrator");
        spend_colorless(&mut s);
        s.game_mut().state.turn.history[attacked.0].attacked = true;
        let managym::state::stack_object::StackObject::Spell(spell) =
            s.game_mut().state.stack_objects.last_mut().unwrap()
        else {
            panic!("administrator spell expected");
        };
        spell.controller = PlayerId(1);
        resolve_top(&mut s);
        let permanent = permanent_of(&s, object).unwrap();
        assert_eq!(
            s.game().state.permanents[permanent]
                .as_ref()
                .unwrap()
                .controller,
            PlayerId(1)
        );
        assert_eq!(counters(&s, permanent), i32::from(attacked == PlayerId(1)));
    }
}

/// Surveil is a separate keyword event; Planetarium waits for Joo Dee's
/// inspection to finish before offering the resulting top card.
#[test]
fn planetarium_casts_after_joo_dee_surveillance_finishes() {
    let mut s = five_color_setup(&[
        "Planetarium of Wan Shi Tong",
        "Joo Dee, One of Many",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Planetarium of Wan Shi Tong");
    let joo_dee = s.force_permanent_on_battlefield(0, "Joo Dee, One of Many");
    clear_summoning_sickness(&mut s, joo_dee);
    let top = pin_top(&mut s, &["Forest", "Gray Ogre"]);
    activate(&mut s, joo_dee, 0);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(offered_cards(&s), vec![top[0]]);
    assert!(s.game().state.pending_triggers.is_empty());
    select_card(&mut s, top[0]);
    assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Graveyard));
    // Joo Dee's remaining instructions still finish before Planetarium's
    // queued trigger can resolve and inspect the new top.
    let original = card_of(&s, joo_dee);
    select_card(&mut s, original);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(offered_cards(&s), vec![top[1]]);
    select_card(&mut s, top[1]);
    settle(&mut s);
    assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Battlefield));
}

#[test]
fn doubled_battle_fan_tokens_offer_either_attachment_without_an_implicit_choice() {
    let mut s = five_color_setup(&["Doubling Season", "Kyoshi Battle Fan"]);
    s.force_permanent_on_battlefield(0, "Doubling Season");
    let fan_card = cast(&mut s, "Kyoshi Battle Fan");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let fan = permanent_of(&s, fan_card).unwrap();
    let allies = s.battlefield_permanents_named(0, "Ally Token");
    assert_eq!(allies.len(), 2);
    assert_eq!(permanent(&s, fan).attached_object(), None);
    let root = s.game().clone();
    for ally in allies {
        let mut branch = root.clone();
        let object = branch.state.permanents[ally].as_ref().unwrap().object;
        let action = branch.action_space().unwrap().actions.iter().position(|action|
            matches!(action, Action::SelectCard { object: candidate, .. } if *candidate == object)
        ).unwrap();
        let frame = branch.semantic_decision_frame().unwrap();
        let command = Command {
            command_id: format!("fan-attach-{}", object.slot()),
            expected_revision: frame.revision,
            offer_id: frame.offers[action].id.0,
            object_preconditions: vec![],
        };
        branch.execute_semantic_command(&command).unwrap();
        assert_eq!(
            branch.state.permanents[fan]
                .as_ref()
                .unwrap()
                .attached_object(),
            branch.permanent_object(ally)
        );
        assert_eq!(branch.characteristics(ally).pt(), (2, 1));
    }
    assert_eq!(witness(s.game()), witness(&root));
}

#[test]
fn doubled_trebuchet_tokens_keep_attack_terms_and_both_delayed_sacrifices() {
    let mut s = five_color_setup(&["Doubling Season", "Fire Navy Trebuchet", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Doubling Season");
    s.force_permanent_on_battlefield(0, "Fire Navy Trebuchet");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    attack_and_settle(&mut s, &[ogre], None);
    let tokens = s.battlefield_permanents_named(0, "Ballistic Boulder");
    assert_eq!(tokens.len(), 2);
    for token in &tokens {
        assert!(permanent(&s, *token).tapped && permanent(&s, *token).attacking);
        assert!(s.game().state.delayed_triggers[0]
            .remembered
            .iter()
            .any(|binding| Some(binding.object) == s.game().permanent_object(*token)));
    }
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Ballistic Boulder")
        .is_empty());
}

#[test]
fn sozins_comet_foretell_spending_choices_preserve_color_and_private_identity() {
    let mut s = five_color_setup(&["Sozin's Comet"]);
    let comet = library_card(&s, 0, "Sozin's Comet");
    let comet = move_card(&mut s, comet, ZoneType::Hand);
    s.set_player_mana_pool(0, "1WU");
    assert!(foretell_offered(&mut s, comet));
    choose(
        &mut s,
        |action| matches!(action, Action::Foretell { object, .. } if *object == comet),
    );
    crate::support::inspect::assert_choice_contract(&s);
    assert_eq!(zone_of(&s, comet), Some(ZoneType::Hand));
    for color in ["{W}", "{U}"] {
        spend_named(&mut s, |label| label.contains(color));
    }
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("1"));
    assert_eq!(zone_of(&s, comet), Some(ZoneType::Exile));
    let opponent = Observation::for_player(s.game(), PlayerId(1));
    assert!(!opponent
        .opponent_cards
        .iter()
        .any(|card| card.name == "Sozin's Comet"));
}

#[test]
fn aang_returning_to_library_cannot_remember_its_departed_back_face() {
    let mut s = five_color_setup(&["Aang, at the Crossroads"]);
    let permanent = s.force_permanent_on_battlefield(0, "Aang, at the Crossroads");
    s.game_mut()
        .transform_permanent(permanent, TransformCause::Instruction);
    let object = s.game().permanent_object(permanent).unwrap();
    assert_eq!(s.game().state[object].name, "Aang, Destined Savior");
    let moved = s.game_mut().move_object(object, ZoneType::Library);
    assert_eq!(s.game().state[moved].name, "Aang, at the Crossroads");
    for viewer in [PlayerId(0), PlayerId(1)] {
        let observation = Observation::for_player(s.game(), viewer);
        let player = if viewer == PlayerId(0) {
            observation.agent
        } else {
            observation.opponent
        };
        assert!(player.known_library.is_empty());
    }
}

fn attacker_life_gains(s: &Scenario, combat_start: usize) -> Vec<i32> {
    s.game()
        .state
        .events
        .iter()
        .skip(combat_start)
        .filter_map(|event| match event {
            GameEvent::LifeChanged {
                player: PlayerId(0),
                old,
                new,
                ..
            } if new > old => Some(new - old),
            _ => None,
        })
        .collect()
}

#[test]
fn combat_assignment_deals_all_five_damage_as_one_lifelink_gain() {
    for trample in [false, true] {
        let mut s = five_color_setup(&[
            "Foggy Swamp Spirit Keeper",
            "Gray Ogre",
            "Ajani's Pridemate",
        ]);
        let attacker = s.force_permanent_on_battlefield(0, "Foggy Swamp Spirit Keeper");
        let pridemate = s.force_permanent_on_battlefield(0, "Ajani's Pridemate");
        let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
        clear_summoning_sickness(&mut s, attacker);
        set_counters(&mut s, attacker, CounterKind::PlusOnePlusOne, 3);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        if trample {
            until_end_of_turn(
                &mut s,
                attacker,
                Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
            );
        }
        attack_with(&mut s, attacker);
        s.advance_to_active_step(0, StepKind::DeclareBlockers);
        let combat_start = s.game().state.events.len();
        s.declare_block();
        if trample {
            pass_until(&mut s, ActionSpaceKind::Modal);
            let splits = offer_labels(&s);
            assert_eq!(splits.len(), 4);
            for (label, blocker) in splits.iter().zip(2..=5) {
                assert!(
                    label.contains(&format!(
                        "{blocker} to Gray Ogre, {} to defending player",
                        5 - blocker
                    )),
                    "{label}"
                );
            }
            crate::support::play::command(&mut s, |a| {
                matches!(a, Action::ChooseMode { mode: 2, .. })
            });
        }
        s.advance_to_active_step(0, StepKind::EndOfCombat);
        assert_eq!(attacker_life_gains(&s, combat_start), [5]);
        let blocker_damage: Vec<_> = s
            .game()
            .state
            .events
            .iter()
            .skip(combat_start)
            .filter_map(|event| match event {
                GameEvent::DamageDealt {
                    target: managym::flow::event::DamageTarget::Permanent(id),
                    amount,
                    ..
                } if *id == blocker => Some(*amount),
                _ => None,
            })
            .collect();
        assert_eq!(blocker_damage, [if trample { 2 } else { 5 }]);
        assert_eq!(s.life(0), 25);
        assert_eq!(s.life(1), if trample { 17 } else { 20 });
        assert_eq!(counters_of(&s, pridemate, CounterKind::PlusOnePlusOne), 1);
    }
}

#[test]
fn cr_702_15e_two_lifelink_attackers_trigger_pridemate_twice() {
    let mut s = five_color_setup(&["Foggy Swamp Spirit Keeper", "Ajani's Pridemate"]);
    let small = s.force_permanent_on_battlefield(0, "Foggy Swamp Spirit Keeper");
    let large = s.force_permanent_on_battlefield(0, "Foggy Swamp Spirit Keeper");
    let pridemate = s.force_permanent_on_battlefield(0, "Ajani's Pridemate");
    set_counters(&mut s, large, CounterKind::PlusOnePlusOne, 1);
    for attacker in [small, large] {
        clear_summoning_sickness(&mut s, attacker);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    let combat_start = s.game().state.events.len();
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        choose(&mut s, |a| {
            matches!(a, Action::DeclareAttacker { permanent, attack, .. }
                if attack.is_some() == [small, large].contains(permanent))
        });
    }
    pass_until(&mut s, ActionSpaceKind::OrderTriggers);
    assert_eq!(s.action_space().actions.len(), 2);
    assert_eq!(counters_of(&s, pridemate, CounterKind::PlusOnePlusOne), 0);
    let second = s.action_space().actions[1].clone();
    let (mut replay, _) = crate::support::play::command(&mut s, |a| *a == second);
    for branch in [&mut s, &mut replay] {
        branch.advance_to_active_step(0, StepKind::EndOfCombat);
        // Two simultaneous gains, one per lifelink source (CR 119.9); their
        // relative order is the engine's damage order, not a rules fact.
        let mut gains = attacker_life_gains(branch, combat_start);
        gains.sort_unstable();
        assert_eq!(gains, [2, 3]);
        assert_eq!(branch.life(1), 15);
        assert_eq!(
            counters_of(branch, pridemate, CounterKind::PlusOnePlusOne),
            2
        );
    }
}

#[test]
fn replacement_order_separates_prevented_combat_damage_from_prohibited_lifelink() {
    use managym::flow::event::DamageTarget;
    use managym::state::{
        ability::Actor,
        card::{DamageRecipient, DamageSource, DamageTransform, ReplacementEffect},
    };

    // Preventing first absorbs the hit. Doubling first leaves two damage,
    // so only Cindermaw distinguishes the last two outcomes.
    for (prohibit_gain, mode, hits_expected, gains_expected) in [
        (false, 0, &[][..], &[][..]),
        (false, 1, &[2][..], &[2][..]),
        (true, 1, &[2][..], &[][..]),
    ] {
        let mut s = five_color_setup(&[
            "Foggy Swamp Spirit Keeper",
            "Ajani's Pridemate",
            "Giant Cindermaw",
        ]);
        let attacker = s.force_permanent_on_battlefield(0, "Foggy Swamp Spirit Keeper");
        let pridemate = s.force_permanent_on_battlefield(0, "Ajani's Pridemate");
        if prohibit_gain {
            s.force_permanent_on_battlefield(0, "Giant Cindermaw");
        }
        let shield = s.force_permanent_on_battlefield(1, "Island");
        let object = card_of(&s, shield);
        s.game_mut().state[object].replacement_effects = vec![
            ReplacementEffect::ModifyDamage {
                source: DamageSource::any(),
                recipient: DamageRecipient::player_or_their_permanents(Actor::You),
                kind: DamageKind::Any,
                transform: DamageTransform::Prevent(2),
            },
            ReplacementEffect::ModifyDamage {
                source: DamageSource::any(),
                recipient: DamageRecipient::player_or_their_permanents(Actor::You),
                kind: DamageKind::Any,
                transform: DamageTransform::Double,
            },
        ];
        clear_summoning_sickness(&mut s, attacker);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        let combat_start = s.game().state.events.len();
        attack_with(&mut s, attacker);
        pass_until(&mut s, ActionSpaceKind::Modal);
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        assert_eq!(s.action_space().actions.len(), 2);
        assert_eq!(s.life(1), 20);
        let root = s.game().clone();
        let before = witness(&root);
        let (mut replay, _) = crate::support::play::command(
            &mut s,
            |a| matches!(a, Action::ChooseMode { mode: choice, .. } if *choice == mode),
        );
        for branch in [&mut s, &mut replay] {
            branch.advance_to_active_step(0, StepKind::EndOfCombat);
            let hits: Vec<_> = branch
                .game()
                .state
                .events
                .iter()
                .skip(combat_start)
                .filter_map(|event| match event {
                    GameEvent::DamageDealt {
                        target: DamageTarget::Player(PlayerId(1)),
                        amount,
                        ..
                    } => Some(*amount),
                    _ => None,
                })
                .collect();
            assert_eq!(hits, hits_expected);
            assert_eq!(
                branch.life(1),
                20 - hits_expected.iter().sum::<u32>() as i32
            );
            assert_eq!(attacker_life_gains(branch, combat_start), gains_expected);
            assert_eq!(branch.life(0), 20 + gains_expected.iter().sum::<i32>());
            assert_eq!(
                counters_of(branch, pridemate, CounterKind::PlusOnePlusOne),
                gains_expected.len() as i32
            );
        }
        assert_eq!(witness(s.game()), witness(replay.game()));
        assert_eq!(witness(&root), before);
    }
}

#[test]
fn permanent_details_follow_public_board_and_layer_six_grants() {
    use managym::experience::{
        AbilityGrantView, KeywordAbilityView, PermanentRestriction, RestrictionView,
    };
    use managym::state::ability::PaymentCost;

    let mut s = five_color_unfunded_setup(&[
        "Platypus-Bear",
        "Mai, Jaded Edge",
        "Fire Nation Cadets",
        "Sokka, Tenacious Tactician",
        "Sire of Seven Deaths",
        "Abandon Attachments",
        "Watery Grasp",
        "Tiger-Dillo",
        "Foggy Swamp Hunters",
    ]);
    let bear = s.force_permanent_on_battlefield(0, "Platypus-Bear");
    let mai = s.force_permanent_on_battlefield(0, "Mai, Jaded Edge");
    let cadets = s.force_permanent_on_battlefield(0, "Fire Nation Cadets");
    let sire = s.force_permanent_on_battlefield(1, "Sire of Seven Deaths");
    s.force_permanent_on_battlefield(1, "Sokka, Tenacious Tactician");
    let token = |s: &mut Scenario, key: &str| s.game_mut().create_token(key, PlayerId(1)).unwrap();
    let ally = token(&mut s, "token.ally");
    let soldier = token(&mut s, "token.soldier");
    let vanilla = token(&mut s, "token.soldier_1_1_w");
    let details = |s: &Scenario, id: PermanentId| {
        s.game()
            .permanent_details(PlayerId(0))
            .remove(&permanent(s, id).id.0)
            .unwrap()
    };
    let tiger = s.force_permanent_on_battlefield(0, "Tiger-Dillo");
    assert_eq!(
        details(&s, tiger).restrictions,
        [RestrictionView {
            kind: PermanentRestriction::CantAttackOrBlock,
            source: None,
            amount: None,
        }]
    );
    let hunters = s.force_permanent_on_battlefield(0, "Foggy Swamp Hunters");
    s.game_mut().state.turn.history[0].cards_drawn = 2;
    assert!(observed_keywords(&s, hunters).has(Keyword::Lifelink));
    assert!(details(&s, hunters).keyword_grants.unwrap().is_empty());
    add_counters(&mut s, mai, CounterKind::DoubleStrike, 1);
    assert!(details(&s, mai).keyword_grants.unwrap()["double_strike"].counter);
    add_counters(&mut s, sire, CounterKind::Trample, 1);
    assert!(!details(&s, sire)
        .keyword_grants
        .unwrap()
        .contains_key("trample"));
    let sokka = "Sokka, Tenacious Tactician";
    let label = |name: &str, granted, effect_timestamp| KeywordAbilityView {
        source: None,
        label: name.into(),
        granted,
        effect_timestamp,
    };
    assert_eq!(
        details(&s, ally).keyword_grants.unwrap().get("menace"),
        Some(&AbilityGrantView {
            effect_timestamp: None,
            source: Some(sokka.into()),
            counter: false
        })
    );
    assert!(details(&s, bear).keyword_grants.unwrap().is_empty());
    assert!(!details(&s, bear).attacks_despite_defender);
    assert!(details(&s, cadets).keyword_abilities.is_empty());
    plant_in_graveyard(&mut s, 0, "Abandon Attachments");
    assert!(details(&s, bear).attacks_despite_defender);
    assert_eq!(
        details(&s, cadets).keyword_abilities,
        [label("Firebending 2", false, None)]
    );
    assert_eq!(
        details(&s, mai).keyword_abilities,
        [label("Prowess", false, None)]
    );
    assert_eq!(
        details(&s, ally).keyword_abilities,
        [KeywordAbilityView {
            source: Some(sokka.into()),
            ..label("Prowess", true, None)
        }]
    );
    assert_eq!(
        details(&s, soldier).keyword_abilities,
        [label("Firebending 1", false, None)]
    );
    assert!(details(&s, vanilla).keyword_abilities.is_empty());

    until_end_of_turn(
        &mut s,
        sire,
        Modification::GrantStatic(Box::new(StaticAbility::Ward(PaymentCost::Discard))),
    );
    assert_eq!(
        details(&s, sire).keyword_abilities,
        [
            label("Ward—Pay 7 life", false, None),
            label(
                "Ward—Discard a card",
                true,
                Some(s.game().effects_on(sire).last().unwrap().timestamp.0)
            )
        ]
    );
    until_end_of_turn(&mut s, sire, Modification::LoseAllAbilities);
    until_end_of_turn(&mut s, sire, Modification::Firebending(3));
    assert_eq!(
        details(&s, sire).keyword_abilities,
        [label(
            "Firebending 3",
            true,
            Some(s.game().effects_on(sire).last().unwrap().timestamp.0)
        )]
    );
    enchant(&mut s, "Watery Grasp", "U", vanilla);
    assert_eq!(
        details(&s, vanilla).restrictions,
        [RestrictionView {
            kind: PermanentRestriction::DoesntUntap,
            source: Some("Watery Grasp".into()),
            amount: None,
        }]
    );
}

#[test]
fn permanent_details_hide_manifest_and_foretold_identities() {
    let mut s = five_color_unfunded_setup(&["Mai, Jaded Edge", "Sozin's Comet"]);
    let mai = library_card(&s, 0, "Mai, Jaded Edge");
    let manifested = s.game_mut().manifest(mai, PlayerId(0));
    let id = permanent(&s, permanent_of(&s, manifested).unwrap()).id.0;
    let before = s.game().permanent_details(PlayerId(1));
    assert_eq!(before.len(), 1);
    assert!(before[&id].keyword_abilities.is_empty());
    let comet = move_to_hand(&mut s, "Sozin's Comet");
    s.set_player_mana_pool(0, "2");
    assert!(foretell_offered(&mut s, comet));
    choose(
        &mut s,
        |a| matches!(a, Action::Foretell {object, ..} if *object == comet),
    );
    assert_eq!(zone_of(&s, comet), Some(ZoneType::Exile));
    assert_eq!(
        serde_json::to_value(before).unwrap(),
        serde_json::to_value(s.game().permanent_details(PlayerId(1))).unwrap()
    );
}

/// CR 601.2f: Gran-Gran's reduction is read with the Lesson already on the
/// stack (CR 601.2a), so a Lesson cast from the graveyard doesn't count
/// toward its own reduction.
#[test]
fn gran_gran_does_not_count_the_lesson_being_cast_from_the_graveyard() {
    for others in [2, 3] {
        let mut s = five_color_unfunded_setup(&[
            "Iroh, Grand Lotus",
            "Gran-Gran",
            "Waterbending Lesson",
            "Firebending Lesson",
            "Accumulate Wisdom",
            "Combustion Technique",
        ]);
        s.force_permanent_on_battlefield(0, "Iroh, Grand Lotus");
        s.force_permanent_on_battlefield(0, "Gran-Gran");
        let lesson = plant_in_graveyard(&mut s, 0, "Waterbending Lesson");
        for name in [
            "Firebending Lesson",
            "Accumulate Wisdom",
            "Combustion Technique",
        ]
        .into_iter()
        .take(others)
        {
            plant_in_graveyard(&mut s, 0, name);
        }
        s.game_mut().scenario_refresh_priority().unwrap();
        // Flashback {1} with no mana: payable only if three other Lessons
        // remain in the graveyard once this one is on the stack.
        assert_eq!(can_cast(&s, lesson), others == 3, "{others} other Lessons");
        if others == 3 {
            choose(
                &mut s,
                |a| matches!(a, Action::CastSpell { object, .. } if *object == lesson),
            );
            assert!(!s.game().state.turn.casts.this_turn[0].is_empty());
            assert_eq!(top_spell(&s).cast_from, Some(ZoneType::Graveyard));
        }
    }
}

#[test]
fn vizier_and_hakoda_share_one_cast_offer_for_the_top_ally() {
    let mut s = five_color_setup(&[
        "Vizier of the Menagerie",
        "Hakoda, Selfless Commander",
        "Avatar Enthusiasts",
    ]);
    let top = library_to_top(&mut s, 0, "Avatar Enthusiasts");
    let vizier = s.force_permanent_on_battlefield(0, "Vizier of the Menagerie");
    let vizier = card_of(&s, vizier);
    let offers = |s: &mut Scenario| {
        s.game_mut().scenario_refresh_priority().unwrap();
        s.action_space()
            .actions
            .iter()
            .filter(|action| matches!(action, Action::CastSpell {object, ..} if *object == top))
            .count()
    };
    assert_eq!(offers(&mut s), 1);
    s.force_permanent_on_battlefield(0, "Hakoda, Selfless Commander");
    assert_eq!(offers(&mut s), 1);
    move_card(&mut s, vizier, ZoneType::Graveyard);
    assert_eq!(offers(&mut s), 1);
}

#[test]
fn iroh_combines_only_equal_flashback_casts() {
    let mut s = five_color_setup(&[
        "Iroh, Grand Lotus",
        "Revenge of the Rats",
        "Inspiration from Beyond",
    ]);
    s.force_permanent_on_battlefield(0, "Iroh, Grand Lotus");
    let rats = plant_in_graveyard(&mut s, 0, "Revenge of the Rats");
    let inspiration = plant_in_graveyard(&mut s, 0, "Inspiration from Beyond");
    s.set_player_mana_pool(0, "5BBUU");
    s.game_mut().scenario_refresh_priority().unwrap();
    let observation = Observation::for_player(s.game(), PlayerId(0));
    let offers = |spell| {
        s.action_space()
            .actions
            .iter()
            .zip(&observation.action_space.actions)
            .filter_map(|(action, offer)| {
                matches!(action, Action::CastSpell {object, ..} if *object == spell).then_some((
                    offer.play_route.unwrap_or_default(),
                    offer.route_mana_value.unwrap_or_default(),
                ))
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(offers(rats), [(4, 4)]);
    assert_eq!(offers(inspiration), [(4, 7), (5, 3)]);
}

/// Waterbend {8} with exactly four lands and four tappable permanents: mana
/// abilities come first (CR 601.2g), then each tap that is offered pays.
#[test]
fn aang_waterbend_eight_from_four_lands_and_four_taps_pays_every_offered_way() {
    use managym::state::player::ManaPayment;
    for payment in [ManaPayment::Auto, ManaPayment::default()] {
        for last in [false, true] {
            let mut s = five_color_unfunded_setup(&[
                "Aang, Swift Savior",
                "Waterbending Scroll",
                "Omashu City",
                "Gray Ogre",
            ]);
            // Lands and tappers alternate in battlefield order, so a payment
            // witness read in that order names a tap before its last land.
            for name in ["Plains", "Island", "Waterbending Scroll", "Omashu City"] {
                s.force_permanent_on_battlefield(0, name);
            }
            let aang = s.force_permanent_on_battlefield(0, "Aang, Swift Savior");
            for name in ["Forest", "Gray Ogre", "Gray Ogre"] {
                s.force_permanent_on_battlefield(0, name);
            }
            s.game_mut().mana_payment = [payment; 2];
            activate(&mut s, aang, 0);
            for _ in 0..40 {
                if s.action_space().kind == ActionSpaceKind::Priority {
                    break;
                }
                let count = s.action_space().actions.len();
                s.step_action(if last { count - 1 } else { 0 });
            }
            assert_eq!(
                top_activation(&s).source_object,
                s.game().state.permanents[aang].as_ref().unwrap().object,
                "{payment:?}, last {last}"
            );
        }
    }
}

// Release notes: tla/flashback #1, #3–5 (CR 702.34a, 601.2f, 202.3)
#[test]
fn fire_nation_attacks_flashback_pays_the_alternative_cost_and_exiles_on_departure() {
    crate::support::cards::flashback_cast_and_departure("Fire Nation Attacks", "8R", 5);
}

// Release notes: tla/flashback #2, #5–6 (CR 117.1a, 702.34a, 117.3b)
#[test]
fn rockalanche_and_fire_nation_attacks_follow_printed_timing_after_mill() {
    crate::support::cards::flashback_after_mill("Fire Nation Attacks", "Rockalanche");
}

// Release notes: tla/food #1–2 (CR 205.3g, 118.10)
#[test]
fn canyon_crawler_food_is_an_artifact_and_can_only_be_sacrificed_once() {
    let mut s = five_color_setup(&[
        "Canyon Crawler",
        "Solemn Simulacrum",
        "Gray Ogre",
        "Feed the Cycle",
    ]);
    enter_and_settle(&mut s, "Canyon Crawler");
    crate::support::cards::food_subtype_and_sacrifice(&mut s);
}

// Release notes: tla/food #3 (CR 608.2b)
#[test]
fn canyon_crawler_food_trigger_fails_if_its_fixture_target_leaves() {
    use managym::state::ability::{Ability, Program, TargetSpec};
    for remove_target in [false, true] {
        let mut s = five_color_setup(&["Canyon Crawler", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let card = card_of(&s, ogre);
        let crawler = move_to_hand(&mut s, "Canyon Crawler");
        // TLA's printed Food-making abilities don't target. Put the real
        // trigger's Food instruction behind a required target for this case.
        let Ability::Triggered { program, .. } = &mut s.game_mut().state[crawler].abilities[0];
        let Program::Effects(effects) = program else {
            panic!("nonmodal trigger")
        };
        effects.insert(
            0,
            Effect::tap(ObjectSelector::target(TargetSpec::creature())),
        );
        cast_card(&mut s, crawler);
        spend_colorless(&mut s);
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(ogre)));
        if remove_target {
            move_card(&mut s, card, ZoneType::Hand);
        }
        settle(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(0, "Food Token").len(),
            usize::from(!remove_target)
        );
    }
}

// Release notes: tla/earthbend #2, #6 (CR 608.2b, 701.66a)
#[test]
fn earthbending_lesson_loses_its_target_and_does_not_return_a_bounced_land() {
    for before_resolution in [true, false] {
        let mut s = five_color_setup(&["Earthbending Lesson"]);
        let land = s.force_permanent_on_battlefield(0, "Forest");
        let card = card_of(&s, land);
        cast(&mut s, "Earthbending Lesson");
        assert!(s.choose_target(Target::Permanent(land)));
        spend_colorless(&mut s);
        if !before_resolution {
            settle(&mut s);
            assert!(is_land_creature(&s, land));
            assert_eq!(s.game().state.delayed_triggers.len(), 1);
        }
        move_card(&mut s, card, ZoneType::Hand);
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
        assert!(s.game().state.delayed_triggers.is_empty());
    }
}

// Release notes: tla/earthbend #3–4 (CR 701.66a, 305.6)
#[test]
fn earthbending_lesson_keeps_basic_forest_type_mana_and_no_color() {
    let mut s = five_color_setup(&["Earthbending Lesson"]);
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    cast(&mut s, "Earthbending Lesson");
    assert!(s.choose_target(Target::Permanent(forest)));
    settle(&mut s);
    let view = s.game().characteristics(forest);
    assert!(view.has_subtype("Forest"));
    assert!(view.colors.is_empty());
    assert!(view.keywords.has(Keyword::Haste));
    s.set_player_mana_pool(0, "");
    s.allow_priority_floats();
    crate::support::play::tap_for_mana(&mut s, forest);
    assert_eq!(pool(&s), &Mana::parse("G"));
}

// Release notes: tla/airbend #4 (CR 701.65a, 704.5d)
#[test]
fn glider_staff_airbent_token_ceases_to_exist() {
    let mut s = five_color_setup(&["Glider Staff"]);
    let token = s
        .game_mut()
        .create_token("token.ally", PlayerId(0))
        .unwrap();
    let object = card_of(&s, token);
    cast(&mut s, "Glider Staff");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(token)));
    settle(&mut s);
    assert_eq!(zone_of(&s, object), None);
    assert!(s.battlefield_permanents_named(0, "Ally Token").is_empty());
}

// Release notes: tla/airbend #2 (CR 701.65a, 118.9a, 118.9d)
#[test]
fn aang_airbends_firebending_lesson_and_its_owner_can_still_kick_it() {
    let mut s = five_color_setup(&["Aang, Swift Savior", "Firebending Lesson", "Craw Wurm"]);
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let wurm_card = card_of(&s, wurm);
    let lesson = cast(&mut s, "Firebending Lesson");
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert!(s.choose_target(Target::Permanent(wurm)));
    spend_colorless(&mut s);
    cast(&mut s, "Aang, Swift Savior");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::StackSpell(now(&s, lesson))));
    settle(&mut s);
    assert_eq!(zone_of(&s, lesson), Some(ZoneType::Exile));

    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    s.set_player_mana_pool(0, "6");
    cast_card(&mut s, lesson);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert!(s.choose_target(Target::Permanent(wurm)));
    assert!(top_spell(&s).kicked);
    assert_eq!(top_spell(&s).spent.total(), 6);
    settle(&mut s);
    assert_eq!(zone_of(&s, wurm_card), Some(ZoneType::Graveyard));
}

// Release notes: tla/airbend #2 (CR 118.9d, 701.65a)
#[test]
fn glider_staff_airbent_river_spirit_still_requires_waterbend() {
    let mut s = five_color_unfunded_setup(&["Glider Staff", "Benevolent River Spirit"]);
    let spirit = s.force_permanent_on_battlefield(0, "Benevolent River Spirit");
    let card = card_of(&s, spirit);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "2W");
    cast(&mut s, "Glider Staff");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(spirit)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    s.set_player_mana_pool(0, "2");
    assert!(
        !castable(&mut s, card),
        "the airbend cost alone is not enough"
    );
    s.set_player_mana_pool(0, "7");
    cast_card(&mut s, card);
    if s.action_space().kind == ActionSpaceKind::Waterbend {
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    }
    let paid = &top_spell(&s).spent;
    assert_eq!(paid.total(), 7);
    settle(&mut s);
    assert!(permanent_of(&s, card).is_some());
}

// Release notes: tla/waterbend #4 (CR 601.2g, 701.67a)
#[test]
fn beneath_a_waterbend_payment_mana_sources_cannot_also_contribute_a_tap() {
    use crate::support::play::tap_for_mana;
    let mut s =
        five_color_unfunded_setup(&["Benevolent River Spirit", "Bender's Waterskin", "Gray Ogre"]);
    let skin = s.force_permanent_on_battlefield(0, "Bender's Waterskin");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let treasure = s
        .game_mut()
        .create_token("token.treasure", PlayerId(0))
        .unwrap();
    s.set_player_mana_pool(0, "2UU");
    cast(&mut s, "Benevolent River Spirit");
    for source in [skin, treasure] {
        assert!(s.action_space().actions.iter().any(|action| matches!(
            action, Action::WaterbendTap { permanent, .. } if *permanent == source
        )));
    }
    tap_for_mana(&mut s, skin);
    tap_for_mana(&mut s, treasure);
    assert!(tapped(&s, skin));
    assert!(s
        .battlefield_permanents_named(0, "Treasure Token")
        .is_empty());
    assert!(!s.choose_waterbend_tap(skin));
    assert!(!s.choose_waterbend_tap(treasure));
    assert!(s.choose_waterbend_tap(ogre));
    pay_rest(&mut s);
    assert_eq!(top_spell(&s).spent.total(), 6);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Benevolent River Spirit")
            .len(),
        1
    );
}

// Release notes: tla/exhaust #3 (CR 602.2b, 603.3)
#[test]
fn hog_monkey_activation_trigger_goes_above_the_exhaust_ability() {
    use managym::state::{
        ability::{Ability, Actor, EffectValue, TriggerCondition},
        predicate::CardPredicate,
    };
    let mut s = five_color_setup(&["Hog-Monkey"]);
    let monkey = s.force_permanent_on_battlefield(0, "Hog-Monkey");
    // The Monkey's only activated ability is its exhaust ability. Watch the
    // activation through the standard activation event, with no tap cost.
    until_end_of_turn(
        &mut s,
        monkey,
        Modification::GrantTriggered(Box::new(Ability::Triggered {
            condition: TriggerCondition::ActivatesAbility {
                who: Actor::You,
                source: CardPredicate::subtype("Monkey"),
                exhaust_only: false,
                nonmana_only: false,
            },
            intervening_if: None,
            program: vec![Effect::draw_cards(EffectValue::Fixed(1))].into(),
        })),
    );
    s.set_player_mana_pool(0, "5");
    activate(&mut s, monkey, 0);
    spend_colorless(&mut s);
    let hand = hand(&s, 0).len();
    resolve_top(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
    assert_eq!(counters(&s, monkey), 0);
    settle(&mut s);
    assert_eq!(counters(&s, monkey), 2);
}

#[test]
fn oracle_cast_costs_add_taxes_before_reductions_without_changing_mana_value() {
    use managym::{
        flow::cast_permission::PlayGrant,
        state::{
            ability::Actor,
            cost_modification::{CostModification, CostSubject},
            permission::{PlayCost, PlayDuration, PlayTerms},
            predicate::CardPredicate,
        },
    };

    for (name, insufficient, mana, value) in [
        ("Allies at Last", "3", "G", 3),
        ("Serpent of the Pass", "3U", "UU", 7),
        ("Swampsnare Trap", "1B", "2B", 3),
    ] {
        let mut s = five_color_unfunded_setup(&[
            name,
            "Thalia, Guardian of Thraben",
            "Kyoshi Warriors",
            "Wind Drake",
            "Lightning Strike",
            "Earthbending Lesson",
        ]);
        let thalia = s.force_permanent_on_battlefield(1, "Thalia, Guardian of Thraben");
        let drake = s.force_permanent_on_battlefield(1, "Wind Drake");
        match name {
            "Allies at Last" => {
                for _ in 0..3 {
                    s.force_permanent_on_battlefield(0, "Kyoshi Warriors");
                }
            }
            "Serpent of the Pass" => {
                // Apply a creature tax using Thalia's existing cost rule.
                let object = card_of(&s, thalia);
                s.game_mut().state[object].statics = vec![CostModification::increase(
                    CostSubject::spells(CardPredicate::creature()),
                    ManaCost::parse("{1}"),
                )
                .who(Actor::AnyPlayer)
                .into()];
                for (spell, copies) in [("Lightning Strike", 4), ("Earthbending Lesson", 2)] {
                    for _ in 0..copies {
                        plant_in_graveyard(&mut s, 0, spell);
                    }
                }
            }
            _ => {}
        }
        let card = move_to_hand(&mut s, name);
        s.set_player_mana_pool(0, insufficient);
        assert!(!castable(&mut s, card), "{name}: still owes mana");
        if name == "Serpent of the Pass" {
            let mut alternative = s.clone();
            let exiled = move_card(&mut alternative, card, ZoneType::Exile);
            alternative
                .game_mut()
                .state
                .cast_permissions
                .grant(PlayGrant::new(
                    exiled,
                    PlayerId(0),
                    PlayDuration::ThisTurn,
                    PlayTerms {
                        cost: PlayCost::Mana(ManaCost::parse("{6}{U}")),
                        ..Default::default()
                    },
                ));
            alternative.set_player_mana_pool(0, "U");
            assert!(!castable(&mut alternative, exiled), "the tax still applies");
            alternative.set_player_mana_pool(0, "1U");
            cast_card(&mut alternative, exiled);
            let spell = top_spell(&alternative);
            assert_eq!(spell.spent.mana().len(), 2);
            assert_eq!(
                alternative.game().state[spell.object].mana_value_with_x(spell.x),
                7
            );
        }
        s.set_player_mana_pool(0, mana);
        cast_card(&mut s, card);
        if name == "Allies at Last" {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        if name != "Serpent of the Pass" {
            assert!(s.choose_target(Target::Permanent(drake)));
        }
        let spell = top_spell(&s);
        assert_eq!(
            spell.spent.mana().len(),
            Mana::parse(mana).total() as usize,
            "{name}"
        );
        assert_eq!(
            s.game().state[spell.object].mana_value_with_x(spell.x),
            value,
            "{name}"
        );
        assert_eq!(pool(&s).total(), 0);
    }
}

#[test]
fn oracle_momo_counts_the_first_flier_even_when_it_has_no_generic_cost() {
    let mut s =
        five_color_unfunded_setup(&["Momo, Friendly Flier", "Spectral Sailor", "Messenger Hawk"]);
    s.force_permanent_on_battlefield(0, "Momo, Friendly Flier");
    let sailor = move_to_hand(&mut s, "Spectral Sailor");
    let hawk = move_to_hand(&mut s, "Messenger Hawk");
    s.set_player_mana_pool(0, "1U");
    assert!(
        castable(&mut s, hawk),
        "would be discounted as the first flier"
    );
    s.set_player_mana_pool(0, "1");
    assert!(!castable(&mut s, sailor), "the blue cannot be discounted");
    s.set_player_mana_pool(0, "U");
    cast_card(&mut s, sailor);
    assert_eq!(top_spell(&s).spent.mana().len(), 1);
    settle(&mut s);
    s.set_player_mana_pool(0, "1U");
    assert!(
        !castable(&mut s, hawk),
        "the first flier consumed the discount"
    );
    s.set_player_mana_pool(0, "2U");
    assert!(castable(&mut s, hawk));
}

#[test]
fn oracle_free_cast_windows_waive_only_the_printed_cost_and_fix_mana_x_to_zero() {
    for source in [
        "Solstice Revelations",
        "Yue, the Moon Spirit",
        "Planetarium of Wan Shi Tong",
    ] {
        for name in [
            "Exsanguinate",
            "Altar's Reap",
            "Burst Lightning",
            "Alchemist's Retrieval",
        ] {
            let mut s = five_color_unfunded_setup(&[source, name, "Gray Ogre"]);
            s.game_mut().mana_payment[0] = ManaPayment::Auto;
            let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
            let ogre_card = card_of(&s, ogre);
            let card = match source {
                "Solstice Revelations" => {
                    let card = library_to_top(&mut s, 0, name);
                    for _ in 0..3 {
                        s.force_permanent_on_battlefield(0, "Mountain");
                    }
                    s.set_player_mana_pool(0, "2R");
                    cast(&mut s, source);
                    resolve_top(&mut s);
                    card
                }
                "Yue, the Moon Spirit" => {
                    let yue = s.force_permanent_on_battlefield(0, source);
                    clear_summoning_sickness(&mut s, yue);
                    let card = move_to_hand(&mut s, name);
                    s.set_player_mana_pool(0, "5");
                    activate(&mut s, yue, 0);
                    if s.action_space().kind == ActionSpaceKind::PayOrNot {
                        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
                    }
                    resolve_top(&mut s);
                    card
                }
                _ => {
                    let planetarium = s.force_permanent_on_battlefield(0, source);
                    let card = library_to_top(&mut s, 0, name);
                    planetarium_scry(&mut s, planetarium);
                    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
                    card
                }
            };
            // Give the caster enough mana to pay a normal or alternative cost.
            // The window still only grants the free route.
            s.set_player_mana_pool(0, "8UBR");
            assert_eq!(offered_cards(&s), [now(&s, card)], "{source} / {name}");
            let mut declined = s.clone();
            choose(&mut declined, |a| matches!(a, Action::Decline { .. }));
            assert_ne!(zone_of(&declined, card), Some(ZoneType::Stack));
            let card = now(&s, card);
            select_card(&mut s, card);
            match name {
                "Altar's Reap" => {
                    assert!(
                        offered_cards(&s).contains(&ogre_card),
                        "{source}: sacrifice is required"
                    );
                    assert_ne!(zone_of(&s, card), Some(ZoneType::Graveyard));
                    select_card(&mut s, ogre_card);
                    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Graveyard));
                }
                "Burst Lightning" => {
                    assert!(has_action(&s, |a| matches!(a, Action::PayCost { .. })));
                    assert!(has_action(&s, |a| matches!(a, Action::Decline { .. })));
                    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
                    target_opponent(&mut s);
                }
                "Alchemist's Retrieval" => {
                    assert_eq!(
                        s.action_space().kind,
                        ActionSpaceKind::ChooseTarget,
                        "{source}: no route choice"
                    );
                    assert!(s.choose_target(Target::Permanent(ogre)));
                }
                _ => assert_eq!(
                    s.action_space().kind,
                    ActionSpaceKind::Priority,
                    "{source}: no X choice"
                ),
            }
            let spell = top_spell(&s);
            assert_eq!(spell.object, now(&s, card));
            assert_eq!(spell.x, 0);
            assert_eq!(spell.profile, SpellProfile::Front);
            assert_eq!(
                spell.spent.mana().len(),
                if name == "Burst Lightning" { 4 } else { 0 }
            );
            assert_eq!(spell.kicked, name == "Burst Lightning");
            settle(&mut s);
            s.assert_life(1, if name == "Burst Lightning" { 16 } else { 20 });
        }
    }
}

#[test]
fn oracle_solstice_casts_during_resolution_without_ignoring_cast_restrictions() {
    for restricted in [false, true] {
        let mut s = five_color_unfunded_setup(&[
            "Solstice Revelations",
            "Gray Ogre",
            "Drannith Magistrate",
        ]);
        if restricted {
            s.force_permanent_on_battlefield(1, "Drannith Magistrate");
        }
        let ogre = library_to_top(&mut s, 0, "Gray Ogre");
        for _ in 0..4 {
            s.force_permanent_on_battlefield(0, "Mountain");
        }
        s.advance_to_active_step(1, StepKind::End);
        s.pass_priority();
        s.set_player_mana_pool(0, "2R");
        let card = move_to_hand(&mut s, "Solstice Revelations");
        cast_card(&mut s, card);
        resolve_top(&mut s);
        if restricted {
            assert_eq!(zone_of(&s, ogre), Some(ZoneType::Hand));
            continue;
        }
        let mut declined = s.clone();
        choose(&mut declined, |a| matches!(a, Action::Decline { .. }));
        declined.advance_to_active_step(0, StepKind::Main);
        assert_eq!(zone_of(&declined, ogre), Some(ZoneType::Hand));
        for mountain in declined.battlefield_permanents_named(0, "Mountain") {
            declined.game_mut().state.permanents[mountain]
                .as_mut()
                .unwrap()
                .tapped = true;
        }
        assert!(!castable(&mut declined, ogre));
        declined.set_player_mana_pool(0, "2R");
        assert!(
            castable(&mut declined, ogre),
            "only the ordinary paid cast remains"
        );

        let ogre = now(&s, ogre);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Stack));
        select_card(&mut s, ogre);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
        assert_eq!(zone_of(&s, ogre), Some(ZoneType::Stack));
        assert!(top_spell(&s).spent.is_empty());
        settle(&mut s);
        assert_eq!(zone_of(&s, ogre), Some(ZoneType::Battlefield));
    }
}

#[test]
fn oracle_foretell_with_priority_is_immediate_and_later_casts_follow_card_timing() {
    let mut s = five_color_unfunded_setup(&["Sozin's Comet", "Lightning Bolt"]);
    let comet = move_to_hand(&mut s, "Sozin's Comet");
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    // The catalog's foretold cards are sorceries. Exercise the other timing
    // branch with an actual instant granted the same foretell ability.
    s.game_mut().state[bolt]
        .statics
        .push(StaticAbility::Foretell(ManaCost::parse("{R}")));
    let trigger = move_to_hand(&mut s, "Lightning Bolt");
    s.set_player_mana_pool(0, "4R");
    cast_card(&mut s, trigger);
    target_opponent(&mut s);
    let stack_id = top_spell(&s).id;
    for card in [comet, bolt] {
        assert!(foretell_offered(&mut s, card));
        choose(
            &mut s,
            |a| matches!(a, Action::Foretell { object, .. } if *object == card),
        );
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
        let id = current_object(&s, card).id.0 as i32;
        assert!(Observation::for_player(s.game(), PlayerId(0))
            .agent_cards
            .iter()
            .any(|c| c.id == id && c.face_down));
        assert_eq!(s.game().state.stack_objects.len(), 1);
        assert_eq!(top_spell(&s).id, stack_id);
        assert_eq!(s.action_space().player, Some(PlayerId(0)));
    }
    settle(&mut s);
    s.set_player_mana_pool(0, "3RR");
    assert!(!castable(&mut s, comet));
    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();
    s.set_player_mana_pool(0, "2RR");
    let instant = now(&s, bolt);
    let comet = now(&s, comet);
    assert!(
        !castable(&mut s, comet),
        "sorcery on the other player's turn"
    );
    cast_card(&mut s, instant);
    target_opponent(&mut s);
    assert_eq!(top_spell(&s).cast_from, Some(ZoneType::Exile));
    assert_eq!(top_spell(&s).spent.mana().len(), 1);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "2R");
    assert!(
        castable(&mut s, comet),
        "sorcery on its owner's next main phase"
    );
}

#[test]
fn oracle_foretell_combines_with_additional_costs_but_not_cleave() {
    use managym::state::{
        ability::PaymentCost,
        card::{AdditionalCost, SacrificeCost},
        predicate::CardPredicate,
    };

    let mut s =
        five_color_unfunded_setup(&["Alchemist's Retrieval", "Gray Ogre", "Trusty Boomerang"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let card = move_to_hand(&mut s, "Alchemist's Retrieval");
    s.game_mut().state[card]
        .statics
        .push(StaticAbility::Foretell(ManaCost::parse("{U}")));
    s.set_player_mana_pool(0, "2");
    assert!(foretell_offered(&mut s, card));
    choose(
        &mut s,
        |a| matches!(a, Action::Foretell { object, .. } if *object == card),
    );
    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();

    let card = now(&s, card);
    s.game_mut().state[card].additional_costs.extend([
        AdditionalCost::Pay(PaymentCost::Sacrifice(SacrificeCost {
            count: 1,
            predicate: CardPredicate::creature(),
            another: false,
            attached_to_source: false,
        })),
        AdditionalCost::kicker(ManaCost::parse("{2}")),
    ]);
    let target = s.force_permanent_on_battlefield(0, "Trusty Boomerang");
    s.set_player_mana_pool(0, "3UU");
    assert!(!castable(&mut s, card), "no creature to sacrifice");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre = card_of(&s, ogre);
    assert!(castable(&mut s, card));
    let profiles = crate::support::play::cast_profiles(&mut s, card);
    assert_eq!(
        profiles,
        [SpellProfile::Front],
        "foretell cannot also use cleave"
    );
    cast_card(&mut s, card);
    assert!(has_action(&s, |a| matches!(a, Action::Decline { .. })));
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert_eq!(
        s.action_space().kind,
        ActionSpaceKind::ChooseTarget,
        "{:?}",
        s.action_space().actions,
    );
    assert!(s.choose_target(Target::Permanent(target)));
    if s.action_space().kind == ActionSpaceKind::LookAndSelect {
        select_card(&mut s, ogre);
    }
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
    let spell = top_spell(&s);
    assert!(spell.kicked);
    assert_eq!(spell.spent.mana().len(), 3, "foretell plus kicker");
}

#[test]
fn oracle_roku_grants_paid_spells_and_normal_land_plays_even_after_leaving() {
    let mut s = five_color_unfunded_setup(&["The Legend of Roku", "Gray Ogre", "Lightning Bolt"]);
    let ogre = library_to_top(&mut s, 0, "Gray Ogre");
    let forest = library_to_top(&mut s, 0, "Forest");
    let saga = enter_saga(&mut s, "The Legend of Roku");
    let saga = card_of(&s, saga);
    move_card(&mut s, saga, ZoneType::Graveyard);
    let (ogre, forest) = (now(&s, ogre), now(&s, forest));

    let has_land_play = |s: &Scenario| {
        has_action(
            s,
            |a| matches!(a, Action::PlayLand { object, .. } if *object == forest),
        )
    };
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    s.set_player_mana_pool(0, "2RR");
    cast_card(&mut s, bolt);
    target_opponent(&mut s);
    assert!(!has_land_play(&s));
    assert!(!can_cast(&s, ogre));
    settle(&mut s);

    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    s.set_player_mana_pool(0, "2R");
    assert!(!castable(&mut s, ogre), "creature timing still applies");
    assert!(!has_land_play(&s), "a land still needs your main phase");
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert!(!castable(&mut s, ogre), "the cast still needs mana");
    s.set_player_mana_pool(0, "2R");
    cast_card(&mut s, ogre);
    assert_eq!(top_spell(&s).spent.mana().len(), 3);
    settle(&mut s);
    choose(
        &mut s,
        |a| matches!(a, Action::PlayLand { object, .. } if *object == forest),
    );
    assert_eq!(zone_of(&s, forest), Some(ZoneType::Battlefield));
}

#[test]
fn oracle_ember_island_copies_entry_triggers_and_replacements() {
    use crate::support::play::choose_entry_value;

    let mut s = five_color_unfunded_setup(&[
        "Ember Island Production",
        "Helpful Hunter",
        "Mossborn Hydra",
        "Adaptive Automaton",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let hunter = s.force_permanent_on_battlefield(0, "Helpful Hunter");
    let hydra = s.force_permanent_on_battlefield(0, "Mossborn Hydra");
    set_counters(&mut s, hydra, CounterKind::PlusOnePlusOne, 3);
    s.set_player_mana_pool(0, "3");
    let automaton = cast(&mut s, "Adaptive Automaton");
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Elf");
    let automaton = permanent_of(&s, automaton).unwrap();

    for target in [hunter, hydra, automaton] {
        s.set_player_mana_pool(0, "3UU");
        let production = cast(&mut s, "Ember Island Production");
        choose_mode(&mut s, 0);
        assert!(s.choose_target(Target::Permanent(target)));
        let hand_before = hand(&s, 0).len();
        resolve_top(&mut s);
        let name = s.game().state[card_of(&s, target)].name.clone();
        if target == automaton {
            assert_eq!(zone_of(&s, production), Some(ZoneType::Stack));
            choose_entry_value(&mut s, "Goblin");
        }
        let token = s
            .battlefield_permanents_named(0, &name)
            .into_iter()
            .find(|id| *id != target)
            .unwrap();
        if target == hunter {
            assert_eq!(hand(&s, 0).len(), hand_before);
            assert_eq!(
                s.game().state.stack_objects.last().unwrap().source_object(),
                Some(card_of(&s, token))
            );
            resolve_top(&mut s);
            assert_eq!(hand(&s, 0).len(), hand_before + 1);
        } else if target == hydra {
            assert_eq!(counters_of(&s, token, CounterKind::PlusOnePlusOne), 1);
        } else {
            let view = s.game().characteristics(token);
            assert!(view.has_subtype("Goblin"));
            assert!(!view.has_subtype("Elf"), "a fresh entry choice");
        }
        assert_eq!(zone_of(&s, production), Some(ZoneType::Graveyard));
    }
}

#[test]
fn oracle_ember_island_excludes_noncopy_changes_and_attachments() {
    let mut s = five_color_unfunded_setup(&[
        "Ember Island Production",
        "Gray Ogre",
        "Avatar Destiny",
        "Trusty Boomerang",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let aura = enchant(&mut s, "Avatar Destiny", "2GG", ogre);
    let equipment = s.force_permanent_on_battlefield(0, "Trusty Boomerang");
    s.set_player_mana_pool(0, "1");
    equip(&mut s, equipment, ogre);
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 2);
    until_end_of_turn(&mut s, ogre, Modification::pump(3, 1));
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::AddTypes(vec![CardType::Artifact]),
    );
    until_end_of_turn(&mut s, ogre, Modification::SetColors([Color::Green].into()));

    s.set_player_mana_pool(0, "3UU");
    cast(&mut s, "Ember Island Production");
    choose_mode(&mut s, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let copy = s
        .battlefield_permanents_named(0, "Gray Ogre")
        .into_iter()
        .find(|id| *id != ogre)
        .unwrap();
    assert!(!tapped(&s, copy));
    assert_eq!(counters(&s, copy), 0);
    let view = s.game().characteristics(copy);
    assert_eq!(view.pt(), (4, 4));
    assert!(view.has_subtype("Hero") && view.has_subtype("Ogre"));
    assert!(!view.has_subtype("Avatar"));
    assert!(!view.types.is_artifact());
    assert_eq!(view.colors, [Color::Red].into());
    assert!(view.activated_abilities.is_empty());
    assert!(!view.is_legendary);
    for attachment in [aura, equipment] {
        assert_eq!(
            permanent(&s, attachment).attached_object(),
            Some(card_of(&s, ogre))
        );
    }
}

#[test]
fn oracle_phoenix_fleet_copies_copiable_exceptions_but_not_damage_counters_or_crew() {
    let mut s = five_color_unfunded_setup(&[
        "Phoenix Fleet Airship",
        "Ember Island Production",
        "Gray Ogre",
    ]);
    let airship = s.force_permanent_on_battlefield(1, "Phoenix Fleet Airship");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    // A crewed enemy Vehicle is a legal target for the 2/2 copy mode.
    until_end_of_turn(&mut s, airship, Modification::BecomeCreature);
    s.set_player_mana_pool(0, "3UU");
    cast(&mut s, "Ember Island Production");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(airship)));
    settle(&mut s);
    let source = airships(&s)[0];
    assert_eq!(current_object(&s, card_of(&s, source)).power, Some(2));

    sacrifice_a_clue(&mut s);
    activate(&mut s, source, 0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    crew_with(&mut s, ogre);
    settle(&mut s);
    set_counters(&mut s, source, CounterKind::PlusOnePlusOne, 2);
    until_end_of_turn(&mut s, source, Modification::pump(2, 3));
    until_end_of_turn(
        &mut s,
        source,
        Modification::SetColors([Color::Green].into()),
    );
    s.game_mut().state.permanents[source]
        .as_mut()
        .unwrap()
        .damage = 3;
    assert_eq!(s.game().characteristics(source).pt(), (6, 7));

    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    let token = airships(&s).into_iter().find(|id| *id != source).unwrap();
    assert_eq!(counters(&s, token), 0);
    assert_eq!(permanent(&s, token).damage, 0);
    let view = s.game().characteristics(token);
    assert!(!view.is_creature());
    assert_eq!(view.colors, [Color::Black].into());
    let card = current_object(&s, card_of(&s, token));
    assert_eq!(
        (card.power, card.toughness),
        (Some(2), Some(2)),
        "the earlier copy's 2/2 exception survives instead of the printed 4/4",
    );
}

#[test]
fn oracle_spell_copy_triggers_and_copies_resolve_before_or_without_the_original() {
    for source in ["Fire Lord Azula", "Jeong Jeong, the Deserter"] {
        for countered in [false, true] {
            let mut s = five_color_setup(&[source, "Yip Yip!", "Gray Ogre", "Counterspell"]);
            s.game_mut().mana_payment = [ManaPayment::Auto; 2];
            let source_perm = s.force_permanent_on_battlefield(0, source);
            let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
            if source == "Fire Lord Azula" {
                clear_summoning_sickness(&mut s, source_perm);
                s.advance_to_active_step(0, StepKind::DeclareAttackers);
                attack_with(&mut s, source_perm);
                settle(&mut s);
            } else {
                activate(&mut s, source_perm, 0);
                settle(&mut s);
            }
            s.set_player_mana_pool(0, "W");
            let original = cast(&mut s, "Yip Yip!");
            assert!(s.choose_target(Target::Permanent(ogre)));
            let copy_trigger = s.game().state.stack_objects.last().unwrap().id();
            assert!(matches!(
                s.game().state.stack_objects.as_slice(),
                [StackObject::Spell(_), StackObject::TriggeredAbility(_)]
            ));
            if countered {
                let counter = move_from_library(&mut s, 1, "Counterspell", ZoneType::Hand);
                s.pass_priority();
                s.set_player_mana_pool(1, "UU");
                cast_card(&mut s, counter);
                let spell_object = now(&s, original);
                assert!(s.choose_target(Target::StackSpell(spell_object)));
                resolve_top(&mut s);
                assert_eq!(zone_of(&s, original), Some(ZoneType::Graveyard));
                assert_eq!(s.game().state.stack_objects.len(), 1);
            }
            assert_eq!(
                s.game().state.stack_objects.last().unwrap().id(),
                copy_trigger
            );
            resolve_top(&mut s);
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
            let copy = top_spell(&s).object;
            assert_eq!(s.game().state[copy].kind(), ObjectKind::Copy);
            assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
            resolve_top(&mut s);
            assert_eq!(s.game().characteristics(ogre).pt(), (4, 4));
            if !countered {
                assert_eq!(top_spell(&s).object, now(&s, original));
                resolve_top(&mut s);
            }
            assert_eq!(
                s.game().characteristics(ogre).pt(),
                if countered { (4, 4) } else { (6, 6) }
            );
        }
    }
}

#[test]
fn oracle_firebender_ascension_copies_the_chosen_mode_above_the_original() {
    let mut s =
        five_color_unfunded_setup(&["Firebender Ascension", "Appa, Loyal Sky Bison", "Gray Ogre"]);
    let ascension = s.force_permanent_on_battlefield(0, "Firebender Ascension");
    set_counters(&mut s, ascension, CounterKind::Quest, 3);
    let appa = s.force_permanent_on_battlefield(0, "Appa, Loyal Sky Bison");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let target = card_of(&s, ogre);
    attack_until_decision(&mut s, &[appa]);
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(ogre)));
    let [StackObject::TriggeredAbility(original), StackObject::TriggeredAbility(copying)] =
        s.game().state.stack_objects.as_slice()
    else {
        panic!("expected Appa, then Ascension")
    };
    let (original, copying) = (original.id, copying.id);
    assert_ne!(original, copying);
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert!(s.take_action_by_type(ActionType::PayCost));
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    assert_eq!(
        s.action_space().kind,
        ActionSpaceKind::Priority,
        "no new modal choice"
    );
    let [StackObject::TriggeredAbility(bottom), StackObject::TriggeredAbility(copy)] =
        s.game().state.stack_objects.as_slice()
    else {
        panic!("expected Appa and its copy")
    };
    assert_eq!(bottom.id, original);
    assert_eq!(copy.chosen_modes, [1]);
    assert_ne!(copy.id, original);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, target), Some(ZoneType::Exile));
    assert_eq!(s.game().state.stack_objects.last().unwrap().id(), original);
    settle(&mut s);
    assert_eq!(zone_of(&s, target), Some(ZoneType::Exile));
}

#[test]
fn oracle_base_pt_settings_follow_timestamps_but_bonuses_and_switches_use_later_layers() {
    let pump = Modification::ModifyPt {
        power: 2,
        toughness: 1,
    };
    for pump_first in [false, true] {
        let mut s = five_color_unfunded_setup(&[
            "Turtle-Duck",
            "Katara, Water Tribe's Hope",
            "The Mechanist, Aerial Artisan",
        ]);
        let duck = s.force_permanent_on_battlefield(0, "Turtle-Duck");
        let katara = s.force_permanent_on_battlefield(0, "Katara, Water Tribe's Hope");
        let mechanist = s.force_permanent_on_battlefield(0, "The Mechanist, Aerial Artisan");
        clear_summoning_sickness(&mut s, mechanist);
        let thopter = s
            .game_mut()
            .create_token("token.thopter_1_1_c_flying", PlayerId(0))
            .unwrap();
        for id in [duck, thopter] {
            until_end_of_turn(
                &mut s,
                id,
                Modification::SetBasePt {
                    power: Some(8),
                    toughness: Some(4),
                },
            );
            if pump_first {
                until_end_of_turn(&mut s, id, pump.clone());
                add_counters(&mut s, id, CounterKind::PlusOnePlusOne, 1);
            }
        }
        if pump_first {
            until_end_of_turn(&mut s, thopter, Modification::SwitchPt);
        }
        s.set_player_mana_pool(0, "5");
        activate(&mut s, duck, 0);
        settle(&mut s);
        activate(&mut s, mechanist, 0);
        assert!(s.choose_target(Target::Permanent(thopter)));
        settle(&mut s);
        for id in [duck, thopter] {
            if !pump_first {
                until_end_of_turn(&mut s, id, pump.clone());
                add_counters(&mut s, id, CounterKind::PlusOnePlusOne, 1);
            }
        }
        assert_eq!(s.game().characteristics(duck).pt(), (7, 6));
        assert!(keywords(&s, duck).has(Keyword::Trample));
        if !pump_first {
            assert_eq!(s.game().characteristics(thopter).pt(), (6, 3));
            until_end_of_turn(&mut s, thopter, Modification::SwitchPt);
        }
        assert_eq!(s.game().characteristics(thopter).pt(), (3, 6));
        activate(&mut s, katara, 0);
        choose_mode(&mut s, 2);
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        settle(&mut s);
        assert_eq!(s.game().characteristics(duck).pt(), (5, 4));
        assert_eq!(s.game().characteristics(thopter).pt(), (4, 5));
    }
}

#[test]
fn oracle_mechanist_keeps_noncreature_traits_and_can_attack_with_an_older_clue() {
    let mut s = combat_priority_setup(&["The Mechanist, Aerial Artisan"]);
    let name = "The Mechanist, Aerial Artisan";
    let clue = s
        .game_mut()
        .create_token("token.clue", PlayerId(0))
        .unwrap();
    // A legendary Clue distinguishes retaining supertypes from just retaining
    // its artifact type. The investigate activation is the original ability.
    let object = card_of(&s, clue);
    s.game_mut().state[object]
        .supertypes
        .push("Legendary".into());
    let mechanist = s.force_permanent_on_battlefield(0, name);
    // Let the Mechanist and the first Clue start a turn under our control.
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    let fresh = s
        .game_mut()
        .create_token("token.clue", PlayerId(0))
        .unwrap();
    activate(&mut s, mechanist, 0);
    assert!(s.choose_target(Target::Permanent(clue)));
    settle(&mut s);
    s.game_mut().state.permanents[mechanist]
        .as_mut()
        .unwrap()
        .tapped = false;
    activate(&mut s, mechanist, 0);
    assert!(s.choose_target(Target::Permanent(fresh)));
    settle(&mut s);
    let view = s.game().characteristics(clue);
    assert!(view.types.is_artifact() && view.is_creature() && view.is_legendary);
    assert!(view.has_subtype("Clue") && view.has_subtype("Construct"));
    assert_eq!(view.pt(), (3, 1));
    assert!(view.keywords.has(Keyword::Flying));
    s.set_player_mana_pool(0, "2");
    assert!(offers_ability(&mut s, clue, 0), "keeps its Clue ability");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert!(offered_in_combat(&s, clue));
    assert!(!offered_in_combat(&s, fresh));
}

#[test]
fn oracle_zhao_removes_land_entry_triggers_but_not_names_or_supertypes() {
    for conquered in [false, true] {
        let mut s = five_color_unfunded_setup(&[
            "Zhao, the Moon Slayer",
            "Rumble Arena",
            "Eye of Ugin",
            "Abandoned Air Temple",
            "Lightning Bolt",
        ]);
        let zhao = s.force_permanent_on_battlefield(1, "Zhao, the Moon Slayer");
        let eye = s.force_permanent_on_battlefield(0, "Eye of Ugin");
        let temple_id = s.force_permanent_on_battlefield(0, "Abandoned Air Temple");
        let temple = card_of(&s, temple_id);
        s.game_mut().state[temple]
            .subtypes
            .extend(["Forest".into(), "Island".into()]);
        set_counters(&mut s, zhao, CounterKind::Conqueror, i32::from(conquered));
        let arena = play_land(&mut s, "Rumble Arena");
        assert!(tapped(&s, arena));
        if !conquered {
            pass_until(&mut s, ActionSpaceKind::Scry);
        } else {
            assert!(s.game().state.pending_triggers.is_empty());
            assert!(s.game().state.stack_objects.is_empty());
        }
        settle(&mut s);
        let view = s.game().characteristics(eye);
        assert!(view.is_legendary);
        assert_eq!(view.name, "Eye of Ugin");
        assert_eq!(view.has_subtype("Mountain"), conquered);
        let view = s.game().characteristics(temple_id);
        assert_eq!(view.name, "Abandoned Air Temple");
        assert_eq!(view.has_subtype("Mountain"), conquered);
        assert_eq!(view.has_subtype("Forest"), !conquered);
        assert_eq!(view.has_subtype("Island"), !conquered);
        if conquered {
            s.game_mut().state.permanents[temple_id]
                .as_mut()
                .unwrap()
                .tapped = true;
            s.game_mut().state.permanents[eye].as_mut().unwrap().tapped = false;
            let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
            cast_card(&mut s, bolt);
            target_opponent(&mut s);
            settle(&mut s);
            assert!(tapped(&s, eye), "the named legendary Mountain supplied red");
            s.assert_life(1, 17);
        }
    }
}

#[test]
fn oracle_cdas_apply_off_the_battlefield_and_use_the_current_controller_on_it() {
    let mut s = five_color_unfunded_setup(&[
        "Suki, Kyoshi Warrior",
        "Toph, the Blind Bandit",
        "Gray Ogre",
    ]);
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    set_counters(&mut s, forest, CounterKind::PlusOnePlusOne, 3);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let enemy = s.force_permanent_on_battlefield(1, "Forest");
    set_counters(&mut s, enemy, CounterKind::PlusOnePlusOne, 6);
    for (name, off_board, on_board, cost) in [
        ("Suki, Kyoshi Warrior", 1, 2, "2GG"),
        ("Toph, the Blind Bandit", 3, 3, "2G"),
    ] {
        let object = library_card(&s, 0, name);
        assert_eq!(s.game().object_pt(object).0, off_board);
        for zone in [ZoneType::Graveyard, ZoneType::Exile, ZoneType::Hand] {
            s.game_mut().state.place_object(object, PlayerId(0), zone);
            assert_eq!(s.game().object_pt(object).0, off_board, "{name}: {zone:?}");
        }
        s.set_player_mana_pool(0, cost);
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, object);
        assert_eq!(
            s.game().object_pt(now(&s, object)).0,
            off_board,
            "{name}: stack"
        );
        resolve_top(&mut s);
        let id = permanent_of(&s, object).unwrap();
        assert_eq!(
            s.game().characteristics(id).power,
            on_board,
            "{name}: battlefield"
        );
        move_card(&mut s, object, ZoneType::Exile);
        settle(&mut s);
    }
}

#[test]
fn oracle_kyoshi_adds_island_mana_without_removing_types_or_abilities() {
    let mut s = five_color_setup(&["The Legend of Kyoshi", "Rumble Arena", "Unsummon"]);
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    let arena = s.force_permanent_on_battlefield(0, "Rumble Arena");
    // An existing non-Island land type and Arena's printed activated ability.
    let object = card_of(&s, arena);
    s.game_mut().state[object].subtypes.push("Forest".into());
    enter_saga(&mut s, "The Legend of Kyoshi");
    next_main_phase(&mut s);
    assert!(s.choose_target(Target::Permanent(arena)));
    settle(&mut s);
    next_main_phase(&mut s);
    settle(&mut s);
    let kyoshi = s.battlefield_permanents_named(0, "Avatar Kyoshi")[0];
    let kyoshi = card_of(&s, kyoshi);
    move_card(&mut s, kyoshi, ZoneType::Exile);
    let view = s.game().characteristics(arena);
    assert!(view.has_subtype("Forest") && view.has_subtype("Island"));
    assert!(!s.game().characteristics(forest).has_subtype("Island"));
    assert!(view.keywords.has(Keyword::Vigilance));
    s.set_player_mana_pool(0, "1");
    assert!(
        !s.game()
            .characteristics(arena)
            .activated_abilities
            .is_empty(),
        "keeps its original activated ability"
    );
    // With no mana to spend on Arena's filter, only the intrinsic Island
    // ability can pay for Unsummon.
    s.set_player_mana_pool(0, "");
    let spell = force_new_card_in_hand(&mut s, 0, "Unsummon");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, spell));
}

#[test]
fn oracle_earthen_ally_counts_the_five_colors_once_each() {
    let mut s =
        five_color_unfunded_setup(&["Earthen Ally", "Toph, the First Metalbender", "Gray Ogre"]);
    let ally = s.force_permanent_on_battlefield(0, "Earthen Ally");
    let colors = s.force_permanent_on_battlefield(0, "Toph, the First Metalbender");
    let colorless = s.force_permanent_on_battlefield(0, "Earthen Ally");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    until_end_of_turn(
        &mut s,
        colorless,
        Modification::SetColors(Default::default()),
    );
    assert_eq!(
        s.game().characteristics(ally).pt(),
        (3, 2),
        "duplicate green and non-Allies do not count"
    );
    until_end_of_turn(
        &mut s,
        colors,
        Modification::AddColors([Color::Blue, Color::Black].into()),
    );
    assert_eq!(s.game().characteristics(ally).pt(), (5, 2));
    until_end_of_turn(
        &mut s,
        colorless,
        Modification::SetColors(Color::COLORS.into_iter().collect()),
    );
    assert_eq!(
        s.game().characteristics(ally).pt(),
        (5, 2),
        "five colors is the maximum"
    );
}

#[test]
fn oracle_attacking_tokens_choose_their_defender_without_being_declared() {
    use managym::flow::combat::AttackTarget;
    for source in ["Suki, Kyoshi Warrior", "Fire Navy Trebuchet"] {
        let jace = "The Theorist, Jace Beleren";
        let mut s = combat_priority_setup(&[source, "Team Avatar", "Gray Ogre", jace]);
        s.force_permanent_on_battlefield(0, "Team Avatar");
        let permanent = s.force_permanent_on_battlefield(0, source);
        let attacker = if source == "Suki, Kyoshi Warrior" {
            permanent
        } else {
            s.force_permanent_on_battlefield(0, "Gray Ogre")
        };
        let planeswalker = s.force_permanent_on_battlefield(1, jace);
        set_counters(&mut s, planeswalker, CounterKind::Loyalty, 4);
        let defender = card_of(&s, planeswalker);
        clear_summoning_sickness(&mut s, attacker);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        choose(&mut s, |a| {
            matches!(a, Action::DeclareAttacker {
            permanent, attack: Some(AttackTarget::Player(PlayerId(1))), ..
        } if *permanent == attacker)
        });
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert_eq!(s.action_space().player, Some(PlayerId(0)));
        assert!(offered_targets(&s).contains(&Target::Player(PlayerId(1))));
        assert!(offered_targets(&s).contains(&Target::Permanent(planeswalker)));
        assert!(s.choose_target(Target::Permanent(planeswalker)));
        settle(&mut s);
        let token = battlefield_token(&s, 0);
        let combat = s.game().state.combat.as_ref().unwrap();
        assert_eq!(
            combat.defender(attacker),
            Some(AttackTarget::Player(PlayerId(1)))
        );
        assert_eq!(
            combat.defender(token),
            Some(AttackTarget::Permanent(defender))
        );
        assert!(tapped(&s, token));
        assert_eq!(
            s.game().characteristics(token).power,
            if source == "Suki, Kyoshi Warrior" {
                1
            } else {
                2
            }
        );
        // Team Avatar rewards the declared attacker, not the creature that entered attacking.
        assert!(s.game().characteristics(attacker).power > 2);
    }
}

#[test]
fn oracle_losing_attack_eligibility_does_not_remove_a_declared_attacker() {
    let mut s = combat_priority_setup(&["Platypus-Bear", "Abandon Attachments"]);
    let bear = s.force_permanent_on_battlefield(0, "Platypus-Bear");
    clear_summoning_sickness(&mut s, bear);
    let lesson = plant_in_graveyard(&mut s, 0, "Abandon Attachments");
    declare_attackers(&mut s, &[bear]);
    assert!(permanent(&s, bear).attacking);
    move_card(&mut s, lesson, ZoneType::Exile);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    assert!(permanent(&s, bear).attacking);
    assert_eq!(s.life(1), 20 - s.game().characteristics(bear).power);
}

#[test]
fn oracle_only_the_original_declaration_counts_as_attacking_alone() {
    let mut s = combat_priority_setup(&["Team Avatar", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Team Avatar");
    let stays = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let goes = s.force_permanent_on_battlefield(0, "Gray Ogre");
    for id in [stays, goes] {
        clear_summoning_sickness(&mut s, id);
    }
    declare_attackers(&mut s, &[stays, goes]);
    assert!(s.game().state.stack_objects.is_empty());
    let goes = card_of(&s, goes);
    move_card(&mut s, goes, ZoneType::Hand);
    settle(&mut s);
    assert!(permanent(&s, stays).attacking);
    assert_eq!(s.game().characteristics(stays).pt(), (2, 2));
}

#[test]
fn oracle_unblockable_effects_cannot_undo_an_existing_block() {
    for (name, disciple) in [
        ("Gray Ogre", true),
        ("June, Bounty Hunter", false),
        ("Otter-Penguin", false),
    ] {
        let mut s = combat_priority_setup(&[name, "Deserter's Disciple", "Craw Wurm"]);
        let attacker = s.force_permanent_on_battlefield(0, name);
        let blocker = s.force_permanent_on_battlefield(1, "Craw Wurm");
        let source = disciple.then(|| s.force_permanent_on_battlefield(0, "Deserter's Disciple"));
        clear_summoning_sickness(&mut s, attacker);
        if let Some(source) = source {
            clear_summoning_sickness(&mut s, source);
        }
        declare_attackers(&mut s, &[attacker]);
        block_with(&mut s, blocker, attacker);
        assert!(s.game().state.combat.as_ref().unwrap().is_blocked(attacker));
        if let Some(source) = source {
            activate(&mut s, source, 0);
            if s.action_space().kind == ActionSpaceKind::ChooseTarget {
                assert!(s.choose_target(Target::Permanent(attacker)));
            }
        } else {
            s.game_mut().draw_cards(PlayerId(0), 2);
            resolve_until_priority(&mut s);
        }
        settle(&mut s);
        if name != "June, Bounty Hunter" {
            assert!(s.game().cant_be_blocked(attacker), "{name}");
        }
        assert!(s.game().state.combat.as_ref().unwrap().is_blocked(attacker));
        s.advance_to_active_step(0, StepKind::EndOfCombat);
        s.assert_life(1, 20);
    }
}

#[test]
fn oracle_second_draw_counts_earlier_draws_but_never_catches_up() {
    for arrives_after in [1, 2] {
        let mut s = five_color_setup(&["Knowledge Seeker", "Raven Eagle", "Tiger-Seal", "Wolfbat"]);
        for _ in 0..arrives_after {
            s.game_mut().draw_cards(PlayerId(0), 1);
            s.game_mut().scenario_refresh_priority().unwrap();
            settle(&mut s);
            s.assert_life(1, 20);
        }

        let fox = s.force_permanent_on_battlefield(0, "Knowledge Seeker");
        s.force_permanent_on_battlefield(0, "Raven Eagle");
        let tiger = s.force_permanent_on_battlefield(0, "Tiger-Seal");
        s.game_mut().state.permanents[tiger]
            .as_mut()
            .unwrap()
            .tapped = true;
        let bat = plant_in_graveyard(&mut s, 0, "Wolfbat");
        for draw in (arrives_after + 1)..=4 {
            s.game_mut().draw_cards(PlayerId(0), 1);
            s.game_mut().scenario_refresh_priority().unwrap();
            s.advance_until(
                |s| {
                    s.action_space().kind == ActionSpaceKind::PayOrNot
                        || (s.action_space().kind == ActionSpaceKind::Priority
                            && s.game().state.pending_triggers.is_empty()
                            && s.game().state.stack_objects.is_empty())
                },
                "second-draw triggers or Wolfbat payment".into(),
            );
            assert_eq!(
                s.action_space().kind == ActionSpaceKind::PayOrNot,
                draw == 2,
                "draw {draw}"
            );
            if draw == 2 {
                assert!(s.take_action_by_type(ActionType::PayCost));
            }
            settle(&mut s);
            assert_eq!(counters(&s, fox), i32::from(arrives_after == 1));
            assert_eq!(s.life(1), 20 - i32::from(arrives_after == 1));
            assert_eq!(tapped(&s, tiger), draw != 2);
            assert_eq!(
                zone_of(&s, bat),
                Some(if draw == 2 {
                    ZoneType::Battlefield
                } else {
                    ZoneType::Graveyard
                })
            );
            if draw == 2 {
                // A repeat trigger would have something observable to do.
                s.game_mut().state.permanents[tiger]
                    .as_mut()
                    .unwrap()
                    .tapped = true;
                let returned = permanent_of(&s, bat).unwrap();
                set_counters(&mut s, returned, CounterKind::Finality, 0);
                move_card(&mut s, bat, ZoneType::Graveyard);
            }
        }
    }
}

#[test]
fn oracle_hawk_and_unagi_count_draws_not_cards_put_into_hand() {
    let mut s = five_color_setup(&[
        "Messenger Hawk",
        "Master Piandao",
        "Abandon Attachments",
        "The Unagi of Kyoshi Island",
    ]);
    s.force_permanent_on_battlefield(1, "The Unagi of Kyoshi Island");
    let hawk = s.force_permanent_on_battlefield(0, "Messenger Hawk");
    let master = s.force_permanent_on_battlefield(0, "Master Piandao");
    clear_summoning_sickness(&mut s, master);
    let top = pin_top(
        &mut s,
        &["Abandon Attachments", "Forest", "Island", "Swamp"],
    );
    let theirs = s.zone_size(1, ZoneType::Hand);
    declare_attackers(&mut s, &[master]);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, top[0]);
    settle(&mut s);
    assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Hand));
    s.game_mut().draw_cards(PlayerId(0), 1);
    resolve_until_priority(&mut s);
    assert_eq!(s.zone_size(1, ZoneType::Hand), theirs);
    assert_eq!(s.game().characteristics(hawk).power, 1);
    s.game_mut().draw_cards(PlayerId(0), 1);
    resolve_until_priority(&mut s);
    assert_eq!(s.zone_size(1, ZoneType::Hand), theirs + 2);
    let late_hawk = s.force_permanent_on_battlefield(0, "Messenger Hawk");
    for id in [hawk, late_hawk] {
        assert_eq!(s.game().characteristics(id).power, 3);
    }

    for unagi_arrives_after in [1, 2] {
        let mut s = five_color_setup(&["Ancestral Recall", "The Unagi of Kyoshi Island"]);
        let recall = force_new_card_in_hand(&mut s, 0, "Ancestral Recall");
        s.game_mut().draw_cards(PlayerId(1), unagi_arrives_after);
        settle(&mut s);
        s.force_permanent_on_battlefield(0, "The Unagi of Kyoshi Island");
        let theirs = s.zone_size(1, ZoneType::Hand);
        let yours = s.zone_size(0, ZoneType::Hand) - 1; // casting Recall
        s.set_player_mana_pool(0, "U");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, recall);
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        resolve_top(&mut s);
        assert_eq!(s.zone_size(1, ZoneType::Hand), theirs + 3);
        assert_eq!(s.zone_size(0, ZoneType::Hand), yours);
        assert_eq!(
            s.game().state.stack_objects.len(),
            usize::from(unagi_arrives_after == 1)
        );
        settle(&mut s);
        assert_eq!(
            s.zone_size(0, ZoneType::Hand),
            yours + if unagi_arrives_after == 1 { 2 } else { 0 }
        );
    }
}

#[test]
fn oracle_departed_iceberg_does_not_exile_its_target() {
    let mut s = five_color_setup(&["Aang's Iceberg", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let object = card_of(&s, ogre);
    let iceberg = enter_battlefield(&mut s, "Aang's Iceberg");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    if s.action_space().player == Some(PlayerId(1)) {
        s.pass_priority();
    }
    s.set_player_mana_pool(0, "3");
    activate(&mut s, iceberg, 0);
    if s.action_space().kind != ActionSpaceKind::Priority {
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    }
    spend_colorless(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 2);
    settle(&mut s);
    assert_eq!(permanent_of(&s, object), Some(ogre));
    assert!(s.game().state.permanents[iceberg].is_none());
}

#[test]
fn oracle_airbending_a_spell_exiles_it_without_resolving_or_countering_it() {
    let mut s = five_color_setup(&["Aang, Swift Savior", "Sphinx of the Final Word"]);
    s.set_player_mana_pool(0, "5UU2WU");
    let sphinx = cast(&mut s, "Sphinx of the Final Word");
    spend_colorless(&mut s);
    cast(&mut s, "Aang, Swift Savior");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let exact = now(&s, sphinx);
    assert!(s.choose_target(Target::StackSpell(exact)));
    s.drain_events();
    settle(&mut s);
    assert_eq!(zone_of(&s, sphinx), Some(ZoneType::Exile));
    assert!(may_play_exiled(&s, sphinx));
    assert!(!s.drain_events().iter().any(|event| matches!(
        event,
        GameEvent::SpellResolved { object_id } | GameEvent::SpellCountered { object_id, .. } if *object_id == exact
    )));
}

#[test]
fn oracle_exiled_tokens_cease_to_exist_for_both_airbender_ascension_abilities() {
    for airbend in [false, true] {
        let mut s = five_color_setup(&["Airbender Ascension", "Gray Ogre"]);
        s.force_permanent_on_battlefield(0, "Gray Ogre");
        let token = s
            .game_mut()
            .create_token("token.ally", PlayerId(0))
            .unwrap();
        let object = card_of(&s, token);
        if airbend {
            enter_battlefield(&mut s, "Airbender Ascension");
        } else {
            let ascension = s.force_permanent_on_battlefield(0, "Airbender Ascension");
            set_counters(&mut s, ascension, CounterKind::Quest, 4);
            s.advance_to_active_step(0, StepKind::End);
        }
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(token)));
        settle(&mut s);
        assert!(s.battlefield_permanents_named(0, "Ally Token").is_empty());
        assert_ne!(zone_of(&s, object), Some(ZoneType::Exile));
        assert!(!may_play_exiled(&s, object));
    }
}

#[test]
fn oracle_ty_lee_untap_lock_ends_permanently_on_losing_control() {
    for changes_before_resolution in [false, true] {
        let mut s = five_color_setup(&["Ty Lee, Chi Blocker", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        s.force_permanent_on_battlefield(0, "Gray Ogre");
        let ty_lee = enter_battlefield(&mut s, "Ty Lee, Chi Blocker");
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(ogre)));
        if !changes_before_resolution {
            settle(&mut s);
            assert!(s.game().doesnt_untap(ogre));
        }
        let affected = s.game().affected_permanent(ty_lee).unwrap();
        s.game_mut().apply_continuous(
            None,
            PlayerId(1),
            [affected],
            Modification::Control,
            EffectDuration::EndOfTurn,
        );
        assert_eq!(permanent(&s, ty_lee).controller, PlayerId(1));
        settle(&mut s);
        assert!(tapped(&s, ogre));
        assert!(!s.game().doesnt_untap(ogre));
        s.advance_to_active_step(1, StepKind::Main);
        assert_eq!(permanent(&s, ty_lee).controller, PlayerId(0));
        assert!(!tapped(&s, ogre));
        assert!(!s.game().doesnt_untap(ogre));
    }
}

#[test]
fn oracle_allies_see_the_other_allies_in_their_entry_batch() {
    for (source_name, other_name) in [
        ("Earth King's Lieutenant", "Compassionate Healer"),
        ("Katara, the Fearless", "Kyoshi Warriors"),
    ] {
        let mut s = five_color_setup(&["Brought Back", source_name, other_name]);
        let [other, source] = [other_name, source_name].map(|name| {
            let permanent = s.force_permanent_on_battlefield(0, name);
            let object = card_of(&s, permanent);
            move_card(&mut s, object, ZoneType::Graveyard)
        });
        cast(&mut s, "Brought Back");
        // Return the other Ally first to exercise seeing the same entry batch.
        for object in [other, source] {
            assert!(s.choose_target(Target::GraveyardCard(object)));
        }
        settle(&mut s);
        for object in [other, source] {
            assert_eq!(zone_of(&s, object), Some(ZoneType::Battlefield));
        }
        if source_name == "Earth King's Lieutenant" {
            for object in [other, source] {
                assert_eq!(counters(&s, permanent_of(&s, object).unwrap()), 1);
            }
            assert!(s.battlefield_permanents_named(0, "Ally Token").is_empty());
        } else {
            assert_eq!(s.battlefield_permanents_named(0, "Ally Token").len(), 2);
        }
    }
}

#[test]
fn oracle_katara_adds_one_trigger_per_copy_and_does_not_double_replacements() {
    let mut s = five_color_setup(&[
        "Katara, the Fearless",
        "Sakashima of a Thousand Faces",
        "Kyoshi Warriors",
        "Cruel Administrator",
        "Gray Ogre",
    ]);
    let katara = s.force_permanent_on_battlefield(0, "Katara, the Fearless");
    let sakashima = move_to_hand(&mut s, "Sakashima of a Thousand Faces");
    cast_card(&mut s, sakashima);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(katara)));
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Katara, the Fearless")
            .len(),
        2
    );
    enter_and_settle(&mut s, "Kyoshi Warriors");
    assert_eq!(s.battlefield_permanents_named(0, "Ally Token").len(), 3);

    // The Administrator's raid replacement enters with one counter even
    // under two Kataras. It does not use the stack.
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    declare_attackers(&mut s, &[ogre]);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    enter_and_settle(&mut s, "Cruel Administrator");
    let administrator = permanent_named(&s, "Cruel Administrator");
    assert_eq!(counters(&s, administrator), 1);
}

#[test]
fn oracle_colony_sees_both_counter_kinds_when_a_creature_dies_before_annihilation() {
    let mut s = five_color_setup(&[
        "Buzzard-Wasp Colony",
        "Llanowar Elves",
        "Black Sun's Zenith",
    ]);
    let colony = s.force_permanent_on_battlefield(0, "Buzzard-Wasp Colony");
    until_end_of_turn(
        &mut s,
        colony,
        Modification::ModifyPt {
            power: 0,
            toughness: 4,
        },
    );
    let victim = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    set_counters(&mut s, victim, CounterKind::PlusOnePlusOne, 1);
    set_counters(&mut s, victim, CounterKind::Stun, 2);
    let object = card_of(&s, victim);
    s.set_player_mana_pool(0, "BB2");
    cast(&mut s, "Black Sun's Zenith");
    choose_mode(&mut s, 2);
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
    assert_eq!(counters_of(&s, colony, CounterKind::Stun), 2);
    assert_eq!(counters_of(&s, colony, CounterKind::PlusOnePlusOne), 0);
    assert_eq!(
        counters_of(&s, colony, CounterKind::MinusOneMinusOne),
        3,
        "two from Zenith and two copied, minus the paired +1/+1"
    );
}

#[test]
fn oracle_ascension_flicker_detaches_equipment_and_drops_auras_and_counters() {
    let mut s = five_color_setup(&[
        "Airbender Ascension",
        "Gray Ogre",
        "Pacifism",
        "Kyoshi Battle Fan",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let object = card_of(&s, ogre);
    let aura = enchant(&mut s, "Pacifism", "1W", ogre);
    let aura = card_of(&s, aura);
    let fan = s.force_permanent_on_battlefield(0, "Kyoshi Battle Fan");
    s.set_player_mana_pool(0, "2");
    equip(&mut s, fan, ogre);
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    assert_eq!(permanent(&s, fan).attached_object(), Some(object));
    let ascension = s.force_permanent_on_battlefield(0, "Airbender Ascension");
    set_counters(&mut s, ascension, CounterKind::Quest, 4);
    s.advance_to_active_step(0, StepKind::End);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let returned = permanent_of(&s, object).expect("Ogre returned");
    assert_ne!(returned, ogre);
    assert_ne!(now(&s, object), object);
    assert_eq!(counters(&s, returned), 0);
    assert_eq!(zone_of(&s, aura), Some(ZoneType::Graveyard));
    assert_eq!(permanent(&s, fan).attached_object(), None);
}

#[test]
fn oracle_koh_cannot_inherit_from_a_creature_removed_before_its_death_trigger_resolves() {
    let mut s = five_color_setup(&["Koh, the Face Stealer", "Turtle-Duck", "Gray Ogre"]);
    let duck = s.force_permanent_on_battlefield(1, "Turtle-Duck");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let (duck_card, ogre_card) = (card_of(&s, duck), card_of(&s, ogre));
    let koh = enter_battlefield(&mut s, "Koh, the Face Stealer");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(duck)));
    settle(&mut s);

    move_card(&mut s, ogre_card, ZoneType::Graveyard);
    s.pass_priority();
    assert_eq!(s.game().state.stack_objects.len(), 1);
    move_card(&mut s, ogre_card, ZoneType::Hand);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Hand));
    activate(&mut s, koh, 0);
    pass_until(&mut s, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().actions.len(), 1);
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, duck_card), Some(ZoneType::Exile));
    assert!(
        offers_ability(&mut s, koh, 1),
        "the sole choice granted Turtle-Duck's ability"
    );
}

#[test]
fn oracle_yangchen_exiles_all_choices_in_one_batch() {
    let mut s = five_color_setup(&[
        "The Legend of Yangchen",
        "Suki, Courageous Rescuer",
        "Gray Ogre",
        "Craw Wurm",
    ]);
    let suki = s.force_permanent_on_battlefield(1, "Suki, Courageous Rescuer");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.advance_to_active_step(1, StepKind::Main);
    let (suki, ogre) = (card_of(&s, suki), card_of(&s, ogre));
    enters_battlefield_with_triggers(&mut s, 0, "The Legend of Yangchen");
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, suki);
    assert_eq!(zone_of(&s, suki), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Battlefield));
    select_card(&mut s, ogre);
    settle(&mut s);
    for card in [suki, ogre] {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    }
    assert_eq!(
        s.battlefield_permanents_named(1, "Ally Token").len(),
        1,
        "Suki sees the other departure despite leaving first"
    );
}

#[test]
fn oracle_katara_instances_choose_modes_targets_and_payments_independently() {
    for same_mode in [false, true] {
        let mut s = five_color_setup(&["Katara, the Fearless", "Momo, Playful Pet", "Gray Ogre"]);
        s.force_permanent_on_battlefield(0, "Katara, the Fearless");
        let a = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let b = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let momo = s.force_permanent_on_battlefield(0, "Momo, Playful Pet");
        let object = card_of(&s, momo);
        move_card(&mut s, object, ZoneType::Hand);
        pass_until(&mut s, ActionSpaceKind::Modal);
        choose_mode(&mut s, 1);
        assert!(s.choose_target(Target::Permanent(a)));
        pass_until(&mut s, ActionSpaceKind::Modal);
        choose_mode(&mut s, usize::from(same_mode));
        if same_mode {
            assert!(s.choose_target(Target::Permanent(b)));
        }
        assert_eq!(s.game().state.stack_objects.len(), 2);
        assert_eq!(counters(&s, a), 0);
        settle(&mut s);
        assert_eq!(counters(&s, a), 1);
        assert_eq!(counters(&s, b), i32::from(same_mode));
        assert_eq!(
            s.battlefield_permanents_named(0, "Food Token").len(),
            usize::from(!same_mode)
        );
    }

    let mut s = five_color_setup(&[
        "Katara, the Fearless",
        "Mentor of the Meek",
        "Llanowar Elves",
    ]);
    s.force_permanent_on_battlefield(0, "Katara, the Fearless");
    let mentor = s.force_permanent_on_battlefield(0, "Mentor of the Meek");
    let object = card_of(&s, mentor);
    s.game_mut().state[object].subtypes.push("Ally".into());
    let before = s.zone_size(0, ZoneType::Hand);
    enter_battlefield(&mut s, "Llanowar Elves");
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert!(s.take_action_by_type(ActionType::PayCost));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), before + 1);
}

#[test]
fn oracle_battle_fan_token_enters_as_one_one_before_becoming_equipped() {
    use managym::state::ability::{Ability, TriggerCondition, TriggerSubject};
    use managym::state::predicate::CardPredicate;
    let mut s = five_color_setup(&["Kyoshi Battle Fan", "Gray Ogre"]);
    let watcher = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let object = card_of(&s, watcher);
    for (predicate, amount) in [
        (
            CardPredicate {
                max_power: Some(1),
                max_toughness: Some(1),
                ..CardPredicate::creature()
            },
            1,
        ),
        (
            CardPredicate {
                min_power: Some(2),
                ..CardPredicate::creature()
            },
            5,
        ),
    ] {
        crate::support::game::inject_ability(
            &mut s,
            object,
            Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::another_you_control(predicate),
                    per: managym_state::ability::Per::Object,
                },
                intervening_if: None,
                program: vec![Effect::gain_life(amount)].into(),
            },
        );
    }
    enter_and_settle(&mut s, "Kyoshi Battle Fan");
    let token = battlefield_token(&s, 0);
    assert_eq!(s.game().characteristics(token).pt(), (2, 1));
    s.assert_life(0, 21);
}
