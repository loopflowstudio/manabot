//! Tests for cards filed in `src/lea.rs`, in card order.

use crate::support::{
    game::{deck, deck_of, five_color_setup, force_new_card_in_hand, move_card, ready, Scenario},
    inspect::{
        card_of, counters_of, current_object, library_card, library_top, now, offered_targets,
        permanent_named, permanent_of, zone_of,
    },
    play::{
        activate_named, cast, cast_card, cast_clone_as, choose, enter_and_settle, resolve_top,
        select_card, settle, spend_colorless,
    },
};
use managym::{
    agent::{
        action::{Action, ActionSpaceKind, ActionType},
        observation::Observation,
    },
    flow::turn::StepKind,
    state::{
        card::EntryScope,
        game_object::{ObjectId, PlayerId, Target},
        permanent::CounterKind,
        zone::ZoneType,
    },
};

#[test]
fn dark_ritual_adds_three_black_mana_on_resolution() {
    use managym::state::mana::Mana;

    let mut s = five_color_setup(&["Dark Ritual"]);
    s.set_player_mana_pool(0, "B");
    cast(&mut s, "Dark Ritual");
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    settle(&mut s);
    assert_eq!(
        s.game().state.players[0].mana_pool.mana(),
        &Mana::parse("BBB")
    );
}

#[test]
fn swords_to_plowshares_gives_the_creatures_controller_its_last_known_power() {
    let mut s = five_color_setup(&["Swords to Plowshares", "Giant Growth", "Gray Ogre"]);
    let target = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = card_of(&s, target);
    cast(&mut s, "Giant Growth");
    assert!(s.choose_target(Target::Permanent(target)));
    settle(&mut s);
    cast(&mut s, "Swords to Plowshares");
    assert!(s.choose_target(Target::Permanent(target)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    s.assert_life(0, 20);
    s.assert_life(1, 25);
}

/// CR 121.1 — Resolving a draw spell moves cards from library to hand.
#[test]
fn ancestral_recall_draws_three_for_the_target_player() {
    let mut s = Scenario::new(
        deck_of("Island", "Ancestral Recall"),
        deck(&[("Island", 40)]),
        1211,
    );

    s.advance_to_active_step(0, StepKind::Main);
    s.force_card_in_hand(0, "Island");
    s.force_card_in_hand(0, "Ancestral Recall");
    assert!(s.take_action_by_type(ActionType::PriorityPlayLand));
    assert!(s.take_action_by_type(ActionType::PriorityCastSpell));
    let targets = offered_targets(&s);
    assert_eq!(targets.len(), 2);
    assert!(targets.contains(&Target::Player(PlayerId(0))));
    assert!(s.choose_target(Target::Player(PlayerId(1))));

    s.assert_zone_size(0, ZoneType::Stack, 1);
    let caster_hand = s.zone_size(0, ZoneType::Hand);
    let hand_before = s.zone_size(1, ZoneType::Hand);
    let library_before = s.zone_size(1, ZoneType::Library);

    s.pass_priority();
    s.pass_priority();

    s.assert_zone_size(0, ZoneType::Stack, 0);
    s.assert_zone_size(0, ZoneType::Hand, caster_hand);
    s.assert_zone_size(1, ZoneType::Hand, hand_before + 3);
    s.assert_zone_size(1, ZoneType::Library, library_before - 3);
    // The spell itself goes to the graveyard.
    s.assert_zone_size(0, ZoneType::Graveyard, 1);
}

/// CR 704.5c — Drawing from an empty library loses the game, including
/// draws caused by spell effects.
#[test]
fn ancestral_recall_decking_loses_game() {
    let mut s = Scenario::new(
        deck_of("Island", "Ancestral Recall"),
        deck(&[("Island", 40)]),
        1212,
    );

    s.advance_to_active_step(0, StepKind::Main);
    s.force_card_in_hand(0, "Island");
    s.force_card_in_hand(0, "Ancestral Recall");
    assert!(s.take_action_by_type(ActionType::PriorityPlayLand));

    // Empty player 0's library so the draw spell decks them.
    let library: Vec<_> = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Library, PlayerId(0))
        .to_vec();
    for object in library {
        s.game_mut()
            .state
            .place_object(object, PlayerId(0), ZoneType::Graveyard);
    }

    assert!(s.take_action_by_type(ActionType::PriorityCastSpell));
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    s.pass_priority();
    s.pass_priority();

    s.assert_game_over();
    s.assert_winner(1);
}

/// CR 405 — Counterspell can counter a draw spell on the stack; no cards
/// are drawn and the countered spell goes to the graveyard.
#[test]
fn counterspell_counters_ancestral_recall() {
    let mut s = Scenario::new(
        deck_of("Island", "Ancestral Recall"),
        deck_of("Island", "Counterspell"),
        1214,
    );

    s.advance_to_active_step(0, StepKind::Main);
    s.force_permanent_on_battlefield(0, "Island");
    s.force_permanent_on_battlefield(1, "Island");
    s.force_permanent_on_battlefield(1, "Island");
    s.force_card_in_hand(0, "Ancestral Recall");
    s.force_card_in_hand(1, "Counterspell");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(s.take_action_by_type(ActionType::PriorityCastSpell));
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    let hand_before = s.zone_size(0, ZoneType::Hand);
    let library_before = s.zone_size(0, ZoneType::Library);
    s.pass_priority();

    assert!(s.take_action_by_type(ActionType::PriorityCastSpell));
    let recall_card = s
        .game()
        .state
        .stack_objects
        .iter()
        .find_map(|obj| match obj {
            managym::state::stack_object::StackObject::Spell(spell) => Some(spell.object),
            _ => None,
        })
        .expect("recall should be on stack");
    assert!(s.choose_target(Target::StackSpell(now(&s, recall_card))));

    s.pass_priority();
    s.pass_priority();

    // Recall was countered: no cards drawn, recall in the graveyard.
    s.assert_zone_size(0, ZoneType::Stack, 0);
    s.assert_zone_size(0, ZoneType::Hand, hand_before);
    s.assert_zone_size(0, ZoneType::Library, library_before);
    assert_eq!(zone_of(&s, recall_card), Some(ZoneType::Graveyard));
}

#[test]
fn cr_120_5_lightning_bolt_marks_damage_before_state_based_destruction() {
    use crate::support::{
        game::five_color_setup,
        inspect::{card_of, top_spell, zone_of},
        play::{cast, resolve_top},
    };
    use managym::{
        flow::event::{DamageTarget, GameEvent},
        state::{game_object::Target, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Lightning Bolt", "Bear Cub"]);
    let bear = s.force_permanent_on_battlefield(1, "Bear Cub");
    let bear_card = card_of(&s, bear);
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(bear)));
    let bolt = top_spell(&s).object;
    resolve_top(&mut s);

    let events = s.drain_events();
    let damage = events.iter().position(|event| matches!(event,
        GameEvent::DamageDealt { source: Some(source), target: DamageTarget::Permanent(target), amount: 3, combat: false }
        if *source == bolt && *target == bear
    )).expect("Bolt dealt three to the Bear");
    let resolved = events
        .iter()
        .position(|event| {
            matches!(
                event, GameEvent::SpellResolved { object_id } if *object_id == bolt
            )
        })
        .expect("Bolt resolved");
    let died = events.iter().position(|event| matches!(
        event, GameEvent::CardMoved { departed: Some(card), from: Some(ZoneType::Battlefield), to: ZoneType::Graveyard, .. }
            if *card == bear_card
    )).expect("Bear died");
    assert!(damage < resolved && resolved < died);
    assert_eq!(zone_of(&s, bear_card), Some(ZoneType::Graveyard));
}

/// Lightning Bolt deals 3 to whichever player it targets, its caster included.
#[test]
fn lightning_bolt_deals_three_to_either_player() {
    for player in [0, 1] {
        let mut s = five_color_setup(&["Lightning Bolt"]);
        cast(&mut s, "Lightning Bolt");
        assert!(s.choose_target(Target::Player(PlayerId(player))));
        settle(&mut s);
        s.assert_life(player, 17);
        s.assert_life(1 - player, 20);
    }
}

/// Damage stays marked: one Bolt leaves a Craw Wurm (toughness 4) alive and
/// a second Bolt in the same turn destroys it.
#[test]
fn second_lightning_bolt_destroys_a_craw_wurm_the_first_did_not() {
    let mut s = five_color_setup(&["Lightning Bolt", "Craw Wurm"]);
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let wurm_card = card_of(&s, wurm);
    for (bolts, survives) in [(1, true), (2, false)] {
        cast(&mut s, "Lightning Bolt");
        assert!(s.choose_target(Target::Permanent(wurm)));
        settle(&mut s);
        assert_eq!(
            zone_of(&s, wurm_card),
            Some(if survives {
                ZoneType::Battlefield
            } else {
                ZoneType::Graveyard
            }),
            "after {bolts} Bolts"
        );
    }
}

#[test]
fn an_announced_tap_cannot_be_used_to_fund_itself() {
    use managym::state::{
        ability::{Effect, EffectValue, PaymentCost},
        card::ActivatedAbilityDefinition,
        mana::ManaCost,
        payment::How,
    };

    for tap_source in [false, true] {
        let mut s = five_color_setup(&["Llanowar Elves"]);
        let elves_card = enter_and_settle(&mut s, "Llanowar Elves");
        ready(&mut s, "Llanowar Elves");
        let elves = permanent_named(&s, "Llanowar Elves");
        s.game_mut().state[elves_card]
            .activated_abilities
            .push(ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("1"),
                costs: [
                    tap_source.then_some(PaymentCost::source(How::Tapped)),
                    Some(PaymentCost::source(How::Sacrificed)),
                ]
                .into_iter()
                .flatten()
                .collect(),
                effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                ..Default::default()
            });
        s.set_player_mana_pool(0, "0");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert_eq!(
            s.action_space().actions.iter().any(
                |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == elves)
            ),
            !tap_source
        );
        if !tap_source {
            activate_named(&mut s, "Llanowar Elves", 0);
            assert!(s.game().state.permanents[elves].is_none());
            assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
            assert_eq!(
                s.game().state.stack_objects.len(),
                1,
                "the nonmana parent ability uses the stack"
            );
        }
    }
}

#[test]
fn sol_ring_taps_for_two_colorless() {
    let mut s = crate::support::game::five_color_unfunded_setup(&["Sol Ring", "Prophetic Prism"]);
    let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
    let prism = crate::support::game::move_to_hand(&mut s, "Prophetic Prism");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(crate::support::inspect::can_cast(&s, prism));
    crate::support::play::cast_card(&mut s, prism);
    crate::support::play::settle(&mut s);
    assert!(crate::support::inspect::tapped(&s, ring));
    assert_eq!(
        s.battlefield_permanents_named(0, "Prophetic Prism").len(),
        1
    );
}

/// Clone offers every creature on the battlefield, enters as the chosen one
/// (a card, not a token, still its caster's), and is Clone again once it
/// leaves the battlefield.
#[test]
fn clone_enters_as_a_copy_and_leaves_as_clone() {
    let mut s = five_color_setup(&["Clone", "Gray Ogre", "Wolf Cove Villager"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let villager = s.force_permanent_on_battlefield(0, "Wolf Cove Villager");
    let clone = cast(&mut s, "Clone");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    let offered: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|action| match action {
            Action::ChooseTarget {
                target: Target::Permanent(id),
                ..
            } => Some(*id),
            _ => None,
        })
        .collect();
    assert_eq!(offered.len(), 2);
    assert!(offered.contains(&ogre) && offered.contains(&villager));
    // Project the pending choice too: its entering card and copy candidates
    // must have registered execution labels before a policy can choose.
    let pending = Observation::for_player(s.game(), PlayerId(0));
    assert!(pending
        .continuation
        .iter()
        .any(|frame| !frame.effect_execution.is_empty()));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);

    let copy = permanent_of(&s, clone).expect("entered");
    let object = current_object(&s, clone);
    assert_eq!(object.name, "Gray Ogre");
    assert!(object.is_card());
    assert_eq!(s.game().characteristics(copy).pt(), (2, 2));
    assert_eq!(
        s.game().state.permanents[copy].as_ref().unwrap().controller,
        PlayerId(0)
    );
    let observation = Observation::for_player(s.game(), PlayerId(1));
    let seen = observation
        .opponent_permanents
        .iter()
        .find_map(|permanent| permanent.copy.as_ref())
        .expect("the copy effect is observed");
    assert_eq!(seen.name, "Gray Ogre");

    let clone = move_card(&mut s, clone, ZoneType::Graveyard);
    assert_eq!(s.game().state[clone].name, "Clone");
    assert!(s.game().state[clone].copy().is_none());
}

/// The copied creature's own entry replacement applies (CR 614.12): a copy
/// of Wolf Cove Villager enters tapped. Declining leaves a 0/0 Clone, which
/// dies.
#[test]
fn clone_takes_the_copied_entry_replacements_or_dies_as_itself() {
    let mut s = five_color_setup(&["Clone", "Wolf Cove Villager"]);
    let villager = s.force_permanent_on_battlefield(1, "Wolf Cove Villager");
    let clone = cast_clone_as(&mut s, villager);
    let copy = permanent_of(&s, clone).expect("entered");
    assert!(s.game().state.permanents[copy].as_ref().unwrap().tapped);

    let second = library_card(&s, 0, "Clone");
    let second = move_card(&mut s, second, ZoneType::Hand);
    cast_card(&mut s, second);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, second), Some(ZoneType::Graveyard));
    assert_eq!(current_object(&s, second).name, "Clone");
}

#[test]
fn clone_can_copy_shroud_and_a_copy_ignoring_counters_and_tapped_status() {
    use crate::support::{
        game::{set_counters, until_end_of_turn},
        inspect::{counters_of, tapped},
    };
    use managym::state::{
        card::{Keyword, Keywords},
        effect::Modification,
        permanent::CounterKind,
    };

    let mut s = five_color_setup(&["Clone", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::AddKeywords(Keywords::of(&[Keyword::Shroud])),
    );
    let first = cast_clone_as(&mut s, ogre);
    let first = permanent_of(&s, first).unwrap();
    set_counters(&mut s, first, CounterKind::PlusOnePlusOne, 2);
    s.game_mut().state.permanents[first]
        .as_mut()
        .unwrap()
        .tapped = true;
    let second = cast_clone_as(&mut s, first);
    let second = permanent_of(&s, second).unwrap();
    assert_eq!(s.game().characteristics(second).pt(), (2, 2));
    assert_eq!(counters_of(&s, second, CounterKind::PlusOnePlusOne), 0);
    assert!(!tapped(&s, second));
    assert_eq!(s.game().characteristics(second).name, "Gray Ogre");
}

/// CR 614.12: the prospective copy and its entry terms survive another
/// replacement choice and an exact fork. The original printing remains the
/// base for the next appearance, including changes made by a rules fixture.
#[test]
fn clone_copy_survives_suspended_entry_and_keeps_its_printed_base() {
    use managym::state::{card::ReplacementEffect, permanent::CounterKind};

    let mut s = five_color_setup(&["Clone", "Wolf Cove Villager"]);
    let villager = s.force_permanent_on_battlefield(1, "Wolf Cove Villager");
    let source = s.game().state.permanents[villager].as_ref().unwrap().object;
    s.game_mut().state[source].replacement_effects = vec![
        ReplacementEffect::enters_tapped(),
        ReplacementEffect::EntersWithCounters {
            tapped_if: None,
            on: EntryScope::This,
            condition: None,
            kind: CounterKind::PlusOnePlusOne,
            count: 2.into(),
        },
    ];
    let clone = crate::support::game::move_to_hand(&mut s, "Clone");
    s.game_mut().state[clone].power = Some(3);
    s.game_mut().state[clone].toughness = Some(3);
    cast_card(&mut s, clone);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(villager)));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    assert_eq!(current_object(&s, clone).name, "Wolf Cove Villager");
    // The prospective copy is on the suspended entry, and both copied
    // replacements wait as the modes of the order choice.
    let villager_def = s.game().state[source].definition_id;
    assert_eq!(
        current_object(&s, clone).copy().map(|copy| copy.of),
        Some(villager_def)
    );
    assert_eq!(
        current_object(&s, clone).replacement_effects.len(),
        2,
        "the copy carries the source's replacements"
    );
    assert_eq!(
        s.action_space()
            .actions
            .iter()
            .filter(|action| matches!(action, Action::ChooseMode { .. }))
            .count(),
        2
    );
    let pending = Observation::for_player(s.game(), PlayerId(0));
    let mut fork = s.game().clone();
    assert_eq!(
        pending.to_json(),
        Observation::for_player(&fork, PlayerId(0)).to_json()
    );
    // Both the prospective copy and the unanswered replacement belong to
    // the canonical state. Vary each independently within the same catalog.
    let hash = s.game().state.deterministic_hash();
    assert_eq!(fork.state.deterministic_hash(), hash);
    let entering = now(&s, clone);
    let form = fork.state[entering].form.take().expect("prospective copy");
    assert_ne!(fork.state.deterministic_hash(), hash);
    fork.state[entering].form = Some(form);
    assert_eq!(fork.state.deterministic_hash(), hash);
    fork.state
        .suspended_decision
        .take()
        .expect("pending replacement");
    assert_ne!(fork.state.deterministic_hash(), hash);

    crate::support::play::command(&mut s, |action| {
        matches!(action, Action::ChooseMode { mode: 0, .. })
    });
    settle(&mut s);
    let copy = permanent_of(&s, clone).expect("entered");
    let permanent = s.game().state.permanents[copy].as_ref().unwrap();
    assert!(permanent.tapped);
    assert_eq!(permanent.counter_count(CounterKind::PlusOnePlusOne), 2);
    assert_eq!(current_object(&s, clone).name, "Wolf Cove Villager");

    let clone = move_card(&mut s, clone, ZoneType::Hand);
    assert_eq!(s.game().state[clone].name, "Clone");
    assert_eq!(s.game().state[clone].power, Some(3));
    assert_eq!(s.game().state[clone].toughness, Some(3));
    assert!(s.game().state[clone].copy().is_none());
}

/// A Clone of Ravenous Giant has the Giant's upkeep trigger for its own
/// controller, so each Giant damages its controller in that player's upkeep.
/// Once the Clone is sacrificed it is a Clone card again and only the
/// original Giant's trigger remains.
#[test]
fn clone_copies_an_upkeep_trigger_until_it_is_sacrificed() {
    use crate::support::game::move_from_library;
    for sacrificed in [false, true] {
        let mut s = five_color_setup(&["Clone", "Ravenous Giant", "Crude Bent Blade"]);
        let giant = s.force_permanent_on_battlefield(1, "Ravenous Giant");
        let clone = cast_clone_as(&mut s, giant);
        assert_eq!(current_object(&s, clone).name, "Ravenous Giant");
        if sacrificed {
            move_from_library(&mut s, 1, "Crude Bent Blade", ZoneType::Battlefield);
            s.game_mut().scenario_refresh_priority().unwrap();
            crate::support::play::resolve_everything(&mut s);
            settle(&mut s);
            assert_eq!(zone_of(&s, clone), Some(ZoneType::Graveyard));
            assert_eq!(current_object(&s, clone).name, "Clone");
        }
        s.advance_to_active_step(1, StepKind::Upkeep);
        settle(&mut s);
        s.advance_to_active_step(0, StepKind::Upkeep);
        settle(&mut s);
        s.advance_to_active_step(0, StepKind::Draw);
        s.assert_life(1, 19);
        s.assert_life(0, if sacrificed { 20 } else { 19 });
    }
}

/// A Clone of Mirkwood Pathmaker copies its characteristic-defining ability,
/// which counts the lands of the copy's controller. Returned to hand, the
/// card is a 0/0 Clone again and the original keeps its own count.
#[test]
fn clone_of_a_land_counting_creature_counts_its_controllers_lands() {
    use crate::support::game::force_lands;
    let mut s = five_color_setup(&["Clone", "Mirkwood Pathmaker", "Into the Roil"]);
    force_lands(&mut s, 0, "Forest", 2);
    force_lands(&mut s, 1, "Forest", 4);
    let pathmaker = s.force_permanent_on_battlefield(1, "Mirkwood Pathmaker");
    let original = s.game().characteristics(pathmaker).pt();
    let clone = cast_clone_as(&mut s, pathmaker);
    let copy = permanent_of(&s, clone).expect("entered");
    assert_eq!(
        (original, s.game().characteristics(copy).pt()),
        ((4, 4), (2, 2))
    );
    force_lands(&mut s, 0, "Forest", 1);
    assert_eq!(s.game().characteristics(copy).pt(), (3, 3));
    assert_eq!(s.game().characteristics(pathmaker).pt(), original);

    cast(&mut s, "Into the Roil");
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert!(s.choose_target(Target::Permanent(copy)));
    settle(&mut s);
    assert_eq!(zone_of(&s, clone), Some(ZoneType::Hand));
    let card = current_object(&s, clone);
    assert_eq!(card.name, "Clone");
    assert!(card.copy().is_none());
    assert_eq!(card.power, Some(0));
    assert_eq!(s.game().characteristics(pathmaker).pt(), original);
}

#[test]
fn departed_clone_creates_joo_dee_before_the_sacrifice_choice() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{activate, pass_until, select_card},
    };

    let name = "Joo Dee, One of Many";
    let mut s = five_color_setup(&["Clone", name]);
    let source = s.force_permanent_on_battlefield(1, name);
    let clone = cast_clone_as(&mut s, source);
    let permanent = permanent_of(&s, clone).unwrap();
    clear_summoning_sickness(&mut s, permanent);
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, permanent, 0);
    move_card(&mut s, clone, ZoneType::Hand);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    let tokens = s.battlefield_permanents_named(0, name);
    assert_eq!(tokens.len(), 1);
    let token = card_of(&s, tokens[0]);
    assert!(!s.game().state[token].is_card());
    select_card(&mut s, token);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, name).is_empty());
}

#[test]
fn departed_clone_horde_trigger_survives_a_new_form_and_snapshot() {
    let horde = "Homunculus Horde";
    let mut s = five_color_setup(&["Clone", horde, "Gray Ogre", "Scout's Warning"]);
    let original = s.force_permanent_on_battlefield(1, horde);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let clone = cast_clone_as(&mut s, original);
    s.game_mut().state.turn.history[0].cards_drawn = 1;
    cast(&mut s, "Scout's Warning");
    resolve_top(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 1);

    let parent = s.game().clone();
    let pending = parent.state.deterministic_hash();
    let departed = now(&s, clone);
    let returned = move_card(&mut s, clone, ZoneType::Hand);
    cast_card(&mut s, returned);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert_eq!(s.game().state.stack_objects.len(), 1);

    s.restore(&s.snapshot());
    resolve_top(&mut s);
    assert_eq!(current_object(&s, clone).name, "Gray Ogre");
    let copies = s.battlefield_permanents_named(0, horde);
    assert_eq!(copies.len(), 1);
    let token = card_of(&s, copies[0]);
    assert!(!s.game().state[token].is_card());
    let values = s.game().state[token].copiable_definition();
    assert!(s.game().object_lki(departed).unwrap().copiable.is_none());
    assert!(s.game().state.stack_objects.is_empty());

    assert_eq!(parent.state.deterministic_hash(), pending);
    *s.game_mut() = parent;
    resolve_top(&mut s);
    let copies = s.battlefield_permanents_named(0, horde);
    assert_eq!(copies.len(), 2);
    let live_token = copies
        .into_iter()
        .map(|id| card_of(&s, id))
        .find(|id| !s.game().state[*id].is_card())
        .unwrap();
    assert_eq!(s.game().state[live_token].copiable_definition(), values);
    assert!(s.game().state.stack_objects.is_empty());
}

#[test]
fn cr_707_8a_token_created_as_clone_cannot_acquire_a_second_face_at_entry() {
    use crate::support::{game::set_counters, play::target_opponent};
    use managym::{cards::content_pack::default_content_pack, state::permanent::CounterKind};

    let mut s = five_color_setup(&["Clone Legion", "Clone", "Aang, Swift Savior"]);
    let clone = s.force_permanent_on_battlefield(1, "Clone");
    set_counters(&mut s, clone, CounterKind::PlusOnePlusOne, 1);
    let aang = s.force_permanent_on_battlefield(0, "Aang, Swift Savior");
    crate::support::game::until_end_of_turn(
        &mut s,
        aang,
        managym::state::effect::Modification::Nonlegendary,
    );
    cast(&mut s, "Clone Legion");
    target_opponent(&mut s);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.action_space().focus.is_empty());
    assert!(s.choose_target(Target::Permanent(aang)));
    settle(&mut s);
    let copies = s.battlefield_permanents_named(0, "Aang, Swift Savior");
    assert_eq!(copies.len(), 2);
    let copy = *copies.iter().find(|id| **id != aang).unwrap();
    let token = card_of(&s, copy);
    assert!(!s.game().state[token].is_card());
    let pack = default_content_pack();
    assert!(pack
        .transforming_faces(&s.game().state[card_of(&s, aang)])
        .is_some());
    assert!(pack.transforming_faces(&s.game().state[token]).is_none());
    s.game_mut()
        .transform_permanent(copy, managym::flow::zones::TransformCause::Instruction);
    assert_eq!(s.game().state[token].name, "Aang, Swift Savior");
}

#[test]
fn howling_mine_rechecks_tap_state_and_uses_it_after_leaving() {
    for (tapped_at_draw, tapped_after_draw, destroyed, additional) in [
        (true, false, false, 0),
        (false, false, false, 1),
        (false, true, false, 0),
        (false, false, true, 1),
        (false, true, true, 0),
    ] {
        let mut s = five_color_setup(&["Howling Mine", "Disenchant"]);
        let mine = s.force_permanent_on_battlefield(0, "Howling Mine");
        s.game_mut().state.permanents[mine].as_mut().unwrap().tapped = tapped_at_draw;
        s.advance_to_active_step(1, StepKind::Draw);
        s.assert_zone_size(1, ZoneType::Hand, 1);
        assert_eq!(
            s.game().state.stack_objects.len(),
            usize::from(!tapped_at_draw)
        );
        s.game_mut().state.permanents[mine].as_mut().unwrap().tapped = tapped_after_draw;
        if destroyed {
            s.set_player_mana_pool(1, "1W");
            let removal = crate::support::game::force_new_card_in_hand(&mut s, 1, "Disenchant");
            cast_card(&mut s, removal);
            assert!(s.choose_target(Target::Permanent(mine)));
            resolve_top(&mut s);
            assert!(s.game().state.permanents[mine].is_none());
        }
        settle(&mut s);
        s.assert_zone_size(1, ZoneType::Hand, 1 + additional);
    }
}

#[test]
fn cr_707_10_fork_changes_the_copy_color_and_keeps_the_mode() {
    use crate::support::{inspect::keywords, play::choose_mode};
    use managym::state::{card::Keyword, mana::Color, stack_object::StackObject};

    let mut s = five_color_setup(&["Fork", "Emerald Charm", "Serra Angel", "Shivan Dragon"]);
    let angel = s.force_permanent_on_battlefield(0, "Serra Angel");
    let dragon = s.force_permanent_on_battlefield(0, "Shivan Dragon");
    s.set_player_mana_pool(0, "G");
    cast(&mut s, "Emerald Charm");
    choose_mode(&mut s, 2);
    assert!(s.choose_target(Target::Permanent(angel)));
    let original = s.game().state.stack_objects.last().unwrap().as_target();

    s.set_player_mana_pool(0, "RR");
    cast(&mut s, "Fork");
    assert!(s.choose_target(original));
    let announced = s.game().state.stack_objects.clone();
    resolve_top(&mut s);
    assert_eq!(s.game().state.stack_objects, announced);
    assert!(s.choose_target(Target::Permanent(dragon)));
    let [StackObject::Spell(charm), StackObject::Spell(copy)] =
        s.game().state.stack_objects.as_slice()
    else {
        panic!("expected Emerald Charm and its copy");
    };
    assert_eq!(charm.chosen_modes, [2]);
    assert_eq!(copy.chosen_modes, charm.chosen_modes);
    assert_eq!(
        s.game().state[copy.object].mana_value_cost(),
        s.game().state[charm.object].mana_value_cost()
    );
    assert_eq!(s.game().state[charm.object].colors(), [Color::Green].into());
    assert_eq!(s.game().state[copy.object].colors(), [Color::Red].into());
    resolve_top(&mut s);
    assert!(keywords(&s, angel).has(Keyword::Flying));
    assert!(!keywords(&s, dragon).has(Keyword::Flying));
    settle(&mut s);
    assert!(!keywords(&s, angel).has(Keyword::Flying));
}

#[test]
fn fork_keeps_x_target_count_and_division_without_casting_the_copy() {
    use crate::support::inspect::top_spell;
    use crate::support::play::{choose_mode, pay_rest};
    use managym::state::game_object::ObjectKind;

    let mut s = five_color_setup(&["Rolling Thunder", "Fork", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.set_player_mana_pool(0, "3RR");
    cast(&mut s, "Rolling Thunder");
    choose_mode(&mut s, 3);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert!(s.choose_target(Target::Permanent(giant)));
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    choose_mode(&mut s, 2);
    pay_rest(&mut s);
    let original = top_spell(&s).clone();

    s.set_player_mana_pool(0, "RR");
    let fork = cast(&mut s, "Fork");
    assert!(s.choose_target(Target::StackSpell(original.object)));
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    let copy = top_spell(&s);
    assert_eq!(
        copy.answers.chosen,
        [Target::Player(PlayerId(0)), Target::Permanent(giant)]
    );
    assert_eq!(copy.x, 3);
    assert_eq!(copy.answers.divisions, [2, 1]);
    assert_eq!(copy.controller, PlayerId(0));
    assert_eq!(s.game().state[copy.object].owner, PlayerId(0));
    assert_eq!(s.game().state[copy.object].kind(), ObjectKind::Copy);
    assert!(s.game().state.card_of(copy.object).is_none());
    assert!(copy.spent.is_empty());
    assert_eq!(s.game().state.turn.casts.this_turn[0].len(), 2);
    assert_eq!(zone_of(&s, fork), Some(ZoneType::Graveyard));
    resolve_top(&mut s);
    assert_eq!((s.life(0), s.life(1)), (18, 20));
    settle(&mut s);
    assert_eq!((s.life(0), s.life(1)), (18, 18));
}

#[test]
fn fork_copy_controller_makes_and_pays_its_own_resolution_choice() {
    use crate::support::{
        game::{force_new_card_in_hand, put_onto_battlefield},
        inspect::top_spell,
        play::{pay_rest, select_card},
    };

    let mut s = five_color_setup(&["Entrust the Spark", "Fork", "Ajani Resolute", "Vivien Reid"]);
    let ajani = put_onto_battlefield(&mut s, 0, "Ajani Resolute");
    let vivien = put_onto_battlefield(&mut s, 1, "Vivien Reid");
    let vivien_card = card_of(&s, vivien);
    let fork = force_new_card_in_hand(&mut s, 1, "Fork");
    let entrust = cast(&mut s, "Entrust the Spark");
    spend_colorless(&mut s);
    let original = top_spell(&s).object;
    s.pass_priority();
    cast_card(&mut s, fork);
    assert!(s.choose_target(Target::StackSpell(original)));
    pay_rest(&mut s);
    resolve_top(&mut s);
    assert_eq!(top_spell(&s).controller, PlayerId(1));
    assert_eq!(s.game().state[top_spell(&s).object].owner, PlayerId(1));
    resolve_top(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    let ajani_card = card_of(&s, ajani);
    assert!(!s.action_space().actions.iter().any(
        |action| matches!(action, Action::SelectCard { object, .. } if *object == ajani_card)
    ));
    select_card(&mut s, vivien_card);
    assert_eq!(zone_of(&s, vivien_card), Some(ZoneType::Graveyard));
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    resolve_top(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    assert_eq!(zone_of(&s, ajani_card), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, entrust), Some(ZoneType::Graveyard));
}

#[test]
fn fork_publishes_after_restoring_the_choice_to_keep_an_illegal_target() {
    use managym::{
        decision::{Command, SemanticError},
        search_state::witness,
    };

    let mut s = five_color_setup(&[
        "Arc Trail",
        "Fork",
        "Lightning Bolt",
        "Gray Ogre",
        "Shivan Dragon",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let dragon = s.force_permanent_on_battlefield(0, "Shivan Dragon");
    let departed = Target::Permanent(ogre);
    s.set_player_mana_pool(0, "1R");
    cast(&mut s, "Arc Trail");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert!(s.choose_target(departed));
    spend_colorless(&mut s);
    let original = s.game().state.stack_objects.last().unwrap().as_target();
    s.set_player_mana_pool(0, "R");
    let bolt = crate::support::game::move_to_hand(&mut s, "Lightning Bolt");
    let exposed_targets = s
        .game()
        .semantic_decision_frame()
        .unwrap()
        .object_candidates;
    assert!(!exposed_targets.is_empty());
    cast_card(&mut s, bolt);
    assert!(s.choose_target(departed));
    resolve_top(&mut s);
    assert!(s.game().permanent_object(ogre).is_none());

    s.set_player_mana_pool(0, "RR");
    cast(&mut s, "Fork");
    assert!(s.choose_target(original));
    let announced = s.game().state.stack_objects.clone();
    resolve_top(&mut s);

    let command = |branch: &Scenario, matches: fn(&Action) -> bool| {
        let frame = branch.game().semantic_decision_frame().unwrap();
        let offer_id = branch
            .action_space()
            .actions
            .iter()
            .position(matches)
            .unwrap() as u32;
        Command {
            command_id: format!("fork-{}-{offer_id}", frame.revision),
            expected_revision: frame.revision,
            offer_id,
            object_preconditions: frame
                .object_candidates
                .into_iter()
                .filter(|address| address.offer_id == offer_id)
                .collect(),
        }
    };
    let first = command(&s, |action| {
        matches!(
            action,
            Action::ChooseTarget {
                target: Target::Player(PlayerId(0)),
                ..
            }
        )
    });
    s.assert_zone_size(0, ZoneType::Stack, 2);
    assert_eq!(s.game().state.stack_objects, announced);
    s.game_mut().execute_semantic_command(&first).unwrap();
    s.assert_zone_size(0, ZoneType::Stack, 2);
    assert_eq!(s.game().state.stack_objects, announced);

    let frame = s.game().semantic_decision_frame().unwrap();
    let keep = command(&s, |action| matches!(action, Action::Decline { .. }));
    let stale_object = Command {
        object_preconditions: exposed_targets,
        ..keep.clone()
    };
    let snapshot = s.snapshot();
    let mut restored = s.clone();
    restored.restore(&snapshot);
    assert_eq!(
        serde_json::to_value(restored.game().semantic_decision_frame().unwrap()).unwrap(),
        serde_json::to_value(frame).unwrap()
    );
    for branch in [&mut s, &mut restored] {
        let context = branch.game().decision_context(PlayerId(0)).unwrap();
        let retarget = context.retarget.unwrap();
        let [Some(chosen)] = retarget.chosen.as_slice() else {
            panic!("expected the first target slot to contain seat 1");
        };
        assert_eq!(
            chosen.subject,
            managym::experience::SubjectRef::Player {
                id: managym::experience::PlayerId(0),
            }
        );
        assert!(retarget.keep.unwrap().target.0.is_none());
        assert!(
            branch.game().decision_offer_subjects(PlayerId(0))[keep.offer_id as usize].is_empty()
        );
        assert!(branch
            .game()
            .decision_context(PlayerId(1))
            .unwrap()
            .retarget
            .is_none());
        let before = witness(branch.game());
        assert!(matches!(
            branch.game_mut().execute_semantic_command(&first),
            Err(SemanticError::StaleRevision { .. })
        ));
        assert_eq!(witness(branch.game()), before);
        assert!(matches!(
            branch.game_mut().execute_semantic_command(&stale_object),
            Err(SemanticError::StaleObject)
        ));
        assert_eq!(witness(branch.game()), before);
        branch.game_mut().execute_semantic_command(&keep).unwrap();
        branch.assert_zone_size(0, ZoneType::Stack, 2);
        let stack = &branch.game().state.stack_objects;
        assert_eq!(stack.len(), 2);
        assert_eq!(stack[0].as_target(), original);
        assert_eq!(stack[1].targets(), [Target::Player(PlayerId(0)), departed]);
    }
    assert_eq!(witness(s.game()), witness(restored.game()));
    resolve_top(&mut s);
    assert!(s.game().permanent_object(dragon).is_some());
}

#[test]
fn cr_707_9b_copy_artifact_adds_a_copiable_enchantment_type() {
    use managym::state::card::CardType;

    let mut s = five_color_setup(&["Copy Artifact", "Juggernaut", "Clone"]);
    let juggernaut = s.force_permanent_on_battlefield(0, "Juggernaut");
    s.set_player_mana_pool(0, "1U");
    cast(&mut s, "Copy Artifact");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(juggernaut)));
    settle(&mut s);
    let copy = s
        .battlefield_permanents_named(0, "Juggernaut")
        .into_iter()
        .find(|&id| id != juggernaut)
        .unwrap();

    s.set_player_mana_pool(0, "3U");
    let clone = cast_clone_as(&mut s, copy);
    for id in [copy, permanent_of(&s, clone).expect("Clone entered")] {
        assert_eq!(
            s.game().characteristics(id).types.types,
            [
                CardType::Artifact,
                CardType::Creature,
                CardType::Enchantment
            ]
            .into()
        );
    }
}

/// The five basic lands each tap for their own color, and Reality Fracture
/// reprints them with Unsummon.
#[test]
fn basic_lands_tap_for_their_color_and_are_fra_reprints() {
    use crate::support::play::tap_for_mana;
    use managym::state::mana::Mana;

    let printed = managym_cards::cards_printed_in("fra").unwrap();
    for (land, color) in [
        ("Plains", "W"),
        ("Island", "U"),
        ("Swamp", "B"),
        ("Mountain", "R"),
        ("Forest", "G"),
    ] {
        let key = format!("lea.{}", land.to_lowercase());
        assert!(printed.contains(key.as_str()), "{key}");
        let mut s = five_color_setup(&[]);
        let id = s.force_permanent_on_battlefield(0, land);
        s.set_player_mana_pool(0, "");
        s.allow_priority_floats();
        tap_for_mana(&mut s, id);
        assert_eq!(
            *s.game().state.players[0].mana_pool.mana(),
            Mana::parse(color)
        );
    }
    assert!(printed.contains("lea.unsummon"));
}

#[test]
fn unsummon_returns_a_creature_to_its_owners_hand() {
    let mut s = five_color_setup(&["Unsummon", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = card_of(&s, ogre);
    cast(&mut s, "Unsummon");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let back = now(&s, card);
    assert_eq!(zone_of(&s, back), Some(ZoneType::Hand));
    assert_eq!(current_object(&s, back).owner, PlayerId(1));
}

/// Give the opponent `count` creature cards in hand, cast Mind Twist at
/// them for `x` and return the discarded cards.
fn mind_twist_at_opponent(s: &mut Scenario, count: usize, x: usize) -> Vec<ObjectId> {
    use crate::support::{game::force_new_card_in_hand, inspect::hand, play::choose_mode};
    let before: Vec<_> = ["Gray Ogre", "Hill Giant"]
        .iter()
        .cycle()
        .take(count)
        .map(|name| force_new_card_in_hand(s, 1, name))
        .collect();
    cast(s, "Mind Twist");
    choose_mode(s, x);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(s);
    let after = hand(s, 1);
    before
        .into_iter()
        .filter(|card| !after.contains(card))
        .collect()
}

/// "Target player discards X cards at random" (CR 701.9b): X distinct
/// cards leave the hand together, a smaller hand is discarded whole, and
/// X = 0 discards nothing.
#[test]
fn mind_twist_discards_x_distinct_random_cards_clamped_to_hand_size() {
    for (count, x, expected) in [(4, 2, 2), (2, 5, 2), (3, 0, 0)] {
        let mut s = five_color_setup(&["Mind Twist", "Gray Ogre", "Hill Giant"]);
        let discarded = mind_twist_at_opponent(&mut s, count, x);
        assert_eq!(discarded.len(), expected, "{count} cards, X = {x}");
        assert_eq!(s.zone_size(1, ZoneType::Hand), count - expected);
        assert_eq!(s.zone_size(1, ZoneType::Graveyard), expected);
    }
}

/// The random choice comes from the game's seeded generator, so replaying
/// the same game discards the same cards.
#[test]
fn mind_twist_random_discard_replays_from_the_seed() {
    let run = || {
        let mut s = five_color_setup(&["Mind Twist", "Gray Ogre", "Hill Giant"]);
        mind_twist_at_opponent(&mut s, 6, 3)
    };
    let first = run();
    assert_eq!(first.len(), 3);
    assert_eq!(first, run());
}

/// The discards are one simultaneous event through the opponent's
/// Necrodominance: each discarded card is exiled instead.
#[test]
fn mind_twist_discards_through_necrodominance_into_exile() {
    let mut s = five_color_setup(&["Mind Twist", "Gray Ogre", "Hill Giant", "Necrodominance"]);
    s.force_permanent_on_battlefield(1, "Necrodominance");
    let discarded = mind_twist_at_opponent(&mut s, 4, 3);
    assert_eq!(discarded.len(), 3);
    for card in discarded {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    }
    assert_eq!(s.zone_size(1, ZoneType::Graveyard), 0);
}

/// CR 707.10a: a resolved spell copy ceases to exist rather than moving to a
/// graveyard, so graveyard replacements never redirect it. The original card
/// is redirected (Dryad Militant for an instant, Necrodominance for any card).
#[test]
fn spell_copies_are_not_redirected_by_graveyard_replacements() {
    use crate::support::{inspect::top_spell, play::target_opponent};
    use managym::state::game_object::ObjectKind;
    for replacer in ["Necrodominance", "Dryad Militant"] {
        let mut s = five_color_setup(&["Lightning Bolt", "Fork", replacer]);
        s.force_permanent_on_battlefield(0, replacer);
        cast(&mut s, "Lightning Bolt");
        target_opponent(&mut s);
        let bolt = top_spell(&s).object;
        cast(&mut s, "Fork");
        assert!(s.choose_target(Target::StackSpell(bolt)));
        resolve_top(&mut s);
        settle(&mut s);

        assert_eq!(zone_of(&s, bolt), Some(ZoneType::Exile), "{replacer}");
        let exiled = s
            .game()
            .state
            .zones
            .zone_objects(ZoneType::Exile, PlayerId(0));
        assert!(
            exiled
                .iter()
                .all(|&object| s.game().state[object].kind() != ObjectKind::Copy),
            "{replacer}"
        );
    }
}

/// Fork's copy of a counterspell may target the original counterspell. The
/// copy counters it (Force of Negation exiles it), and Lightning Bolt resolves.
#[test]
fn fork_copy_of_a_counterspell_counters_the_original() {
    use crate::support::{game::force_new_card_in_hand, inspect::top_spell, play::target_opponent};
    for (counter, mana, zone) in [
        ("Counterspell", "UU", ZoneType::Graveyard),
        ("Force of Negation", "UUU", ZoneType::Exile),
    ] {
        let mut s = five_color_setup(&["Lightning Bolt", "Fork", counter]);
        s.set_player_mana_pool(1, mana);
        let counter_card = force_new_card_in_hand(&mut s, 1, counter);
        cast(&mut s, "Lightning Bolt");
        target_opponent(&mut s);
        let bolt = top_spell(&s).object;
        s.pass_priority();

        choose(
            &mut s,
            |a| matches!(a, Action::CastSpell { object, .. } if *object == counter_card),
        );
        assert!(s.choose_target(Target::StackSpell(bolt)));
        let original = top_spell(&s).object;

        s.pass_priority(); // the caster holds priority until they pass (CR 117.3c)
        cast(&mut s, "Fork");
        assert!(s.choose_target(Target::StackSpell(original)));
        resolve_top(&mut s);
        assert!(s.choose_target(Target::StackSpell(original)));
        settle(&mut s);

        assert_eq!(zone_of(&s, original), Some(zone), "{counter}");
        s.assert_life(1, 17);
        s.assert_life(0, 20);
    }
}

/// Giant Spider's reach lets it stop a flyer; Savannah Lions, Fire Elemental
/// and War Mammoth deal their printed combat damage.
#[test]
fn vanilla_creatures_deal_their_printed_combat_damage() {
    use managym::state::card::Keyword;
    crate::printed_creature_combat("Savannah Lions", 2, 1, &[]);
    crate::printed_creature_combat("Fire Elemental", 5, 4, &[]);
    crate::printed_creature_combat("War Mammoth", 3, 3, &[Keyword::Trample]);
    crate::printed_creature_combat("Giant Spider", 2, 4, &[Keyword::Reach]);
}

/// Wall of Stone is a 0/8 defender: it is never offered as an attacker, and it
/// blocks and survives combat.
#[test]
fn wall_of_stone_is_a_zero_eight_defender_that_cannot_attack() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{pass_until, play_and_settle},
    };
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Wall of Stone", "Gray Ogre"]);
    s.set_player_mana_pool(0, "20WWWWWWUUUUUUBBBBBBRRRRRRGGGGGG");
    play_and_settle(&mut s, "Wall of Stone");
    let wall = permanent_named(&s, "Wall of Stone");
    clear_summoning_sickness(&mut s, wall);
    let face = s.game().characteristics(wall);
    assert_eq!(face.pt(), (0, 8));
    assert!(face.keywords.has(Keyword::Defender));
    let only_wall = s.snapshot();
    let ally = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ally);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert_eq!(s.action_space().kind, ActionSpaceKind::DeclareAttacker);
    assert!(!s.action_space().actions.iter().any(|action| matches!(
        action,
        Action::DeclareAttacker {
            permanent,
            attack: Some(_),
            ..
        } if *permanent == wall
    )));
    s.restore(&only_wall);
    let foe = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, foe);
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    s.declare_attack();
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    assert!(s.action_space().actions.iter().any(|action| matches!(
        action,
        Action::DeclareBlocker {
            blocker,
            attacker: Some(_),
            ..
        } if *blocker == wall
    )));
    s.declare_block();
    s.advance_to_active_step(1, StepKind::PostcombatMain);
    s.assert_life(0, 20);
    assert!(s.game().permanent_object(wall).is_some());
}

/// Disenchant destroys an artifact or an enchantment and rejects a creature.
#[test]
fn disenchant_destroys_an_artifact_or_enchantment_but_not_a_creature() {
    crate::check_targeted_removal("Disenchant", "Sol Ring", "Gray Ogre", ZoneType::Graveyard);
    crate::check_targeted_removal(
        "Disenchant",
        "Copy Artifact",
        "Gray Ogre",
        ZoneType::Graveyard,
    );
}

#[test]
fn disenchant_destroys_its_target_even_if_it_switches_types() {
    use crate::support::game::until_end_of_turn;
    use managym::state::{card::CardType, effect::Modification};
    for (start, finish) in [
        ("Sol Ring", CardType::Enchantment),
        ("Impact Tremors", CardType::Artifact),
    ] {
        let mut s = five_color_setup(&["Disenchant", start]);
        let target = s.force_permanent_on_battlefield(1, start);
        let object = card_of(&s, target);
        cast(&mut s, "Disenchant");
        assert!(s.choose_target(Target::Permanent(target)));
        until_end_of_turn(
            &mut s,
            target,
            Modification::SetTypes {
                types: vec![finish],
                subtypes: vec![],
            },
        );
        settle(&mut s);
        assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
    }
}

#[test]
fn juggernaut_does_not_attack_when_unable_or_when_a_tax_is_declined() {
    use crate::support::{
        game::{clear_summoning_sickness, until_end_of_turn},
        play::attack_with,
    };
    use managym::state::{card::StaticAbility, effect::Modification, mana::ManaCost};
    for (ready, tapped, taxed, ends_at) in [
        (false, false, false, 18),
        (true, true, false, 18),
        (true, false, true, 20),
    ] {
        let mut s = five_color_setup(&["Juggernaut", "Gray Ogre"]);
        let juggernaut = s.force_permanent_on_battlefield(0, "Juggernaut");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        clear_summoning_sickness(&mut s, ogre);
        if ready {
            clear_summoning_sickness(&mut s, juggernaut);
        }
        s.game_mut().state.permanents[juggernaut]
            .as_mut()
            .unwrap()
            .tapped = tapped;
        if taxed {
            let source = s.force_permanent_on_battlefield(1, "Forest");
            until_end_of_turn(
                &mut s,
                source,
                Modification::GrantStatic(Box::new(StaticAbility::AttackTax {
                    cost: ManaCost::parse("{1}"),
                    condition: None,
                })),
            );
            s.advance_to_active_step(0, StepKind::BeginningOfCombat);
            s.force_permanent_on_battlefield(0, "Forest");
        }
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        if taxed {
            while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
                s.decline_attack();
            }
        } else {
            attack_with(&mut s, ogre);
        }
        s.advance_to_active_step(0, StepKind::PostcombatMain);
        s.assert_life(1, ends_at);
    }
}

/// Giant Growth gives +3/+3 until end of turn.
#[test]
fn giant_growth_gives_three_three_until_end_of_turn() {
    crate::assert_targeted_pump("Giant Growth", "Gray Ogre", 0, (5, 5), &[], 0, 0);
}

#[test]
fn copy_artifact_copies_color_or_enters_as_an_inert_enchantment() {
    use managym::state::mana::Color;

    let mut s = five_color_setup(&["Copy Artifact", "Juggernaut"]);
    let first = cast(&mut s, "Copy Artifact");
    settle(&mut s);
    let first = permanent_of(&s, first).unwrap();
    let view = s.game().characteristics(first);
    assert_eq!(view.name, "Copy Artifact");
    assert!(view.types.is_enchantment());
    assert!(!view.types.is_artifact());
    assert!(view.colors.contains(&Color::Blue));

    let juggernaut = s.force_permanent_on_battlefield(1, "Juggernaut");
    let second = cast(&mut s, "Copy Artifact");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(juggernaut)));
    settle(&mut s);
    let view = s.game().characteristics(permanent_of(&s, second).unwrap());
    assert_eq!(view.name, "Juggernaut");
    assert!(view.colors.is_empty());
}

/// Player 0 controls Library of Leng and casts Mind Rot on themself,
/// holding the two named cards.
fn rot_yourself(second: &str) -> (Scenario, [ObjectId; 2]) {
    let mut s = five_color_setup(&["Library of Leng", "Mind Roots", "Gray Ogre", second]);
    s.force_permanent_on_battlefield(0, "Library of Leng");
    let first = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let second = force_new_card_in_hand(&mut s, 0, second);
    cast(&mut s, "Mind Roots");
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    (s, [first, second])
}

fn discard(s: &mut Scenario, card: ObjectId) {
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::Discard,
        "no discard".into(),
    );
    select_card(s, card);
}

fn offered_replacement(s: &Scenario) -> bool {
    s.action_space()
        .actions
        .iter()
        .any(|action| matches!(action, Action::Decline { .. }))
}

fn answer(s: &mut Scenario, apply: bool) {
    assert!(offered_replacement(s), "{:?}", s.action_space().actions);
    choose(s, |action| match action {
        Action::ChooseMode { .. } => apply,
        Action::Decline { .. } => !apply,
        _ => false,
    });
}

#[test]
fn library_of_leng_puts_a_discard_on_top_or_lets_it_go() {
    let (mut s, [first, second]) = rot_yourself("Hill Giant");
    discard(&mut s, first);
    discard(&mut s, second);
    answer(&mut s, true);
    answer(&mut s, false);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, first)), Some(ZoneType::Library));
    assert_eq!(card_of_top(&s), Some("Gray Ogre".to_string()));
    assert_eq!(zone_of(&s, now(&s, second)), Some(ZoneType::Graveyard));
}

fn card_of_top(s: &Scenario) -> Option<String> {
    let top = library_top(s, 0);
    Some(s.game().state[top].name.clone())
}

#[test]
fn library_of_leng_lets_its_owner_order_two_discards() {
    let (mut s, [first, second]) = rot_yourself("Hill Giant");
    discard(&mut s, first);
    discard(&mut s, second);
    answer(&mut s, true);
    answer(&mut s, true);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    // The first card chosen is drawn first.
    let on_top = now(&s, first);
    select_card(&mut s, on_top);
    settle(&mut s);
    assert_eq!(card_of_top(&s), Some("Gray Ogre".to_string()));
}

#[test]
fn library_of_leng_does_not_replace_a_discard_paid_as_a_cost() {
    let mut s = five_color_setup(&["Library of Leng", "Thrill of Possibility", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Library of Leng");
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    cast(&mut s, "Thrill of Possibility");
    s.advance_until(
        |s| zone_of(s, now(s, ogre)) != Some(ZoneType::Hand),
        "cost never paid".into(),
    );
    assert_eq!(zone_of(&s, now(&s, ogre)), Some(ZoneType::Graveyard));
    assert!(!offered_replacement(&s));
}

fn offered(s: &Scenario) -> bool {
    s.action_space()
        .actions
        .iter()
        .any(|action| matches!(action, Action::Decline { .. }))
}

#[test]
fn library_of_leng_applies_to_an_opponents_effect() {
    let mut s = five_color_setup(&["Library of Leng", "Mind Roots", "Gray Ogre"]);
    s.force_permanent_on_battlefield(1, "Library of Leng");
    let theirs = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    cast(&mut s, "Mind Roots");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    s.advance_until(offered, "no offer".into());
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    answer(&mut s, true);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, theirs)), Some(ZoneType::Library));
}

/// CR 701.9c: a card discarded to a library unrevealed has no known
/// characteristics, so "a land card discarded this way" can't be it.
#[test]
fn library_of_leng_hides_the_discarded_card_from_discarded_this_way() {
    let (mut s, [ogre, land]) = rot_yourself("Mountain");
    discard(&mut s, ogre);
    discard(&mut s, land);
    answer(&mut s, false);
    answer(&mut s, true);
    assert_eq!(
        s.action_space().kind,
        ActionSpaceKind::Priority,
        "no land to put onto the battlefield: {:?}",
        s.action_space().actions
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, land)), Some(ZoneType::Library));
}

#[test]
fn library_of_leng_does_not_show_the_opponent_the_discarded_card() {
    let seen_by_opponent = |kept: &str| {
        let mut s = five_color_setup(&["Library of Leng", "Mind Roots", "Gray Ogre", "Hill Giant"]);
        s.force_permanent_on_battlefield(0, "Library of Leng");
        let hidden = force_new_card_in_hand(&mut s, 0, kept);
        cast(&mut s, "Mind Roots");
        assert!(s.choose_target(Target::Player(PlayerId(0))));
        s.advance_until(offered, "no offer".into());
        answer(&mut s, true);
        settle(&mut s);
        assert_eq!(library_top(&s, 0), now(&s, hidden));
        let seen = Observation::for_player(s.game(), PlayerId(1)).to_json();
        let name = s.game().state[now(&s, hidden)].name.clone();
        (seen, name)
    };
    let (ogre, _) = seen_by_opponent("Gray Ogre");
    let (giant, _) = seen_by_opponent("Hill Giant");
    assert_eq!(ogre, giant);
}

#[test]
fn library_of_leng_discards_still_trigger_discard_abilities() {
    let mut s = five_color_setup(&[
        "Library of Leng",
        "Mind Roots",
        "Gray Ogre",
        "Hill Giant",
        "Marauding Mako",
    ]);
    s.force_permanent_on_battlefield(0, "Library of Leng");
    let mako = s.force_permanent_on_battlefield(0, "Marauding Mako");
    let first = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let second = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    cast(&mut s, "Mind Roots");
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    discard(&mut s, first);
    discard(&mut s, second);
    answer(&mut s, true);
    answer(&mut s, false);
    settle(&mut s);
    assert_eq!(counters_of(&s, mako, CounterKind::PlusOnePlusOne), 2);
}

#[test]
fn library_of_leng_ignores_cards_milled_from_a_library() {
    let mut s = five_color_setup(&["Library of Leng", "Space-Time Anomaly"]);
    s.force_permanent_on_battlefield(0, "Library of Leng");
    let before = s.zone_size(0, ZoneType::Graveyard);
    cast(&mut s, "Space-Time Anomaly");
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    s.advance_until(
        |s| {
            assert!(!offered(s));
            s.game().state.stack_objects.is_empty()
                && s.action_space().kind == ActionSpaceKind::Priority
        },
        "never resolved".into(),
    );
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), before + 21);
}

#[test]
fn library_of_leng_is_offered_after_a_random_discard_is_known() {
    let mut s = five_color_setup(&["Library of Leng", "Curse-Marred Demon", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Library of Leng");
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    cast(&mut s, "Curse-Marred Demon");
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::LookAndSelect,
        "no search".into(),
    );
    let found = crate::support::inspect::offered_cards(&s)[0];
    crate::support::play::select_card(&mut s, found);
    s.advance_until(offered, "no offer".into());
    // The random card is already picked: it is the offer's subject while
    // it is still in the owner's hand.
    let picked = Observation::for_player(s.game(), PlayerId(0));
    assert!(zone_of(&s, now(&s, ogre)) == Some(ZoneType::Hand) || !picked.agent_cards.is_empty());
    answer(&mut s, true);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), 1);
}

#[test]
fn library_of_leng_and_a_hand_size_limit_apply_in_timestamp_order() {
    let limit = |first: &str, second: &str| {
        let mut s = five_color_setup(&["Library of Leng", "The Ten Rings"]);
        enter_and_settle(&mut s, first);
        enter_and_settle(&mut s, second);
        s.game().maximum_hand_size(PlayerId(0))
    };
    assert_eq!(limit("Library of Leng", "The Ten Rings"), Some(10));
    assert_eq!(limit("The Ten Rings", "Library of Leng"), None);
}

#[test]
fn berserk_doubles_power_and_destroys_only_an_attacker_at_the_end_step() {
    use crate::support::game::{five_color_setup, force_new_card_in_hand};
    use crate::support::inspect::keywords;
    use crate::support::play::{attack_with, cast_card, settle};
    use managym::flow::turn::StepKind;
    use managym::state::game_object::Target;

    for attacks in [true, false] {
        let mut s = five_color_setup(&["Berserk", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        crate::support::game::clear_summoning_sickness(&mut s, ogre);
        let berserk = force_new_card_in_hand(&mut s, 0, "Berserk");
        cast_card(&mut s, berserk);
        s.choose_target(Target::Permanent(ogre));
        settle(&mut s);
        assert_eq!(s.game().characteristics(ogre).power, 4);
        assert!(keywords(&s, ogre).has(managym::state::card::Keyword::Trample));
        if attacks {
            s.advance_to_active_step(0, StepKind::DeclareAttackers);
            attack_with(&mut s, ogre);
        }
        s.advance_to_active_step(0, StepKind::PostcombatMain);
        let late = force_new_card_in_hand(&mut s, 0, "Berserk");
        assert!(!crate::support::play::castable(&mut s, late));
        s.advance_to_active_step(1, StepKind::Upkeep);
        assert_eq!(s.game().permanent_object(ogre).is_none(), attacks);
    }
}

#[test]
fn berserk_is_castable_on_either_turn_until_the_combat_damage_step() {
    use crate::support::game::{
        clear_summoning_sickness, five_color_setup, force_new_card_in_hand,
    };
    use crate::support::play::{castable, pass_until};
    use managym::agent::action::ActionSpaceKind;
    use managym::flow::turn::StepKind;

    let mut s = five_color_setup(&["Berserk", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let berserk = force_new_card_in_hand(&mut s, 0, "Berserk");
    crate::support::game::force_lands(&mut s, 0, "Forest", 1);
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.pass_priority();
    assert!(castable(&mut s, berserk));
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    s.declare_attack();
    pass_until(&mut s, ActionSpaceKind::Priority);
    assert!(s.game().state.turn.current_step_kind() < StepKind::CombatDamage);
}

#[test]
fn berserk_destroys_the_attacker_even_after_it_stops_being_a_creature() {
    use crate::support::game::{
        clear_summoning_sickness, five_color_setup, force_new_card_in_hand, until_end_of_turn,
    };
    use crate::support::play::{attack_with, cast_card, settle, spend_colorless};
    use managym::flow::turn::StepKind;
    use managym::state::game_object::Target;
    use managym::state::{card::CardType, effect::Modification};

    let mut s = five_color_setup(&["Berserk", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let berserk = force_new_card_in_hand(&mut s, 0, "Berserk");
    cast_card(&mut s, berserk);
    s.choose_target(Target::Permanent(ogre));
    spend_colorless(&mut s);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::SetTypes {
            types: [CardType::Enchantment].into_iter().collect(),
            subtypes: Vec::new(),
        },
    );
    assert!(!s.game().characteristics(ogre).is_creature());
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(s.game().permanent_object(ogre).is_none());
}

#[test]
fn armageddon_destroys_every_land_on_both_sides() {
    let mut s = five_color_setup(&["Armageddon", "Mountain", "Forest", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Mountain");
    s.force_permanent_on_battlefield(1, "Forest");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Armageddon");
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Mountain").is_empty());
    assert!(s.battlefield_permanents_named(1, "Forest").is_empty());
    assert!(permanent_of(&s, card_of(&s, ogre)).is_some());
}

/// Lord of Atlantis gives other Merfolk of either player +1/+1 and
/// islandwalk (CR 702.14c): unblockable only against an Island controller.
#[test]
fn lord_of_atlantis_gives_other_merfolk_islandwalk_against_an_island_controller() {
    use crate::support::cards::blocks_against;

    let setup = |land: &str| {
        let mut s =
            five_color_setup(&["Lord of Atlantis", "Mindspring Merfolk", "Gray Ogre", land]);
        let lord = s.force_permanent_on_battlefield(0, "Lord of Atlantis");
        let merfolk = s.force_permanent_on_battlefield(0, "Mindspring Merfolk");
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        s.force_permanent_on_battlefield(1, land);
        (s, lord, merfolk, ogre)
    };
    let offered = |s: &mut Scenario, attacker| {
        let mut blocks = blocks_against(s, attacker);
        blocks.retain(|(_, offered)| !offered.is_empty());
        blocks
    };

    let (mut s, lord, merfolk, _) = setup("Island");
    assert_eq!(s.game().characteristics(merfolk).pt(), (2, 2));
    assert_eq!(s.game().characteristics(lord).pt(), (2, 2));
    assert!(offered(&mut s, merfolk).is_empty());

    let (mut s, _, merfolk, ogre) = setup("Mountain");
    assert_eq!(offered(&mut s, merfolk), [(ogre, vec![merfolk])]);
}

/// Lord of Atlantis affects other Merfolk of either player, and a nonbasic
/// Island still enables islandwalk (CR 702.14c, 205.3i).
#[test]
fn lord_of_atlantis_pumps_the_opponents_merfolk_and_islandwalk_sees_nonbasic_islands() {
    use crate::support::cards::blocks_against;

    let mut s = five_color_setup(&[
        "Lord of Atlantis",
        "Mindspring Merfolk",
        "Gray Ogre",
        "Breeding Pool",
    ]);
    s.force_permanent_on_battlefield(0, "Lord of Atlantis");
    let theirs = s.force_permanent_on_battlefield(1, "Mindspring Merfolk");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert_eq!(s.game().characteristics(theirs).pt(), (2, 2));
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));

    let mut s = five_color_setup(&[
        "Lord of Atlantis",
        "Mindspring Merfolk",
        "Gray Ogre",
        "Breeding Pool",
    ]);
    s.force_permanent_on_battlefield(0, "Lord of Atlantis");
    let merfolk = s.force_permanent_on_battlefield(0, "Mindspring Merfolk");
    s.force_permanent_on_battlefield(1, "Breeding Pool");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let mut blocks = blocks_against(&mut s, merfolk);
    blocks.retain(|(_, offered)| !offered.is_empty());
    assert!(blocks.is_empty());
}

/// CR 702.14a: the granted islandwalk is observed as one word, "Islandwalk",
/// on every affected Merfolk and on nothing else.
#[test]
fn lord_of_atlantis_islandwalk_is_observed_as_one_word() {
    use crate::support::inspect::observed;
    let mut s = five_color_setup(&["Lord of Atlantis", "Mindspring Merfolk", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Lord of Atlantis");
    let merfolk = s.force_permanent_on_battlefield(0, "Mindspring Merfolk");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    assert_eq!(observed(&s, merfolk).landwalk, ["Islandwalk"]);
    assert!(observed(&s, ogre).landwalk.is_empty());
}
