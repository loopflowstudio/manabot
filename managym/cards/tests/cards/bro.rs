//! Tests for cards filed in `src/bro.rs`, in card order.

use crate::support::inspect::zone_of;
use crate::support::{
    game::{five_color_setup, five_color_unfunded_setup, plant_in_graveyard, Scenario},
    inspect::{can_cast, find_owned_card, offered_targets, permanent, permanent_named},
    play::{activate_card, attack_with, cast, pass_until, spend_colorless},
};
use managym::{
    agent::action::ActionSpaceKind,
    flow::turn::StepKind,
    state::{
        card::Keyword,
        game_object::{PermanentId, PlayerId, Target},
        zone::ZoneType,
    },
};

/// Resolve to rest, choosing `target` whenever a target is asked.
fn settle_targeting(s: &mut Scenario, target: Target) {
    for _ in 0..40 {
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(offered_targets(s).contains(&target), "{target:?} offered");
            assert!(s.choose_target(target));
        } else if s.action_space().kind == ActionSpaceKind::OrderTriggers {
            s.step_action(0);
        } else if s.action_space().kind == ActionSpaceKind::Priority
            && s.game().state.stack_objects.is_empty()
            && s.game().state.pending_triggers.is_empty()
        {
            return;
        } else {
            s.pass_priority();
        }
    }
    panic!("stack did not settle");
}

fn powerstones(s: &Scenario, player: usize) -> Vec<bool> {
    s.battlefield_permanents_named(player, "Powerstone Token")
        .into_iter()
        .map(|id| permanent(s, id).tapped)
        .collect()
}

#[test]
fn cityscape_leveler_cast_trigger_destroys_and_pays_the_controller_a_tapped_powerstone() {
    let mut s = five_color_setup(&["Cityscape Leveler", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast(&mut s, "Cityscape Leveler");
    spend_colorless(&mut s);
    settle_targeting(&mut s, Target::Permanent(ogre));
    assert!(s.game().state.permanents[ogre].is_none());
    assert_eq!(powerstones(&s, 1), vec![true]);
    assert!(powerstones(&s, 0).is_empty());
    assert_eq!(
        s.battlefield_permanents_named(0, "Cityscape Leveler").len(),
        1
    );
}

/// Academy links a cast trigger to its source spell while that spell is on
/// the stack, by the object id its stack entry shows, and drops the link once
/// the spell has left (CR 400.7).
#[test]
fn cityscape_leveler_cast_trigger_names_its_spell_on_the_stack_as_source() {
    use crate::support::game::move_card;
    use managym::agent::observation::Observation;
    use managym::experience::SubjectRef;
    use managym::state::stack_object::StackObject;
    let mut s = five_color_setup(&["Cityscape Leveler"]);
    s.game_mut().scenario_refresh_priority().unwrap();
    cast(&mut s, "Cityscape Leveler");
    spend_colorless(&mut s);
    for _ in 0..8 {
        if s.game().state.stack_objects.len() == 2 {
            break;
        }
        s.step_action(0);
    }
    let stack = &s.game().state.stack_objects;
    let (StackObject::Spell(spell), trigger) = (&stack[0], &stack[1]) else {
        panic!("the spell is under its cast trigger");
    };
    let StackObject::TriggeredAbility(cast_trigger) = trigger else {
        panic!("expected the printed cast trigger");
    };
    assert!(cast_trigger.inline.is_none());
    assert_eq!(cast_trigger.ability_index, 0);
    let spell = spell.object;
    let key = format!("stack_source:{}", trigger.id().0);
    let observation = Observation::for_player(s.game(), PlayerId(0));
    let description = observation.stack_objects[0].description.as_deref().unwrap();
    assert!(
        description.starts_with("Cityscape Leveler — When you cast this spell:"),
        "{description}"
    );
    assert!(observation.continuation[0].program.is_empty());
    let shown = observation
        .stack_objects
        .iter()
        .find_map(|entry| entry.spell.as_ref())
        .expect("the spell's stack entry")
        .object_id as u32;
    let Some(SubjectRef::Object { id }) = s.game().presentation_subjects().get(&key).cloned()
    else {
        panic!("the spell source is named");
    };
    assert_eq!(id.entity, shown);

    move_card(&mut s, spell, ZoneType::Graveyard);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert!(!s.game().presentation_subjects().contains_key(&key));
}

#[test]
fn cityscape_leveler_attack_trigger_declined_leaves_itself_and_makes_no_powerstone() {
    use crate::support::{game::clear_summoning_sickness, play::settle};
    use managym::agent::action::ActionType;

    let mut s = five_color_setup(&["Cityscape Leveler"]);
    let leveler = s.force_permanent_on_battlefield(0, "Cityscape Leveler");
    clear_summoning_sickness(&mut s, leveler);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, leveler);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Cityscape Leveler"),
        vec![leveler]
    );
    assert!(powerstones(&s, 0).is_empty());
    assert!(powerstones(&s, 1).is_empty());
}

#[test]
fn powerstone_mana_pays_for_artifact_spells_but_not_nonartifact_spells() {
    for (pool, name, castable) in [
        ("1R", "Gray Ogre", false),
        ("2R", "Gray Ogre", true),
        ("7", "Cityscape Leveler", true),
        ("6", "Cityscape Leveler", false),
    ] {
        let mut s = five_color_unfunded_setup(&["Cityscape Leveler", "Gray Ogre"]);
        s.force_card_in_hand(0, name);
        let stone = s
            .game_mut()
            .create_token("token.powerstone", PlayerId(0))
            .expect("powerstone");
        let face = s.game().characteristics(stone);
        assert!(face.types.is_artifact());
        assert!(face.subtypes.iter().any(|subtype| subtype == "Powerstone"));
        s.set_player_mana_pool(0, pool);
        s.game_mut().scenario_refresh_priority().unwrap();
        let object = find_owned_card(&s, 0, name);
        assert_eq!(
            can_cast(&s, object),
            castable,
            "{name} with {pool} and a Powerstone"
        );
    }
}

#[test]
fn unearthed_cityscape_leveler_has_haste_and_is_exiled_instead_of_destroyed() {
    let mut s = five_color_setup(&["Cityscape Leveler"]);
    let object = plant_in_graveyard(&mut s, 0, "Cityscape Leveler");
    activate_card(&mut s, object, 0);
    spend_colorless(&mut s);
    settle_targeting(&mut s, Target::Player(PlayerId(1)));
    let leveler = permanent_named(&s, "Cityscape Leveler");
    assert!(powerstones(&s, 0).is_empty() && powerstones(&s, 1).is_empty());
    assert!(s
        .game()
        .characteristics(leveler)
        .keywords
        .has(Keyword::Haste));
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, leveler);
    // Its attack trigger destroys the Leveler itself: it is exiled instead,
    // and its controller still creates the Powerstone.
    settle_targeting(&mut s, Target::Permanent(leveler));
    assert_eq!(zone_of(&s, object), Some(ZoneType::Exile));
    assert_eq!(powerstones(&s, 0), vec![true]);
}

#[test]
fn unearthed_cityscape_leveler_does_not_return_a_card_that_left_the_graveyard() {
    use crate::support::{
        game::move_card,
        play::{settle, target_opponent},
    };
    use managym::state::stack_object::StackObject;

    let mut s = five_color_setup(&["Cityscape Leveler", "Lightning Bolt"]);
    let object = plant_in_graveyard(&mut s, 0, "Cityscape Leveler");
    activate_card(&mut s, object, 0);
    spend_colorless(&mut s);
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [StackObject::ActivatedAbility(_)]
    ));
    assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
    cast(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    move_card(&mut s, object, ZoneType::Exile);
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Exile));
    assert!(s
        .battlefield_permanents_named(0, "Cityscape Leveler")
        .is_empty());
}

#[test]
fn unearthed_cityscape_leveler_is_exiled_at_the_next_end_step() {
    let mut s = five_color_setup(&["Cityscape Leveler"]);
    let object = plant_in_graveyard(&mut s, 0, "Cityscape Leveler");
    activate_card(&mut s, object, 0);
    spend_colorless(&mut s);
    settle_targeting(&mut s, Target::Player(PlayerId(1)));
    assert_eq!(zone_of(&s, object), Some(ZoneType::Battlefield));
    let leveler = permanent_named(&s, "Cityscape Leveler");
    crate::support::game::until_end_of_turn(
        &mut s,
        leveler,
        managym::state::effect::Modification::LoseAllAbilities,
    );
    s.advance_to_step(StepKind::End);
    let obs = managym::agent::observation::Observation::for_player(s.game(), PlayerId(0));
    let description = obs
        .stack_objects
        .last()
        .unwrap()
        .description
        .as_deref()
        .unwrap();
    assert!(
        description.starts_with("Cityscape Leveler — delayed ability:"),
        "{description}"
    );
    settle_targeting(&mut s, Target::Player(PlayerId(1)));
    assert_eq!(zone_of(&s, object), Some(ZoneType::Exile));
}

/// Goblin Firebomb pays {7}, its tap and itself to destroy any permanent, a
/// land included, and has flash.
#[test]
fn goblin_firebomb_sacrifices_itself_to_destroy_any_permanent_and_has_flash() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_lands},
        inspect::{card_of, zone_of},
        play::{activate, settle},
    };
    use managym::state::{game_object::Target, player::ManaPayment, zone::ZoneType};
    let mut s = five_color_unfunded_setup(&["Goblin Firebomb"]);
    let bomb = s.force_permanent_on_battlefield(0, "Goblin Firebomb");
    let bomb_card = card_of(&s, bomb);
    force_lands(&mut s, 0, "Mountain", 7);
    let plains = s.force_permanent_on_battlefield(1, "Plains");
    let plains_card = card_of(&s, plains);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    activate(&mut s, bomb, 0);
    assert!(s.choose_target(Target::Permanent(plains)));
    assert_eq!(zone_of(&s, bomb_card), Some(ZoneType::Graveyard));
    assert_eq!(s.untapped_permanents_named(0, "Mountain"), 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, plains_card), Some(ZoneType::Graveyard));

    crate::support::play::casts_at_instant_speed("Goblin Firebomb");
}

#[test]
fn foundations_5d_bushwhack() {
    use crate::support::game::five_color_setup;
    use crate::support::inspect::{
        card_of, library_card, offered_cards, offered_targets, permanent, zone_of,
    };
    use crate::support::play::{cast, choose_mode, pass_until, select_card, settle};
    use managym::agent::action::ActionSpaceKind;
    use managym::state::game_object::{PlayerId, Target};
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Bushwhack", "Gray Ogre", "Hill Giant"]);
    let ally = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let enemy = s.force_permanent_on_battlefield(1, "Hill Giant");
    cast(&mut s, "Bushwhack");
    assert!(crate::support::inspect::mode_labels(&s)[1].contains("fights"));
    let mut search = s.clone();
    choose_mode(&mut search, 0);
    pass_until(&mut search, ActionSpaceKind::LookAndSelect);
    assert_eq!(search.action_space().player, Some(PlayerId(0)));
    let forest = library_card(&search, 0, "Forest");
    assert!(!offered_cards(&search).contains(&library_card(&search, 0, "Gray Ogre")));
    let definition = search.game().state[forest].definition_id;
    select_card(&mut search, forest);
    settle(&mut search);
    assert_eq!(zone_of(&search, forest), Some(ZoneType::Hand));
    assert!(search.game().state.events.iter().any(|event| matches!(
        event,
        managym::flow::event::GameEvent::CardRevealed { definition: shown, .. } if *shown == definition
    )));
    assert_eq!(
        search.game().state.players[0].known_hand.get(&definition),
        Some(&1)
    );
    choose_mode(&mut s, 1);
    assert!(!offered_targets(&s).contains(&Target::Permanent(enemy)));
    assert!(s.choose_target(Target::Permanent(ally)));
    assert!(!offered_targets(&s).contains(&Target::Permanent(ally)));
    assert!(s.choose_target(Target::Permanent(enemy)));
    let ogre = card_of(&s, ally);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
    assert_eq!(permanent(&s, enemy).damage, 2);
}

#[test]
fn foundations_5e_deadly_riposte() {
    use crate::support::game::five_color_setup;
    use crate::support::inspect::{card_of, offered_targets, zone_of};
    use crate::support::play::{cast, settle};
    use managym::state::game_object::Target;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Deadly Riposte", "Gray Ogre"]);
    let untapped = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let tapped = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut().state.permanents[tapped]
        .as_mut()
        .unwrap()
        .tapped = true;
    let card = card_of(&s, tapped);
    cast(&mut s, "Deadly Riposte");
    assert_eq!(offered_targets(&s), [Target::Permanent(tapped)]);
    assert!(s.choose_target(Target::Permanent(tapped)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    assert!(s.game().state.permanents[untapped].is_some());
    assert_eq!(s.life(0), 22);
}

/// "Obliterating Bolt deals 4 damage to target creature or planeswalker. If
/// that creature or planeswalker would die this turn, exile it instead."
#[test]
fn foundations_5g_obliterating_bolt() {
    crate::assert_damage_exiles_creature_or_planeswalker("Obliterating Bolt", 4);
}

#[test]
fn demolition_field_destroys_nonbasic_and_lets_both_players_search_untapped_basics() {
    use crate::support::{
        inspect::{card_of, library_card, tapped},
        play::{activate, choose, select_card, settle},
    };
    use managym::{agent::action::Action, state::player::ManaPayment};

    let mut s = five_color_setup(&["Demolition Field", "Azorius Guildgate"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let field = s.force_permanent_on_battlefield(0, "Demolition Field");
    let field_card = card_of(&s, field);
    let basic = s.force_permanent_on_battlefield(1, "Plains");
    let gate = s.force_permanent_on_battlefield(1, "Azorius Guildgate");
    let gate_card = card_of(&s, gate);

    activate(&mut s, field, 0);
    let offers = offered_targets(&s);
    assert!(offers.contains(&Target::Permanent(gate)));
    assert!(!offers.contains(&Target::Permanent(basic)));
    assert!(s.choose_target(Target::Permanent(gate)));
    assert_eq!(zone_of(&s, field_card), Some(ZoneType::Graveyard));

    // Target's controller (player 1) may search for an untapped basic.
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    let their_basic = library_card(&s, 1, "Island");
    select_card(&mut s, their_basic);

    // Controller (player 0) may search for an untapped basic.
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    let our_basic = library_card(&s, 0, "Forest");
    select_card(&mut s, our_basic);
    settle(&mut s);

    assert_eq!(zone_of(&s, gate_card), Some(ZoneType::Graveyard));
    let their_perm = crate::support::inspect::permanent_of(&s, their_basic).unwrap();
    let our_perm = crate::support::inspect::permanent_of(&s, our_basic).unwrap();
    assert!(!tapped(&s, their_perm));
    assert!(!tapped(&s, our_perm));
}

/// Giant Cindermaw is a 4/3 trampler, and while it is on the battlefield no
/// player gains life: a lifelinker's damage gains nothing, and gaining resumes
/// once it leaves.
#[test]
fn giant_cindermaw_stops_life_gain_while_on_the_battlefield() {
    use crate::support::{
        game::{clear_summoning_sickness, move_card},
        play::{attack_with, enter_and_settle},
    };
    crate::printed_creature_combat("Giant Cindermaw", 4, 3, &[Keyword::Trample]);
    for (maw_leaves, life) in [(false, 20), (true, 21)] {
        let mut s = five_color_setup(&["Giant Cindermaw", "Healer's Hawk"]);
        let maw = enter_and_settle(&mut s, "Giant Cindermaw");
        let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk");
        clear_summoning_sickness(&mut s, hawk);
        if maw_leaves {
            move_card(&mut s, maw, ZoneType::Graveyard);
        }
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, hawk);
        s.advance_to_active_step(0, StepKind::PostcombatMain);
        s.assert_life(1, 19);
        s.assert_life(0, life);
    }
}

#[test]
fn deadly_riposte_does_not_gain_life_when_its_target_untaps() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{cast_card, choose_mode, resolve_top, settle},
    };
    use managym::state::player::ManaPayment;

    let mut s = five_color_setup(&["Deadly Riposte", "Hill Giant", "Emerald Charm", "Bear Cub"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.game_mut().state.permanents[giant]
        .as_mut()
        .unwrap()
        .tapped = true;
    // The spare target keeps target selection explicit.
    let spare = s.force_permanent_on_battlefield(1, "Bear Cub");
    s.game_mut().state.permanents[spare]
        .as_mut()
        .unwrap()
        .tapped = true;
    cast(&mut s, "Deadly Riposte");
    assert!(s.choose_target(Target::Permanent(giant)));
    s.pass_priority();
    s.set_player_mana_pool(1, "G");
    let charm = force_new_card_in_hand(&mut s, 1, "Emerald Charm");
    cast_card(&mut s, charm);
    choose_mode(&mut s, 0);
    assert!(s.choose_target(Target::Permanent(giant)));
    resolve_top(&mut s);
    assert!(!permanent(&s, giant).tapped);
    settle(&mut s);
    assert_eq!(permanent(&s, giant).damage, 0);
    s.assert_life(0, 20);
}

#[test]
fn demolition_field_searches_for_an_indestructible_target_but_not_an_illegal_one() {
    use crate::support::{
        game::{move_card, until_end_of_turn},
        inspect::{card_of, library_card},
        play::{activate, choose, select_card, settle},
    };
    use managym::{
        agent::action::Action,
        state::{card::Keywords, effect::Modification, player::ManaPayment},
    };

    let mut s = five_color_setup(&["Demolition Field", "Azorius Guildgate"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let field = s.force_permanent_on_battlefield(0, "Demolition Field");
    let gate = s.force_permanent_on_battlefield(1, "Azorius Guildgate");
    let target = card_of(&s, gate);
    until_end_of_turn(
        &mut s,
        gate,
        Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
    );
    activate(&mut s, field, 0);
    assert!(s.choose_target(Target::Permanent(gate)));
    let mut illegal = s.clone();
    move_card(&mut illegal, target, ZoneType::Hand);
    crate::support::play::resolve_top(&mut illegal);
    assert_eq!(illegal.action_space().kind, ActionSpaceKind::Priority);
    assert!(illegal.game().state.stack_objects.is_empty());
    assert!(illegal.battlefield_permanents_named(1, "Island").is_empty());
    assert!(illegal.battlefield_permanents_named(0, "Forest").is_empty());

    for (player, name) in [(1, "Island"), (0, "Forest")] {
        pass_until(&mut s, ActionSpaceKind::PayOrNot);
        assert_eq!(s.action_space().player, Some(PlayerId(player)));
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        let basic = library_card(&s, player, name);
        select_card(&mut s, basic);
        assert_eq!(zone_of(&s, basic), Some(ZoneType::Battlefield));
    }
    settle(&mut s);
    assert_eq!(zone_of(&s, target), Some(ZoneType::Battlefield));
}

#[test]
fn giant_cindermaw_prevents_life_gain_but_not_the_rest_of_the_spell() {
    use crate::support::{
        game::move_to_hand,
        play::{cast_card, settle},
    };
    use managym::state::{
        ability::{Effect, EffectValue, PlayerQuantity, PlayerSelector},
        player::ManaPayment,
    };

    for fixed_total in [false, true] {
        let mut s = five_color_setup(&["Giant Cindermaw", "Sorin's Thirst", "Gray Ogre"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.force_permanent_on_battlefield(0, "Giant Cindermaw");
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let card = crate::support::inspect::card_of(&s, ogre);
        let thirst = move_to_hand(&mut s, "Sorin's Thirst");
        if fixed_total {
            // CR 119.5: setting life to 25 means gaining the difference.
            let life = EffectValue::player(PlayerSelector::You, PlayerQuantity::LifeTotal);
            let gain = Effect::gain_life(EffectValue::Fixed(25).minus(life));
            let gain_instruction = s.game_mut().state[thirst]
                .spell_effects
                .effects_mut()
                .unwrap()
                .last_mut()
                .unwrap();
            assert!(matches!(gain_instruction, Effect::GainLife { .. }));
            *gain_instruction = gain;
        }
        let mut without = s.clone();
        let maw = permanent_named(&without, "Giant Cindermaw");
        let source = crate::support::inspect::card_of(&without, maw);
        crate::support::game::move_card(&mut without, source, ZoneType::Hand);
        for (branch, life) in [
            (&mut s, 20),
            (&mut without, if fixed_total { 25 } else { 22 }),
        ] {
            cast_card(branch, thirst);
            assert!(branch.choose_target(Target::Permanent(ogre)));
            settle(branch);
            assert_eq!(zone_of(branch, card), Some(ZoneType::Graveyard));
            branch.assert_life(0, life);
        }
    }
}

#[test]
fn unearthed_cityscape_leveler_keeps_its_replacement_after_the_delayed_trigger_is_countered() {
    use crate::support::{
        game::{force_new_card_in_hand, move_card},
        play::{cast_card, choose_mode, settle},
    };
    use managym::state::stack_object::StackObject;

    let mut s = five_color_setup(&["Cityscape Leveler", "Consign to Memory"]);
    let object = plant_in_graveyard(&mut s, 0, "Cityscape Leveler");
    activate_card(&mut s, object, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    s.advance_to_step(StepKind::End);
    let [StackObject::TriggeredAbility(trigger)] = s.game().state.stack_objects.as_slice() else {
        panic!("expected the unearth delayed trigger");
    };
    let target = Target::StackAbility(trigger.id);
    let consign = force_new_card_in_hand(&mut s, 1, "Consign to Memory");
    s.set_player_mana_pool(1, "U");
    s.pass_priority();
    cast_card(&mut s, consign);
    choose_mode(&mut s, 0);
    assert!(s.choose_target(target));
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::End);
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Battlefield));
    move_card(&mut s, object, ZoneType::Graveyard);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Exile));
}

#[test]
fn copying_a_tapped_powerstone_makes_an_untapped_copy_with_the_same_mana() {
    use crate::support::{
        game::{set_counters, until_end_of_turn},
        inspect::tapped,
        play::{choose, choose_mode, settle, tap_for_mana},
    };
    use managym::{
        agent::action::Action,
        state::{
            effect::Modification,
            mana::{Mana, ManaRestriction},
            permanent::CounterKind,
        },
    };

    let mut s = five_color_setup(&["Sublime Epiphany"]);
    let stone = s
        .game_mut()
        .create_token("token.powerstone", PlayerId(0))
        .unwrap();
    s.allow_priority_floats();
    s.set_player_mana_pool(0, "4UU");
    tap_for_mana(&mut s, stone);
    assert!(tapped(&s, stone));
    until_end_of_turn(&mut s, stone, Modification::BecomeCreature);
    set_counters(&mut s, stone, CounterKind::PlusOnePlusOne, 1);
    s.game_mut().scenario_refresh_priority().unwrap();
    cast(&mut s, "Sublime Epiphany");
    choose_mode(&mut s, 3);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert!(s.choose_target(Target::Permanent(stone)));
    spend_colorless(&mut s);
    settle(&mut s);

    let copy = s
        .battlefield_permanents_named(0, "Powerstone Token")
        .into_iter()
        .find(|&id| id != stone)
        .unwrap();
    assert!(!tapped(&s, copy));
    assert!(!s.game().characteristics(copy).is_creature());
    s.set_player_mana_pool(0, "");
    tap_for_mana(&mut s, copy);
    assert_eq!(
        s.game().state.players[0].mana_pool,
        Mana::restricted_to(ManaRestriction::ExceptNonartifactSpells, [0, 0, 0, 0, 0, 1],)
    );
}

#[test]
fn flickering_unearthed_cityscape_leveler_ends_both_unearth_effects() {
    use crate::support::{
        game::move_card,
        inspect::{card_of, now},
        play::{resolve_top, settle},
    };
    let mut s = five_color_setup(&["Cityscape Leveler", "Flickering Hound", "Llanowar Elves"]);
    s.force_permanent_on_battlefield(0, "Flickering Hound");
    let object = plant_in_graveyard(&mut s, 0, "Cityscape Leveler");
    activate_card(&mut s, object, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    let old = permanent_named(&s, "Cityscape Leveler");
    let old_object = card_of(&s, old);
    cast(&mut s, "Llanowar Elves");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(old)));
    resolve_top(&mut s);
    let new = now(&s, object);
    assert_ne!(old_object, new);
    assert_eq!(zone_of(&s, new), Some(ZoneType::Battlefield));
    settle(&mut s);

    s.advance_to_step(StepKind::End);
    settle(&mut s);
    assert_eq!(zone_of(&s, new), Some(ZoneType::Battlefield));
    move_card(&mut s, new, ZoneType::Graveyard);
    assert_eq!(zone_of(&s, new), Some(ZoneType::Graveyard));
}

#[test]
fn powerstone_mana_pays_for_artifact_and_creature_activations_and_ward() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::{card_of, zone_of},
        play::{activate, cast_card, choose, settle, tap_for_mana},
    };
    use managym::{agent::action::Action, state::player::ManaPayment};

    let mut s = five_color_unfunded_setup(&[
        "Swiftfoot Boots",
        "Spectral Sailor",
        "Dragonfly Swarm",
        "Lightning Bolt",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.allow_priority_floats();
    let stone = s
        .game_mut()
        .create_token("token.powerstone", PlayerId(0))
        .unwrap();
    let boots = s.force_permanent_on_battlefield(0, "Swiftfoot Boots");
    let sailor = s.force_permanent_on_battlefield(0, "Spectral Sailor");
    let swarm = s.force_permanent_on_battlefield(1, "Dragonfly Swarm");
    let swarm_card = card_of(&s, swarm);
    clear_summoning_sickness(&mut s, sailor);
    s.game_mut().scenario_refresh_priority().unwrap();
    tap_for_mana(&mut s, stone);
    activate(&mut s, boots, 0);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(sailor)));
    }
    settle(&mut s);
    assert_eq!(
        permanent(&s, boots).attached_object(),
        Some(card_of(&s, sailor))
    );

    s.game_mut().state.permanents[stone]
        .as_mut()
        .unwrap()
        .tapped = false;
    s.set_player_mana_pool(0, "2U");
    let before = s.zone_size(0, ZoneType::Hand);
    activate(&mut s, sailor, 0);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, before + 1);
    assert!(
        permanent(&s, stone).tapped,
        "Powerstone paid part of the draw activation"
    );

    s.game_mut().state.permanents[stone]
        .as_mut()
        .unwrap()
        .tapped = false;
    s.set_player_mana_pool(0, "R");
    let bolt = crate::support::game::move_to_hand(&mut s, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(swarm)));
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert!(permanent(&s, stone).tapped, "Powerstone paid the ward fee");
    assert_eq!(zone_of(&s, swarm_card), Some(ZoneType::Graveyard));
}

/// Loran's entry may destroy an artifact or enchantment (nothing else), and
/// its tap ability draws for its controller and the targeted opponent.
#[test]
fn loran_destroys_an_artifact_on_entry_then_taps_for_a_shared_draw() {
    use crate::support::{
        inspect::hand,
        play::{activate, cast, choose, settle, target_opponent},
    };
    use managym::{agent::action::Action, state::game_object::Target};
    let mut s = five_color_setup(&["Loran of the Third Path", "Sol Ring", "Gray Ogre"]);
    let ring = s.force_permanent_on_battlefield(1, "Sol Ring");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Loran of the Third Path");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(!offered_targets(&s).contains(&Target::Permanent(
        s.battlefield_permanents_named(1, "Gray Ogre")[0]
    )));
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == ring),
    );
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Sol Ring").is_empty());
    let loran = s.battlefield_permanents_named(0, "Loran of the Third Path")[0];
    crate::support::game::clear_summoning_sickness(&mut s, loran);
    s.game_mut().scenario_refresh_priority().unwrap();
    let (mine, theirs) = (hand(&s, 0).len(), hand(&s, 1).len());
    activate(&mut s, loran, 0);
    target_opponent(&mut s);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), mine + 1);
    assert_eq!(hand(&s, 1).len(), theirs + 1);
}

/// With no artifact or enchantment to destroy, Loran's entry trigger puts no
/// target on the stack and the game proceeds (CR 603.3d).
#[test]
fn loran_with_no_artifact_or_enchantment_enters_without_a_target() {
    use crate::support::play::{cast, settle};
    let mut s = five_color_setup(&["Loran of the Third Path", "Gray Ogre"]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Loran of the Third Path");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Loran of the Third Path")
            .len(),
        1
    );
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 1);
}

/// With no legal opponent to target (CR 602.2b, 115.2), Loran's tap ability
/// is not offered: it cannot be activated and nobody draws.
#[test]
fn loran_cannot_activate_while_the_only_opponent_has_hexproof() {
    use crate::support::play::{cast, settle};
    use managym::agent::action::Action;
    let mut s = five_color_setup(&["Loran of the Third Path", "Crystal Barricade"]);
    s.force_permanent_on_battlefield(1, "Crystal Barricade");
    cast(&mut s, "Loran of the Third Path");
    spend_colorless(&mut s);
    settle(&mut s);
    let loran = s.battlefield_permanents_named(0, "Loran of the Third Path")[0];
    crate::support::game::clear_summoning_sickness(&mut s, loran);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!s.action_space().actions.iter().any(|a| matches!(
        a,
        Action::ActivateAbility { permanent, .. } if *permanent == loran
    )));
}

#[test]
fn awaken_the_woods_makes_x_summoning_sick_forest_dryad_land_creatures() {
    use crate::support::play::{cast_owned, choose_mode, settle, spend_colorless};
    let mut s = five_color_setup(&["Awaken the Woods"]);
    cast_owned(&mut s, "Awaken the Woods");
    choose_mode(&mut s, 2);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Forest Dryad Token")
            .len(),
        2
    );
}

#[test]
fn brotherhoods_end_damage_mode_hits_every_creature_but_spares_the_big_one() {
    use crate::support::play::{cast_owned, choose_mode, settle, spend_colorless};
    let mut s = five_color_setup(&["Brotherhood's End", "Gray Ogre", "Craw Wurm"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Craw Wurm");
    cast_owned(&mut s, "Brotherhood's End");
    choose_mode(&mut s, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
    assert_eq!(s.battlefield_permanents_named(1, "Craw Wurm").len(), 1);
}

use crate::support::{
    game::{force_new_card_in_hand, pin_library_top},
    play::{activate, choose_mode, resolve_top, target_opponent},
};

fn gix_with_hand(spells: &[&str], hand: usize) -> (Scenario, PermanentId) {
    let mut names = vec!["Gix, Yawgmoth Praetor"];
    names.extend_from_slice(spells);
    let mut s = five_color_setup(&names);
    let gix = s.force_permanent_on_battlefield(0, "Gix, Yawgmoth Praetor");
    for _ in 0..hand {
        force_new_card_in_hand(&mut s, 0, "Plains");
    }
    (s, gix)
}

fn hand_size(s: &Scenario) -> usize {
    s.game()
        .state
        .zones
        .zone_objects(ZoneType::Hand, PlayerId(0))
        .len()
}

/// Activate for `x`, discarding the first offered cards, and resolve up to
/// the free-cast window.
fn activate_for(s: &mut Scenario, gix: PermanentId, x: usize) {
    activate(s, gix, 0);
    choose_mode(s, x);
    target_opponent(s);
    for _ in 0..x {
        s.step_action(0);
    }
    spend_colorless(s);
    resolve_top(s);
}

#[test]
fn x_cards_are_discarded_and_exiled_from_the_opponents_library() {
    let (mut s, gix) = gix_with_hand(&["Gray Ogre"], 3);
    let top = pin_library_top(&mut s, 1, &["Mountain", "Gray Ogre", "Plains"]);
    activate_for(&mut s, gix, 2);
    assert_eq!(hand_size(&s), 1, "two of three cards discarded");
    for card in &top[..2] {
        assert_ne!(
            zone_of(&s, *card),
            Some(ZoneType::Library),
            "the top two cards left the library"
        );
    }
    assert_eq!(zone_of(&s, top[2]), Some(ZoneType::Library));
}

#[test]
fn x_zero_is_payable_and_exiles_nothing() {
    let (mut s, gix) = gix_with_hand(&[], 0);
    let top = pin_library_top(&mut s, 1, &["Mountain"]);
    activate(&mut s, gix, 0);
    choose_mode(&mut s, 0);
    target_opponent(&mut s);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Library));
}

#[test]
fn the_land_is_playable_once_during_resolution() {
    let (mut s, gix) = gix_with_hand(&[], 2);
    pin_library_top(&mut s, 1, &["Mountain", "Mountain"]);
    activate_for(&mut s, gix, 2);
    let before = s.battlefield_permanents_named(0, "Mountain").len();
    crate::support::play::choose(&mut s, |a| {
        matches!(a, managym::agent::action::Action::PlayLand { .. })
    });
    assert_eq!(
        s.battlefield_permanents_named(0, "Mountain").len(),
        before + 1
    );
}

#[test]
fn the_land_is_not_playable_after_the_land_drop_is_used() {
    let (mut s, gix) = gix_with_hand(&[], 1);
    crate::support::play::play_land(&mut s, "Plains");
    pin_library_top(&mut s, 1, &["Mountain"]);
    activate_for(&mut s, gix, 1);
    assert!(
        !s.action_space()
            .actions
            .iter()
            .any(|a| matches!(a, managym::agent::action::Action::PlayLand { .. })),
        "CR 305.2: the land drop is already spent"
    );
}

#[test]
fn exiled_spell_is_cast_without_paying_its_mana_cost() {
    let (mut s, gix) = gix_with_hand(&["Gray Ogre"], 1);
    pin_library_top(&mut s, 1, &["Gray Ogre"]);
    activate_for(&mut s, gix, 1);
    let before = s.battlefield_permanents_named(0, "Gray Ogre").len();
    crate::support::play::choose(&mut s, |a| {
        matches!(a, managym::agent::action::Action::SelectCard { .. })
    });
    resolve_top(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Gray Ogre").len(),
        before + 1,
        "the opponent's Gray Ogre was cast for free under Gix's controller"
    );
}

/// Gix (2022-10-14): a spell with {X} in its cost is cast with X = 0, so
/// no X is offered and the 0/0 Walker dies as a state-based action.
#[test]
fn an_exiled_x_spell_is_cast_with_x_zero() {
    let (mut s, gix) = gix_with_hand(&["Marketback Walker"], 1);
    let top = pin_library_top(&mut s, 1, &["Marketback Walker"]);
    activate_for(&mut s, gix, 1);
    crate::support::play::choose(&mut s, |a| {
        matches!(a, managym::agent::action::Action::SelectCard { .. })
    });
    resolve_top(&mut s);
    assert_eq!(
        zone_of(&s, top[0]),
        Some(ZoneType::Graveyard),
        "cast with X = 0, entered as a 0/0, and died"
    );
}

/// Teferi, Mage of Zhalfir (2021-03-19): its controller's opponents can't
/// cast during resolution, so Gix's free cast is skipped.
#[test]
fn an_opposing_teferi_locks_out_the_free_cast() {
    let (mut s, gix) = gix_with_hand(&["Gray Ogre", "Teferi, Mage of Zhalfir"], 1);
    let rival = s.force_permanent_on_battlefield(1, "Teferi, Mage of Zhalfir");
    crate::support::game::clear_summoning_sickness(&mut s, rival);
    pin_library_top(&mut s, 1, &["Gray Ogre"]);
    activate_for(&mut s, gix, 1);
    assert!(
        !s.action_space()
            .actions
            .iter()
            .any(|a| matches!(a, managym::agent::action::Action::SelectCard { .. })),
        "no free cast is offered under an opposing Teferi"
    );
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 0);
}

#[test]
fn combat_damage_to_an_opponent_lets_its_controller_pay_one_life_to_draw() {
    let (mut s, gix) = gix_with_hand(&[], 0);
    crate::support::game::clear_summoning_sickness(&mut s, gix);
    let library = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Library, PlayerId(0))
        .len();
    s.advance_to_active_step(0, managym::flow::turn::StepKind::DeclareAttackers);
    crate::support::play::attack_with(&mut s, gix);
    let life = s.life(0);
    s.advance_until(
        |sc| !sc.game().state.stack_objects.is_empty(),
        "Gix's trigger should reach the stack".to_string(),
    );
    crate::support::play::resolve_top(&mut s);
    s.step_action(0);
    crate::support::play::resolve_everything(&mut s);
    assert_eq!(s.life(0), life - 1);
    assert_eq!(
        s.game()
            .state
            .zones
            .zone_objects(ZoneType::Library, PlayerId(0))
            .len(),
        library - 1,
        "paying 1 life drew a card"
    );
}
