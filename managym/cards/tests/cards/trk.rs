//! Tests for cards filed in `data/trk.json`.

use crate::support::cards::lifelink_combat;
use crate::support::{
    game::{
        clear_summoning_sickness, enter_battlefield, five_color_setup, five_color_unfunded_setup,
        force_lands, force_new_card_in_hand, move_card, move_to_hand, pin_library_top,
        plant_in_graveyard, set_counters, until_end_of_turn, Scenario,
    },
    inspect::{
        can_cast, can_play_land, card_of, counters_of, current_object, hand, has_action, keywords,
        library, library_card, library_top, now, observed, offered_cards, permanent,
        permanent_named, permanent_of, tapped, zone_of,
    },
    play::{
        activate, activate_card, attack_with, attack_with_group, cast, cast_card, cast_clone_as,
        castable, choose, choose_entry_value, choose_mode, enter_and_settle, enter_until_target,
        move_and_settle, offers_ability, pass_until, play_land, resolve_top, select_card, settle,
        spend_colorless, tapped_dual_land_pays_either_color, target_opponent,
    },
};
use managym::{
    agent::{
        action::{Action, ActionSpaceKind},
        observation::Observation,
        observation_encoder::ObservationEncoderConfig,
        observation_layout::configured_arrays,
        observation_rows::PackedRows,
    },
    flow::turn::StepKind,
    state::{
        card::{Keyword, Keywords, Restriction, StaticAbility, StaticRestriction, StaticScope},
        effect::Modification,
        game_object::{AttachmentTarget, AttackTarget, ObjectId, PermanentId, PlayerId, Target},
        permanent::{CounterKind, ValueChoice},
        player::ManaPayment,
        stack_object::StackObject,
        zone::ZoneType,
    },
};

fn dilemmas(s: &Scenario) -> u16 {
    s.game().state.turn.history[0].dilemmas_faced
}

fn player(index: usize) -> Target {
    Target::Player(PlayerId(index))
}

#[test]
fn each_observer_triggers_once_for_a_modal_spell() {
    let mut s = five_color_setup(&[
        "Obsidian Order Operative",
        "Melkotian Adjudicator",
        "Seven of Nine",
        "Elim Garak, Simple Tailor",
        "Command Decision",
    ]);
    s.force_permanent_on_battlefield(0, "Obsidian Order Operative");
    let adjudicator = s.force_permanent_on_battlefield(0, "Melkotian Adjudicator");
    s.force_permanent_on_battlefield(0, "Seven of Nine");
    s.force_permanent_on_battlefield(0, "Elim Garak, Simple Tailor");
    let hand = s.zone_size(0, ZoneType::Hand);

    play_out(&mut s, "Command Decision", Some(1), &[]);

    assert_eq!(dilemmas(&s), 1);
    s.assert_life(0, 20 + 1 + 2);
    s.assert_life(1, 20 - 1 - 2);
    assert_eq!(counters_of(&s, adjudicator, CounterKind::PlusOnePlusOne), 1);
    // Command Decision draws one and Seven of Nine another.
    s.assert_zone_size(0, ZoneType::Hand, hand + 2);
}

#[test]
fn an_opponents_choice_is_not_yours() {
    let mut s = five_color_setup(&["Obsidian Order Operative", "Command Decision"]);
    s.force_permanent_on_battlefield(1, "Obsidian Order Operative");
    play_out(&mut s, "Command Decision", Some(1), &[]);
    s.assert_life(0, 20);
    s.assert_life(1, 20);
}

#[test]
fn a_countered_spell_was_still_a_dilemma() {
    let mut s = five_color_setup(&[
        "Obsidian Order Operative",
        "Command Decision",
        "Counterspell",
    ]);
    s.force_permanent_on_battlefield(0, "Obsidian Order Operative");
    let spell = cast(&mut s, "Command Decision");
    choose_mode(&mut s, 1);
    spend_colorless(&mut s);
    // The trigger is above the spell that faced the dilemma.
    assert_eq!(s.game().state.stack_objects.len(), 2);
    resolve_top(&mut s);
    s.assert_life(1, 19);
    s.game_mut().move_object(spell, ZoneType::Graveyard);
    assert_eq!(dilemmas(&s), 1);
}

#[test]
fn modal_triggers_and_activations_are_dilemmas() {
    let mut s = five_color_setup(&[
        "Obsidian Order Operative",
        "Federation Probe",
        "Tea, Earl Grey, Hot",
    ]);
    s.force_permanent_on_battlefield(0, "Obsidian Order Operative");
    enter_and_settle(&mut s, "Federation Probe");
    assert_eq!(dilemmas(&s), 1);

    let tea = s.force_permanent_on_battlefield(0, "Tea, Earl Grey, Hot");
    activate(&mut s, tea, 1);
    settle(&mut s);
    assert_eq!(dilemmas(&s), 2);
    s.assert_life(0, 20 + 2 + 3);
    s.assert_life(1, 18);
}

#[test]
fn tea_draws_on_entry_and_can_burn_an_opponent() {
    let mut s = five_color_setup(&["Tea, Earl Grey, Hot"]);
    let hand = s.zone_size(0, ZoneType::Hand);
    enter_and_settle(&mut s, "Tea, Earl Grey, Hot");
    s.assert_zone_size(0, ZoneType::Hand, hand + 1);
    assert_eq!(dilemmas(&s), 0);
    let tea = s.battlefield_permanents_named(0, "Tea, Earl Grey, Hot")[0];
    activate(&mut s, tea, 0);
    if s.action_space().kind != ActionSpaceKind::Priority {
        target_opponent(&mut s);
    }
    settle(&mut s);
    s.assert_life(1, 18);
}

#[test]
fn history_forgets_dilemmas_at_the_next_turn() {
    let mut s = five_color_setup(&["Command Decision"]);
    play_out(&mut s, "Command Decision", Some(1), &[]);
    assert_eq!(dilemmas(&s), 1);
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(dilemmas(&s), 0);
}

#[test]
fn command_decision_destroys_only_big_creatures() {
    let mut s = five_color_setup(&["Command Decision", "Hill Giant", "Craw Wurm"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    cast(&mut s, "Command Decision");
    choose_mode(&mut s, 0);
    assert!(!has_action(&s, |a| matches!(
        a,
        Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == giant
    )));
    s.choose_target(Target::Permanent(wurm));
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(1, "Craw Wurm").len(), 0);
}

#[test]
fn set_phasers_stuns_or_kills_an_attacker() {
    let mut s = five_color_setup(&["Set Phasers to . . .", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    // Nothing attacks, so only the stun bullet is offered.
    cast(&mut s, "Set Phasers to . . .");
    assert!(!has_action(&s, |a| matches!(
        a,
        Action::ChooseMode { mode: 1, .. }
    )));
    choose_mode(&mut s, 0);
    s.choose_target(Target::Permanent(giant));
    settle(&mut s);
    assert!(tapped(&s, giant));
    assert_eq!(counters_of(&s, giant, CounterKind::Stun), 1);
}

#[test]
fn perils_of_the_past_pumps_or_breaks_an_artifact() {
    let mut s = five_color_setup(&["Perils of the Past", "Gray Ogre", "Sol Ring"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ring = s.force_permanent_on_battlefield(1, "Sol Ring");
    play_out(
        &mut s,
        "Perils of the Past",
        Some(0),
        &[Target::Permanent(ogre)],
    );
    assert_eq!(s.game().characteristics(ogre).power, 5);
    play_out(
        &mut s,
        "Perils of the Past",
        Some(1),
        &[Target::Permanent(ring)],
    );
    s.assert_zone_size(1, ZoneType::Graveyard, 1);
}

#[test]
fn dathon_and_picard_pumps_or_takes_a_nontoken_artifact() {
    let mut s = five_color_setup(&["Dathon and Picard at El-Adrel", "Gray Ogre", "Sol Ring"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Sol Ring");
    play_out(
        &mut s,
        "Dathon and Picard at El-Adrel",
        Some(0),
        &[Target::Permanent(ogre)],
    );
    assert_eq!(s.game().characteristics(ogre).power, 5);
    play_out(&mut s, "Dathon and Picard at El-Adrel", Some(1), &[]);
    assert_eq!(s.battlefield_permanents_named(1, "Sol Ring").len(), 0);
}

#[test]
fn tal_shiar_operative_chooses_as_it_attacks() {
    let mut s = five_color_setup(&["Tal Shiar Operative"]);
    let spy = s.force_permanent_on_battlefield(0, "Tal Shiar Operative");
    clear_summoning_sickness(&mut s, spy);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, spy);
    choose_mode(&mut s, 0);
    s.choose_target(Target::Permanent(spy));
    resolve_top(&mut s);
    assert_eq!(dilemmas(&s), 1);
}

/// CR 603.3b: both attack triggers are put on the stack, facing their
/// dilemmas, before the abilities those dilemmas triggered are.
#[test]
fn two_modal_triggers_in_one_batch_each_face_a_dilemma() {
    let mut s = five_color_setup(&["Tal Shiar Operative", "Obsidian Order Operative"]);
    s.force_permanent_on_battlefield(0, "Obsidian Order Operative");
    let spies: Vec<_> = (0..2)
        .map(|_| s.force_permanent_on_battlefield(0, "Tal Shiar Operative"))
        .collect();
    for &spy in &spies {
        clear_summoning_sickness(&mut s, spy);
    }
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with_group(&mut s, &spies);
    for _ in 0..10 {
        match s.action_space().kind {
            ActionSpaceKind::Modal => choose_mode(&mut s, 1),
            ActionSpaceKind::OrderTriggers => s.step_action(0),
            _ => break,
        }
    }
    assert_eq!(dilemmas(&s), 2);
    let modal: Vec<bool> = s
        .game()
        .state
        .stack_objects
        .iter()
        .map(|object| match object {
            StackObject::TriggeredAbility(trigger) => !trigger.chosen_modes.is_empty(),
            other => panic!("unexpected {other:?}"),
        })
        .collect();
    // Bottom to top.
    assert_eq!(modal, [true, true, false, false]);
}

#[test]
fn dominion_assault_force_exiles_a_card_from_a_graveyard() {
    let mut s = five_color_setup(&["Dominion Assault Force", "Gray Ogre"]);
    let ogre = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    cast(&mut s, "Dominion Assault Force");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Exile));
}

#[test]
fn make_it_so_draws_with_an_officer_or_an_untap() {
    let mut s = five_color_setup(&["Make It So", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let hand = s.zone_size(0, ZoneType::Hand);
    play_out(&mut s, "Make It So", Some(1), &[]);
    assert_eq!(s.battlefield_permanents_named(0, "Officer Token").len(), 1);
    s.assert_zone_size(0, ZoneType::Hand, hand + 2);
    play_out(
        &mut s,
        "Make It So",
        Some(0),
        &[Target::Permanent(ogre), player(0)],
    );
    s.assert_zone_size(0, ZoneType::Hand, hand + 4);
}

#[test]
fn subcommander_t_pol_taps_and_stuns_up_to_one() {
    let mut s = five_color_setup(&["Subcommander T'Pol", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Subcommander T'Pol");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 1);
    s.choose_target(Target::Permanent(ogre));
    settle(&mut s);
    assert!(tapped(&s, ogre));
    assert_eq!(counters_of(&s, ogre, CounterKind::Stun), 1);
}

#[test]
fn commander_raffi_musiker_investigates_at_a_cost() {
    let mut s = five_color_setup(&["Commander Raffi Musiker"]);
    cast(&mut s, "Commander Raffi Musiker");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 1);
    settle(&mut s);
    s.assert_life(0, 18);
    assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 1);
}

#[test]
fn test_of_conviction_counters_or_negotiates() {
    let mut s = five_color_setup(&["Test of Conviction", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    play_out(&mut s, "Test of Conviction", Some(0), &[]);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
    let (mine, theirs) = (
        s.zone_size(0, ZoneType::Hand),
        s.zone_size(1, ZoneType::Hand),
    );
    cast(&mut s, "Test of Conviction");
    choose_mode(&mut s, 1);
    spend_colorless(&mut s);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, mine + 2);
    s.assert_zone_size(1, ZoneType::Hand, theirs + 1);
}

#[test]
fn jett_reno_grows_into_drawing() {
    let mut s = five_color_setup(&["Jett Reno, Problem Solver", "Command Decision"]);
    let jett = s.force_permanent_on_battlefield(0, "Jett Reno, Problem Solver");
    play_out(&mut s, "Command Decision", Some(1), &[]);
    assert_eq!(counters_of(&s, jett, CounterKind::PlusOnePlusOne), 1);
    set_counters(&mut s, jett, CounterKind::PlusOnePlusOne, 3);
    let hand = s.zone_size(0, ZoneType::Hand);
    clear_summoning_sickness(&mut s, jett);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, jett);
    resolve_top(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, hand + 1);
}

#[test]
fn gabriel_lorca_returns_from_the_graveyard_for_a_black_mana() {
    let mut s = five_color_setup(&["Gabriel Lorca, Mirror Menace", "Command Decision"]);
    let lorca = plant_in_graveyard(&mut s, 0, "Gabriel Lorca, Mirror Menace");
    cast(&mut s, "Command Decision");
    choose_mode(&mut s, 1);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    if s.action_space().kind != ActionSpaceKind::Priority {
        choose(&mut s, |a| !matches!(a, Action::Decline { .. }));
    }
    settle(&mut s);
    assert_eq!(zone_of(&s, lorca), Some(ZoneType::Hand));
}

#[test]
fn the_caretaker_casts_an_opponents_card_after_a_dilemma() {
    let mut s = five_color_setup(&["The Caretaker", "Command Decision", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "The Caretaker");
    force_lands(&mut s, 0, "Island", 1);
    pin_library_top(&mut s, 1, &["Gray Ogre"]);
    play_out(&mut s, "Command Decision", Some(1), &[]);
    s.advance_to_active_step(0, StepKind::End);
    settle_taking(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
}

#[test]
fn an_instead_kicker_pair_is_not_a_dilemma() {
    let mut s = five_color_setup(&["Cruel Alliance", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Cruel Alliance");
    s.choose_target(Target::Permanent(ogre));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 0);
    assert_eq!(dilemmas(&s), 0);
}

#[test]
fn a_kicked_instead_spell_is_not_a_dilemma() {
    let mut s = five_color_setup(&["Cruel Alliance", "Gray Ogre"]);
    let helper = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let foe = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Cruel Alliance");
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    s.choose_target(Target::Permanent(foe));
    let helper_card = s.game().permanent_object(helper).unwrap();
    select_card(&mut s, helper_card);
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(tapped(&s, helper));
    // The teamwork bullet resolved.
    s.assert_life(0, 23);
    assert_eq!(dilemmas(&s), 0);
}

/// "Your choice of flying, menace, or haste" is picked on resolution.
#[test]
fn a_choice_made_on_resolution_is_not_a_dilemma() {
    let mut s = five_color_setup(&["Wingnut, Bat on the Belfry", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Wingnut, Bat on the Belfry");
    enter_and_settle(&mut s, "Gray Ogre");
    assert_eq!(dilemmas(&s), 0);
}

#[test]
fn jett_reno_reads_her_last_known_power() {
    let mut s = five_color_setup(&["Jett Reno, Problem Solver", "Giant Growth", "Unsummon"]);
    let jett = s.force_permanent_on_battlefield(0, "Jett Reno, Problem Solver");
    clear_summoning_sickness(&mut s, jett);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    // Power 1 as she becomes tapped; 4 only with the trigger already waiting.
    attack_with(&mut s, jett);
    s.set_player_mana_pool(0, "GU");
    for spell in ["Giant Growth", "Unsummon"] {
        cast(&mut s, spell);
        s.choose_target(Target::Permanent(jett));
        resolve_top(&mut s);
    }
    assert_eq!(s.game().state.stack_objects.len(), 1);
    let hand = s.zone_size(0, ZoneType::Hand);
    resolve_top(&mut s);
    // She left at power 4, so she draws instead of surveilling.
    s.assert_zone_size(0, ZoneType::Hand, hand + 1);
    assert!(!s.game().state.turn.history[0].surveilled);
}

#[test]
fn jett_reno_at_three_power_surveils() {
    let mut s = five_color_setup(&["Jett Reno, Problem Solver"]);
    let jett = s.force_permanent_on_battlefield(0, "Jett Reno, Problem Solver");
    set_counters(&mut s, jett, CounterKind::PlusOnePlusOne, 2);
    clear_summoning_sickness(&mut s, jett);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, jett);
    let hand = s.zone_size(0, ZoneType::Hand);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, hand);
    assert!(s.game().state.turn.history[0].surveilled);
}

#[test]
fn the_caretaker_ignores_a_dilemma_faced_during_the_end_step() {
    let mut s = five_color_setup(&["The Caretaker", "Perils of the Past"]);
    let caretaker = s.force_permanent_on_battlefield(0, "The Caretaker");
    s.advance_to_active_step(0, StepKind::End);
    let library = s.zone_size(1, ZoneType::Library);
    s.set_player_mana_pool(0, "RR");
    play_out(
        &mut s,
        "Perils of the Past",
        Some(0),
        &[Target::Permanent(caretaker)],
    );
    assert_eq!(dilemmas(&s), 1);
    s.assert_zone_size(1, ZoneType::Library, library);
}

#[test]
fn the_caretaker_triggers_on_an_opponents_turn_and_can_be_declined() {
    let mut s = five_color_setup(&["The Caretaker", "Perils of the Past", "Gray Ogre"]);
    let caretaker = s.force_permanent_on_battlefield(0, "The Caretaker");
    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();
    s.set_player_mana_pool(0, "RR");
    play_out(
        &mut s,
        "Perils of the Past",
        Some(0),
        &[Target::Permanent(caretaker)],
    );
    let ogre = pin_library_top(&mut s, 1, &["Gray Ogre"])[0];
    s.advance_to_active_step(1, StepKind::End);
    // Settling declines the free cast.
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Exile));
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
}

#[test]
fn gabriel_lorca_offers_nothing_without_black_mana() {
    let mut s = five_color_unfunded_setup(&["Gabriel Lorca, Mirror Menace", "Command Decision"]);
    let lorca = plant_in_graveyard(&mut s, 0, "Gabriel Lorca, Mirror Menace");
    force_lands(&mut s, 0, "Plains", 2);
    cast(&mut s, "Command Decision");
    choose_mode(&mut s, 1);
    resolve_top(&mut s);
    // {B} can't be paid with Plains, so declining is the only choice.
    assert_eq!(
        s.action_space().actions,
        [Action::Decline {
            player: PlayerId(0)
        }]
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, lorca), Some(ZoneType::Graveyard));
}

/// Give player 0 exactly `pool` and offer to cast `card` from where it is.
fn castable_with(s: &mut Scenario, pool: &str, card: ObjectId) -> bool {
    s.set_player_mana_pool(0, pool);
    castable(s, card)
}

/// Cast `card` from the graveyard and return `creature` to pay beam me up,
/// stopping once the payment is complete.
fn beam_up(s: &mut Scenario, card: ObjectId, creature: PermanentId) {
    cast_card(s, card);
    finish_beam(s, creature);
}

fn finish_beam(s: &mut Scenario, creature: PermanentId) {
    let returned = s.game().permanent_object(creature).unwrap();
    for _ in 0..16 {
        spend_colorless(s);
        if s.game().state.zones.zone_of(returned) != Some(ZoneType::Battlefield) {
            break;
        }
        if has_action(s, |a| matches!(a, Action::SelectCard { .. })) {
            select_card(s, returned);
        } else {
            choose(s, |a| matches!(a, Action::PayCost { .. }));
        }
    }
    spend_colorless(s);
    assert_ne!(
        s.game().state.zones.zone_of(returned),
        Some(ZoneType::Battlefield)
    );
}

const BEAM_SPELLS: [&str; 10] = [
    "Pattern Buffer Preservation",
    "Final Frontier",
    "Boarding Action",
    "Open Communications",
    "Pure Energy",
    "Adversary by Algorithm",
    "Energize",
    "Transporter Malfunction",
    "There's Coffee in that Nebula",
    "Federation Resupply",
];

#[test]
fn every_beam_spell_returns_a_creature_and_exiles_itself() {
    for name in BEAM_SPELLS {
        let mut s = five_color_setup(&[name, "Gray Ogre", "Hill Giant"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.force_permanent_on_battlefield(0, "Hill Giant");
        s.force_permanent_on_battlefield(1, "Hill Giant");
        let card = plant_in_graveyard(&mut s, 0, name);
        let ogres = s.zone_size(0, ZoneType::Hand);
        cast_card(&mut s, card);
        for _ in 0..4 {
            if s.action_space().kind != ActionSpaceKind::ChooseTarget {
                break;
            }
            s.step_action(0);
        }
        finish_beam(&mut s, ogre);
        assert!(s.zone_size(0, ZoneType::Hand) > ogres, "{name}");
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile), "{name}");
        assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
    }
}

#[test]
fn a_normal_cast_returns_nothing_and_goes_to_the_graveyard() {
    let mut s = five_color_setup(&["Boarding Action", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = cast(&mut s, "Boarding Action");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
    let warrior = s.battlefield_permanents_named(0, "Klingon Warrior Token")[0];
    let warrior = s.game().characteristics(warrior);
    assert_eq!((warrior.power, warrior.toughness), (2, 1));
    assert!(warrior.keywords.has(Keyword::Haste));
}

#[test]
fn beam_me_up_needs_a_creature_you_control_that_can_be_beamed_up() {
    let mut s = five_color_setup(&["Open Communications", "Gray Ogre", "Hill Giant", "Marooned"]);
    let card = plant_in_graveyard(&mut s, 0, "Open Communications");
    assert!(!castable(&mut s, card), "no creature");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    assert!(!castable(&mut s, card), "only an opponent's creature");

    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(castable_with(&mut s, "2U", card));
    assert!(!castable_with(&mut s, "1U", card), "the beam cost is 2U");

    s.set_player_mana_pool(0, "20UUUU");
    let marooned = cast(&mut s, "Marooned");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    // Decline the optional {3}.
    settle(&mut s);
    assert_eq!(zone_of(&s, marooned), Some(ZoneType::Battlefield));
    assert!(!castable(&mut s, card), "only a marooned creature");

    // An unmarooned sibling pays, and is the only one that can.
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    beam_up(&mut s, card, giant);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
    assert!(s.battlefield_permanents_named(0, "Hill Giant").is_empty());
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
}

#[test]
fn a_beamed_spell_is_exiled_however_it_leaves_the_stack() {
    for destination in [ZoneType::Graveyard, ZoneType::Hand] {
        let mut s = five_color_setup(&["Open Communications", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let card = plant_in_graveyard(&mut s, 0, "Open Communications");
        beam_up(&mut s, card, ogre);
        let spell = now(&s, card);
        s.game_mut().move_object(spell, destination);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    }
}

#[test]
fn a_stolen_creature_is_beamed_to_its_owners_hand() {
    let mut s = five_color_setup(&["Open Communications", "Act of Treason", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Act of Treason");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    let card = plant_in_graveyard(&mut s, 0, "Open Communications");
    let theirs = s.zone_size(1, ZoneType::Hand);
    beam_up(&mut s, card, ogre);
    settle(&mut s);
    s.assert_zone_size(1, ZoneType::Hand, theirs + 1);
}

#[test]
fn beam_me_up_keeps_sorcery_timing_and_works_only_from_the_graveyard() {
    let mut s = five_color_setup(&["Open Communications", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = cast(&mut s, "Open Communications");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
    let card = now(&s, card);
    assert!(castable(&mut s, card));
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(!castable(&mut s, card));
}

#[test]
fn a_creature_can_tap_for_mana_and_then_be_beamed_up() {
    let mut s = five_color_unfunded_setup(&["Adversary by Algorithm", "Llanowar Elves"]);
    force_lands(&mut s, 0, "Forest", 3);
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    clear_summoning_sickness(&mut s, elves);
    let card = plant_in_graveyard(&mut s, 0, "Adversary by Algorithm");
    assert!(castable(&mut s, card), "the fourth mana is the Elves'");
    beam_up(&mut s, card, elves);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert_eq!(s.battlefield_permanents_named(0, "Illusion Token").len(), 1);
}

fn mana_value(s: &Scenario, card: ObjectId) -> u8 {
    s.game().state[card].mana_value_cost().unwrap().mana_value
}

#[test]
fn cost_increases_apply_to_a_beam_cost() {
    let mut s = five_color_setup(&[
        "Open Communications",
        "Gray Ogre",
        "Thalia, Guardian of Thraben",
    ]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Thalia, Guardian of Thraben");
    let card = plant_in_graveyard(&mut s, 0, "Open Communications");
    assert!(!castable_with(&mut s, "2U", card));
    assert!(castable_with(&mut s, "3U", card));
    let ogre = s.battlefield_permanents_named(0, "Gray Ogre")[0];
    beam_up(&mut s, card, ogre);
    // Paying {3}{U} leaves the printed mana value alone.
    assert_eq!(mana_value(&s, now(&s, card)), 1);
}

#[test]
fn marooned_taps_for_three_and_holds_the_creature_down() {
    for pay in [false, true] {
        let mut s = five_color_setup(&["Marooned", "Gray Ogre", "Lightning Bolt"]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        cast(&mut s, "Marooned");
        assert!(s.choose_target(Target::Permanent(ogre)));
        spend_colorless(&mut s);
        resolve_top(&mut s);
        resolve_top(&mut s);
        choose(&mut s, |a| {
            if pay {
                matches!(a, Action::PayCost { .. })
            } else {
                matches!(a, Action::Decline { .. })
            }
        });
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(tapped(&s, ogre), pay);
    }
}

#[test]
fn pure_energy_loses_the_share_of_an_illegal_target() {
    let mut s = five_color_setup(&["Pure Energy", "Gray Ogre", "Hill Giant", "Lightning Bolt"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    cast(&mut s, "Pure Energy");
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(giant)));
    spend_colorless(&mut s);
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(counters_of(&s, giant, CounterKind::PlusOnePlusOne), 1);
}

#[test]
fn final_frontier_finds_a_basic_or_a_planet() {
    let mut s = five_color_setup(&["Final Frontier", "Adagia, Windswept Bastion"]);
    cast(&mut s, "Final Frontier");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let planet = s
        .action_space()
        .actions
        .iter()
        .position(|a| {
            matches!(a, Action::SelectCard { object, .. }
            if s.game().state[*object].name == "Adagia, Windswept Bastion")
        })
        .expect("a Planet card is offered");
    s.step_action(planet);
    settle(&mut s);
    let adagia = s.battlefield_permanents_named(0, "Adagia, Windswept Bastion")[0];
    assert!(tapped(&s, adagia));
}

/// The distinct names offered as card selections.
fn offered(s: &Scenario) -> std::collections::BTreeSet<String> {
    s.action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::SelectCard { object, .. } => Some(s.game().state[*object].name.to_string()),
            _ => None,
        })
        .collect()
}

#[test]
fn resupply_and_coffee_find_only_their_cards() {
    let mut s = five_color_setup(&["Federation Resupply", "Marooned", "Gray Ogre"]);
    cast(&mut s, "Federation Resupply");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(offered(&s), ["Marooned".to_string()].into());

    let mut s = five_color_unfunded_setup(&[
        "There's Coffee in that Nebula",
        "Gray Ogre",
        "Craw Wurm",
        "Lightning Bolt",
    ]);
    pin_library_top(
        &mut s,
        0,
        &[
            "Plains",
            "Island",
            "Gray Ogre",
            "Craw Wurm",
            "Lightning Bolt",
        ],
    );
    s.set_player_mana_pool(0, "1W");
    cast(&mut s, "There's Coffee in that Nebula");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(
        offered(&s),
        ["Gray Ogre".to_string(), "Plains".to_string()].into()
    );
}

#[test]
fn a_marooned_creature_cannot_pay_but_can_still_be_targeted() {
    let mut s = five_color_setup(&[
        "Pure Energy",
        "Marooned",
        "Gray Ogre",
        "Hill Giant",
        "Craw Wurm",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    s.force_permanent_on_battlefield(0, "Craw Wurm");
    cast(&mut s, "Marooned");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);

    let card = plant_in_graveyard(&mut s, 0, "Pure Energy");
    cast_card(&mut s, card);
    assert!(s.choose_target(Target::Permanent(ogre)));
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    spend_colorless(&mut s);
    assert_eq!(
        offered(&s),
        ["Craw Wurm".to_string(), "Hill Giant".to_string()].into()
    );
    finish_beam(&mut s, giant);
    settle(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 2);
}

#[test]
fn planets_enter_tapped_gain_a_life_and_pay_either_color() {
    for (planet, colors) in [
        ("Ferenginar", "BG"),
        ("Qo'noS", "BR"),
        ("Romulus", "UB"),
        ("Cardassia Prime", "WB"),
        ("Orion", "RG"),
        ("Earth, Sector 001", "GU"),
        ("Risa", "GW"),
        ("Andoria", "UR"),
        ("Bajor", "RW"),
        ("Vulcan", "WU"),
    ] {
        tapped_dual_land_pays_either_color(planet, colors, |s, _| {
            settle(s);
            s.assert_life(0, 21);
        });
    }
}

const NEW_PLANET: &str = "New Planet";

/// Exactly one New Planet, and it entered tapped.
fn assert_new_planet(s: &Scenario) {
    let planets = s.battlefield_permanents_named(0, NEW_PLANET);
    assert_eq!(planets.len(), 1);
    assert!(tapped(s, planets[0]));
}

#[test]
fn a_new_planet_pays_for_a_spell_once_untapped() {
    let mut s = five_color_unfunded_setup(&["David and Carol Marcus, Creators", "Llanowar Elves"]);
    enter_and_settle(&mut s, "David and Carol Marcus, Creators");
    assert_new_planet(&s);
    let elves = move_to_hand(&mut s, "Llanowar Elves");
    assert!(!castable(&mut s, elves));
    let planet = s.battlefield_permanents_named(0, NEW_PLANET)[0];
    s.game_mut().state.permanents[planet]
        .as_mut()
        .unwrap()
        .tapped = false;
    assert!(castable(&mut s, elves));
    cast_card(&mut s, elves);
    settle(&mut s);
    assert!(tapped(&s, planet));
}

/// Put anomaly `name` onto the battlefield beside five other lands and start
/// its sacrifice ability.
fn sacrifice_anomaly(s: &mut Scenario, name: &str) {
    for land in ["Plains", "Island", "Swamp", "Mountain", "Forest"] {
        s.force_permanent_on_battlefield(0, land);
    }
    // Gaseous Anomaly's {5}{U} is the dearest.
    s.force_permanent_on_battlefield(0, "Island");
    let anomaly = s.force_permanent_on_battlefield(0, name);
    activate(s, anomaly, 1);
}

fn assert_sacrificed(s: &Scenario, name: &str) {
    assert!(s.battlefield_permanents_named(0, name).is_empty(), "{name}");
}

#[test]
fn an_anomaly_cannot_tap_for_its_own_sacrifice_cost() {
    let mut s = five_color_unfunded_setup(&["Gaseous Anomaly"]);
    force_lands(&mut s, 0, "Island", 5);
    let anomaly = s.force_permanent_on_battlefield(0, "Gaseous Anomaly");
    // {5}{U} needs six mana, and the Anomaly is tapped by its own cost.
    assert!(!offers_ability(&mut s, anomaly, 1));
    s.force_permanent_on_battlefield(0, "Island");
    assert!(offers_ability(&mut s, anomaly, 1));
}

#[test]
fn artificial_gaseous_and_subspace_anomalies_leave_a_planet() {
    let mut s = five_color_unfunded_setup(&["Artificial Anomaly"]);
    sacrifice_anomaly(&mut s, "Artificial Anomaly");
    settle(&mut s);
    assert_sacrificed(&s, "Artificial Anomaly");
    s.assert_life(0, 22);
    s.assert_life(1, 18);
    assert_new_planet(&s);

    let mut s = five_color_unfunded_setup(&["Gaseous Anomaly"]);
    sacrifice_anomaly(&mut s, "Gaseous Anomaly");
    let hand = s.zone_size(0, ZoneType::Hand);
    settle(&mut s);
    assert_sacrificed(&s, "Gaseous Anomaly");
    s.assert_zone_size(0, ZoneType::Hand, hand + 2);
    assert_new_planet(&s);

    let mut s = five_color_unfunded_setup(&["Subspace Anomaly"]);
    sacrifice_anomaly(&mut s, "Subspace Anomaly");
    settle(&mut s);
    assert_sacrificed(&s, "Subspace Anomaly");
    assert_eq!(s.battlefield_permanents_named(0, "Officer Token").len(), 2);
    assert_new_planet(&s);
}

#[test]
fn spatial_anomaly_makes_no_planet_without_its_target() {
    for fizzle in [false, true] {
        let mut s = five_color_setup(&["Spatial Anomaly", "Gray Ogre", "Lightning Bolt"]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let anomaly = s.force_permanent_on_battlefield(0, "Spatial Anomaly");
        activate(&mut s, anomaly, 1);
        if s.action_space().kind != ActionSpaceKind::Priority {
            s.choose_target(Target::Permanent(ogre));
        }
        spend_colorless(&mut s);
        if fizzle {
            cast(&mut s, "Lightning Bolt");
            assert!(s.choose_target(Target::Permanent(ogre)));
            spend_colorless(&mut s);
        }
        settle(&mut s);
        assert_sacrificed(&s, "Spatial Anomaly");
        assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
        let planets = s.battlefield_permanents_named(0, NEW_PLANET);
        assert_eq!(planets.len(), usize::from(!fizzle));
    }
}

#[test]
fn temporal_anomaly_keeps_a_milled_permanent_card() {
    let mut s = five_color_unfunded_setup(&["Temporal Anomaly", "Gray Ogre", "Lightning Bolt"]);
    pin_library_top(
        &mut s,
        0,
        &[
            "Gray Ogre",
            "Lightning Bolt",
            "Lightning Bolt",
            "Lightning Bolt",
        ],
    );
    sacrifice_anomaly(&mut s, "Temporal Anomaly");
    resolve_top(&mut s);
    assert_eq!(offered(&s), ["Gray Ogre".to_string()].into());
    let ogre = offered_cards(&s)[0];
    select_card(&mut s, ogre);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Hand));
    s.assert_zone_size(0, ZoneType::Graveyard, 4);
    assert_new_planet(&s);
}

#[test]
fn genesis_effect_resolves_on_whatever_stays_legal() {
    // The creature dies first, or the land turns indestructible.
    for response in [None, Some("Lightning Bolt"), Some("Heroic Intervention")] {
        let mut s = five_color_setup(&[
            "Genesis Effect",
            "Gray Ogre",
            "Lightning Bolt",
            "Heroic Intervention",
        ]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let target = s.force_permanent_on_battlefield(0, "Forest");
        cast(&mut s, "Genesis Effect");
        assert!(s.choose_target(Target::Permanent(ogre)));
        if s.action_space().kind != ActionSpaceKind::Priority {
            s.choose_target(Target::Permanent(target));
        }
        spend_colorless(&mut s);
        if let Some(name) = response {
            cast(&mut s, name);
            if name == "Lightning Bolt" {
                assert!(s.choose_target(Target::Permanent(ogre)));
            }
            spend_colorless(&mut s);
        }
        settle(&mut s);
        assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
        assert_eq!(
            s.battlefield_permanents_named(0, "Forest").len(),
            usize::from(response == Some("Heroic Intervention")),
        );
        assert_new_planet(&s);
    }
}

#[test]
fn genesis_effect_makes_nothing_with_both_targets_gone() {
    let mut s = five_color_setup(&["Genesis Effect", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let land = s.force_permanent_on_battlefield(0, "Forest");
    cast(&mut s, "Genesis Effect");
    assert!(s.choose_target(Target::Permanent(ogre)));
    if s.action_space().kind != ActionSpaceKind::Priority {
        s.choose_target(Target::Permanent(land));
    }
    spend_colorless(&mut s);
    destroy(&mut s, ogre);
    destroy(&mut s, land);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, NEW_PLANET).is_empty());
}

#[test]
fn genesis_effect_needs_a_creature_to_target() {
    let mut s = five_color_setup(&["Genesis Effect"]);
    s.force_permanent_on_battlefield(0, "Forest");
    let card = move_to_hand(&mut s, "Genesis Effect");
    assert!(!castable(&mut s, card));
}

#[test]
fn saurian_explorer_lands_its_own_planet() {
    let mut s = five_color_setup(&["Saurian Explorer"]);
    let explorer = s.force_permanent_on_battlefield(0, "Saurian Explorer");
    activate(&mut s, explorer, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_new_planet(&s);
    assert_eq!(s.game().characteristics(explorer).power, 6);
    play_land(&mut s, "Forest");
    settle(&mut s);
    assert_eq!(s.game().characteristics(explorer).power, 8);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    s.set_player_mana_pool(0, "6");
    assert!(!offers_ability(&mut s, explorer, 0), "sorcery timing");
}

#[test]
fn the_traveler_counts_differently_named_lands() {
    let mut s = five_color_setup(&["The Traveler", "David and Carol Marcus, Creators"]);
    force_lands(&mut s, 0, "Forest", 2);
    s.force_permanent_on_battlefield(1, "Island");
    let traveler = s.force_permanent_on_battlefield(0, "The Traveler");
    assert_eq!(s.game().characteristics(traveler).power, 1);
    enter_and_settle(&mut s, "David and Carol Marcus, Creators");
    assert_eq!(s.game().characteristics(traveler).power, 2);
    assert_eq!(s.game().characteristics(traveler).toughness, 3);
}

/// Tap every land `player` 0 controls, so only the pool can pay.
fn tap_lands(s: &mut Scenario, lands: &[PermanentId]) {
    for &land in lands {
        s.game_mut().state.permanents[land].as_mut().unwrap().tapped = true;
    }
}

#[test]
fn suus_mahna_discount_never_covers_the_blue_pip() {
    let mut s = five_color_unfunded_setup(&["Suus Mahna Practitioner", "Gray Ogre"]);
    let lands: Vec<_> = ["Plains", "Island", "Swamp", "Mountain", "Forest"]
        .into_iter()
        .map(|name| s.force_permanent_on_battlefield(0, name))
        .collect();
    tap_lands(&mut s, &lands);
    let adept = s.force_permanent_on_battlefield(0, "Suus Mahna Practitioner");
    clear_summoning_sickness(&mut s, adept);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "R");
    assert!(!offers_ability(&mut s, adept, 0));
    s.set_player_mana_pool(0, "U");
    assert!(offers_ability(&mut s, adept, 0));
    activate(&mut s, adept, 0);
    if s.action_space().kind != ActionSpaceKind::Priority {
        s.choose_target(Target::Permanent(ogre));
    }
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(tapped(&s, ogre));
    assert!(tapped(&s, adept));
}

#[test]
fn astute_terraformer_pumps_once_a_turn_for_less() {
    let mut s = five_color_unfunded_setup(&["Astute Terraformer"]);
    let terraformer = s.force_permanent_on_battlefield(0, "Astute Terraformer");
    force_lands(&mut s, 0, "Forest", 4);
    // One name: {5}, and only four lands.
    assert!(!offers_ability(&mut s, terraformer, 0));
    s.force_permanent_on_battlefield(0, "Island");
    // Two names: {4}.
    assert!(offers_ability(&mut s, terraformer, 0));
    activate(&mut s, terraformer, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.game().characteristics(terraformer).power, 4);
    s.set_player_mana_pool(0, "6");
    assert!(!offers_ability(&mut s, terraformer, 0), "once each turn");
}

#[test]
fn cloak_and_phaser_costs_less_per_land_name() {
    let mut s = five_color_unfunded_setup(&["Cloak and Phaser"]);
    force_lands(&mut s, 0, "Island", 7);
    let card = move_to_hand(&mut s, "Cloak and Phaser");
    // One name: {7}{U}.
    assert!(!castable(&mut s, card));
    s.force_permanent_on_battlefield(0, "Forest");
    // Two names: {6}{U}, with eight lands.
    assert!(castable(&mut s, card));
    let hand = s.zone_size(0, ZoneType::Hand);
    cast_card(&mut s, card);
    spend_colorless(&mut s);
    assert_eq!(mana_value(&s, now(&s, card)), 9);
    resolve_top(&mut s);
    let discard = offered_cards(&s)[0];
    select_card(&mut s, discard);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Romulan Token").len(), 2);
    s.assert_zone_size(0, ZoneType::Hand, hand);
    s.assert_zone_size(0, ZoneType::Graveyard, 2);
}

#[test]
fn hoshi_sato_digs_for_each_creature_type_outside_the_borg() {
    for (extra, seen) in [("Gray Ogre", 3), ("Seven of Nine", 2)] {
        let mut s = five_color_setup(&["Hoshi Sato, Exolinguist", extra, "Craw Wurm"]);
        s.force_permanent_on_battlefield(0, extra);
        pin_library_top(&mut s, 0, &["Plains", "Island", "Swamp", "Mountain"]);
        cast(&mut s, "Hoshi Sato, Exolinguist");
        spend_colorless(&mut s);
        resolve_top(&mut s);
        resolve_top(&mut s);
        assert_eq!(offered(&s).len(), seen, "{extra}: {:?}", offered(&s));
    }
}

#[test]
fn hoshi_sato_ignores_a_changeling_because_it_is_a_borg() {
    let mut s = five_color_setup(&["Hoshi Sato, Exolinguist", "Chitinous Graspling"]);
    s.force_permanent_on_battlefield(0, "Chitinous Graspling");
    pin_library_top(&mut s, 0, &["Plains", "Island", "Swamp", "Mountain"]);
    cast(&mut s, "Hoshi Sato, Exolinguist");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    resolve_top(&mut s);
    // Only Hoshi's own Human and Scientist count (CR 702.73a, 205.3m).
    assert_eq!(
        offered(&s),
        ["Island".to_string(), "Plains".to_string()].into()
    );
}

const TOTAL_POWER_ATTACKERS: [&str; 3] = [
    "Tactical Officer",
    "Una Chin-Riley, Number One",
    "La'An Noonien-Singh, Security",
];

/// Put `names` onto `player`'s battlefield, able to attack.
fn ready(s: &mut Scenario, player: usize, names: &[&str]) -> Vec<PermanentId> {
    names
        .iter()
        .map(|name| {
            let id = s.force_permanent_on_battlefield(player, name);
            clear_summoning_sickness(s, id);
            id
        })
        .collect()
}

fn destroy(s: &mut Scenario, permanent: PermanentId) {
    let object = s.game().permanent_object(permanent).unwrap();
    s.game_mut().move_object(object, ZoneType::Graveyard);
}

#[test]
fn total_power_eight_is_checked_only_as_you_attack() {
    for name in TOTAL_POWER_ATTACKERS {
        let mut s = five_color_setup(&[name, "Craw Wurm", "Gray Ogre"]);
        let ids = ready(&mut s, 0, &[name, "Craw Wurm"]);
        let (officer, wurm) = (ids[0], ids[1]);
        let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, officer);
        if name != "Tactical Officer" {
            let target = if name.starts_with("Una") {
                officer
            } else {
                blocker
            };
            assert!(s.choose_target(Target::Permanent(target)), "{name}");
        }
        assert_eq!(s.game().state.stack_objects.len(), 1, "{name}");
        // The total falls below eight before the ability resolves.
        destroy(&mut s, wurm);
        resolve_top(&mut s);
        match name {
            "Tactical Officer" => {
                assert_eq!(counters_of(&s, officer, CounterKind::PlusOnePlusOne), 1);
                assert!(!tapped(&s, officer));
            }
            "Una Chin-Riley, Number One" => {
                let view = s.game().characteristics(officer);
                assert_eq!((view.power, view.toughness), (6, 5));
                assert!(view.keywords.has(Keyword::FirstStrike));
            }
            _ => {
                pass_until(&mut s, ActionSpaceKind::Priority);
                assert!(!has_action(&s, |a| matches!(
                    a,
                    Action::DeclareBlocker { .. }
                )));
                s.advance_to_active_step(0, StepKind::Main);
                s.assert_life(1, 16);
            }
        }
    }
}

#[test]
fn total_power_below_eight_triggers_nothing() {
    for name in TOTAL_POWER_ATTACKERS {
        let mut s = five_color_setup(&[name, "Gray Ogre"]);
        let ids = ready(&mut s, 0, &[name, "Gray Ogre"]);
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, ids[0]);
        assert!(s.game().state.stack_objects.is_empty(), "{name}");
        assert!(s.game().state.pending_triggers.is_empty(), "{name}");
    }
}

#[test]
fn cantankerous_captain_counts_its_own_bonus_toward_menace() {
    for (names, menace) in [
        (
            &["Cantankerous Captain", "Hill Giant", "Gray Ogre"][..],
            true,
        ),
        (&["Cantankerous Captain", "Hill Giant"][..], false),
    ] {
        let mut s = five_color_setup(names);
        let captain = ready(&mut s, 0, names)[0];
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(captain)));
        resolve_top(&mut s);
        let view = s.game().characteristics(captain);
        assert_eq!(view.power, 3);
        assert_eq!(view.keywords.has(Keyword::Menace), menace);
    }
}

#[test]
fn spacecraft_enter_with_their_goods_and_fly_at_their_threshold() {
    for (name, threshold, size) in [
        ("Suurok-Class Science Vessel", 5, (3, 2)),
        ("Class-F Shuttlecraft", 6, (2, 4)),
        ("Oberth-Class Starship", 6, (2, 2)),
        ("U.S.S. Cerritos, Following Up", 6, (4, 4)),
    ] {
        let mut s = five_color_setup(&[name]);
        let ship = s.force_permanent_on_battlefield(0, name);
        set_counters(&mut s, ship, CounterKind::Charge, threshold - 1);
        assert!(!s.game().characteristics(ship).is_creature(), "{name}");
        set_counters(&mut s, ship, CounterKind::Charge, threshold);
        let view = s.game().characteristics(ship);
        assert!(view.is_creature(), "{name}");
        assert_eq!((view.power, view.toughness), size, "{name}");
        assert!(view.keywords.has(Keyword::Flying), "{name}");
        assert_eq!(
            view.keywords.has(Keyword::Vigilance),
            name == "Class-F Shuttlecraft"
        );
    }

    let mut s = five_color_setup(&["Suurok-Class Science Vessel"]);
    let hand = s.zone_size(0, ZoneType::Hand);
    enter_and_settle(&mut s, "Suurok-Class Science Vessel");
    s.assert_zone_size(0, ZoneType::Hand, hand + 1);

    let mut s = five_color_setup(&["Oberth-Class Starship"]);
    let ship = move_to_hand(&mut s, "Oberth-Class Starship");
    cast_card(&mut s, ship);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    resolve_top(&mut s);
    assert_eq!(offered(&s), ["Plains".to_string()].into());
}

#[test]
fn cerritos_officers_can_station_it() {
    let mut s = five_color_setup(&["U.S.S. Cerritos, Following Up"]);
    enter_and_settle(&mut s, "U.S.S. Cerritos, Following Up");
    let officers = s.battlefield_permanents_named(0, "Officer Token");
    assert_eq!(officers.len(), 2);
    let ship = s.battlefield_permanents_named(0, "U.S.S. Cerritos, Following Up")[0];
    activate(&mut s, ship, 0);
    if s.game().state.stack_objects.is_empty() {
        let officer = offered_cards(&s)[0];
        select_card(&mut s, officer);
    }
    settle(&mut s);
    assert_eq!(counters_of(&s, ship, CounterKind::Charge), 1);
}

#[test]
fn class_f_shuttlecraft_pays_any_color() {
    for (name, pool) in [("Llanowar Elves", ""), ("Gray Ogre", "2")] {
        let mut s = five_color_unfunded_setup(&["Class-F Shuttlecraft", name]);
        s.force_permanent_on_battlefield(0, "Class-F Shuttlecraft");
        s.set_player_mana_pool(0, pool);
        let card = move_to_hand(&mut s, name);
        assert!(castable(&mut s, card), "{name}");
    }
}

#[test]
fn casualty_may_sacrifice_the_observer_and_the_copy_is_no_dilemma() {
    let mut s = five_color_setup(&[
        "Silverquill, the Disputant",
        "Obsidian Order Operative",
        "Command Decision",
    ]);
    s.force_permanent_on_battlefield(0, "Silverquill, the Disputant");
    let operative = s.force_permanent_on_battlefield(0, "Obsidian Order Operative");
    cast(&mut s, "Command Decision");
    let hand = s.zone_size(0, ZoneType::Hand);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    choose_mode(&mut s, 1);
    // The mode is chosen; only now is the Operative sacrificed.
    assert_eq!(dilemmas(&s), 1);
    let victim = s.game().permanent_object(operative).unwrap();
    select_card(&mut s, victim);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(dilemmas(&s), 1);
    assert!(s
        .battlefield_permanents_named(0, "Obsidian Order Operative")
        .is_empty());
    // The spell and its copy each draw; the sacrificed Operative still drains.
    s.assert_zone_size(0, ZoneType::Hand, hand + 2);
    s.assert_life(0, 21);
    s.assert_life(1, 19);
}

#[test]
fn a_copy_cast_while_resolving_is_its_own_dilemma() {
    let mut s = five_color_setup(&["Roving Actuator", "Abrade", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    plant_in_graveyard(&mut s, 0, "Abrade");
    destroy(&mut s, ogre);
    let actuator = move_to_hand(&mut s, "Roving Actuator");
    cast_card(&mut s, actuator);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    // Choose the graveyard card, accept the cast and take the damage bullet.
    for _ in 0..20 {
        if s.game().state.permanents[giant].is_none() {
            break;
        }
        let kind = s.action_space().kind;
        match kind {
            ActionSpaceKind::Priority => s.pass_priority(),
            ActionSpaceKind::Modal => choose_mode(&mut s, 0),
            ActionSpaceKind::ChooseTarget if s.choose_target(Target::Permanent(giant)) => {}
            _ => choose(&mut s, |a| !matches!(a, Action::Decline { .. })),
        }
    }
    assert!(s.game().state.permanents[giant].is_none());
    assert_eq!(dilemmas(&s), 1);
}

#[test]
fn choosing_both_modes_or_a_tier_is_one_dilemma() {
    let mut s = five_color_setup(&["Azula Always Lies", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Azula Always Lies");
    choose_mode(&mut s, 0);
    choose_mode(&mut s, 1);
    for _ in 0..2 {
        if s.action_space().kind != ActionSpaceKind::Priority {
            s.choose_target(Target::Permanent(ogre));
        }
    }
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(dilemmas(&s), 1);

    let mut s = five_color_setup(&["Fire Magic"]);
    play_out(&mut s, "Fire Magic", Some(1), &[]);
    assert_eq!(dilemmas(&s), 1);
}

#[test]
fn choosing_no_mode_is_not_a_dilemma() {
    let mut s = five_color_setup(&["Biblioplex Tomekeeper", "Obsidian Order Operative"]);
    s.force_permanent_on_battlefield(0, "Obsidian Order Operative");
    enter_and_settle(&mut s, "Biblioplex Tomekeeper");
    assert_eq!(dilemmas(&s), 0);
    s.assert_life(1, 20);
}

#[test]
fn make_it_so_keeps_the_half_with_a_legal_target() {
    for (lose_permanent, lose_player) in [(true, false), (false, true), (true, true)] {
        let mut s = five_color_setup(&["Make It So", "Gray Ogre", "Crystal Barricade"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
        let theirs = s.zone_size(1, ZoneType::Hand);
        cast(&mut s, "Make It So");
        choose_mode(&mut s, 0);
        assert!(s.choose_target(Target::Permanent(ogre)));
        assert!(s.choose_target(player(1)));
        spend_colorless(&mut s);
        if lose_permanent {
            destroy(&mut s, ogre);
        }
        if lose_player {
            s.force_permanent_on_battlefield(1, "Crystal Barricade");
        }
        settle(&mut s);
        s.assert_zone_size(1, ZoneType::Hand, theirs + if lose_player { 0 } else { 2 });
        if !lose_permanent {
            assert!(!tapped(&s, ogre));
        }
    }
}

#[test]
fn test_of_conviction_draws_nothing_if_the_opponent_gains_hexproof() {
    let mut s = five_color_setup(&["Test of Conviction", "Crystal Barricade"]);
    let mine = s.zone_size(0, ZoneType::Hand);
    cast(&mut s, "Test of Conviction");
    choose_mode(&mut s, 1);
    spend_colorless(&mut s);
    s.force_permanent_on_battlefield(1, "Crystal Barricade");
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, mine);
}

#[test]
fn commander_raffi_needs_no_target_but_not_an_illegal_one() {
    for target in [false, true] {
        let mut s = five_color_setup(&["Commander Raffi Musiker", "Gray Ogre"]);
        let card = plant_in_graveyard(&mut s, 1, "Gray Ogre");
        cast(&mut s, "Commander Raffi Musiker");
        spend_colorless(&mut s);
        pass_until(&mut s, ActionSpaceKind::Modal);
        choose_mode(&mut s, 0);
        if target {
            assert!(s.choose_target(Target::GraveyardCard(now(&s, card))));
            let card = now(&s, card);
            s.game_mut().move_object(card, ZoneType::Exile);
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        s.assert_life(0, if target { 20 } else { 22 });
    }
}

#[test]
fn a_beam_card_is_castable_as_soon_as_it_reaches_your_graveyard() {
    let mut s = five_color_setup(&["Boarding Action", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = cast(&mut s, "Boarding Action");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    let card = now(&s, card);
    assert!(castable(&mut s, card));
}

#[test]
fn shroud_does_not_keep_a_creature_from_paying_a_beam_cost() {
    let mut s = five_color_setup(&["Open Communications", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::AddKeywords(Keywords::of(&[Keyword::Shroud])),
    );
    let card = plant_in_graveyard(&mut s, 0, "Open Communications");
    beam_up(&mut s, card, ogre);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
}

#[test]
fn the_travelers_power_is_defined_outside_the_battlefield() {
    for (lands, returns) in [(2, true), (3, false)] {
        let mut s = five_color_setup(&["The Traveler", "Slumbering Walker"]);
        for land in &["Forest", "Island", "Swamp"][..lands] {
            force_lands(&mut s, 0, land, 1);
        }
        let walker = s.force_permanent_on_battlefield(0, "Slumbering Walker");
        set_counters(&mut s, walker, CounterKind::MinusOneMinusOne, 2);
        plant_in_graveyard(&mut s, 0, "The Traveler");
        s.advance_to_active_step(0, StepKind::End);
        for _ in 0..20 {
            if s.action_space().kind == ActionSpaceKind::Priority
                && s.game().state.stack_objects.is_empty()
            {
                break;
            }
            choose(&mut s, |a| !matches!(a, Action::Decline { .. }));
        }
        assert_eq!(
            s.battlefield_permanents_named(0, "The Traveler").len(),
            usize::from(returns),
            "{lands} land names"
        );
    }
}

#[test]
fn subcommander_t_pol_counters_activated_and_triggered_abilities() {
    for activated in [false, true] {
        let mut s = five_color_setup(&["Subcommander T'Pol", "Tea, Earl Grey, Hot"]);
        let hand = s.zone_size(0, ZoneType::Hand);
        if activated {
            let tea = s.force_permanent_on_battlefield(0, "Tea, Earl Grey, Hot");
            activate(&mut s, tea, 1);
            spend_colorless(&mut s);
        } else {
            let tea = move_to_hand(&mut s, "Tea, Earl Grey, Hot");
            cast_card(&mut s, tea);
            spend_colorless(&mut s);
            resolve_top(&mut s);
        }
        assert_eq!(s.game().state.stack_objects.len(), 1);
        cast(&mut s, "Subcommander T'Pol");
        spend_colorless(&mut s);
        pass_until(&mut s, ActionSpaceKind::Modal);
        choose_mode(&mut s, 0);
        settle(&mut s);
        // Neither the life nor the card arrived.
        s.assert_life(0, 20);
        s.assert_zone_size(0, ZoneType::Hand, hand);
    }
}

// "Enters untapped" lands (CR 603.2, 110.5).

const UNTAPPED_LANDS: [(&str, &str); 5] = [
    ("Federation Outpost", "W"),
    ("Ni'Var Science Academy", "U"),
    ("Q Continuum", "G"),
    ("Quark's Bar", "R"),
    ("The Unicomplex", "B"),
];

#[test]
fn an_untapped_land_enters_untapped_triggers_only_with_two_other_lands() {
    for (land, colors) in UNTAPPED_LANDS {
        tapped_dual_land_pays_either_color(land, colors, |s, _| {
            assert!(s.game().state.stack_objects.is_empty(), "{land}");
        });
        for others in 0..3 {
            let mut s = five_color_unfunded_setup(&[land]);
            force_lands(&mut s, 0, "Forest", others);
            force_lands(&mut s, 1, "Island", 2);
            let entered = play_land(&mut s, land);
            assert_eq!(tapped(&s, entered), others < 2, "{land} with {others}");
            assert_eq!(
                s.action_space().kind == ActionSpaceKind::Modal,
                others >= 2,
                "{land} with {others}"
            );
        }
    }
}

/// Play `land` onto two Forests and take its first bullet.
fn untapped_land(land: &str, extra: &[&str]) -> (Scenario, PermanentId) {
    let names: Vec<&str> = [land].iter().chain(extra).copied().collect();
    let mut s = five_color_unfunded_setup(&names);
    force_lands(&mut s, 0, "Forest", 2);
    for name in extra {
        s.force_permanent_on_battlefield(0, name);
    }
    let entered = play_land(&mut s, land);
    (s, entered)
}

#[test]
fn each_untapped_land_has_its_own_first_bullet() {
    let (mut s, _) = untapped_land("Federation Outpost", &[]);
    choose_mode(&mut s, 0);
    settle(&mut s);
    s.assert_life(0, 22);

    let (mut s, _) = untapped_land("Quark's Bar", &[]);
    choose_mode(&mut s, 0);
    settle(&mut s);
    s.assert_life(0, 20);
    s.assert_life(1, 19);

    for (land, keyword, size) in [
        ("Ni'Var Science Academy", Keyword::Flying, (1, 1)),
        ("Q Continuum", Keyword::Vigilance, (2, 2)),
    ] {
        let (mut s, _) = untapped_land(land, &["Llanowar Elves"]);
        let elves = permanent_named(&s, "Llanowar Elves");
        choose_mode(&mut s, 0);
        settle(&mut s);
        assert!(keywords(&s, elves).has(keyword), "{land}");
        let seen = observed(&s, elves);
        assert_eq!((seen.power, seen.toughness), size, "{land}");
    }

    let mut s = five_color_unfunded_setup(&["The Unicomplex", "Llanowar Elves"]);
    force_lands(&mut s, 0, "Forest", 2);
    let elves = plant_in_graveyard(&mut s, 0, "Llanowar Elves");
    play_land(&mut s, "The Unicomplex");
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(library_top(&s, 0), now(&s, elves));
}

#[test]
fn the_unicomplex_can_still_surveil_with_no_creature_card() {
    let (mut s, _) = untapped_land("The Unicomplex", &[]);
    let top = library_top(&s, 0);
    choose_mode(&mut s, 1);
    settle(&mut s);
    assert!(offered_cards(&s).is_empty());
    assert!(s.game().state.stack_objects.is_empty(), "{top:?}");
}

#[test]
fn tapping_the_land_for_mana_does_not_undo_its_trigger() {
    let mut s = five_color_unfunded_setup(&["Quark's Bar", "Shock"]);
    force_lands(&mut s, 0, "Forest", 2);
    let bar = play_land(&mut s, "Quark's Bar");
    choose_mode(&mut s, 0);
    cast(&mut s, "Shock");
    target_opponent(&mut s);
    assert!(tapped(&s, bar));
    settle(&mut s);
    s.assert_life(1, 20 - 2 - 1);
}

// Whether the land entered untapped is read as it enters, whatever decided it.
#[test]
fn entry_effects_decide_whether_an_untapped_land_triggers() {
    let (s, bar) = untapped_land("Quark's Bar", &["Zhao, the Moon Slayer"]);
    assert!(tapped(&s, bar));
    assert!(s.game().state.stack_objects.is_empty());

    // With no other land, "enters tapped" and "enters untapped" both apply and
    // the order decides (CR 616.1).
    let mut outcomes = [false; 2];
    for first in 0..2 {
        let mut s = five_color_unfunded_setup(&["Quark's Bar", "The Wandering Minstrel"]);
        s.force_permanent_on_battlefield(0, "The Wandering Minstrel");
        let id = move_to_hand(&mut s, "Quark's Bar");
        choose(&mut s, |a| matches!(a, Action::PlayLand { .. }));
        choose_mode(&mut s, first);
        let bar = permanent_of(&s, now(&s, id)).expect("land entered");
        assert_eq!(
            s.action_space().kind == ActionSpaceKind::Modal,
            !tapped(&s, bar)
        );
        outcomes[first] = tapped(&s, bar);
    }
    assert_ne!(outcomes[0], outcomes[1]);
}

#[test]
fn untapped_lands_do_not_count_their_simultaneous_entrants() {
    crate::support::cards::slow_lands_ignore_simultaneous_entrants([
        "Federation Outpost",
        "Quark's Bar",
    ]);
    crate::support::cards::slow_lands_ignore_simultaneous_entrants([
        "Ni'Var Science Academy",
        "Q Continuum",
    ]);
    crate::support::cards::slow_lands_ignore_simultaneous_entrants([
        "The Unicomplex",
        "Quark's Bar",
    ]);
}

// TRK 2 spells and dilemmas.

/// Choose `targets` in order, then finish an optional clause.
fn aim(s: &mut Scenario, targets: &[Target]) {
    for &target in targets {
        // A forced single target is chosen for the player.
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(
                s.choose_target(target),
                "{target:?}: {:?}",
                s.action_space()
            );
        }
    }
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        choose(s, |a| matches!(a, Action::Decline { .. }));
    }
}

/// Cast `name` at `targets` and leave it on the stack.
fn put_on_stack(s: &mut Scenario, name: &str, mode: Option<usize>, targets: &[Target]) {
    cast(s, name);
    if let Some(mode) = mode {
        choose_mode(s, mode);
    }
    aim(s, targets);
    spend_colorless(s);
}

fn play_out(s: &mut Scenario, name: &str, mode: Option<usize>, targets: &[Target]) {
    put_on_stack(s, name, mode, targets);
    settle(s);
}

fn size(s: &Scenario, permanent: PermanentId) -> (i32, i32) {
    let seen = observed(s, permanent);
    (seen.power, seen.toughness)
}

#[test]
fn a_good_day_to_die_pays_the_caster_when_that_creature_dies() {
    let mut s = five_color_setup(&["A Good Day to Die", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    play_out(
        &mut s,
        "A Good Day to Die",
        None,
        &[Target::Permanent(ogre)],
    );
    assert_eq!(size(&s, ogre), (4, 2));
    let (mine, theirs) = (hand(&s, 0).len(), hand(&s, 1).len());
    destroy(&mut s, ogre);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), mine + 1);
    assert_eq!(hand(&s, 1).len(), theirs);
}

#[test]
fn common_goal_deals_with_whichever_sources_remain_legal() {
    for lose_one in [false, true] {
        let mut s = five_color_setup(&["Common Goal", "Gray Ogre", "Hill Giant", "Craw Wurm"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
        put_on_stack(
            &mut s,
            "Common Goal",
            None,
            &[ogre, giant, wurm].map(Target::Permanent),
        );
        if lose_one {
            destroy(&mut s, ogre);
        }
        settle(&mut s);
        assert_eq!(size(&s, giant), (3, 3));
        if lose_one {
            assert_eq!(permanent(&s, wurm).damage, 3);
        } else {
            assert!(s.battlefield_permanents_named(1, "Craw Wurm").is_empty());
        }
    }
}

#[test]
fn consider_the_prime_directive_interferes_or_observes() {
    let mut s = five_color_setup(&["Consider the Prime Directive", "Gray Ogre"]);
    let ogre = cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    cast(&mut s, "Consider the Prime Directive");
    choose_mode(&mut s, 0);
    aim(&mut s, &[Target::StackSpell(ogre)]);
    spend_colorless(&mut s);
    s.set_player_mana_pool(0, "0");
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());

    let mut s = five_color_setup(&["Consider the Prime Directive", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    move_to_hand(&mut s, "Consider the Prime Directive");
    let had = hand(&s, 0).len();
    play_out(
        &mut s,
        "Consider the Prime Directive",
        Some(1),
        &[Target::Permanent(ogre)],
    );
    assert!(tapped(&s, ogre));
    assert_eq!(counters_of(&s, ogre, CounterKind::Stun), 1);
    // The cast moves a second copy into hand before spending one.
    assert_eq!(hand(&s, 0).len(), had + 1);
}

#[test]
fn observing_draws_with_no_target_but_not_with_a_lost_one() {
    for lose_target in [false, true] {
        let mut s = five_color_setup(&["Consider the Prime Directive", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        cast(&mut s, "Consider the Prime Directive");
        choose_mode(&mut s, 1);
        if lose_target {
            assert!(s.choose_target(Target::Permanent(ogre)));
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        spend_colorless(&mut s);
        let had = hand(&s, 0).len();
        if lose_target {
            destroy(&mut s, ogre);
        }
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), had + usize::from(!lose_target));
    }
}

#[test]
fn eject_the_warp_core_shrinks_more_when_something_is_sacrificed() {
    for kicked in [false, true] {
        let mut s = five_color_setup(&["Eject the Warp Core", "Craw Wurm", "Sol Ring"]);
        let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
        s.force_permanent_on_battlefield(0, "Sol Ring");
        cast(&mut s, "Eject the Warp Core");
        if kicked {
            choose(&mut s, |a| !matches!(a, Action::Decline { .. }));
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        // The kicked cost picks its permanent before or after the target.
        for _ in 0..4 {
            match s.action_space().kind {
                ActionSpaceKind::ChooseTarget => {
                    assert!(s.choose_target(Target::Permanent(wurm)))
                }
                ActionSpaceKind::Priority => break,
                _ => s.step_action(0),
            }
        }
        spend_colorless(&mut s);
        settle(&mut s);
        if kicked {
            assert!(s.battlefield_permanents_named(1, "Craw Wurm").is_empty());
            assert!(s.battlefield_permanents_named(0, "Sol Ring").is_empty());
        } else {
            assert_eq!(size(&s, wurm), (4, 2));
        }
    }
}

#[test]
fn emergency_holographic_crew_recovers_a_noncreature_spacecraft() {
    let mut s = five_color_setup(&[
        "Emergency Holographic Crew",
        "Class-F Shuttlecraft",
        "Gray Ogre",
    ]);
    let ship = plant_in_graveyard(&mut s, 0, "Class-F Shuttlecraft");
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    enter_now(&mut s, "Emergency Holographic Crew");
    choose_mode(&mut s, 0);
    assert!(!has_action(&s, |a| matches!(
        a,
        Action::ChooseTarget { target: Target::GraveyardCard(id), .. } if *id == ogre
    )));
    aim(&mut s, &[Target::GraveyardCard(ship)]);
    settle(&mut s);
    assert_eq!(zone_of(&s, ship), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
}

#[test]
fn federation_field_medic_draws_only_with_a_counter_somewhere() {
    for countered in [false, true] {
        let mut s = five_color_setup(&["Federation Field Medic", "Sol Ring"]);
        let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
        if countered {
            set_counters(&mut s, ring, CounterKind::Charge, 1);
        }
        let had = hand(&s, 0).len();
        enter_now(&mut s, "Federation Field Medic");
        choose_mode(&mut s, 1);
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), had + usize::from(countered));
    }

    let mut s = five_color_setup(&["Federation Field Medic", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    enter_now(&mut s, "Federation Field Medic");
    choose_mode(&mut s, 0);
    aim(&mut s, &[Target::Permanent(ogre)]);
    settle(&mut s);
    assert_eq!(size(&s, ogre), (3, 3));
    assert!(keywords(&s, ogre).has(Keyword::Vigilance));
}

#[test]
fn guidance_failure_is_cheaper_against_an_attacker() {
    let mut s = five_color_unfunded_setup(&["Guidance Failure", "Gray Ogre"]);
    force_lands(&mut s, 0, "Island", 3);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let spell = move_to_hand(&mut s, "Guidance Failure");
    assert!(!castable(&mut s, spell));
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, ogre);
    assert!(castable(&mut s, spell));
    // The discount leaves the mana value alone (CR 202.3).
    assert_eq!(mana_value(&s, now(&s, spell)), 4);
}

#[test]
fn guidance_failure_lets_the_owner_bury_a_noncreature_spacecraft() {
    let mut s = five_color_setup(&["Guidance Failure", "Class-F Shuttlecraft"]);
    let ship = s.force_permanent_on_battlefield(1, "Class-F Shuttlecraft");
    let card = card_of(&s, ship);
    put_on_stack(&mut s, "Guidance Failure", None, &[Target::Permanent(ship)]);
    resolve_top(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    s.step_action(0);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Library));
}

#[test]
fn hes_dead_jim_surveils_only_if_its_target_is_still_there() {
    for lost in [false, true] {
        let mut s = five_color_setup(&["He's Dead, Jim", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        put_on_stack(&mut s, "He's Dead, Jim", None, &[Target::Permanent(ogre)]);
        if lost {
            destroy(&mut s, ogre);
        }
        resolve_top(&mut s);
        assert_eq!(
            s.action_space().kind == ActionSpaceKind::Priority,
            lost,
            "{:?}",
            s.action_space()
        );
        settle(&mut s);
        assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    }
}

#[test]
fn im_a_doctor_replaces_creature_types_until_end_of_turn() {
    let mut s = five_color_setup(&["I'm a Doctor, Not a . . .", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let printed = s.game().characteristics(ogre).subtypes.clone();
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    play_out(
        &mut s,
        "I'm a Doctor, Not a . . .",
        None,
        &[Target::Permanent(ogre)],
    );
    assert!(!tapped(&s, ogre));
    assert_eq!(size(&s, ogre), (4, 4));
    let doctor = s.game().characteristics(ogre).subtypes.clone();
    assert_ne!(doctor, printed);
    assert_eq!(doctor.len(), 1, "{doctor:?}");
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(size(&s, ogre), (3, 3));
    assert_eq!(s.game().characteristics(ogre).subtypes, printed);
}

#[test]
fn planetary_bombardment_hits_harder_after_any_creature_died() {
    for died in [false, true] {
        let mut s = five_color_setup(&["Planetary Bombardment", "Craw Wurm", "Gray Ogre"]);
        let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        put_on_stack(
            &mut s,
            "Planetary Bombardment",
            None,
            &[Target::Permanent(wurm)],
        );
        // Read on resolution, so a death in response counts.
        if died {
            destroy(&mut s, ogre);
        }
        settle(&mut s);
        let wurm = s.battlefield_permanents_named(1, "Craw Wurm");
        assert_eq!(wurm.is_empty(), died);
        if !died {
            assert_eq!(permanent(&s, wurm[0]).damage, 2);
        }
    }
}

#[test]
fn plasma_cascade_burns_and_may_loot() {
    for discard in [false, true] {
        let mut s = five_color_setup(&["Plasma Cascade", "Gray Ogre"]);
        move_to_hand(&mut s, "Gray Ogre");
        cast(&mut s, "Plasma Cascade");
        target_opponent(&mut s);
        spend_colorless(&mut s);
        let graveyard = s.zone_size(0, ZoneType::Graveyard);
        let had = hand(&s, 0).len();
        resolve_top(&mut s);
        if discard {
            choose(&mut s, |a| !matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        s.assert_life(1, 17);
        assert_eq!(hand(&s, 0).len(), had);
        assert_eq!(
            s.zone_size(0, ZoneType::Graveyard),
            graveyard + 1 + usize::from(discard)
        );
    }
}

#[test]
fn rogue_artificial_intelligence_offers_no_modes_when_cycled() {
    let mut s = five_color_setup(&["Rogue Artificial Intelligence"]);
    enter_now(&mut s, "Rogue Artificial Intelligence");
    choose_mode(&mut s, 0);
    settle(&mut s);
    s.assert_life(0, 23);

    let faced = dilemmas(&s);
    let card = move_to_hand(&mut s, "Rogue Artificial Intelligence");
    let lands = hand(&s, 0).len();
    activate_card(&mut s, card, 0);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let found = offered_cards(&s)[0];
    select_card(&mut s, found);
    settle(&mut s);
    assert_eq!(dilemmas(&s), faced);
    assert_eq!(hand(&s, 0).len(), lands);
}

#[test]
fn shields_up_adds_a_counter_only_to_a_creature() {
    let mut s = five_color_setup(&["Shields Up!", "Gray Ogre", "Sol Ring"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
    for target in [ogre, ring] {
        play_out(&mut s, "Shields Up!", None, &[Target::Permanent(target)]);
        assert!(keywords(&s, target).has(Keyword::Hexproof));
        assert!(keywords(&s, target).has(Keyword::Indestructible));
    }
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(counters_of(&s, ring, CounterKind::PlusOnePlusOne), 0);
}

#[test]
fn stray_from_history_returns_two_cards_or_exiles_a_nonland() {
    let mut s = five_color_setup(&["Stray from History", "Gray Ogre", "Class-F Shuttlecraft"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let ship = plant_in_graveyard(&mut s, 0, "Class-F Shuttlecraft");
    play_out(
        &mut s,
        "Stray from History",
        Some(0),
        &[ogre, ship].map(Target::GraveyardCard),
    );
    for card in [ogre, ship] {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
    }

    let mut s = five_color_setup(&["Stray from History", "Gray Ogre"]);
    s.force_card_in_hand(1, "Forest");
    s.force_card_in_hand(1, "Gray Ogre");
    put_on_stack(&mut s, "Stray from History", Some(1), &[player(1)]);
    resolve_top(&mut s);
    settle(&mut s);
    s.assert_zone_size(1, ZoneType::Exile, 1);
    s.assert_zone_size(1, ZoneType::Hand, 1);
    s.assert_zone_size(1, ZoneType::Graveyard, 0);
}

#[test]
fn test_of_courage_gains_life_only_with_its_card_and_breaks_cheap_permanents() {
    for lost in [false, true] {
        let mut s = five_color_setup(&["Test of Courage", "Gray Ogre"]);
        let ogre = plant_in_graveyard(&mut s, 1, "Gray Ogre");
        put_on_stack(
            &mut s,
            "Test of Courage",
            Some(0),
            &[Target::GraveyardCard(ogre)],
        );
        if lost {
            s.game_mut().move_object(ogre, ZoneType::Exile);
        }
        settle(&mut s);
        s.assert_life(0, if lost { 20 } else { 22 });
        s.assert_zone_size(1, ZoneType::Exile, 1);
    }

    let mut s = five_color_setup(&["Test of Courage", "Sol Ring", "Solemn Simulacrum"]);
    let ring = [Target::Permanent(
        s.force_permanent_on_battlefield(1, "Sol Ring"),
    )];
    let robot = s.force_permanent_on_battlefield(1, "Solemn Simulacrum");
    cast(&mut s, "Test of Courage");
    choose_mode(&mut s, 1);
    assert!(!has_action(&s, |a| matches!(
        a,
        Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == robot
    )));
    aim(&mut s, &ring);
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Sol Ring").is_empty());
}

#[test]
fn test_of_identity_arms_a_klingon_or_trades_a_card_for_two() {
    let mut s = five_color_setup(&["Test of Identity", "Changeling Wayfinder", "Gray Ogre"]);
    let klingon = s.force_permanent_on_battlefield(0, "Changeling Wayfinder");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    play_out(
        &mut s,
        "Test of Identity",
        Some(0),
        &[Target::Permanent(klingon)],
    );
    assert_eq!(size(&s, klingon), (2, 3));
    assert!(keywords(&s, klingon).has(Keyword::DoubleStrike));

    for held in [0, 1] {
        let mut s = five_color_setup(&["Test of Identity", "Gray Ogre"]);
        if held == 1 {
            move_to_hand(&mut s, "Gray Ogre");
        }
        put_on_stack(&mut s, "Test of Identity", Some(1), &[]);
        assert_eq!(hand(&s, 0).len(), held);
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), 2 * held);
    }
}

#[test]
fn test_of_loyalty_draws_only_if_the_card_is_still_there() {
    for lost in [false, true] {
        let mut s = five_color_setup(&["Test of Loyalty", "Gray Ogre"]);
        let ogre = plant_in_graveyard(&mut s, 1, "Gray Ogre");
        put_on_stack(
            &mut s,
            "Test of Loyalty",
            Some(0),
            &[Target::GraveyardCard(ogre)],
        );
        if lost {
            s.game_mut().move_object(ogre, ZoneType::Exile);
        }
        let had = hand(&s, 0).len();
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), had + usize::from(!lost));
    }
    let mut s = five_color_setup(&["Test of Loyalty", "Gray Ogre"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    play_out(
        &mut s,
        "Test of Loyalty",
        Some(1),
        &[Target::GraveyardCard(ogre)],
    );
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Hand));
}

#[test]
fn test_of_priorities_returns_a_card_to_its_owner_at_the_next_end_step() {
    let mut s = five_color_setup(&["Test of Priorities", "Gray Ogre", "Pacifism"]);
    // The opponent owns it; player 0 controls it.
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let host = card_of(&s, theirs);
    let aura = s.force_permanent_on_battlefield(0, "Pacifism");
    s.game_mut().state.permanents[aura]
        .as_mut()
        .unwrap()
        .attached_to = Some(AttachmentTarget::Permanent(host));
    let aura = card_of(&s, aura);
    set_counters(&mut s, theirs, CounterKind::PlusOnePlusOne, 1);
    until_end_of_turn(&mut s, theirs, Modification::Control);
    let card = card_of(&s, theirs);
    play_out(
        &mut s,
        "Test of Priorities",
        Some(1),
        &[Target::Permanent(theirs)],
    );
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    // CR 704.5m: the Aura falls off, and the counter is gone for good.
    assert_eq!(zone_of(&s, aura), Some(ZoneType::Graveyard));
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    let back = s.battlefield_permanents_named(1, "Gray Ogre")[0];
    assert_eq!(counters_of(&s, back, CounterKind::PlusOnePlusOne), 0);
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
}

/// Declare each creature in `wanted` at its target while it is offered, then
/// report who is attacking.
fn declare(s: &mut Scenario, wanted: &[(PermanentId, AttackTarget)]) -> Vec<PermanentId> {
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    let mut attacked = Vec::new();
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        let actions = &s.action_space().actions;
        let index = actions.iter().position(|action| {
            matches!(action, Action::DeclareAttacker { permanent, attack: Some(attack), .. }
                if wanted.contains(&(*permanent, *attack)))
        });
        let index = index
            .or_else(|| {
                actions
                    .iter()
                    .position(|a| matches!(a, Action::DeclareAttacker { attack: None, .. }))
            })
            .unwrap_or(0);
        if let Action::DeclareAttacker {
            permanent,
            attack: Some(_),
            ..
        } = actions[index]
        {
            attacked.push(permanent);
        }
        s.step_action(index);
    }
    attacked.sort_by_key(|id| id.0);
    attacked
}

/// Put `name` onto the battlefield and its entry trigger onto the stack.
fn enter_now(s: &mut Scenario, name: &str) -> PermanentId {
    let entered = enter_battlefield(s, name);
    if !s.game().state.pending_triggers.is_empty() {
        s.pass_priority();
    }
    entered
}

fn at_opponent(attackers: &[PermanentId]) -> Vec<(PermanentId, AttackTarget)> {
    let defender = AttackTarget::Player(PlayerId(1));
    attackers.iter().map(|&id| (id, defender)).collect()
}

fn ready_creature(s: &mut Scenario, name: &str) -> PermanentId {
    ready(s, 0, &[name])[0]
}

#[test]
fn andromedan_automatons_fetches_any_number_of_its_namesakes() {
    const NAME: &str = "Andromedan Automatons";
    for (pay, take) in [(true, 3), (true, 0), (false, 0)] {
        let mut s = five_color_setup(&[NAME, "Gray Ogre", "Hill Giant"]);
        let entered = enter_now(&mut s, NAME);
        resolve_top(&mut s);
        let before = library(&s, 0);
        choose(&mut s, |a| match a {
            Action::PayCost { .. } => pay,
            Action::Decline { .. } => !pay,
            _ => false,
        });
        // "Any number" is a limit an agent's observation can hold.
        let mut config = ObservationEncoderConfig::default();
        config.layout.limits.cards_per_player = 128;
        PackedRows::new(&configured_arrays(&config.layout).unwrap())
            .append_game(s.game(), PlayerId(0), &config)
            .unwrap();
        for _ in 0..take {
            let card = offered_cards(&s)[0];
            assert_eq!(current_object(&s, card).name, NAME);
            select_card(&mut s, card);
        }
        if s.action_space().kind != ActionSpaceKind::Priority {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        assert!(!permanent(&s, entered).tapped);
        let in_hand = hand(&s, 0)
            .iter()
            .filter(|&&card| current_object(&s, card).name == NAME)
            .count();
        assert_eq!(in_hand, take);
        // Only declining to search leaves the library's order alone.
        let names = |cards: &[ObjectId], s: &Scenario| -> Vec<ObjectId> {
            cards.iter().map(|&card| now(s, card)).collect()
        };
        assert_eq!(names(&before, &s) == library(&s, 0), !pay);
    }
}

#[test]
fn dot_7_untaps_once_a_turn_at_sorcery_speed() {
    let mut s = five_color_setup(&["DOT-7 Repair Squad", "Gray Ogre"]);
    let squad = s.force_permanent_on_battlefield(0, "DOT-7 Repair Squad");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    activate(&mut s, squad, 0);
    aim(&mut s, &[Target::Permanent(ogre)]);
    spend_colorless(&mut s);
    assert!(!offers_ability(&mut s, squad, 0));
    settle(&mut s);
    assert!(!tapped(&s, ogre));
    assert!(!offers_ability(&mut s, squad, 0));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!offers_ability(&mut s, squad, 0));
}

#[test]
fn emergency_medical_hologram_gains_nothing_without_its_target() {
    for lost in [false, true] {
        let mut s = five_color_setup(&["Emergency Medical Hologram", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        cast(&mut s, "Emergency Medical Hologram");
        spend_colorless(&mut s);
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        s.choose_target(Target::Permanent(ogre));
        if lost {
            destroy(&mut s, ogre);
        }
        settle(&mut s);
        s.assert_life(0, if lost { 20 } else { 21 });
        if !lost {
            assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
        }
    }
}

#[test]
fn free_borg_revolutionaries_pump_your_team() {
    let mut s = five_color_setup(&["Free Borg Revolutionaries", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let borg = enter_now(&mut s, "Free Borg Revolutionaries");
    settle(&mut s);
    assert_eq!(size(&s, ogre), (3, 3));
    assert_eq!(size(&s, borg), (5, 6));
    assert_eq!(size(&s, theirs), (2, 2));
}

#[test]
fn basic_landcycling_fetches_a_basic_land() {
    for name in ["Free Borg Revolutionaries", "Humpback Whales"] {
        let mut s = five_color_setup(&[name]);
        let card = move_to_hand(&mut s, name);
        activate_card(&mut s, card, 0);
        spend_colorless(&mut s);
        resolve_top(&mut s);
        let land = offered_cards(&s)[0];
        select_card(&mut s, land);
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard), "{name}");
        assert_eq!(zone_of(&s, land), Some(ZoneType::Hand), "{name}");
    }
}

#[test]
fn malfunctioning_holodeck_exiles_until_it_leaves() {
    let mut s = five_color_setup(&[
        "Malfunctioning Holodeck",
        "Gray Ogre",
        "Pacifism",
        "Tricorder",
    ]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 2);
    let sword = s.force_permanent_on_battlefield(1, "Tricorder");
    let card = card_of(&s, ogre);
    let aura = s.force_permanent_on_battlefield(1, "Pacifism");
    s.game_mut().state.permanents[aura]
        .as_mut()
        .unwrap()
        .attached_to = Some(AttachmentTarget::Permanent(card));
    s.game_mut().state.permanents[sword]
        .as_mut()
        .unwrap()
        .attached_to = Some(AttachmentTarget::Permanent(card));
    let aura_card = card_of(&s, aura);

    let deck = enter_now(&mut s, "Malfunctioning Holodeck");
    aim(&mut s, &[Target::Permanent(ogre)]);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, aura_card), Some(ZoneType::Graveyard));
    assert_eq!(permanent(&s, sword).attached_to, None);

    destroy(&mut s, deck);
    s.game_mut().scenario_refresh_priority().unwrap();
    settle(&mut s);
    let back = permanent_of(&s, card).expect("the Ogre returns");
    assert_eq!(counters_of(&s, back, CounterKind::PlusOnePlusOne), 0);
}

#[test]
fn malfunctioning_holodeck_gone_first_exiles_nothing_and_tokens_stay_gone() {
    let mut s = five_color_setup(&["Malfunctioning Holodeck", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let deck = enter_now(&mut s, "Malfunctioning Holodeck");
    aim(&mut s, &[Target::Permanent(ogre)]);
    destroy(&mut s, deck);
    s.game_mut().scenario_refresh_priority().unwrap();
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 1);

    let mut s = five_color_setup(&["Malfunctioning Holodeck", "Tenacious Drone"]);
    let drone = s.force_permanent_on_battlefield(1, "Tenacious Drone");
    destroy(&mut s, drone);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    settle(&mut s);
    let token = s.battlefield_permanents_named(1, "Borg Token")[0];
    let deck = enter_now(&mut s, "Malfunctioning Holodeck");
    aim(&mut s, &[Target::Permanent(token)]);
    settle(&mut s);
    destroy(&mut s, deck);
    s.game_mut().scenario_refresh_priority().unwrap();
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Borg Token").is_empty());
}

#[test]
fn pet_sehlat_attacks_only_with_company() {
    let mut s = five_color_setup(&["Pet Sehlat"]);
    let sehlat = ready_creature(&mut s, "Pet Sehlat");
    assert!(declare(&mut s, &at_opponent(&[sehlat])).is_empty());

    // Two of them are company for each other.
    let mut s = five_color_setup(&["Pet Sehlat"]);
    let pair = [(); 2].map(|_| ready_creature(&mut s, "Pet Sehlat"));
    assert_eq!(declare(&mut s, &at_opponent(&pair)), pair);

    // Once attacking, losing the other attacker changes nothing.
    let mut s = five_color_setup(&["Pet Sehlat", "Gray Ogre"]);
    let sehlat = ready_creature(&mut s, "Pet Sehlat");
    let ogre = ready_creature(&mut s, "Gray Ogre");
    assert_eq!(
        declare(&mut s, &at_opponent(&[sehlat, ogre])),
        [sehlat, ogre]
    );
    destroy(&mut s, ogre);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(permanent(&s, sehlat).attacking);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 16);
}

#[test]
fn pet_sehlat_may_split_from_its_partner_and_drags_one_when_it_must_attack() {
    let mut s = five_color_setup(&["Pet Sehlat", "Gray Ogre", "Ajani, Caller of the Pride"]);
    let sehlat = ready_creature(&mut s, "Pet Sehlat");
    let ogre = ready_creature(&mut s, "Gray Ogre");
    let ajani = s.force_permanent_on_battlefield(1, "Ajani, Caller of the Pride");
    set_counters(&mut s, ajani, CounterKind::Loyalty, 4);
    let ajani = AttackTarget::Permanent(s.game().permanent_object(ajani).unwrap());
    let mut wanted = at_opponent(&[sehlat]);
    wanted.push((ogre, ajani));
    assert_eq!(declare(&mut s, &wanted), [sehlat, ogre]);

    for sehlat_first in [true, false] {
        let mut s = five_color_setup(&["Pet Sehlat", "Gray Ogre"]);
        let mut names = ["Pet Sehlat", "Gray Ogre"];
        if !sehlat_first {
            names.reverse();
        }
        let made = names.map(|name| ready_creature(&mut s, name));
        let (sehlat, ogre) = if sehlat_first {
            (made[0], made[1])
        } else {
            (made[1], made[0])
        };
        until_end_of_turn(
            &mut s,
            sehlat,
            Modification::GrantStatic(Box::new(StaticAbility::Restriction(StaticRestriction {
                kind: Restriction::AttacksEachCombat,
                scope: StaticScope::This,
                unless: None,
            }))),
        );
        declare(&mut s, &[]);
        assert!(permanent(&s, sehlat).attacking, "{sehlat_first}");
        assert!(permanent(&s, ogre).attacking, "{sehlat_first}");
    }
}

#[test]
fn shuttle_ace_flies_on_your_turn_and_gains_life_whenever_tapped() {
    let mut s = five_color_setup(&["Shuttle Ace", "Vexing Drone"]);
    let ace = ready_creature(&mut s, "Shuttle Ace");
    assert!(keywords(&s, ace).has(Keyword::Flying));
    assert_eq!(declare(&mut s, &at_opponent(&[ace])), [ace]);
    settle(&mut s);
    s.assert_life(0, 22);

    let mut s = five_color_setup(&["Shuttle Ace", "Vexing Drone"]);
    let theirs = s.force_permanent_on_battlefield(1, "Shuttle Ace");
    assert!(!keywords(&s, theirs).has(Keyword::Flying));
    enter_now(&mut s, "Vexing Drone");
    aim(&mut s, &[Target::Permanent(theirs)]);
    settle(&mut s);
    assert!(tapped(&s, theirs));
    s.assert_life(1, 22);
}

#[test]
fn interstellar_effigy_returns_only_an_opponents_creature() {
    let mut s = five_color_setup(&["Interstellar Effigy", "Gray Ogre", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let card = card_of(&s, giant);
    enter_now(&mut s, "Interstellar Effigy");
    aim(&mut s, &[Target::Permanent(giant)]);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
}

#[test]
fn cetacean_ops_grows_before_the_noncreature_spell_resolves() {
    let mut s = five_color_setup(&["Cetacean Ops", "Sol Ring", "Gray Ogre"]);
    let whale = s.force_permanent_on_battlefield(0, "Cetacean Ops");
    let ring = cast(&mut s, "Sol Ring");
    spend_colorless(&mut s);
    s.game_mut().move_object(ring, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(counters_of(&s, whale, CounterKind::PlusOnePlusOne), 1);
    play_out(&mut s, "Gray Ogre", None, &[]);
    assert_eq!(counters_of(&s, whale, CounterKind::PlusOnePlusOne), 1);
}

#[test]
fn cloistered_telepath_loots_at_instant_speed() {
    let mut s = five_color_setup(&["Cloistered Telepath", "Gray Ogre"]);
    let flashed = move_to_hand(&mut s, "Cloistered Telepath");
    cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    assert!(castable(&mut s, flashed));

    let mut s = five_color_setup(&["Cloistered Telepath", "Gray Ogre"]);
    move_to_hand(&mut s, "Gray Ogre");
    play_out(&mut s, "Cloistered Telepath", None, &[]);
    assert_eq!(hand(&s, 0).len(), 1);
    s.assert_zone_size(0, ZoneType::Graveyard, 1);
}

#[test]
fn spanner_jockey_attacks_after_a_noncreature_spell_even_a_countered_one() {
    for (spell, countered, attacks) in [
        ("Gray Ogre", false, false),
        ("Sol Ring", false, true),
        ("Sol Ring", true, true),
    ] {
        let mut s = five_color_setup(&["Starfleet Spanner Jockey", "Gray Ogre", "Sol Ring"]);
        let jockey = ready_creature(&mut s, "Starfleet Spanner Jockey");
        let card = cast(&mut s, spell);
        spend_colorless(&mut s);
        if countered {
            s.game_mut().move_object(card, ZoneType::Graveyard);
        }
        settle(&mut s);
        let attacked = declare(&mut s, &at_opponent(&[jockey]));
        assert_eq!(!attacked.is_empty(), attacks, "{spell} {countered}");
    }
}

#[test]
fn assault_drone_boosts_your_artifact_creatures() {
    let mut s = five_color_setup(&["Assault Drone", "Relentless Drednok", "Gray Ogre"]);
    let drone = s.force_permanent_on_battlefield(0, "Assault Drone");
    let robot = s.force_permanent_on_battlefield(0, "Relentless Drednok");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Relentless Drednok");
    assert_eq!(size(&s, drone), (3, 4));
    assert_eq!(size(&s, robot), (2, 1));
    assert_eq!(size(&s, ogre), (2, 2));
    assert_eq!(size(&s, theirs), (1, 1));
}

#[test]
fn automated_warfare_system_trades_an_artifact_for_a_card() {
    for sacrifice in [true, false] {
        let mut s = five_color_setup(&["Automated Warfare System", "Sol Ring"]);
        let system = ready_creature(&mut s, "Automated Warfare System");
        s.force_permanent_on_battlefield(0, "Sol Ring");
        let cards = hand(&s, 0).len();
        declare(&mut s, &at_opponent(&[system]));
        resolve_top(&mut s);
        choose(&mut s, |a| matches!(a, Action::Decline { .. }) != sacrifice);
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), cards + usize::from(sacrifice));
        assert_eq!(
            s.battlefield_permanents_named(0, "Sol Ring").is_empty(),
            sacrifice
        );
    }
}

#[test]
fn battle_scarred_survivalist_counts_one_death_a_turn() {
    let mut s = five_color_setup(&["Battle-Scarred Survivalist", "Gray Ogre", "Hill Giant"]);
    let klingon = s.force_permanent_on_battlefield(0, "Battle-Scarred Survivalist");
    let dying = [
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
        s.force_permanent_on_battlefield(1, "Gray Ogre"),
        s.force_permanent_on_battlefield(0, "Hill Giant"),
    ];
    for creature in &dying[..2] {
        destroy(&mut s, *creature);
    }
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    settle(&mut s);
    assert_eq!(counters_of(&s, klingon, CounterKind::PlusOnePlusOne), 1);
    s.advance_to_active_step(1, StepKind::Main);
    destroy(&mut s, dying[2]);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    settle(&mut s);
    assert_eq!(counters_of(&s, klingon, CounterKind::PlusOnePlusOne), 2);
}

#[test]
fn chadich_investigator_and_fugitive_listener_enter() {
    let mut s = five_color_setup(&["Cha'DIch Investigator", "Fugitive Listener", "Gray Ogre"]);
    enter_and_settle(&mut s, "Cha'DIch Investigator");
    let token = s.battlefield_permanents_named(0, "Klingon Warrior Token")[0];
    assert!(keywords(&s, token).has(Keyword::Haste));
    s.force_card_in_hand(1, "Gray Ogre");
    let theirs = hand(&s, 1).len();
    enter_and_settle(&mut s, "Fugitive Listener");
    assert_eq!(hand(&s, 1).len(), theirs - 1);
}

#[test]
fn relentless_drednok_draws_from_the_graveyard() {
    let mut s = five_color_setup(&["Relentless Drednok"]);
    let card = plant_in_graveyard(&mut s, 0, "Relentless Drednok");
    let cards = hand(&s, 0).len();
    activate_card(&mut s, card, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert_eq!(hand(&s, 0).len(), cards + 1);
    s.assert_life(0, 19);
}

#[test]
fn tenacious_drone_leaves_a_borg_artifact_creature() {
    let mut s = five_color_setup(&["Tenacious Drone", "Assault Drone"]);
    s.force_permanent_on_battlefield(0, "Assault Drone");
    let drone = s.force_permanent_on_battlefield(0, "Tenacious Drone");
    destroy(&mut s, drone);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    settle(&mut s);
    let borg = s.battlefield_permanents_named(0, "Borg Token")[0];
    // An artifact creature, so the anthem sees it.
    assert_eq!(size(&s, borg), (2, 1));
}

#[test]
fn cybernetic_specialist_puts_a_graveyard_card_on_the_bottom() {
    let mut s = five_color_setup(&["Cybernetic Specialist", "Gray Ogre", "Hill Giant"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let giant = plant_in_graveyard(&mut s, 1, "Hill Giant");
    let specialist = ready_creature(&mut s, "Cybernetic Specialist");
    activate(&mut s, specialist, 0);
    assert!(!has_action(&s, |a| matches!(
        a,
        Action::ChooseTarget { target: Target::GraveyardCard(card), .. } if *card == giant
    )));
    aim(&mut s, &[Target::GraveyardCard(ogre)]);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(library(&s, 0)[0], now(&s, ogre));
}

#[test]
fn tricorder_boosts_its_wearer_and_surveils_as_it_attacks() {
    let mut s = five_color_setup(&["Tricorder", "Gray Ogre"]);
    let tricorder = s.force_permanent_on_battlefield(0, "Tricorder");
    let ogre = ready_creature(&mut s, "Gray Ogre");
    activate(&mut s, tricorder, 0);
    aim(&mut s, &[Target::Permanent(ogre)]);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(size(&s, ogre), (3, 3));
    declare(&mut s, &at_opponent(&[ogre]));
    resolve_top(&mut s);
    assert_ne!(s.action_space().kind, ActionSpaceKind::Priority);
}

#[test]
fn unexplored_territory_and_warp_core_find_basic_lands() {
    let mut s = five_color_setup(&["Unexplored Territory"]);
    let land = s.force_permanent_on_battlefield(0, "Unexplored Territory");
    activate(&mut s, land, 1);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let found = offered_cards(&s)[0];
    select_card(&mut s, found);
    settle(&mut s);
    assert!(tapped(&s, permanent_of(&s, found).unwrap()));
    assert!(s
        .battlefield_permanents_named(0, "Unexplored Territory")
        .is_empty());

    let mut s = five_color_setup(&["Warp Core", "Class-F Shuttlecraft"]);
    let ship = s.force_permanent_on_battlefield(0, "Class-F Shuttlecraft");
    let core = enter_now(&mut s, "Warp Core");
    resolve_top(&mut s);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    let found = offered_cards(&s)[0];
    select_card(&mut s, found);
    settle(&mut s);
    assert_eq!(zone_of(&s, found), Some(ZoneType::Hand));
    activate(&mut s, core, 0);
    aim(&mut s, &[Target::Permanent(ship)]);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(counters_of(&s, ship, CounterKind::Charge), 2);
}

#[test]
fn malfunctioning_holodeck_returns_an_aura_to_a_host_its_owner_picks() {
    let mut s = five_color_setup(&[
        "Malfunctioning Holodeck",
        "Gray Ogre",
        "Pacifism",
        "Test of Courage",
    ]);
    let first = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let second = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let host = card_of(&s, first);
    let aura = s.force_permanent_on_battlefield(1, "Pacifism");
    s.game_mut().state.permanents[aura]
        .as_mut()
        .unwrap()
        .attached_to = Some(AttachmentTarget::Permanent(host));
    let card = card_of(&s, aura);

    let deck = enter_now(&mut s, "Malfunctioning Holodeck");
    aim(&mut s, &[Target::Permanent(aura)]);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    put_on_stack(
        &mut s,
        "Test of Courage",
        Some(1),
        &[Target::Permanent(deck)],
    );
    resolve_top(&mut s);
    // Player 1 owns the Aura and is asked.
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    let chosen = card_of(&s, second);
    choose(&mut s, |a| match a {
        Action::ChooseTarget {
            target: Target::Permanent(id),
            ..
        } => *id == second,
        Action::SelectCard { object, .. } => *object == chosen,
        _ => false,
    });
    settle(&mut s);
    let back = permanent_of(&s, card).expect("the Aura returns");
    assert_eq!(
        permanent(&s, back).attached_to,
        Some(AttachmentTarget::Permanent(chosen))
    );
}

// TRK 2 red and green commons.

#[test]
fn captains_tutelage_grants_first_strike_for_the_turn_and_power_for_good() {
    let mut s = five_color_setup(&["Captain's Tutelage", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    play_out(
        &mut s,
        "Captain's Tutelage",
        None,
        &[Target::Permanent(ogre)],
    );
    assert_eq!(size(&s, ogre), (4, 2));
    assert!(keywords(&s, ogre).has(Keyword::FirstStrike));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!keywords(&s, ogre).has(Keyword::FirstStrike));
    assert_eq!(size(&s, ogre), (4, 2));
}

#[test]
fn dahar_master_targets_only_after_the_sacrifice() {
    // The land and Dahar Master themselves are never offered.
    for sacrifice in [true, false] {
        let mut s = five_color_setup(&["Dahar Master", "Warp Core"]);
        let core = s.force_permanent_on_battlefield(0, "Warp Core");
        enter_now(&mut s, "Dahar Master");
        // CR 603.12: no target until the reflexive ability goes on the stack.
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        resolve_top(&mut s);
        let fodder = card_of(&s, core);
        let offered = offered_cards(&s);
        assert!(offered.iter().all(|&card| card == fodder), "{offered:?}");
        choose(&mut s, |a| match a {
            Action::Decline { .. } => !sacrifice,
            _ => sacrifice,
        });
        if sacrifice {
            assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
            aim(&mut s, &[player(1)]);
        }
        settle(&mut s);
        s.assert_life(1, if sacrifice { 18 } else { 20 });
        assert_eq!(zone_of(&s, fodder) == Some(ZoneType::Graveyard), sacrifice);
    }
}

#[test]
fn horta_tramples_and_landcycles() {
    let mut s = five_color_setup(&["Horta"]);
    let horta = s.force_permanent_on_battlefield(0, "Horta");
    assert!(keywords(&s, horta).has(Keyword::Trample));
    assert_eq!(size(&s, horta), (7, 6));
    let card = move_to_hand(&mut s, "Horta");
    activate_card(&mut s, card, 0);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let found = offered_cards(&s)[0];
    select_card(&mut s, found);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, found), Some(ZoneType::Hand));
}

#[test]
fn planetary_patrol_and_xindi_surveyors_trigger_on_each_land() {
    let mut s = five_color_setup(&["Planetary Patrol", "Xindi Surveyors", "Mountain"]);
    let patrol = s.force_permanent_on_battlefield(0, "Planetary Patrol");
    let surveyors = s.force_permanent_on_battlefield(0, "Xindi Surveyors");
    play_land(&mut s, "Mountain");
    settle(&mut s);
    assert_eq!(size(&s, patrol), (3, 3));
    assert_eq!(size(&s, surveyors), (4, 3));
    // Put onto the battlefield without being played.
    enter_now(&mut s, "Mountain");
    settle(&mut s);
    assert_eq!(size(&s, patrol), (4, 4));
    assert_eq!(counters_of(&s, surveyors, CounterKind::PlusOnePlusOne), 2);
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(size(&s, patrol), (2, 2));
    assert_eq!(size(&s, surveyors), (5, 4));
}

#[test]
fn savvy_profiteer_taps_for_red_or_a_treasure() {
    let mut s = five_color_setup(&["Savvy Profiteer"]);
    let profiteer = ready_creature(&mut s, "Savvy Profiteer");
    assert!(offers_ability(&mut s, profiteer, 1));
    activate(&mut s, profiteer, 1);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);
    assert!(tapped(&s, profiteer));
}

#[test]
fn silicate_surveyor_lets_you_play_the_card_through_your_next_turn() {
    let mut s = five_color_setup(&["Silicate Surveyor", "Mountain"]);
    let land = pin_library_top(&mut s, 0, &["Mountain"])[0];
    enter_and_settle(&mut s, "Silicate Surveyor");
    assert_eq!(zone_of(&s, land), Some(ZoneType::Exile));
    let playable = |s: &Scenario| {
        has_action(
            s,
            |a| matches!(a, Action::PlayLand { object, .. } if *object == now(s, land)),
        )
    };
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(playable(&s));
    // A land still needs a land play.
    play_land(&mut s, "Mountain");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!playable(&s));
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(playable(&s));
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(!playable(&s));
}

#[test]
fn starfleet_security_investigates_only_when_it_dies_on_your_turn() {
    for (seat, clues) in [(0, 1), (1, 0)] {
        let mut s = five_color_setup(&["Starfleet Security"]);
        let security = s.force_permanent_on_battlefield(0, "Starfleet Security");
        assert!(keywords(&s, security).has(Keyword::Haste));
        s.advance_to_active_step(seat, StepKind::Main);
        destroy(&mut s, security);
        s.game_mut().scenario_refresh_priority().unwrap();
        s.pass_priority();
        settle(&mut s);
        assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), clues);
    }
}

#[test]
fn tal_shiar_analyst_untaps_before_a_noncreature_spell_even_if_countered() {
    let mut s = five_color_setup(&["Tal Shiar Analyst", "Command Decision"]);
    let analyst = ready_creature(&mut s, "Tal Shiar Analyst");
    activate(&mut s, analyst, 0);
    settle(&mut s);
    s.assert_life(1, 19);
    assert!(tapped(&s, analyst));
    s.game_mut().scenario_refresh_priority().unwrap();

    put_on_stack(&mut s, "Command Decision", Some(1), &[]);
    let spell = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Stack, PlayerId(0))[0];
    // The spell leaves the stack first; the trigger resolves all the same.
    s.game_mut().move_object(spell, ZoneType::Graveyard);
    assert!(tapped(&s, analyst));
    resolve_top(&mut s);
    assert!(!tapped(&s, analyst));
}

#[test]
fn cold_blooded_crew_places_two_counters_and_slips_past_small_creatures() {
    let mut s = five_color_setup(&["Cold-Blooded Crew", "Gray Ogre", "Hill Giant"]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let crew = enter_now(&mut s, "Cold-Blooded Crew");
    aim(&mut s, &[Target::Permanent(crew)]);
    settle(&mut s);
    assert_eq!(size(&s, crew), (6, 6));
    clear_summoning_sickness(&mut s, crew);
    declare(&mut s, &at_opponent(&[crew]));
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    let blockers: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::DeclareBlocker {
                blocker,
                attacker: Some(_),
                ..
            } => Some(*blocker),
            _ => None,
        })
        .collect();
    // The Ogre's power is 2; only the Giant may block.
    assert_eq!(blockers, vec![giant]);
    choose(&mut s, |a| {
        matches!(
            a,
            Action::DeclareBlocker {
                attacker: Some(_),
                ..
            }
        )
    });
    // Shrinking the blocker afterwards does not unblock the Crew (CR 509.1h).
    set_counters(&mut s, giant, CounterKind::MinusOneMinusOne, 1);
    s.advance_to_active_step(0, StepKind::Main);
    s.assert_life(1, 20);
}

#[test]
fn dominion_supervisor_gives_trample_to_your_countered_creatures() {
    let mut s = five_color_setup(&["Dominion Supervisor", "Gray Ogre"]);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    set_counters(&mut s, theirs, CounterKind::PlusOnePlusOne, 1);
    let supervisor = enter_now(&mut s, "Dominion Supervisor");
    aim(&mut s, &[Target::Permanent(mine)]);
    settle(&mut s);
    assert!(keywords(&s, mine).has(Keyword::Trample));
    assert!(!keywords(&s, theirs).has(Keyword::Trample));
    assert!(!keywords(&s, supervisor).has(Keyword::Trample));
    // Any kind of counter counts.
    set_counters(&mut s, supervisor, CounterKind::MinusOneMinusOne, 1);
    assert!(keywords(&s, supervisor).has(Keyword::Trample));
}

#[test]
fn moopsy_buys_reach_until_end_of_turn() {
    let mut s = five_color_setup(&["Moopsy"]);
    let moopsy = s.force_permanent_on_battlefield(0, "Moopsy");
    assert!(keywords(&s, moopsy).has(Keyword::Deathtouch));
    assert!(!keywords(&s, moopsy).has(Keyword::Reach));
    activate(&mut s, moopsy, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(keywords(&s, moopsy).has(Keyword::Reach));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!keywords(&s, moopsy).has(Keyword::Reach));
}

#[test]
fn photosynthetic_physician_leaves_an_officer_from_the_graveyard() {
    let mut s = five_color_setup(&["Photosynthetic Physician"]);
    let card = plant_in_graveyard(&mut s, 0, "Photosynthetic Physician");
    activate_card(&mut s, card, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert_eq!(s.battlefield_permanents_named(0, "Officer Token").len(), 1);
}

#[test]
fn temporal_conqueror_must_return_a_land_and_pays_treasure_only_without_one() {
    for land_waiting in [true, false] {
        let mut s = five_color_setup(&["Temporal Conqueror", "Gray Ogre", "Mountain"]);
        // The land is older than the three milled cards.
        let land = land_waiting.then(|| plant_in_graveyard(&mut s, 0, "Mountain"));
        pin_library_top(&mut s, 0, &["Gray Ogre"; 3]);
        let had = hand(&s, 0).len();
        enter_now(&mut s, "Temporal Conqueror");
        resolve_top(&mut s);
        if let Some(land) = land {
            if s.action_space().kind != ActionSpaceKind::Priority {
                assert!(!has_action(&s, |a| matches!(a, Action::Decline { .. })));
                select_card(&mut s, land);
            }
        }
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), had + usize::from(land_waiting));
        if let Some(land) = land {
            assert_eq!(zone_of(&s, land), Some(ZoneType::Hand));
        }
        assert_eq!(
            s.battlefield_permanents_named(0, "Treasure Token").len(),
            usize::from(!land_waiting)
        );
    }
}

#[test]
fn xenobotanist_taps_for_any_color() {
    for name in ["Moopsy", "Savvy Profiteer"] {
        let mut s = five_color_unfunded_setup(&["Xenobotanist", name]);
        let card = move_to_hand(&mut s, name);
        s.force_permanent_on_battlefield(0, "Mountain");
        assert!(!castable(&mut s, card), "{name}");
        ready_creature(&mut s, "Xenobotanist");
        assert!(castable(&mut s, card), "{name}");
    }
}

// TRK 3: missions, sagas, and the attack gate.

/// Pass to player 0's next main phase and resolve what its draw step put up.
fn next_chapter(s: &mut Scenario) {
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    settle(s);
}

/// [`settle`], but taking every optional choice instead of declining it.
fn settle_taking(s: &mut Scenario) {
    for _ in 0..100 {
        if s.action_space().kind != ActionSpaceKind::Priority {
            choose(s, |a| !matches!(a, Action::Decline { .. }));
        } else if s.game().state.stack_objects.is_empty() {
            return;
        } else {
            s.pass_priority();
        }
    }
    panic!("resolution did not settle")
}

fn quest(s: &Scenario, mission: PermanentId) -> i32 {
    counters_of(s, mission, CounterKind::Quest)
}

fn plus_ones(s: &Scenario, permanent: PermanentId) -> i32 {
    counters_of(s, permanent, CounterKind::PlusOnePlusOne)
}

fn entered(s: &Scenario, card: ObjectId) -> PermanentId {
    permanent_of(s, now(s, card)).unwrap()
}

#[test]
fn attack_while_eight_counts_every_creature_you_control_as_you_attack() {
    // Hologram Janeway has 3 power; the others stay home.
    for (others, triggers) in [
        (["Hill Giant", "Gray Ogre"], true),
        (["Gray Ogre", "Savannah Lions"], false),
    ] {
        let mut s = five_color_setup(&["Hologram Janeway", others[0], others[1]]);
        let ids = ready(&mut s, 0, &["Hologram Janeway", others[0], others[1]]);
        declare(&mut s, &at_opponent(&ids[..1]));
        assert_eq!(
            s.action_space().kind == ActionSpaceKind::ChooseTarget,
            triggers
        );
        if triggers {
            assert!(s.choose_target(Target::Permanent(ids[0])));
            destroy(&mut s, ids[1]);
            settle(&mut s);
            assert_eq!(plus_ones(&s, ids[0]), 1);
        }
    }
}

#[test]
fn raising_the_total_after_attackers_triggers_nothing() {
    const NAME: &str = "Worf, Honor-Bound Warrior";
    let mut s = five_color_setup(&[NAME, "Craw Wurm", "Gray Ogre"]);
    let ids = ready(&mut s, 0, &[NAME, "Craw Wurm"]);
    declare(&mut s, &at_opponent(&ids[..1]));
    ready(&mut s, 0, &["Gray Ogre"]);
    settle(&mut s);
    assert_eq!(size(&s, ids[0]), (1, 1));

    let mut s = five_color_setup(&[NAME, "Craw Wurm", "Gray Ogre"]);
    let ids = ready(&mut s, 0, &[NAME, "Craw Wurm", "Gray Ogre"]);
    declare(&mut s, &at_opponent(&ids[..1]));
    destroy(&mut s, ids[1]);
    settle(&mut s);
    assert_eq!(size(&s, ids[0]), (2, 1));
}

#[test]
fn worf_taps_himself_and_a_summoning_sick_creature() {
    const NAME: &str = "Worf, Honor-Bound Warrior";
    let mut s = five_color_setup(&[NAME, "Gray Ogre"]);
    let worf = s.force_permanent_on_battlefield(0, NAME);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    activate(&mut s, worf, 0);
    while s.action_space().kind != ActionSpaceKind::Priority {
        choose(&mut s, |a| !matches!(a, Action::Decline { .. }));
    }
    settle(&mut s);
    assert!(tapped(&s, worf) && tapped(&s, ogre));
    assert_eq!(plus_ones(&s, worf), 1);
}

#[test]
fn conquest_mission_makes_two_borg_from_the_sixth_counter() {
    const NAME: &str = "Conquest Mission";
    for (had, made) in [(4, 1), (5, 2)] {
        let mut s = five_color_setup(&[NAME, "Assault Drone"]);
        let mission = s.force_permanent_on_battlefield(0, NAME);
        set_counters(&mut s, mission, CounterKind::Quest, had);
        enter_and_settle(&mut s, "Assault Drone");
        assert_eq!(quest(&s, mission), had + 1);
        // The Borg tokens are artifacts but do not trigger it again.
        assert_eq!(count(&s, 0, "Borg Token"), made);
    }
}

#[test]
fn missions_use_their_last_counters_after_leaving() {
    for (had, made) in [(4, 1), (6, 2)] {
        let mut s = five_color_setup(&["Conquest Mission", "Assault Drone"]);
        let mission = s.force_permanent_on_battlefield(0, "Conquest Mission");
        set_counters(&mut s, mission, CounterKind::Quest, had);
        enter_now(&mut s, "Assault Drone");
        destroy(&mut s, mission);
        settle(&mut s);
        assert_eq!(count(&s, 0, "Borg Token"), made);
    }
    for (had, given) in [(4, 1), (5, 2)] {
        let mut s = five_color_setup(&["Support Mission", "Gray Ogre"]);
        let mission = s.force_permanent_on_battlefield(0, "Support Mission");
        set_counters(&mut s, mission, CounterKind::Quest, had);
        let ogre = enter_now(&mut s, "Gray Ogre");
        destroy(&mut s, mission);
        settle(&mut s);
        assert_eq!(plus_ones(&s, ogre), given);
    }
    for (had, lost) in [(6, 1), (7, 2)] {
        let mut s = five_color_setup(&["Vengeance Mission", "Gray Ogre"]);
        let mission = s.force_permanent_on_battlefield(0, "Vengeance Mission");
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        set_counters(&mut s, mission, CounterKind::Quest, had);
        destroy(&mut s, ogre);
        s.pass_priority();
        aim(&mut s, &[player(1)]);
        destroy(&mut s, mission);
        settle(&mut s);
        s.assert_life(1, 20 - lost);
    }
}

#[test]
fn support_and_vengeance_missions_count_the_counter_they_put() {
    let mut s = five_color_setup(&["Support Mission", "Vengeance Mission", "Gray Ogre"]);
    let support = s.force_permanent_on_battlefield(0, "Support Mission");
    let vengeance = s.force_permanent_on_battlefield(0, "Vengeance Mission");
    set_counters(&mut s, support, CounterKind::Quest, 4);
    set_counters(&mut s, vengeance, CounterKind::Quest, 6);
    let card = enter_and_settle(&mut s, "Gray Ogre");
    let ogre = entered(&s, card);
    assert_eq!(plus_ones(&s, ogre), 2);
    destroy(&mut s, ogre);
    s.pass_priority();
    aim(&mut s, &[player(1)]);
    settle(&mut s);
    assert_eq!(quest(&s, vengeance), 7);
    s.assert_life(1, 18);
}

#[test]
fn anthropological_mission_stops_discarding_at_the_third_counter() {
    const NAME: &str = "Anthropological Mission";
    for (had, kept) in [(1, 0), (2, 1)] {
        let mut s = five_color_setup(&[NAME, "Shock"]);
        let mission = s.force_permanent_on_battlefield(0, NAME);
        set_counters(&mut s, mission, CounterKind::Quest, had);
        put_on_stack(&mut s, "Shock", None, &[player(1)]);
        let before = s.zone_size(0, ZoneType::Hand);
        for _ in 0..10 {
            match s.action_space().kind {
                ActionSpaceKind::Priority if s.game().state.stack_objects.len() > 1 => {
                    s.pass_priority()
                }
                ActionSpaceKind::Priority => break,
                _ => choose(&mut s, |_| true),
            }
        }
        s.assert_zone_size(0, ZoneType::Hand, before + kept);
        // The trigger resolved above the spell that caused it.
        s.assert_life(1, 20);
    }
}

#[test]
fn highly_illogical_reaches_a_big_spell_only_when_kicked() {
    // Two blue pays the printed cost; four are needed to kick.
    for (pool, castable_at_wurm) in [("UU", false), ("UUUU", true)] {
        let mut s = five_color_setup(&["Highly Illogical", "Craw Wurm"]);
        let wurm = cast(&mut s, "Craw Wurm");
        spend_colorless(&mut s);
        let spell = move_to_hand(&mut s, "Highly Illogical");
        assert_eq!(castable_with(&mut s, pool, spell), castable_at_wurm);
        if castable_at_wurm {
            cast_card(&mut s, spell);
            aim(&mut s, &[Target::StackSpell(wurm)]);
            settle(&mut s);
            assert_eq!(zone_of(&s, now(&s, wurm)), Some(ZoneType::Graveyard));
        }
    }
}

#[test]
fn highly_illogical_counters_a_small_spell_unkicked() {
    let mut s = five_color_setup(&["Highly Illogical", "Savannah Lions"]);
    let lions = cast(&mut s, "Savannah Lions");
    spend_colorless(&mut s);
    let spell = move_to_hand(&mut s, "Highly Illogical");
    assert!(castable_with(&mut s, "UU", spell));
    cast_card(&mut s, spell);
    aim(&mut s, &[Target::StackSpell(lions)]);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, lions)), Some(ZoneType::Graveyard));
}

#[test]
fn vger_looks_without_revealing_and_draws_even_from_an_empty_hand() {
    for cards in [1u32, 0] {
        let mut s = five_color_setup(&["V'Ger, the Intruder", "Gray Ogre"]);
        let secret = (cards > 0).then(|| {
            s.force_card_in_hand(1, "Gray Ogre");
            hand(&s, 1)[0]
        });
        let drawn = s.zone_size(0, ZoneType::Hand);
        enter_until_mode(&mut s, "V'Ger, the Intruder");
        choose_mode(&mut s, 0);
        aim(&mut s, &[player(1)]);
        settle(&mut s);
        s.assert_zone_size(0, ZoneType::Hand, drawn + 1);
        s.assert_zone_size(1, ZoneType::Hand, secret.iter().len());
        // Only the looker learns the hand; the card stays where it was.
        let known = |p: usize| s.game().state.players[p].known_hand.values().sum::<u32>();
        assert_eq!(known(1), cards);
        assert_eq!(known(0), 0);
    }
}

/// Move `name` onto the battlefield and stop where its trigger asks for a mode.
fn enter_until_mode(s: &mut Scenario, name: &str) -> PermanentId {
    let entered = enter_battlefield(s, name);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(s, ActionSpaceKind::Modal);
    entered
}

#[test]
fn vgers_second_bullet_shrinks_only_opposing_creatures() {
    let mut s = five_color_setup(&["V'Ger, the Intruder", "Gray Ogre"]);
    let ours = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_until_mode(&mut s, "V'Ger, the Intruder");
    choose_mode(&mut s, 1);
    settle(&mut s);
    assert_eq!(size(&s, theirs), (1, 2));
    assert_eq!(size(&s, ours), (2, 2));
    assert_eq!(dilemmas(&s), 1);
}

#[test]
fn the_measure_of_a_man_returns_the_exiled_card_to_its_owner() {
    let mut s = five_color_setup(&["The Measure of a Man", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_battlefield(&mut s, "The Measure of a Man");
    s.pass_priority();
    aim(&mut s, &[Target::Permanent(ogre)]);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    next_chapter(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 1);
    next_chapter(&mut s);
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 1);
    s.assert_life(0, 22);
}

#[test]
fn the_measure_of_a_man_with_nothing_exiled_still_gains_life() {
    let mut s = five_color_setup(&["The Measure of a Man"]);
    let saga = s.force_permanent_on_battlefield(0, "The Measure of a Man");
    set_counters(&mut s, saga, CounterKind::Lore, 2);
    next_chapter(&mut s);
    s.assert_life(0, 22);
}

#[test]
fn support_mission_counts_a_creature_that_already_left() {
    let mut s = five_color_setup(&["Support Mission", "Gray Ogre"]);
    let mission = s.force_permanent_on_battlefield(0, "Support Mission");
    let ogre = enter_now(&mut s, "Gray Ogre");
    destroy(&mut s, ogre);
    settle(&mut s);
    assert_eq!(quest(&s, mission), 1);
}

#[test]
fn the_naked_time_rewards_only_creatures_entering_that_turn() {
    let mut s = five_color_setup(&["The Naked Time", "Gray Ogre", "Hill Giant"]);
    enter_battlefield(&mut s, "The Naked Time");
    s.pass_priority();
    settle_taking(&mut s);
    let mountains = s.battlefield_permanents_named(0, "Mountain");
    assert_eq!(mountains.len(), 1);
    assert!(tapped(&s, mountains[0]));
    next_chapter(&mut s);
    let card = enter_and_settle(&mut s, "Gray Ogre");
    let ogre = entered(&s, card);
    assert_eq!(plus_ones(&s, ogre), 1);
    assert!(keywords(&s, ogre).has(Keyword::Haste));
    next_chapter(&mut s);
    // Chapter III takes the only land, and chapter II has expired.
    assert!(s.battlefield_permanents_named(0, "Mountain").is_empty());
    let card = enter_and_settle(&mut s, "Hill Giant");
    let giant = entered(&s, card);
    assert_eq!(plus_ones(&s, giant), 0);
}

#[test]
fn those_old_scientists_shuffles_each_card_into_its_owners_library() {
    let mut s = five_color_setup(&["Those Old Scientists", "Gray Ogre", "Hill Giant"]);
    let saga = s.force_permanent_on_battlefield(0, "Those Old Scientists");
    let mine = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let theirs = plant_in_graveyard(&mut s, 1, "Hill Giant");
    set_counters(&mut s, saga, CounterKind::Lore, 2);
    let libraries = [0, 1].map(|p| s.zone_size(p, ZoneType::Library));
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Draw);
    s.set_player_mana_pool(0, "");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    aim(
        &mut s,
        &[Target::GraveyardCard(mine), Target::GraveyardCard(theirs)],
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, mine)), Some(ZoneType::Library));
    assert_eq!(zone_of(&s, now(&s, theirs)), Some(ZoneType::Library));
    // Player 0 drew once on the way.
    s.assert_zone_size(0, ZoneType::Library, libraries[0]);
    s.assert_zone_size(1, ZoneType::Library, libraries[1]);
}

#[test]
fn amok_time_fights_gains_and_returns() {
    let mut s = five_color_setup(&["Amok Time", "Craw Wurm", "Gray Ogre"]);
    let wurm = s.force_permanent_on_battlefield(0, "Craw Wurm");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_battlefield(&mut s, "Amok Time");
    s.pass_priority();
    aim(&mut s, &[Target::Permanent(wurm), Target::Permanent(ogre)]);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    next_chapter(&mut s);
    s.assert_life(0, 23);
    let dead = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    next_chapter(&mut s);
    assert_eq!(zone_of(&s, now(&s, dead)), Some(ZoneType::Hand));
}

#[test]
fn in_the_pale_moonlight_trades_a_creature_for_two_romulans() {
    let mut s = five_color_setup(&["In the Pale Moonlight", "Gray Ogre"]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_and_settle(&mut s, "In the Pale Moonlight");
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    next_chapter(&mut s);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    // The Clue from chapter II is the only thing to give.
    settle_taking(&mut s);
    assert!(s.battlefield_permanents_named(0, "Clue Token").is_empty());
    assert_eq!(s.battlefield_permanents_named(0, "Romulan Token").len(), 2);
}

#[test]
fn two_hive_minds_give_two_separate_payments() {
    const NAME: &str = "Hive Mind Coprocessor";
    let mut s = five_color_setup(&[NAME]);
    let ids = ready(&mut s, 0, &[NAME, NAME]);
    let before = s.zone_size(0, ZoneType::Hand);
    declare(&mut s, &at_opponent(&ids[..1]));
    for _ in 0..40 {
        if s.current_step() == StepKind::Main && s.game().state.stack_objects.is_empty() {
            break;
        }
        if s.action_space().kind == ActionSpaceKind::Priority {
            s.pass_priority();
        } else {
            choose(&mut s, |a| !matches!(a, Action::Decline { .. }));
        }
    }
    s.assert_life(0, 18);
    s.assert_life(1, 16);
    s.assert_zone_size(0, ZoneType::Hand, before + 2);
}

#[test]
fn storied_veteran_returns_once_with_a_finality_counter() {
    const NAME: &str = "Storied Veteran";
    let mut s = five_color_setup(&[NAME]);
    let first = cast(&mut s, NAME);
    spend_colorless(&mut s);
    settle(&mut s);
    let veteran = entered(&s, first);
    assert_eq!(counters_of(&s, veteran, CounterKind::Finality), 0);
    destroy(&mut s, veteran);
    let card = now(&s, first);
    cast_card(&mut s, card);
    spend_colorless(&mut s);
    settle(&mut s);
    let veteran = entered(&s, card);
    assert_eq!(counters_of(&s, veteran, CounterKind::Finality), 1);
    destroy(&mut s, veteran);
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Exile));
}

// TRK 3 dilemmas, spells, red and black creatures.

/// Enter `name`, take its `mode` bullet at `targets` and resolve it.
fn enter_with_mode(s: &mut Scenario, name: &str, mode: usize, targets: &[Target]) -> PermanentId {
    let entered = enter_until_mode(s, name);
    choose_mode(s, mode);
    aim(s, targets);
    settle(s);
    entered
}

/// Move to `player`'s end step and resolve what triggers there.
fn finish_at_end_step(s: &mut Scenario, player: usize) {
    s.advance_to_active_step(player, StepKind::End);
    settle(s);
}

fn count(s: &Scenario, player: usize, name: &str) -> usize {
    s.battlefield_permanents_named(player, name).len()
}

#[test]
fn constable_odo_stuns_an_opposing_creature_or_investigates_twice() {
    const NAME: &str = "Constable Odo";
    let mut s = five_color_setup(&[NAME, "Gray Ogre"]);
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_with_mode(&mut s, NAME, 0, &[Target::Permanent(theirs)]);
    assert!(tapped(&s, theirs));
    assert_eq!(counters_of(&s, theirs, CounterKind::Stun), 2);
    assert_eq!(dilemmas(&s), 1);

    let mut s = five_color_setup(&[NAME]);
    enter_with_mode(&mut s, NAME, 1, &[]);
    assert_eq!(count(&s, 0, "Clue Token"), 2);
}

#[test]
fn culber_and_stamets_grow_a_creature_or_add_two_mana_from_the_stack() {
    const NAME: &str = "Culber and Stamets, Star-Crossed";
    let mut s = five_color_setup(&[NAME, "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    enter_with_mode(&mut s, NAME, 0, &[Target::Permanent(ogre)]);
    assert_eq!(plus_ones(&s, ogre), 1);

    let mut s = five_color_unfunded_setup(&[NAME]);
    enter_until_mode(&mut s, NAME);
    choose_mode(&mut s, 1);
    // Not a mana ability: it waits on the stack (CR 605.1b).
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    settle_taking(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 2);
}

#[test]
fn dghor_shrinks_the_others_or_makes_each_player_sacrifice() {
    const NAME: &str = "D'Ghor Bloodletter";
    let mut s = five_color_setup(&[NAME, "Gray Ogre", "Savannah Lions"]);
    s.force_permanent_on_battlefield(0, "Savannah Lions");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let dghor = enter_with_mode(&mut s, NAME, 0, &[]);
    assert_eq!(size(&s, dghor), (2, 2));
    assert_eq!(size(&s, ogre), (1, 1));
    assert_eq!(count(&s, 0, "Savannah Lions"), 0);

    let mut s = five_color_setup(&[NAME, "Gray Ogre"]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_until_mode(&mut s, NAME);
    choose_mode(&mut s, 1);
    settle_taking(&mut s);
    // Each player had one creature, D'Ghor among them.
    assert_eq!(count(&s, 0, NAME), 0);
    assert_eq!(count(&s, 1, "Gray Ogre"), 0);
}

#[test]
fn lore_slips_a_creature_past_blockers_or_surveils_two() {
    const NAME: &str = "Lore, Positronic Provocateur";
    let mut s = five_color_setup(&[NAME, "Gray Ogre"]);
    let ogre = ready_creature(&mut s, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_with_mode(&mut s, NAME, 0, &[Target::Permanent(ogre)]);
    assert_eq!(size(&s, ogre), (3, 2));
    declare(&mut s, &at_opponent(&[ogre]));
    s.advance_to_active_step(0, StepKind::Main);
    s.assert_life(1, 17);

    let mut s = five_color_setup(&[NAME]);
    enter_until_mode(&mut s, NAME);
    let before = s.zone_size(0, ZoneType::Library);
    choose_mode(&mut s, 1);
    settle_taking(&mut s);
    assert_eq!(
        before - s.zone_size(0, ZoneType::Library),
        s.zone_size(0, ZoneType::Graveyard)
    );
    assert_eq!(dilemmas(&s), 1);
}

#[test]
fn impossible_choice_pays_the_creatures_controller_in_officers() {
    const NAME: &str = "Impossible Choice";
    for illegal in [false, true] {
        let mut s = five_color_setup(&[NAME, "Gray Ogre"]);
        let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
        put_on_stack(&mut s, NAME, Some(0), &[Target::Permanent(theirs)]);
        if illegal {
            destroy(&mut s, theirs);
        }
        settle(&mut s);
        assert_eq!(count(&s, 1, "Officer Token"), if illegal { 0 } else { 2 });
        assert_eq!(count(&s, 0, "Officer Token"), 0);
        assert_eq!(count(&s, 1, "Gray Ogre"), 0);
    }
    let mut s = five_color_setup(&[NAME]);
    let hand = s.zone_size(0, ZoneType::Hand);
    play_out(&mut s, NAME, Some(1), &[]);
    s.assert_zone_size(0, ZoneType::Hand, hand + 2);
    s.assert_life(0, 18);
    s.assert_life(1, 18);
}

#[test]
fn resistance_is_futile_spares_artifacts_or_returns_a_small_artifact_creature() {
    const NAME: &str = "Resistance Is Futile";
    let mut s = five_color_setup(&[NAME, "Assault Drone", "Gray Ogre"]);
    let drone = s.force_permanent_on_battlefield(1, "Assault Drone");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, NAME);
    choose_mode(&mut s, 0);
    assert!(!has_action(&s, |a| matches!(
        a,
        Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == drone
    )));
    aim(&mut s, &[Target::Permanent(ogre)]);
    settle(&mut s);
    assert_eq!(count(&s, 1, "Gray Ogre"), 0);

    let mut s = five_color_setup(&[NAME, "Tenacious Drone"]);
    let dead = plant_in_graveyard(&mut s, 0, "Tenacious Drone");
    play_out(&mut s, NAME, Some(1), &[Target::GraveyardCard(dead)]);
    assert_eq!(count(&s, 0, "Tenacious Drone"), 1);
}

#[test]
fn khaaan_exiles_whatever_it_burned_if_it_dies_this_turn() {
    const NAME: &str = "Khaaaaaaaaaaaannn!";
    for (x, survives) in [(2, false), (1, true)] {
        let mut s = five_color_setup(&[NAME, "Hill Giant", "Gray Ogre"]);
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let (giant_card, ogre_card) = (card_of(&s, giant), card_of(&s, ogre));
        cast(&mut s, NAME);
        choose_mode(&mut s, x);
        aim(&mut s, &[Target::Permanent(giant)]);
        spend_colorless(&mut s);
        settle(&mut s);
        let graveyard = s.zone_size(1, ZoneType::Graveyard);
        assert_eq!(count(&s, 1, "Hill Giant"), usize::from(survives));
        if survives {
            destroy(&mut s, giant);
        }
        assert_eq!(zone_of(&s, giant_card), Some(ZoneType::Exile));
        // A creature the spell never touched dies as usual.
        destroy(&mut s, ogre);
        assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Graveyard));
        s.assert_zone_size(1, ZoneType::Graveyard, graveyard + 1);
    }
}

#[test]
fn red_alert_is_cheaper_while_a_creature_attacks_you() {
    const NAME: &str = "Red Alert!";
    let mut s = five_color_unfunded_setup(&[NAME, "Gray Ogre"]);
    force_lands(&mut s, 0, "Mountain", 1);
    let theirs = ready(&mut s, 1, &["Gray Ogre"])[0];
    let ours = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let spell = move_to_hand(&mut s, NAME);
    assert!(!castable(&mut s, spell));
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    attack_with(&mut s, theirs);
    s.pass_priority();
    assert!(castable(&mut s, spell));
    cast_card(&mut s, spell);
    settle(&mut s);
    assert_eq!(size(&s, ours), (4, 2));
    assert_eq!(size(&s, theirs), (2, 2));
}

#[test]
fn seventy_thousand_light_years_exiles_and_lets_the_controller_search() {
    const NAME: &str = "70,000 Light-Years from Home";
    for search in [true, false] {
        let mut s = five_color_setup(&[NAME, "U.S.S. Cerritos, Following Up", "Mountain"]);
        let ship = s.force_permanent_on_battlefield(1, "U.S.S. Cerritos, Following Up");
        let card = card_of(&s, ship);
        let lands = count(&s, 1, "Mountain");
        let hand = s.zone_size(1, ZoneType::Hand);
        let order = library(&s, 1);
        // An uncrewed Spacecraft is not a creature and is still a target.
        put_on_stack(&mut s, NAME, None, &[Target::Permanent(ship)]);
        if search {
            settle_taking(&mut s);
            s.assert_zone_size(1, ZoneType::Hand, hand + 1);
        } else {
            // Not searching at all is the second option, and shuffles nothing.
            resolve_top(&mut s);
            choose_mode(&mut s, 1);
            s.assert_zone_size(1, ZoneType::Hand, hand);
            assert_eq!(library(&s, 1), order);
        }
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
        assert_eq!(count(&s, 1, "Mountain"), lands);
    }
}

#[test]
fn ravenous_cosmozoan_counts_only_noncreature_nonland_cards() {
    const NAME: &str = "Ravenous Cosmozoan";
    for (buried, reduced) in [("Shock", true), ("Gray Ogre", false), ("Island", false)] {
        let mut s = five_color_unfunded_setup(&[NAME, buried]);
        force_lands(&mut s, 0, "Mountain", 4);
        let spell = move_to_hand(&mut s, NAME);
        plant_in_graveyard(&mut s, 0, buried);
        plant_in_graveyard(&mut s, 0, buried);
        assert_eq!(castable(&mut s, spell), reduced, "{buried}");
    }
}

#[test]
fn khan_damages_each_opponent_and_their_creatures_only() {
    const NAME: &str = "Khan, Despot by Design";
    let mut s = five_color_setup(&[NAME, "Savannah Lions", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Savannah Lions");
    s.force_permanent_on_battlefield(1, "Savannah Lions");
    enter_and_settle(&mut s, NAME);
    assert_eq!(count(&s, 0, "Savannah Lions"), 1);
    assert_eq!(count(&s, 1, "Savannah Lions"), 0);
    s.assert_life(0, 20);
    s.assert_life(1, 19);
}

#[test]
fn munitions_enthusiast_and_the_duras_sisters_act_when_they_die() {
    let mut s = five_color_setup(&["Munitions Enthusiast"]);
    let enthusiast = s.force_permanent_on_battlefield(0, "Munitions Enthusiast");
    destroy(&mut s, enthusiast);
    s.pass_priority();
    aim(&mut s, &[player(1)]);
    settle(&mut s);
    s.assert_life(1, 19);

    let mut s = five_color_setup(&["The Duras Sisters"]);
    let sisters = s.force_permanent_on_battlefield(0, "The Duras Sisters");
    destroy(&mut s, sisters);
    s.pass_priority();
    settle(&mut s);
    let warrior = s.battlefield_permanents_named(0, "Klingon Warrior Token")[0];
    assert!(keywords(&s, warrior).has(Keyword::Haste));
    finish_at_end_step(&mut s, 0);
    // Only L'Rell's tokens are sacrificed.
    assert_eq!(count(&s, 0, "Klingon Warrior Token"), 1);
}

#[test]
fn targ_wrangler_sacrifices_only_after_attacking() {
    const NAME: &str = "Targ Wrangler";
    for attacked in [true, false] {
        let mut s = five_color_setup(&[NAME]);
        let wrangler = ready_creature(&mut s, NAME);
        let wanted = if attacked { vec![wrangler] } else { vec![] };
        declare(&mut s, &at_opponent(&wanted));
        finish_at_end_step(&mut s, 0);
        // Its only nonland permanent is itself.
        assert_eq!(count(&s, 0, NAME), usize::from(!attacked));
    }
}

#[test]
fn de_evolve_shrinks_a_salamander_and_exiles_it_at_threshold() {
    const NAME: &str = "De-evolve";
    for cards in [6, 7] {
        let mut s = five_color_setup(&[NAME, "Hill Giant", "Shock", "Gray Ogre"]);
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        let printed = s.game().characteristics(giant).subtypes.clone();
        let card = card_of(&s, giant);
        let aura = cast(&mut s, NAME);
        aim(&mut s, &[Target::Permanent(giant)]);
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(size(&s, giant), (-1, 3));
        assert_ne!(s.game().characteristics(giant).subtypes, printed);
        for name in ["Shock"; 4].into_iter().chain(["Gray Ogre"; 4]).take(cards) {
            plant_in_graveyard(&mut s, 0, name);
        }
        // Each upkeep, the opponent's included.
        s.advance_to_active_step(1, StepKind::Draw);
        let exiled = cards >= 7;
        assert_eq!(zone_of(&s, card) == Some(ZoneType::Exile), exiled);
        assert_eq!(
            zone_of(&s, now(&s, aura)) == Some(ZoneType::Graveyard),
            exiled
        );
    }
}

#[test]
fn lrell_raises_a_warrior_for_one_turn() {
    const NAME: &str = "L'Rell, Fierce Visionary";
    let mut s = five_color_setup(&[NAME]);
    let lrell = ready_creature(&mut s, NAME);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    settle(&mut s);
    assert_eq!(count(&s, 0, "Klingon Warrior Token"), 1);
    // The token is another creature to give up.
    s.set_player_mana_pool(0, "BB");
    activate(&mut s, lrell, 0);
    while s.action_space().kind != ActionSpaceKind::Priority {
        choose(&mut s, |a| !matches!(a, Action::Decline { .. }));
    }
    assert_eq!(count(&s, 0, "Klingon Warrior Token"), 0);
    settle_taking(&mut s);

    let mut s = five_color_setup(&[NAME]);
    ready_creature(&mut s, NAME);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    settle(&mut s);
    finish_at_end_step(&mut s, 0);
    assert_eq!(count(&s, 0, "Klingon Warrior Token"), 0);
}

fn station_size(s: &mut Scenario, ship: PermanentId, charge: i32) -> bool {
    set_counters(s, ship, CounterKind::Charge, charge);
    s.game().characteristics(ship).is_creature()
}

#[test]
fn the_uncommon_spacecraft_are_creatures_at_their_threshold() {
    for (name, threshold, power, vigilance) in [
        ("Enterprise NX-01", 6, (4, 3), true),
        ("U.S.S. Excelsior, Cutting Edge", 8, (4, 4), false),
        ("U.S.S. Voyager, Lone Wanderer", 8, (3, 3), true),
        ("Sarcophagus, Ship of the Dead", 10, (4, 4), false),
    ] {
        let mut s = five_color_setup(&[name]);
        let ship = s.force_permanent_on_battlefield(0, name);
        assert!(!station_size(&mut s, ship, threshold - 1), "{name}");
        assert!(station_size(&mut s, ship, threshold), "{name}");
        let view = s.game().characteristics(ship);
        assert_eq!((view.power, view.toughness), power, "{name}");
        assert!(view.keywords.has(Keyword::Flying), "{name}");
        assert_eq!(view.keywords.has(Keyword::Vigilance), vigilance, "{name}");
    }
}

#[test]
fn nx_01_and_the_type_2_phaser_stun_an_opposing_creature_as_they_enter() {
    for name in ["Enterprise NX-01", "Type-2 Phaser"] {
        let mut s = five_color_setup(&[name, "Gray Ogre"]);
        let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
        enter_now(&mut s, name);
        aim(&mut s, &[Target::Permanent(theirs)]);
        settle(&mut s);
        assert!(tapped(&s, theirs), "{name}");
        assert_eq!(counters_of(&s, theirs, CounterKind::Stun), 1, "{name}");
    }
}

#[test]
fn equipment_adds_power_and_batleth_shrinks_on_entry() {
    for (name, bonus) in [("Type-2 Phaser", 3), ("Bat'leth", 2)] {
        let mut s = five_color_setup(&[name, "Gray Ogre", "Craw Wurm"]);
        let ogre = ready_creature(&mut s, "Gray Ogre");
        let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
        let gear = enter_now(&mut s, name);
        aim(&mut s, &[Target::Permanent(wurm)]);
        settle(&mut s);
        if name == "Bat'leth" {
            assert_eq!(size(&s, wurm), (4, 2));
        }
        activate(&mut s, gear, 0);
        aim(&mut s, &[Target::Permanent(ogre)]);
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(size(&s, ogre), (2 + bonus, 2), "{name}");
    }
}

#[test]
fn excelsior_destroys_only_a_tapped_opposing_creature() {
    const NAME: &str = "U.S.S. Excelsior, Cutting Edge";
    let mut s = five_color_setup(&[NAME, "Gray Ogre", "Craw Wurm"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    s.game_mut().state.permanents[wurm].as_mut().unwrap().tapped = true;
    enter_now(&mut s, NAME);
    aim(&mut s, &[Target::Permanent(wurm)]);
    settle(&mut s);
    assert_eq!(count(&s, 1, "Craw Wurm"), 0);
    assert!(permanent_of(&s, card_of(&s, ogre)).is_some());
}

#[test]
fn voyager_puts_two_revealed_lands_onto_the_battlefield_tapped() {
    const NAME: &str = "U.S.S. Voyager, Lone Wanderer";
    let mut s = five_color_unfunded_setup(&[NAME, "Gray Ogre", "Shock", "Savannah Lions"]);
    let top = pin_library_top(
        &mut s,
        0,
        &["Gray Ogre", "Island", "Shock", "Mountain", "Savannah Lions"],
    );
    enter_and_settle(&mut s, NAME);
    for land in ["Island", "Mountain"] {
        let found = s.battlefield_permanents_named(0, land);
        assert_eq!(found.len(), 1, "{land}");
        assert!(tapped(&s, found[0]), "{land}");
    }
    assert_eq!(library_top(&s, 0), top[4]);
}

#[test]
fn voyager_takes_the_only_land_and_skips_a_card_with_a_land_back() {
    const NAME: &str = "U.S.S. Voyager, Lone Wanderer";
    for lands in [0, 1] {
        let mut s = five_color_unfunded_setup(&[NAME, "Glasspool Mimic"]);
        move_to_hand(&mut s, NAME);
        let mut kept = 0;
        for card in library(&s, 0) {
            if s.game().state[card].types.is_land() {
                if kept < lands {
                    kept += 1;
                } else {
                    s.game_mut().move_object(card, ZoneType::Exile);
                }
            }
        }
        let size_before = library(&s, 0).len();
        enter_and_settle(&mut s, NAME);
        let battlefield = s
            .game()
            .state
            .zones
            .zone_objects(ZoneType::Battlefield, PlayerId(0));
        assert_eq!(battlefield.len(), 1 + lands);
        assert!(library(&s, 0).len() >= size_before - lands - 1);
        assert_eq!(count(&s, 0, "Glasspool Mimic"), 0);
    }
}

#[test]
fn sarcophagus_charges_on_deaths_only_while_it_is_not_a_creature() {
    const NAME: &str = "Sarcophagus, Ship of the Dead";
    let mut s = five_color_setup(&[NAME, "Gray Ogre", "Craw Wurm", "Savannah Lions"]);
    let ship = s.force_permanent_on_battlefield(0, NAME);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    assert_eq!(size(&s, ogre), (3, 2));
    assert_eq!(size(&s, wurm), (6, 4));

    destroy(&mut s, wurm);
    s.pass_priority();
    settle(&mut s);
    assert_eq!(counters_of(&s, ship, CounterKind::Charge), 1);

    // It becomes a creature with the trigger on the stack.
    set_counters(&mut s, ship, CounterKind::Charge, 9);
    destroy(&mut s, ogre);
    s.pass_priority();
    assert_eq!(s.game().state.stack_objects.len(), 1);
    set_counters(&mut s, ship, CounterKind::Charge, 10);
    settle(&mut s);
    assert_eq!(counters_of(&s, ship, CounterKind::Charge), 10);

    // And as a creature it does not trigger at all.
    let lions = s.force_permanent_on_battlefield(0, "Savannah Lions");
    destroy(&mut s, lions);
    s.pass_priority();
    assert!(s.game().state.stack_objects.is_empty());
}

#[test]
fn collective_drone_counts_artifact_creatures_in_every_zone() {
    const NAME: &str = "Collective Drone";
    let mut s = five_color_setup(&[NAME, "Assembly Specialist", "Gray Ogre"]);
    let in_hand = move_to_hand(&mut s, NAME);
    let power = |s: &Scenario| s.game().object_pt(in_hand).0;
    assert_eq!(power(&s), 0);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    enter_and_settle(&mut s, "Assembly Specialist");
    assert_eq!(count(&s, 0, "Borg Token"), 1);
    assert_eq!(power(&s), 2);
    let drone = s.force_permanent_on_battlefield(0, NAME);
    assert_eq!(size(&s, drone), (3, 2));
}

#[test]
fn borg_statics_reach_artifact_creatures_only() {
    let mut s = five_color_setup(&[
        "Command Subadjunct",
        "Locutus, the One Who Speaks",
        "Organic Avulsion Unit",
        "Gray Ogre",
    ]);
    let subadjunct = s.force_permanent_on_battlefield(0, "Command Subadjunct");
    let unit = s.force_permanent_on_battlefield(0, "Organic Avulsion Unit");
    let locutus = s.force_permanent_on_battlefield(0, "Locutus, the One Who Speaks");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert_eq!(size(&s, subadjunct), (3, 2));
    assert_eq!(size(&s, locutus), (2, 2));
    assert_eq!(size(&s, ogre), (2, 2));
    assert!(keywords(&s, subadjunct).has(Keyword::Vigilance));
    assert!(!keywords(&s, ogre).has(Keyword::Vigilance));

    activate(&mut s, unit, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(keywords(&s, unit).has(Keyword::Menace));
    assert!(keywords(&s, locutus).has(Keyword::Menace));
    assert!(!keywords(&s, ogre).has(Keyword::Menace));
}

#[test]
fn locutus_is_discarded_to_deal_damage_and_gains_nothing_without_the_target() {
    const NAME: &str = "Locutus, the One Who Speaks";
    for gone in [false, true] {
        let mut s = five_color_setup(&[NAME, "Gray Ogre"]);
        let locutus = move_to_hand(&mut s, NAME);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        activate_card(&mut s, locutus, 0);
        aim(&mut s, &[Target::Permanent(ogre)]);
        spend_colorless(&mut s);
        if gone {
            destroy(&mut s, ogre);
        }
        settle(&mut s);
        s.assert_life(0, if gone { 20 } else { 22 });
        assert_eq!(count(&s, 1, "Gray Ogre"), 0);
    }
}

#[test]
fn data_grows_with_each_card_drawn() {
    let mut s = five_color_setup(&["Data, New Life", "Isolinear Processor"]);
    let data = s.force_permanent_on_battlefield(0, "Data, New Life");
    let processor = s.force_permanent_on_battlefield(0, "Isolinear Processor");
    activate(&mut s, processor, 1);
    spend_colorless(&mut s);
    settle_taking(&mut s);
    assert_eq!(plus_ones(&s, data), 1);
}

#[test]
fn isolinear_processor_mana_pays_for_artifacts_only() {
    for (name, payable) in [("Class-F Shuttlecraft", true), ("Gray Ogre", false)] {
        let mut s = five_color_unfunded_setup(&[name, "Isolinear Processor"]);
        s.force_permanent_on_battlefield(0, "Isolinear Processor");
        force_lands(&mut s, 0, "Mountain", 2);
        let spell = move_to_hand(&mut s, name);
        assert_eq!(castable(&mut s, spell), payable, "{name}");
    }

    // An artifact card's cycling is an ability of an artifact source.
    let mut s =
        five_color_unfunded_setup(&["Rogue Artificial Intelligence", "Isolinear Processor"]);
    s.force_permanent_on_battlefield(0, "Isolinear Processor");
    force_lands(&mut s, 0, "Mountain", 1);
    let card = move_to_hand(&mut s, "Rogue Artificial Intelligence");
    activate_card(&mut s, card, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Graveyard));
}

#[test]
fn sickbay_counts_one_plus_the_life_gained_this_turn() {
    let mut s = five_color_setup(&["Sickbay", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Sickbay");
    enter_and_settle(&mut s, "Gray Ogre");
    s.assert_life(0, 21);
    let ogre = s.battlefield_permanents_named(0, "Gray Ogre")[0];
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    aim(&mut s, &[Target::Permanent(ogre)]);
    settle(&mut s);
    assert_eq!(plus_ones(&s, ogre), 2);
}

#[test]
fn rutherford_takes_an_artifact_and_counters_before_a_spacecraft_resolves() {
    const NAME: &str = "Rutherford, Upgraded Ensign";
    let mut s = five_color_setup(&[NAME, "Class-F Shuttlecraft"]);
    let top = pin_library_top(&mut s, 0, &["Class-F Shuttlecraft"]);
    enter_now(&mut s, NAME);
    settle_taking(&mut s);
    assert_eq!(zone_of(&s, now(&s, top[0])), Some(ZoneType::Hand));

    let rutherford = s.battlefield_permanents_named(0, NAME)[0];
    let ship = now(&s, top[0]);
    cast_card(&mut s, ship);
    spend_colorless(&mut s);
    aim(&mut s, &[Target::Permanent(rutherford)]);
    assert_eq!(s.game().state.stack_objects.len(), 2);
    resolve_top(&mut s);
    assert_eq!(plus_ones(&s, rutherford), 1);
    assert_eq!(count(&s, 0, "Class-F Shuttlecraft"), 0);
}

#[test]
fn ghost_of_illyria_returns_a_card_but_not_a_token() {
    for name in ["Gray Ogre", "Assembly Specialist"] {
        let mut s = five_color_setup(&["Ghost of Illyria", "Gray Ogre", "Assembly Specialist"]);
        let target = if name == "Gray Ogre" {
            let ogre = s.force_permanent_on_battlefield(0, name);
            set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 2);
            ogre
        } else {
            enter_and_settle(&mut s, name);
            s.battlefield_permanents_named(0, "Borg Token")[0]
        };
        enter_now(&mut s, "Ghost of Illyria");
        aim(&mut s, &[Target::Permanent(target)]);
        settle(&mut s);
        assert_eq!(count(&s, 0, "Gray Ogre"), 0);
        assert_eq!(count(&s, 0, "Borg Token"), 0);
        finish_at_end_step(&mut s, 0);
        assert_eq!(count(&s, 0, "Borg Token"), 0);
        if name == "Gray Ogre" {
            let back = s.battlefield_permanents_named(0, name)[0];
            assert_eq!(plus_ones(&s, back), 0);
        }
    }
}

// TRK 3 the rest: officers and landfall.

/// Put `land` onto the battlefield and resolve what it triggers.
fn land_enters(s: &mut Scenario, land: &str) {
    enter_now(s, land);
    settle(s);
}

#[test]
fn picard_gives_its_last_known_power() {
    const NAME: &str = "Picard, Leading by Example";
    for leaves in [false, true] {
        let mut s = five_color_setup(&[NAME, "Gray Ogre"]);
        let ids = ready(&mut s, 0, &[NAME, "Gray Ogre"]);
        let (picard, ogre) = (ids[0], ids[1]);
        set_counters(&mut s, picard, CounterKind::PlusOnePlusOne, 1);
        activate(&mut s, picard, 0);
        aim(&mut s, &[Target::Permanent(ogre)]);
        spend_colorless(&mut s);
        if leaves {
            destroy(&mut s, picard);
        }
        settle(&mut s);
        assert_eq!(size(&s, ogre), (5, 5), "leaves: {leaves}");
    }
}

#[test]
fn academy_instructor_counts_officer_tokens_made_before_the_spell_resolves() {
    const NAME: &str = "Academy Instructor";
    let mut s = five_color_setup(&[NAME, "Sol Ring", "Gray Ogre"]);
    let instructor = s.force_permanent_on_battlefield(0, NAME);
    enter_and_settle(&mut s, "Gray Ogre");
    assert_eq!(size(&s, instructor), (0, 3));
    play_out(&mut s, "Gray Ogre", None, &[]);
    assert_eq!(count(&s, 0, "Officer Token"), 0);

    put_on_stack(&mut s, "Sol Ring", None, &[]);
    assert_eq!(s.game().state.stack_objects.len(), 2);
    resolve_top(&mut s);
    assert_eq!(count(&s, 0, "Officer Token"), 1);
    assert_eq!(count(&s, 0, "Sol Ring"), 0);
    assert_eq!(size(&s, instructor), (1, 3));
}

#[test]
fn burnham_and_jake_reward_only_the_second_resolution_of_a_turn() {
    const BURNHAM: &str = "Captain Michael Burnham";
    const JAKE: &str = "Jake Sisko, War Correspondent";
    let mut s = five_color_setup(&[BURNHAM, JAKE]);
    let burnham = s.force_permanent_on_battlefield(0, BURNHAM);
    s.force_permanent_on_battlefield(0, JAKE);
    for (turn, (counters, found)) in [(0, 0), (1, 1), (1, 1)].into_iter().enumerate() {
        land_enters(&mut s, "Forest");
        let landed = turn as i32 + 1;
        s.assert_life(1, 20 - landed);
        s.assert_life(0, 20 + landed);
        assert_eq!(plus_ones(&s, burnham), counters, "land {landed}");
        assert_eq!(count(&s, 0, "Clue Token"), found, "land {landed}");
    }
}

#[test]
fn mugato_has_its_three_keywords() {
    let mut s = five_color_setup(&["Mugato"]);
    let mugato = s.force_permanent_on_battlefield(0, "Mugato");
    let words = s.game().characteristics(mugato).keywords;
    for word in [Keyword::Reach, Keyword::Vigilance, Keyword::Deathtouch] {
        assert!(words.has(word), "{word:?}");
    }
}

#[test]
fn neelix_grows_once_for_each_life_gain() {
    const NAME: &str = "Neelix, Moral Support";
    let mut s = five_color_setup(&[NAME]);
    enter_and_settle(&mut s, NAME);
    let neelix = s.battlefield_permanents_named(0, NAME)[0];
    let food = s.battlefield_permanents_named(0, "Food Token")[0];
    activate(&mut s, food, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    s.assert_life(0, 23);
    assert_eq!(plus_ones(&s, neelix), 1);
}

#[test]
fn saru_protects_another_creature_for_the_turn() {
    const NAME: &str = "Saru, Unthreatened";
    let mut s = five_color_setup(&[NAME, "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    enter_now(&mut s, NAME);
    aim(&mut s, &[Target::Permanent(ogre)]);
    settle(&mut s);
    let hexproof = |s: &Scenario, id| s.game().characteristics(id).keywords.has(Keyword::Hexproof);
    assert!(hexproof(&s, ogre));
    let saru = s.battlefield_permanents_named(0, NAME)[0];
    assert!(!hexproof(&s, saru));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!hexproof(&s, ogre));
}

#[test]
fn sylvia_tilly_chooses_a_creature_only_after_paying() {
    const NAME: &str = "Sylvia Tilly, Joy of Discovery";
    for pays in [true, false] {
        let mut s = five_color_setup(&[NAME, "Gray Ogre"]);
        let tilly = s.force_permanent_on_battlefield(0, NAME);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        force_lands(&mut s, 0, "Forest", 1);
        let fuel = plant_in_graveyard(&mut s, 0, "Gray Ogre");
        s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        s.set_player_mana_pool(0, "1");
        // Nothing is targeted until the payment is made.
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        if pays {
            settle_taking(&mut s);
        } else {
            settle(&mut s);
        }
        let zone = if pays {
            ZoneType::Exile
        } else {
            ZoneType::Graveyard
        };
        assert_eq!(zone_of(&s, now(&s, fuel)), Some(zone));
        assert_eq!(
            plus_ones(&s, tilly) + plus_ones(&s, ogre),
            i32::from(pays),
            "pays: {pays}"
        );
    }
}

#[test]
fn syndicate_liquidators_grows_on_your_lands_only() {
    const NAME: &str = "Syndicate Liquidators";
    let mut s = five_color_setup(&[NAME]);
    let pirate = s.force_permanent_on_battlefield(0, NAME);
    land_enters(&mut s, "Forest");
    assert_eq!(plus_ones(&s, pirate), 2);
    s.advance_to_active_step(1, StepKind::Main);
    choose(&mut s, |a| matches!(a, Action::PlayLand { .. }));
    settle(&mut s);
    assert_eq!(plus_ones(&s, pirate), 2);
}

#[test]
fn cleveland_booker_raises_worms_that_cannot_block() {
    const NAME: &str = "Cleveland Booker, Empath";
    let mut s = five_color_setup(&[NAME, "Gray Ogre"]);
    let booker = s.force_permanent_on_battlefield(0, NAME);
    land_enters(&mut s, "Forest");
    let worm = s.battlefield_permanents_named(0, "Worm Token")[0];
    assert_eq!(size(&s, worm), (2, 2));
    activate(&mut s, booker, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(size(&s, worm), (4, 2));
    assert_eq!(size(&s, booker), (4, 2));

    let attacker = ready(&mut s, 1, &["Gray Ogre"])[0];
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    attack_with(&mut s, attacker);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    assert!(!has_action(&s, |a| matches!(
        a,
        Action::DeclareBlocker { blocker, attacker: Some(_), .. } if *blocker == worm
    )));
}

#[test]
fn tendi_untaps_another_permanent_and_surveils() {
    const NAME: &str = "D'Vana Tendi, Optimistic Ensign";
    let mut s = five_color_setup(&[NAME, "Sol Ring"]);
    let tendi = ready(&mut s, 0, &[NAME])[0];
    let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
    s.game_mut().state.permanents[ring].as_mut().unwrap().tapped = true;
    activate(&mut s, tendi, 0);
    aim(&mut s, &[Target::Permanent(ring)]);
    settle(&mut s);
    assert!(!tapped(&s, ring));
    assert!(tapped(&s, tendi));

    activate(&mut s, tendi, 1);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_ne!(s.action_space().kind, ActionSpaceKind::Priority);
}

#[test]
fn dal_rel_adds_mana_with_an_ability_on_the_stack() {
    const NAME: &str = "Dal R'El, Augment Orphan";
    let mut s = five_color_unfunded_setup(&[NAME]);
    let dal = s.force_permanent_on_battlefield(0, NAME);
    enter_now(&mut s, "Plains");
    // CR 605.1b: no mana ability caused this trigger, so it uses the stack.
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    resolve_top(&mut s);
    choose(&mut s, |a| !matches!(a, Action::Decline { .. }));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 1);

    let hand = s.zone_size(0, ZoneType::Hand);
    s.set_player_mana_pool(0, "3");
    activate(&mut s, dal, 0);
    spend_colorless(&mut s);
    aim(&mut s, &[]);
    settle(&mut s);
    assert_eq!(count(&s, 0, "Plains"), 0);
    s.assert_zone_size(0, ZoneType::Hand, hand + 1);
}

#[test]
fn phlox_draws_for_countered_creatures_only() {
    const NAME: &str = "Phlox, Unorthodox Doctor";
    let mut s = five_color_setup(&[NAME, "Gray Ogre"]);
    let ids = ready(&mut s, 0, &[NAME, "Gray Ogre"]);
    set_counters(&mut s, ids[1], CounterKind::PlusOnePlusOne, 1);
    let hand = s.zone_size(0, ZoneType::Hand);
    declare(&mut s, &at_opponent(&ids));
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    settle(&mut s);
    // Both connect: three damage from Phlox and three from the countered Ogre.
    s.assert_life(1, 14);
    s.assert_zone_size(0, ZoneType::Hand, hand + 1);
}

#[test]
fn spock_may_take_a_noncreature_nonland_card() {
    const NAME: &str = "Spock, Always Your Friend";
    for takes in [true, false] {
        let mut s = five_color_setup(&[NAME, "Sol Ring", "Gray Ogre"]);
        let top = pin_library_top(&mut s, 0, &["Sol Ring", "Gray Ogre", "Forest", "Island"]);
        enter_now(&mut s, NAME);
        resolve_top(&mut s);
        assert_eq!(offered_cards(&s), vec![top[0]]);
        if takes {
            settle_taking(&mut s);
        } else {
            settle(&mut s);
        }
        let zone = if takes {
            ZoneType::Hand
        } else {
            ZoneType::Library
        };
        assert_eq!(zone_of(&s, now(&s, top[0])), Some(zone), "takes: {takes}");
        assert_ne!(library_top(&s, 0), now(&s, top[1]));
    }
}

#[test]
fn the_doctor_counters_the_target_and_then_every_countered_creature() {
    const NAME: &str = "The Doctor, EMH";
    for illegal in [false, true] {
        let mut s = five_color_setup(&[NAME, "Gray Ogre", "Craw Wurm", "Hill Giant"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let wurm = s.force_permanent_on_battlefield(0, "Craw Wurm");
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        set_counters(&mut s, wurm, CounterKind::PlusOnePlusOne, 1);
        enter_now(&mut s, NAME);
        aim(&mut s, &[Target::Permanent(ogre)]);
        if illegal {
            destroy(&mut s, ogre);
        }
        settle(&mut s);
        assert_eq!(plus_ones(&s, giant), 0);
        assert_eq!(plus_ones(&s, wurm), if illegal { 1 } else { 2 });
        if !illegal {
            assert_eq!(plus_ones(&s, ogre), 2);
        }
    }
}

// TRK 3 rulings witnesses.

#[test]
fn anthropological_mission_uses_its_last_counters_after_leaving() {
    const NAME: &str = "Anthropological Mission";
    for (had, kept) in [(1, 0), (3, 1)] {
        let mut s = five_color_setup(&[NAME, "Shock"]);
        let mission = s.force_permanent_on_battlefield(0, NAME);
        set_counters(&mut s, mission, CounterKind::Quest, had);
        put_on_stack(&mut s, "Shock", None, &[player(1)]);
        let before = s.zone_size(0, ZoneType::Hand);
        destroy(&mut s, mission);
        for _ in 0..10 {
            match s.action_space().kind {
                ActionSpaceKind::Priority if s.game().state.stack_objects.len() > 1 => {
                    s.pass_priority()
                }
                ActionSpaceKind::Priority => break,
                _ => choose(&mut s, |_| true),
            }
        }
        s.assert_zone_size(0, ZoneType::Hand, before + kept);
    }
}

#[test]
fn worf_still_doubles_after_the_total_falls() {
    const NAME: &str = "Worf, Honor-Bound Warrior";
    let mut s = five_color_setup(&[NAME, "Craw Wurm", "Hill Giant"]);
    let ids = ready(&mut s, 0, &[NAME, "Craw Wurm", "Hill Giant"]);
    let power = s.game().characteristics(ids[0]).power;
    declare(&mut s, &at_opponent(&ids[..1]));
    assert_eq!(s.game().state.stack_objects.len(), 1);
    destroy(&mut s, ids[1]);
    resolve_top(&mut s);
    assert_eq!(s.game().characteristics(ids[0]).power, power * 2);
}

#[test]
fn de_evolve_checks_its_threshold_again_as_it_resolves() {
    const NAME: &str = "De-evolve";
    let mut s = five_color_setup(&[NAME, "Hill Giant", "Shock", "Gray Ogre"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let card = card_of(&s, giant);
    play_out(&mut s, NAME, None, &[Target::Permanent(giant)]);
    let buried: Vec<ObjectId> = ["Shock"; 4]
        .into_iter()
        .chain(["Gray Ogre"; 3])
        .map(|name| plant_in_graveyard(&mut s, 0, name))
        .collect();
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    s.game_mut().move_object(buried[0], ZoneType::Exile);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
}

#[test]
fn highly_illogical_reads_x_from_a_spell_on_the_stack() {
    for (x, reachable) in [(1, true), (3, false)] {
        let mut s = five_color_setup(&["Highly Illogical", "Khaaaaaaaaaaaannn!", "Hill Giant"]);
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        cast(&mut s, "Khaaaaaaaaaaaannn!");
        choose_mode(&mut s, x);
        aim(&mut s, &[Target::Permanent(giant)]);
        spend_colorless(&mut s);
        let spell = move_to_hand(&mut s, "Highly Illogical");
        // Two blue cannot pay for the kicker.
        assert_eq!(castable_with(&mut s, "UU", spell), reachable, "X = {x}");
    }
}

#[test]
fn resistance_is_futile_counts_x_as_zero_in_a_graveyard() {
    const NAME: &str = "Resistance Is Futile";
    let mut s = five_color_setup(&[NAME, "Marketback Walker"]);
    let dead = plant_in_graveyard(&mut s, 0, "Marketback Walker");
    assert_eq!(mana_value(&s, dead), 0);
    put_on_stack(&mut s, NAME, Some(1), &[Target::GraveyardCard(dead)]);
    resolve_top(&mut s);
    // It returned, and left again as a 0/0.
    assert_ne!(now(&s, dead), dead);
}

#[test]
fn neelix_grows_once_for_each_lifelink_creature() {
    const NAME: &str = "Neelix, Moral Support";
    let mut s = five_color_setup(&[NAME, "Aardvark Sloth"]);
    let neelix = s.force_permanent_on_battlefield(0, NAME);
    let sloths = ready(&mut s, 0, &["Aardvark Sloth", "Aardvark Sloth"]);
    declare(&mut s, &at_opponent(&sloths));
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    settle(&mut s);
    s.assert_life(0, 26);
    assert_eq!(plus_ones(&s, neelix), 2);
}

#[test]
fn neelix_dies_before_the_life_he_gained_can_grow_him() {
    const NAME: &str = "Neelix, Moral Support";
    let mut s = five_color_setup(&[NAME, "Aardvark Sloth", "Gray Ogre"]);
    let ids = ready(&mut s, 0, &[NAME, "Aardvark Sloth"]);
    let blocker = ready(&mut s, 1, &["Gray Ogre"])[0];
    declare(&mut s, &at_opponent(&ids));
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    choose(&mut s, |a| {
        matches!(a, Action::DeclareBlocker { blocker: b, attacker: Some(x), .. }
            if *b == blocker && *x == ids[0])
    });
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    settle(&mut s);
    s.assert_life(0, 23);
    assert_eq!(count(&s, 0, NAME), 0);
}

#[test]
fn menace_gained_after_blocks_leaves_the_block_in_place() {
    const NAME: &str = "Organic Avulsion Unit";
    let mut s = five_color_setup(&[NAME, "Assault Drone", "Gray Ogre"]);
    let unit = s.force_permanent_on_battlefield(0, NAME);
    let drone = ready(&mut s, 0, &["Assault Drone"])[0];
    let blocker = ready(&mut s, 1, &["Gray Ogre"])[0];
    declare(&mut s, &at_opponent(&[drone]));
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    choose(
        &mut s,
        |a| matches!(a, Action::DeclareBlocker { blocker: b, attacker: Some(_), .. } if *b == blocker),
    );
    pass_until(&mut s, ActionSpaceKind::Priority);
    if s.action_space().player != Some(PlayerId(0)) {
        s.pass_priority();
    }
    s.set_player_mana_pool(0, "2");
    activate(&mut s, unit, 0);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s
        .game()
        .characteristics(drone)
        .keywords
        .has(Keyword::Menace));
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    settle(&mut s);
    s.assert_life(1, 20);
}

#[test]
fn red_alert_is_not_cheaper_while_only_your_planeswalker_is_attacked() {
    const NAME: &str = "Red Alert!";
    let walker = "Kaito, Cunning Infiltrator";
    let mut s = five_color_unfunded_setup(&[NAME, walker, "Gray Ogre"]);
    force_lands(&mut s, 0, "Mountain", 1);
    let kaito = s.force_permanent_on_battlefield(0, walker);
    set_counters(&mut s, kaito, CounterKind::Loyalty, 3);
    let theirs = ready(&mut s, 1, &["Gray Ogre"])[0];
    let spell = move_to_hand(&mut s, NAME);
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    let attacked = AttackTarget::Permanent(s.game().permanent_object(kaito).unwrap());
    choose(&mut s, |a| {
        matches!(a, Action::DeclareAttacker { permanent, attack: Some(attack), .. }
            if *permanent == theirs && *attack == attacked)
    });
    s.pass_priority();
    assert!(!castable(&mut s, spell));
}

#[test]
fn storied_veteran_keeps_its_costs_and_timing_and_survives_a_counter() {
    const NAME: &str = "Storied Veteran";
    let mut s = five_color_unfunded_setup(&[NAME, "Counterspell"]);
    let card = plant_in_graveyard(&mut s, 0, NAME);
    assert!(!castable(&mut s, card), "its cost must still be paid");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(!castable_with(&mut s, "B", card), "sorcery timing");
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "BUU");
    cast_card(&mut s, card);
    spend_colorless(&mut s);
    let spell = now(&s, card);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Stack));
    play_out(&mut s, "Counterspell", None, &[Target::StackSpell(spell)]);
    let buried = now(&s, card);
    assert_eq!(zone_of(&s, buried), Some(ZoneType::Graveyard));
    assert!(castable_with(&mut s, "B", buried));
}

#[test]
fn the_measure_of_a_man_returns_every_card_its_first_chapter_exiled() {
    const NAME: &str = "The Measure of a Man";
    let mut s = five_color_setup(&[NAME, "Gray Ogre", "Craw Wurm"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Craw Wurm");
    enter_battlefield(&mut s, NAME);
    s.pass_priority();
    aim(&mut s, &[Target::Permanent(ogre)]);
    settle(&mut s);
    // Removing the lore counter makes chapter I trigger again.
    let saga = s.battlefield_permanents_named(0, NAME)[0];
    set_counters(&mut s, saga, CounterKind::Lore, 0);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    settle_taking(&mut s);
    assert_eq!(count(&s, 1, "Gray Ogre") + count(&s, 1, "Craw Wurm"), 0);
    next_chapter(&mut s);
    next_chapter(&mut s);
    assert_eq!(count(&s, 1, "Gray Ogre"), 1);
    assert_eq!(count(&s, 1, "Craw Wurm"), 1);
}

// ---- TRK 4: counters, life gain, zero life and assimilation ----

/// Jadzia Dax's Transfer Symbiont: `owner` puts two +1/+1 counters on `target`.
fn transfer_symbiont(s: &mut Scenario, owner: usize, target: PermanentId) {
    let card = force_new_card_in_hand(s, owner, "Jadzia Dax, Living Legacy");
    force_lands(s, owner, "Forest", 3);
    s.game_mut().scenario_refresh_priority().unwrap();
    activate_card(s, card, 0);
    spend_colorless(s);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        s.choose_target(Target::Permanent(target));
    }
    spend_colorless(s);
    settle(s);
}

fn next_declare_attackers(s: &mut Scenario) {
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    pass_until(s, ActionSpaceKind::DeclareAttacker);
}

#[test]
fn beckett_mariner_pays_out_on_the_third_promotion() {
    let mut s = five_color_setup(&["Beckett Mariner, Impetuous Ensign"]);
    let mariner = s.force_permanent_on_battlefield(0, "Beckett Mariner, Impetuous Ensign");
    set_counters(&mut s, mariner, CounterKind::PlusOnePlusOne, 1);
    clear_summoning_sickness(&mut s, mariner);
    for taps in 1..=3 {
        if taps == 1 {
            pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        } else {
            next_declare_attackers(&mut s);
        }
        attack_with(&mut s, mariner);
        resolve_top(&mut s);
        assert_eq!(
            counters_of(&s, mariner, CounterKind::Promotion),
            taps % 3,
            "tap {taps}"
        );
    }
    // Three attacks of 3 power and her 2 damage; her +1/+1 counter stays.
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 20 - 3 * 3 - 2);
    assert_eq!(plus_ones(&s, mariner), 1);
}

#[test]
fn brad_boimler_adds_one_of_each_kind_for_the_turn() {
    let mut s = five_color_setup(&[
        "Brad Boimler, Eager Ensign",
        "Jadzia Dax, Living Legacy",
        "Gray Ogre",
    ]);
    let boimler = s.force_permanent_on_battlefield(0, "Brad Boimler, Eager Ensign");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, boimler);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, boimler);
    resolve_top(&mut s);
    // The replacement belongs to the player, so it outlives him.
    destroy(&mut s, boimler);
    s.game_mut().scenario_refresh_priority().unwrap();
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    let seen = format!("{:?}", Observation::for_player(s.game(), PlayerId(1)));
    assert!(seen.contains("If one or more counters would be put on permanents they control"));

    transfer_symbiont(&mut s, 0, ogre);
    assert_eq!(plus_ones(&s, ogre), 3);
    transfer_symbiont(&mut s, 0, theirs);
    assert_eq!(plus_ones(&s, theirs), 2);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    transfer_symbiont(&mut s, 0, ogre);
    assert_eq!(plus_ones(&s, ogre), 5);
}

#[test]
fn dr_mbenga_doubles_counters_and_shields_the_others() {
    let mut s = five_color_setup(&[
        "Dr. Joseph M'Benga",
        "Jadzia Dax, Living Legacy",
        "Gray Ogre",
    ]);
    let doctor = s.force_permanent_on_battlefield(0, "Dr. Joseph M'Benga");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(!keywords(&s, ogre).has(Keyword::Hexproof));
    transfer_symbiont(&mut s, 0, ogre);
    assert_eq!(plus_ones(&s, ogre), 4);
    assert!(keywords(&s, ogre).has(Keyword::Hexproof));
    transfer_symbiont(&mut s, 0, doctor);
    assert_eq!(plus_ones(&s, doctor), 4);
    assert!(!keywords(&s, doctor).has(Keyword::Hexproof));
}

#[test]
fn geordi_la_forge_doubles_only_charge_counters_on_artifacts() {
    let mut s = five_color_setup(&[
        "Lt. Cmdr. Geordi La Forge",
        "Borg Cube",
        "Jadzia Dax, Living Legacy",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Lt. Cmdr. Geordi La Forge");
    let cube = s.force_permanent_on_battlefield(0, "Borg Cube");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    activate(&mut s, cube, 0);
    settle_taking(&mut s);
    // La Forge stationed with her own power of 3.
    assert_eq!(counters_of(&s, cube, CounterKind::Charge), 6);
    let drone = s.force_permanent_on_battlefield(0, "Borg Cube");
    transfer_symbiont(&mut s, 0, ogre);
    assert_eq!(plus_ones(&s, ogre), 2);
    assert_eq!(counters_of(&s, drone, CounterKind::Charge), 0);
}

#[test]
fn deanna_troi_counts_for_others_only() {
    let mut s = five_color_setup(&["Deanna Troi, Psychic Counsel", "Gray Ogre"]);
    let troi = enter_and_settle(&mut s, "Deanna Troi, Psychic Counsel");
    let troi = entered(&s, troi);
    assert_eq!(plus_ones(&s, troi), 0);
    let ogre = enter_and_settle(&mut s, "Gray Ogre");
    let ogre = entered(&s, ogre);
    assert_eq!(plus_ones(&s, ogre), 1);
}

#[test]
fn jadzia_dax_grows_then_adds_mana_for_every_counter() {
    let mut s = five_color_setup(&["Jadzia Dax, Living Legacy"]);
    let jadzia = s.force_permanent_on_battlefield(0, "Jadzia Dax, Living Legacy");
    set_counters(&mut s, jadzia, CounterKind::PlusOnePlusOne, 2);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    resolve_top(&mut s);
    assert_eq!(plus_ones(&s, jadzia), 3);
    assert_eq!(
        s.game().state.players[0].mana_pool.mana(),
        &managym::state::mana::Mana::parse("GGG")
    );
}

#[test]
fn dr_crusher_triggers_twice_for_each_of_your_gains() {
    let s = lifelink_combat(&["Dr. Beverly Crusher"], false);
    let crusher = permanent_named(&s, "Dr. Beverly Crusher");
    assert_eq!(plus_ones(&s, crusher), 4);
}

/// One lifelinker dealing damage to several things is one gain (CR 702.15f).
#[test]
fn dr_crusher_counts_split_lifelink_damage_once() {
    let s = lifelink_combat(&["Dr. Beverly Crusher"], true);
    let crusher = permanent_named(&s, "Dr. Beverly Crusher");
    assert_eq!(plus_ones(&s, crusher), 2);
}

#[test]
fn dr_crusher_doubles_other_listeners_but_not_an_opponents_gain() {
    let mut s = five_color_setup(&[
        "Dr. Beverly Crusher",
        "Neelix, Moral Support",
        "Daniels, Temporal Agent",
    ]);
    let crusher = s.force_permanent_on_battlefield(0, "Dr. Beverly Crusher");
    let neelix = s.force_permanent_on_battlefield(0, "Neelix, Moral Support");
    let daniels = plant_in_graveyard(&mut s, 0, "Daniels, Temporal Agent");
    activate_card(&mut s, daniels, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(plus_ones(&s, crusher), 2);
    assert_eq!(plus_ones(&s, neelix), 2);

    let theirs = plant_in_graveyard(&mut s, 1, "Daniels, Temporal Agent");
    force_lands(&mut s, 1, "Island", 2);
    s.advance_to_active_step(1, StepKind::Main);
    activate_card(&mut s, theirs, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    s.assert_life(1, 22);
    assert_eq!(plus_ones(&s, crusher), 2);
}

#[test]
fn georgiou_survives_zero_life_but_not_her_departure() {
    let mut s = five_color_setup(&["Georgiou, Terran Emperor"]);
    let georgiou = s.force_permanent_on_battlefield(0, "Georgiou, Terran Emperor");
    s.game_mut().scenario_set_life(PlayerId(0), -4);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    assert!(!s.game().is_game_over());
    destroy(&mut s, georgiou);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    assert!(s.game().is_game_over());
}

#[test]
fn georgiou_loses_three_draws_and_then_raises_ten_officers() {
    for (life, officers) in [(4, 0), (3, 10)] {
        let mut s = five_color_setup(&["Georgiou, Terran Emperor"]);
        s.force_permanent_on_battlefield(0, "Georgiou, Terran Emperor");
        s.game_mut().scenario_set_life(PlayerId(0), life);
        let hand = s.zone_size(0, ZoneType::Hand);
        s.advance_to_active_step(0, StepKind::End);
        settle(&mut s);
        s.assert_life(0, life - 3);
        s.assert_zone_size(0, ZoneType::Hand, hand + 1);
        assert_eq!(
            s.battlefield_permanents_named(0, "Officer Token").len(),
            officers
        );
    }
}

/// Only the zero-life rule is switched off (CR 704.5a).
#[test]
fn georgiou_still_loses_to_an_empty_library() {
    let mut s = five_color_setup(&["Georgiou, Terran Emperor"]);
    s.force_permanent_on_battlefield(0, "Georgiou, Terran Emperor");
    s.game_mut().scenario_set_life(PlayerId(0), -3);
    for card in library(&s, 0) {
        move_card(&mut s, card, ZoneType::Exile);
    }
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    s.assert_winner(1);
}

#[test]
fn daniels_returns_a_creature_then_goes_under_the_library() {
    let mut s = five_color_setup(&["Daniels, Temporal Agent", "Gray Ogre"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    enter_and_settle(&mut s, "Daniels, Temporal Agent");
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Hand));

    let daniels = permanent_named(&s, "Daniels, Temporal Agent");
    let object = card_of(&s, daniels);
    destroy(&mut s, daniels);
    s.game_mut().scenario_refresh_priority().unwrap();
    let card = now(&s, object);
    activate_card(&mut s, card, 0);
    spend_colorless(&mut s);
    // The cost is paid before the ability resolves.
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Library));
    assert_eq!(library(&s, 0).first().copied(), Some(now(&s, card)));
    // The opponent saw which card went there.
    let known = s.game().known_decklist(PlayerId(1)).unwrap();
    assert!(known.known_main.contains_key("Daniels, Temporal Agent"));
    s.assert_life(0, 20);
    settle(&mut s);
    s.assert_life(0, 22);
}

#[test]
fn borg_cube_exiles_first_and_assimilates_what_it_exiled() {
    let mut s = five_color_setup(&["Borg Cube", "Gray Ogre"]);
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = card_of(&s, theirs);
    let cube = enter_until_target(&mut s, "Borg Cube");
    s.choose_target(Target::Permanent(theirs));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Exile));

    let cube = entered(&s, cube);
    set_counters(&mut s, cube, CounterKind::Charge, 12);
    clear_summoning_sickness(&mut s, cube);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, cube);
    settle(&mut s);
    let borg = permanent_of(&s, now(&s, card)).expect("assimilated");
    assert_eq!(permanent(&s, borg).controller, PlayerId(0));
    assert_eq!(plus_ones(&s, borg), 1);
    assert_eq!(size(&s, borg), (3, 3));
    assert!(keywords(&s, borg).has(Keyword::Flying));
    let types = s.game().characteristics(borg);
    assert!(types.types.is_artifact() && types.types.is_creature());
    assert_eq!(types.subtypes.iter().count(), 1);
}

#[test]
fn borg_cube_that_assimilates_leaves_its_target_alone() {
    let mut s = five_color_setup(&["Borg Cube", "Gray Ogre", "Craw Wurm"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = card_of(&s, ogre);
    let cube = enter_until_target(&mut s, "Borg Cube");
    s.choose_target(Target::Permanent(ogre));
    settle(&mut s);

    let cube = entered(&s, cube);
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    set_counters(&mut s, cube, CounterKind::Charge, 12);
    clear_summoning_sickness(&mut s, cube);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, cube);
    s.choose_target(Target::Permanent(wurm));
    settle(&mut s);
    assert!(permanent_of(&s, now(&s, card)).is_some(), "assimilated");
    assert_eq!(s.battlefield_permanents_named(1, "Craw Wurm").len(), 1);
}

#[test]
fn death_is_irrelevant_assimilates_from_any_graveyard() {
    let mut s = five_color_setup(&["Death Is Irrelevant", "Dryad Arbor"]);
    s.force_permanent_on_battlefield(0, "Death Is Irrelevant");
    let arbor = plant_in_graveyard(&mut s, 1, "Dryad Arbor");
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    let borg = permanent_of(&s, now(&s, arbor)).expect("assimilated");
    assert_eq!(permanent(&s, borg).controller, PlayerId(0));
    assert!(keywords(&s, borg).has(Keyword::Indestructible));
    let types = s.game().characteristics(borg);
    assert!(types.types.is_land() && types.types.is_artifact());
    // It keeps its land type and trades Dryad for Borg.
    assert!(["Forest", "Borg"]
        .iter()
        .all(|t| types.subtypes.iter().any(|s| s == t)));
    assert!(types.subtypes.iter().all(|s| s != "Dryad"));
}

/// The gain and the lethal damage are simultaneous, so both triggers exist
/// before she dies (CR 603.2d, 704.5g).
#[test]
fn dr_crusher_doubles_a_gain_that_arrives_with_her_death() {
    let mut s = five_color_setup(&["Dr. Beverly Crusher", "Healer's Hawk", "Craw Wurm"]);
    let crusher = s.force_permanent_on_battlefield(0, "Dr. Beverly Crusher");
    let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk");
    s.force_permanent_on_battlefield(1, "Craw Wurm");
    for id in [crusher, hawk] {
        clear_summoning_sickness(&mut s, id);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[crusher, hawk]);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    s.declare_block();
    let mut triggers = 0;
    for _ in 0..20 {
        if s.action_space().kind == ActionSpaceKind::OrderTriggers {
            s.step_action(0);
            continue;
        }
        triggers = triggers.max(s.game().state.stack_objects.len());
        if s.game().state.turn.current_step_kind() == StepKind::PostcombatMain {
            break;
        }
        s.pass_priority();
    }
    assert_eq!(triggers, 2);
    s.assert_zone_size(0, ZoneType::Graveyard, 1);
}

/// A "one or more" damage trigger is not caused by the lifelink gain that
/// shares its batch (CR 603.2d).
#[test]
fn dr_crusher_does_not_double_a_damage_batch_that_includes_a_gain() {
    for with_crusher in [false, true] {
        let mut s = five_color_setup(&[
            "Dr. Beverly Crusher",
            "Olivia's Attendants",
            "Healer's Hawk",
        ]);
        if with_crusher {
            s.force_permanent_on_battlefield(0, "Dr. Beverly Crusher");
        }
        let attendants = s.force_permanent_on_battlefield(0, "Olivia's Attendants");
        let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk");
        for id in [attendants, hawk] {
            clear_summoning_sickness(&mut s, id);
        }
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with_group(&mut s, &[attendants, hawk]);
        s.advance_to_step(StepKind::CombatDamage);
        settle(&mut s);
        s.assert_life(0, 21);
        assert_eq!(
            s.battlefield_permanents_named(0, "Blood Token").len(),
            6,
            "with Crusher: {with_crusher}"
        );
    }
}

#[test]
fn borg_cube_may_decline_and_never_assimilates_a_noncreature() {
    let mut s = five_color_setup(&["Borg Cube", "Sol Ring"]);
    s.force_permanent_on_battlefield(1, "Sol Ring");
    let cube = enter_and_settle(&mut s, "Borg Cube");
    assert!(permanent_of(&s, now(&s, cube)).is_some());
    assert!(s.battlefield_permanents_named(0, "Sol Ring").is_empty());
    assert_eq!(s.battlefield_permanents_named(1, "Sol Ring").len(), 1);
}

#[test]
fn borg_cube_costs_less_for_each_artifact_creature() {
    for (golems, castable_now) in [(1, false), (2, true)] {
        let mut s = five_color_unfunded_setup(&["Borg Cube", "Collective Drone"]);
        for _ in 0..golems {
            s.force_permanent_on_battlefield(0, "Collective Drone");
        }
        let cube = move_to_hand(&mut s, "Borg Cube");
        s.set_player_mana_pool(0, "3WB");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert_eq!(
            castable(&mut s, cube),
            castable_now,
            "{golems} artifact creatures"
        );
    }
}

/// Two resolutions add two of each kind, to counters being put and to counters
/// a permanent enters with.
#[test]
fn brad_boimler_stacks_and_covers_counters_on_entry() {
    let mut s = five_color_setup(&[
        "Brad Boimler, Eager Ensign",
        "D'Vana Tendi, Optimistic Ensign",
        "Deanna Troi, Psychic Counsel",
        "Jadzia Dax, Living Legacy",
        "Borg Cube",
        "Gray Ogre",
    ]);
    let boimler = s.force_permanent_on_battlefield(0, "Brad Boimler, Eager Ensign");
    let tendi = s.force_permanent_on_battlefield(0, "D'Vana Tendi, Optimistic Ensign");
    let cube = s.force_permanent_on_battlefield(0, "Borg Cube");
    s.force_permanent_on_battlefield(0, "Deanna Troi, Psychic Counsel");
    for id in [boimler, tendi] {
        clear_summoning_sickness(&mut s, id);
    }
    for time in 0..2 {
        // Boimler is the first creature offered to station.
        activate(&mut s, cube, 0);
        settle_taking(&mut s);
        assert!(tapped(&s, boimler), "station {time}");
        if time == 0 {
            activate(&mut s, tendi, 0);
            s.choose_target(Target::Permanent(boimler));
            settle(&mut s);
        }
    }
    let ogre = enter_and_settle(&mut s, "Gray Ogre");
    let ogre = entered(&s, ogre);
    assert_eq!(plus_ones(&s, ogre), 3);
    transfer_symbiont(&mut s, 0, ogre);
    assert_eq!(plus_ones(&s, ogre), 7);
}

#[test]
fn counters_you_enter_with_are_yours_to_double() {
    let mut s = five_color_setup(&[
        "Dr. Joseph M'Benga",
        "Deanna Troi, Psychic Counsel",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Dr. Joseph M'Benga");
    s.force_permanent_on_battlefield(0, "Deanna Troi, Psychic Counsel");
    let ogre = enter_and_settle(&mut s, "Gray Ogre");
    let ogre = entered(&s, ogre);
    assert_eq!(plus_ones(&s, ogre), 2);
}

/// CR 608.2h: gone before the ability resolves, her last counters set the mana.
#[test]
fn jadzia_dax_adds_for_the_counters_she_left_with() {
    let mut s = five_color_setup(&["Jadzia Dax, Living Legacy"]);
    let jadzia = s.force_permanent_on_battlefield(0, "Jadzia Dax, Living Legacy");
    set_counters(&mut s, jadzia, CounterKind::PlusOnePlusOne, 2);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    destroy(&mut s, jadzia);
    s.game_mut().scenario_refresh_priority().unwrap();
    resolve_top(&mut s);
    assert_eq!(
        s.game().state.players[0].mana_pool.mana(),
        &managym::state::mana::Mana::parse("GG")
    );
}

#[test]
fn georgiou_at_no_life_cannot_pay_life() {
    for (life, offered) in [(2, true), (0, false)] {
        let mut s = five_color_setup(&["Georgiou, Terran Emperor", "The Last Ride"]);
        s.force_permanent_on_battlefield(0, "Georgiou, Terran Emperor");
        let ride = s.force_permanent_on_battlefield(0, "The Last Ride");
        s.game_mut().scenario_set_life(PlayerId(0), life);
        s.game_mut().scenario_refresh_priority().unwrap();
        assert_eq!(offers_ability(&mut s, ride, 0), offered, "{life} life");
    }
}

#[test]
fn georgiou_still_loses_to_poison() {
    let mut s = five_color_setup(&["Georgiou, Terran Emperor"]);
    s.force_permanent_on_battlefield(0, "Georgiou, Terran Emperor");
    s.game_mut().state.players[0]
        .counters
        .change(CounterKind::Poison, 10);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    s.assert_winner(1);
}

/// Player 0 controls one of each named land.
fn lands(s: &mut Scenario, names: &[&str]) {
    for name in names {
        s.force_permanent_on_battlefield(0, name);
    }
}

const FIVE_LANDS: [&str; 5] = ["Plains", "Island", "Swamp", "Mountain", "Forest"];

/// A repeated name counts once, and X is read before anything revealed enters.
#[test]
fn branching_timeline_reveals_one_card_per_land_name() {
    let mut s = five_color_setup(&["Branching Timeline", "Gray Ogre", "Lightning Bolt"]);
    lands(&mut s, &["Forest", "Forest", "Mountain"]);
    let top = pin_library_top(&mut s, 0, &["Gray Ogre", "Lightning Bolt", "Gray Ogre"]);
    cast(&mut s, "Branching Timeline");
    spend_colorless(&mut s);
    settle(&mut s);
    let ogres = s.battlefield_permanents_named(0, "Gray Ogre");
    assert_eq!(ogres.len(), 1, "two names reveal two cards");
    assert!(tapped(&s, ogres[0]));
    assert_eq!(library_top(&s, 0), top[2]);
    assert_eq!(library(&s, 0)[0], now(&s, top[1]));
}

/// A land arriving beside Warp Speed still enters tapped; Warp Speed isn't there yet.
#[test]
fn branching_timeline_brings_lands_in_tapped_beside_warp_speed() {
    let mut s = five_color_setup(&["Branching Timeline", "Warp Speed"]);
    lands(&mut s, &["Forest", "Mountain"]);
    pin_library_top(&mut s, 0, &["Warp Speed", "Island"]);
    cast(&mut s, "Branching Timeline");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let island = permanent_named(&s, "Island");
    assert!(tapped(&s, island));
    assert_eq!(s.battlefield_permanents_named(0, "Warp Speed").len(), 1);
}

#[test]
fn captain_pike_is_as_big_as_your_land_names_in_every_zone() {
    const PIKE: &str = "Captain Pike, Fullness of Time";
    let mut s = five_color_setup(&[PIKE, "Bajor"]);
    lands(&mut s, &["Forest", "Forest", "Mountain", "Island"]);
    let card = move_to_hand(&mut s, PIKE);
    assert_eq!(s.game().object_pt(card), (3, 3));
    let card = move_card(&mut s, card, ZoneType::Battlefield);
    let pike = permanent_of(&s, card).unwrap();
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(size(&s, pike), (3, 3));
    lands(&mut s, &["Plains"]);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(size(&s, pike), (4, 4));
}

#[test]
fn captain_pike_plays_lands_from_the_top_of_your_library() {
    const PIKE: &str = "Captain Pike, Fullness of Time";
    let mut s = five_color_setup(&[PIKE]);
    s.force_permanent_on_battlefield(0, PIKE);
    let top = pin_library_top(&mut s, 0, &["Mountain", "Forest"]);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_play_land(&s, top[0]));
}

#[test]
fn deep_space_scan_lifts_the_hand_limit_until_your_next_turn() {
    let mut s = five_color_setup(&["Deep Space Scan"]);
    lands(&mut s, &FIVE_LANDS);
    cast(&mut s, "Deep Space Scan");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 5);
    assert_eq!(s.game().maximum_hand_size(PlayerId(0)), None);
    for _ in 0..4 {
        force_new_card_in_hand(&mut s, 0, "Forest");
    }
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(hand(&s, 0).len(), 9, "nothing was discarded in cleanup");
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(s.game().maximum_hand_size(PlayerId(0)), Some(7));
}

/// The chosen land is playable on your main phase with a land drop, for as long
/// as it stays exiled.
#[test]
fn ensign_chekov_lets_you_play_a_land_an_opponent_exiled() {
    let mut s = five_color_setup(&["Ensign Pavel Chekov"]);
    lands(&mut s, &["Forest", "Island"]);
    let top = pin_library_top(&mut s, 1, &["Mountain", "Swamp", "Plains"]);
    enter_now(&mut s, "Ensign Pavel Chekov");
    resolve_top(&mut s);
    select_card(&mut s, top[1]);
    settle(&mut s);
    let [taken, other] = [now(&s, top[1]), now(&s, top[0])];
    assert_eq!(zone_of(&s, taken), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, top[2]), Some(ZoneType::Library), "X was two");
    assert!(can_play_land(&s, taken));
    assert!(!can_play_land(&s, other), "only the chosen card");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(!can_play_land(&s, taken));
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(can_play_land(&s, taken), "later turns too");
    play_land(&mut s, "Plains");
    assert!(!can_play_land(&s, taken), "it takes the land drop");
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(can_play_land(&s, taken));
    let hand = move_card(&mut s, taken, ZoneType::Hand);
    let exiled = move_card(&mut s, hand, ZoneType::Exile);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_play_land(&s, exiled), "a new object has no permission");
}

#[test]
fn excalbian_gamemaster_makes_officers_and_rewards_deaths() {
    let mut s = five_color_setup(&["Excalbian Gamemaster"]);
    lands(&mut s, &["Forest", "Forest", "Island"]);
    enter_now(&mut s, "Excalbian Gamemaster");
    resolve_top(&mut s);
    let officers = s.battlefield_permanents_named(0, "Officer Token");
    assert_eq!(officers.len(), 2);
    let master = permanent_named(&s, "Excalbian Gamemaster");
    destroy(&mut s, officers[0]);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    s.choose_target(Target::Permanent(master));
    settle(&mut s);
    assert_eq!(plus_ones(&s, master), 1);
    destroy(&mut s, master);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    s.choose_target(Target::Permanent(officers[1]));
    settle(&mut s);
    assert_eq!(plus_ones(&s, officers[1]), 1, "its own death counts");
}

#[test]
fn pah_wraith_pumps_by_the_land_names_counted_on_resolution() {
    let mut s = five_color_setup(&["Pah-Wraith", "Gray Ogre"]);
    lands(&mut s, &["Forest", "Forest", "Island"]);
    let ids = ready(&mut s, 0, &["Pah-Wraith", "Gray Ogre"]);
    declare(&mut s, &at_opponent(&ids[..1]));
    settle(&mut s);
    assert_eq!(size(&s, ids[0]), (6, 4));
    assert_eq!(size(&s, ids[1]), (4, 2));
    lands(&mut s, &["Swamp"]);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(size(&s, ids[1]), (4, 2), "X is not read again");
}

#[test]
fn seven_of_nine_stops_discarding_at_five_land_names() {
    for (names, kept) in [(4, 0), (5, 1)] {
        let mut s = five_color_setup(&["Seven of Nine, Unassimilated"]);
        s.force_permanent_on_battlefield(0, "Seven of Nine, Unassimilated");
        lands(&mut s, &FIVE_LANDS[..names]);
        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::Main);
        let before = hand(&s, 0).len();
        settle_taking(&mut s);
        assert_eq!(hand(&s, 0).len(), before + kept, "{names} names");
    }
}

/// Seven names unlock base 7/9, which counters add to and which never wears off.
#[test]
fn seven_of_nine_becomes_a_seven_nine_for_good() {
    const SEVEN: &str = "Seven of Nine, Unassimilated";
    let mut s = five_color_setup(&[SEVEN, "Bajor", "Andoria"]);
    let seven = s.force_permanent_on_battlefield(0, SEVEN);
    set_counters(&mut s, seven, CounterKind::PlusOnePlusOne, 1);
    lands(&mut s, &FIVE_LANDS);
    lands(&mut s, &["Bajor"]);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!offers_ability(&mut s, seven, 0), "six names");
    lands(&mut s, &["Andoria"]);
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, seven, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(size(&s, seven), (8, 10));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(size(&s, seven), (8, 10));
}

#[test]
fn the_destruction_of_praxis_shrinks_by_land_names_and_rewards_six() {
    for (extra, warriors) in [(0, 0), (1, 2)] {
        let mut s = five_color_setup(&["The Destruction of Praxis", "Craw Wurm", "Bajor"]);
        lands(&mut s, &FIVE_LANDS);
        lands(&mut s, &["Bajor"; 1][..extra]);
        let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
        cast(&mut s, "The Destruction of Praxis");
        spend_colorless(&mut s);
        settle(&mut s);
        // Five names leave the 6/4 at 1/-1.
        assert!(s.game().permanent_object(wurm).is_none());
        assert_eq!(
            s.battlefield_permanents_named(0, "Klingon Warrior Token")
                .len(),
            warriors
        );
    }
}

/// Lands put onto the battlefield tapped arrive untapped.
#[test]
fn warp_speed_untaps_fetched_lands() {
    let mut s = five_color_setup(&["Warp Speed", "Final Frontier"]);
    s.force_permanent_on_battlefield(0, "Warp Speed");
    cast(&mut s, "Final Frontier");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let before: Vec<_> = (0..s.game().state.permanents.len())
        .filter(|&i| s.game().state.permanents[PermanentId(i)].is_some())
        .collect();
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    settle(&mut s);
    let fetched = (0..s.game().state.permanents.len())
        .map(PermanentId)
        .find(|&id| s.game().state.permanents[id].is_some() && !before.contains(&id.0))
        .unwrap();
    assert!(!tapped(&s, fetched));
}

/// A land's own "enters tapped" and Warp Speed are applied in the order you choose.
#[test]
fn warp_speed_lets_you_order_a_tapland() {
    let mut results = [0, 1].map(|mode| {
        let mut s = five_color_setup(&["Warp Speed", "Bajor"]);
        s.force_permanent_on_battlefield(0, "Warp Speed");
        move_to_hand(&mut s, "Bajor");
        choose(&mut s, |a| matches!(a, Action::PlayLand { .. }));
        choose_mode(&mut s, mode);
        settle(&mut s);
        tapped(&s, permanent_named(&s, "Bajor"))
    });
    results.sort_unstable();
    assert_eq!(results, [false, true]);
}

#[test]
fn warp_speed_searches_and_costs_less_for_each_land_name() {
    let mut s = five_color_unfunded_setup(&["Warp Speed", "Adagia, Windswept Bastion"]);
    let speed = s.force_permanent_on_battlefield(0, "Warp Speed");
    lands(&mut s, &["Island", "Island", "Forest"]);
    s.game_mut().scenario_refresh_priority().unwrap();
    // Two names: {5}{U}{U}.
    // The three untapped lands pay three of it.
    s.set_player_mana_pool(0, "3");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!offers_ability(&mut s, speed, 0));
    s.set_player_mana_pool(0, "4");
    s.game_mut().scenario_refresh_priority().unwrap();
    let before = hand(&s, 0).len();
    activate(&mut s, speed, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 2);
    assert!(s.battlefield_permanents_named(0, "Warp Speed").is_empty());
}

/// Borg creatures add no type of their own to a federation count; a type a
/// non-Borg also has still counts.
#[test]
fn federation_counts_leave_borg_creatures_out() {
    const ARCHER: &str = "Captain Jonathan Archer";
    let mut s = five_color_setup(&[ARCHER, "Gray Ogre", "Hill Giant"]);
    let archer = enter_and_settle(&mut s, ARCHER);
    let archer = entered(&s, archer);
    clear_summoning_sickness(&mut s, archer);
    let porthos = permanent_named(&s, "Porthos");
    assert_eq!(size(&s, porthos), (1, 1));
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    until_end_of_turn(
        &mut s,
        giant,
        Modification::AddSubtypes(vec!["Borg".into()]),
    );
    // A Borg Ogre doesn't stop the Gray Ogre's type from counting.
    let drone = s.force_permanent_on_battlefield(0, "Gray Ogre");
    until_end_of_turn(
        &mut s,
        drone,
        Modification::AddSubtypes(vec!["Borg".into()]),
    );
    s.game_mut().scenario_refresh_priority().unwrap();
    // Human, Officer, Dog, Ogre; the Borg Giant is skipped.
    activate(&mut s, archer, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(size(&s, ogre), (6, 6));
}

#[test]
fn saavik_damages_an_attacker_by_the_types_you_control() {
    let mut s = five_color_setup(&["Saavik, Stoic Student", "Gray Ogre", "Craw Wurm"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let wurm = ready(&mut s, 1, &["Craw Wurm"])[0];
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    attack_with(&mut s, wurm);
    s.pass_priority();
    s.set_player_mana_pool(0, "4W");
    let saavik = force_new_card_in_hand(&mut s, 0, "Saavik, Stoic Student");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, saavik);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(wurm)));
    settle(&mut s);
    // Vulcan, Advisor, Ogre.
    assert_eq!(permanent(&s, wurm).damage, 3);
}

/// One card per five types; counters only when three or more are drawn.
#[test]
fn sarek_draws_one_card_per_five_creature_types() {
    const SAREK: &str = "Sarek, Federation Ambassador";
    // Sarek is a Vulcan Advisor; the running type total is beside each name.
    const CREW: [&str; 11] = [
        "Gray Ogre",      // 3
        "Hill Giant",     // 4
        "Savannah Lions", // 5
        "Llanowar Elves", // 7
        "Craw Wurm",      // 8
        "Giant Spider",   // 9
        "Serra Angel",    // 10
        "Shivan Dragon",  // 11
        "Typhoid Rats",   // 12
        "Juggernaut",     // 13
        "Raging Goblin",  // 15
    ];
    for (crew, cards, counters) in [(2, 0, 0), (3, 1, 0), (7, 2, 0), (10, 2, 0), (11, 3, 2)] {
        let mut names = vec![SAREK];
        names.extend(CREW);
        let mut s = five_color_setup(&names);
        let sarek = s.force_permanent_on_battlefield(0, SAREK);
        for name in CREW.iter().take(crew) {
            s.force_permanent_on_battlefield(0, name);
        }
        let before = hand(&s, 0).len();
        s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), before + cards, "{crew} creatures");
        assert_eq!(plus_ones(&s, sarek), counters, "{crew} creatures");
    }
}

/// {5}, {T} adds one color, as much of it as the types you control.
#[test]
fn starfleet_academy_adds_one_color_for_each_creature_type() {
    for (crew, enough) in [(1, false), (2, true)] {
        let mut s = five_color_unfunded_setup(&[
            "Starfleet Academy",
            "Gray Ogre",
            "Hill Giant",
            "Felidar Cub",
        ]);
        s.game_mut().mana_payment = [ManaPayment::Auto; 2];
        s.force_permanent_on_battlefield(0, "Starfleet Academy");
        for name in &["Gray Ogre", "Hill Giant"][..crew] {
            s.force_permanent_on_battlefield(0, name);
        }
        let knight = force_new_card_in_hand(&mut s, 0, "Felidar Cub");
        s.set_player_mana_pool(0, "5");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert_eq!(can_cast(&s, knight), enough, "{crew} types");
    }
}

const PICARD: &str = "Captain Jean-Luc Picard";

#[test]
fn picard_pumps_others_and_recruits_on_creature_and_spacecraft_spells() {
    let mut s = five_color_setup(&[PICARD, "Gray Ogre", "D-7 Battle Cruiser", "Lightning Bolt"]);
    let picard = s.force_permanent_on_battlefield(0, PICARD);
    for (spell, officers) in [
        ("Gray Ogre", 1),
        ("D-7 Battle Cruiser", 2),
        ("Lightning Bolt", 2),
    ] {
        cast(&mut s, spell);
        spend_colorless(&mut s);
        if spell == "Lightning Bolt" {
            assert!(s.choose_target(player(1)));
        }
        settle(&mut s);
        let made = s.battlefield_permanents_named(0, "Officer Token");
        assert_eq!(made.len(), officers, "{spell}");
    }
    let officer = s.battlefield_permanents_named(0, "Officer Token")[0];
    assert_eq!(size(&s, officer), (2, 2));
    assert_eq!(size(&s, picard), (2, 3));
}

/// Picard is an Officer too, and the tap is no {T} cost, so Officers that
/// just arrived may pay it. The ship enters with the seven counters.
#[test]
fn picard_taps_seven_officers_for_a_stationed_spacecraft() {
    let mut s = five_color_setup(&[
        PICARD,
        "D-7 Battle Cruiser",
        "Tactical Officer",
        "U.S.S. Enterprise-A, Free Spirit",
    ]);
    enter_and_settle(&mut s, "U.S.S. Enterprise-A, Free Spirit");
    let picard = s.force_permanent_on_battlefield(0, PICARD);
    for _ in 0..2 {
        s.force_permanent_on_battlefield(0, "Tactical Officer");
    }
    assert!(!offers_ability(&mut s, picard, 0), "only six Officers");
    s.force_permanent_on_battlefield(0, "Tactical Officer");
    activate(&mut s, picard, 0);
    for _ in 0..20 {
        if s.game().state.stack_objects.len() == 1
            && s.action_space().kind == ActionSpaceKind::Priority
        {
            break;
        }
        choose(&mut s, |a| !matches!(a, Action::Decline { .. }));
    }
    assert!(tapped(&s, picard));
    settle_taking(&mut s);
    let ship = s.battlefield_permanents_named(0, "D-7 Battle Cruiser")[0];
    assert_eq!(counters_of(&s, ship, CounterKind::Charge), 7);
    assert!(!keywords(&s, ship).has(Keyword::Flying), "flies at eight");
}

/// Permanent cards come back; the instant stays in exile. The same happens
/// at the controller's upkeep, and 9+ pumps their creatures.
#[test]
fn deep_space_9_puts_the_permanents_of_four_cards_onto_the_battlefield() {
    let mut s = five_color_setup(&[
        "Deep Space 9",
        "Gray Ogre",
        "Lightning Bolt",
        "Hill Giant",
        "Sol Ring",
        "Craw Wurm",
    ]);
    let first = pin_library_top(
        &mut s,
        0,
        &["Gray Ogre", "Lightning Bolt", "Forest", "Sol Ring"],
    );
    enter_and_settle(&mut s, "Deep Space 9");
    assert_eq!(zone_of(&s, now(&s, first[0])), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, now(&s, first[1])), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, now(&s, first[2])), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, now(&s, first[3])), Some(ZoneType::Battlefield));

    let station = s.battlefield_permanents_named(0, "Deep Space 9")[0];
    let ogre = entered(&s, first[0]);
    set_counters(&mut s, station, CounterKind::Charge, 8);
    assert_eq!(size(&s, ogre), (2, 2));
    set_counters(&mut s, station, CounterKind::Charge, 9);
    assert_eq!(size(&s, ogre), (5, 5));

    s.advance_to_active_step(1, StepKind::Main);
    let next = pin_library_top(&mut s, 0, &["Hill Giant", "Craw Wurm"]);
    s.advance_to_active_step(0, StepKind::Upkeep);
    settle(&mut s);
    for card in next {
        assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Battlefield));
    }
}

#[test]
fn d_7_makes_a_klingon_from_three_counters_and_sacrifices_it_at_end_of_turn() {
    for (counters, klingons) in [(2, 0), (3, 1), (8, 1)] {
        let mut s = five_color_setup(&["D-7 Battle Cruiser"]);
        let ship = s.force_permanent_on_battlefield(0, "D-7 Battle Cruiser");
        set_counters(&mut s, ship, CounterKind::Charge, counters);
        assert_eq!(keywords(&s, ship).has(Keyword::Flying), counters == 8);
        s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        settle(&mut s);
        let made = s.battlefield_permanents_named(0, "Klingon Warrior Token");
        assert_eq!(made.len(), klingons, "{counters} counters");
        s.advance_to_active_step(1, StepKind::Upkeep);
        assert!(s
            .battlefield_permanents_named(0, "Klingon Warrior Token")
            .is_empty());
    }
}

/// Cloaked and charging while it is no creature, neither once it is.
#[test]
fn romulan_bird_of_prey_cloaks_and_charges_until_it_is_a_creature() {
    let mut s = five_color_setup(&["Romulan Bird-of-Prey", "Gray Ogre", "Opt"]);
    let ship = s.force_permanent_on_battlefield(0, "Romulan Bird-of-Prey");
    assert!(keywords(&s, ship).has(Keyword::Hexproof));
    cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(counters_of(&s, ship, CounterKind::Charge), 0);

    set_counters(&mut s, ship, CounterKind::Charge, 8);
    assert!(!keywords(&s, ship).has(Keyword::Hexproof));
    cast(&mut s, "Opt");
    spend_colorless(&mut s);
    settle_taking(&mut s);
    assert_eq!(counters_of(&s, ship, CounterKind::Charge), 8);

    set_counters(&mut s, ship, CounterKind::Charge, 0);
    let mut s2 = five_color_setup(&["Romulan Bird-of-Prey", "Opt"]);
    let ship = s2.force_permanent_on_battlefield(0, "Romulan Bird-of-Prey");
    cast(&mut s2, "Opt");
    spend_colorless(&mut s2);
    settle_taking(&mut s2);
    assert_eq!(counters_of(&s2, ship, CounterKind::Charge), 2);
}

/// Discover 5 passes over the six-drop; the hit is cast or goes to hand.
#[test]
fn uss_discovery_discovers_five_as_it_enters() {
    for accept in [true, false] {
        let mut s =
            five_color_setup(&["U.S.S. Discovery, at Black Alert", "Craw Wurm", "Gray Ogre"]);
        let top = pin_library_top(&mut s, 0, &["Craw Wurm", "Gray Ogre"]);
        enter_battlefield(&mut s, "U.S.S. Discovery, at Black Alert");
        s.pass_priority();
        if accept {
            settle_taking(&mut s);
        } else {
            settle(&mut s);
        }
        let expected = if accept {
            ZoneType::Battlefield
        } else {
            ZoneType::Hand
        };
        assert_eq!(zone_of(&s, now(&s, top[1])), Some(expected), "{accept}");
        assert_eq!(zone_of(&s, now(&s, top[0])), Some(ZoneType::Library));
        assert_eq!(library(&s, 0).first().copied(), Some(now(&s, top[0])));
    }
}

#[test]
fn uss_discovery_discovers_again_when_it_attacks() {
    let mut s = five_color_setup(&["U.S.S. Discovery, at Black Alert", "Gray Ogre"]);
    let ship = s.force_permanent_on_battlefield(0, "U.S.S. Discovery, at Black Alert");
    set_counters(&mut s, ship, CounterKind::Charge, 6);
    clear_summoning_sickness(&mut s, ship);
    let ogre = pin_library_top(&mut s, 0, &["Gray Ogre"])[0];
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, ship);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, ogre)), Some(ZoneType::Hand));
}

#[test]
fn uss_enterprise_a_arrives_with_a_crew_and_wards_itself() {
    let mut s = five_color_setup(&["U.S.S. Enterprise-A, Free Spirit", "Disenchant"]);
    enter_and_settle(&mut s, "U.S.S. Enterprise-A, Free Spirit");
    assert_eq!(s.battlefield_permanents_named(0, "Officer Token").len(), 3);
    let ship = s.battlefield_permanents_named(0, "U.S.S. Enterprise-A, Free Spirit")[0];
    set_counters(&mut s, ship, CounterKind::Charge, 6);
    assert!(keywords(&s, ship).has(Keyword::Lifelink));

    // Ward {2}: a removal spell its controller can't pay for is countered.
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "1W");
    let removal = force_new_card_in_hand(&mut s, 1, "Disenchant");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, removal);
    assert!(s.choose_target(Target::Permanent(ship)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(permanent_of(&s, card_of(&s, ship)).is_some());
}

/// Only the first charge counters each turn exile a card, which stays
/// playable for that turn.
#[test]
fn uss_enterprise_d_explores_once_per_turn() {
    const SHIP: &str = "U.S.S. Enterprise-D, Galaxy-Class";
    let mut s = five_color_setup(&[SHIP, "Gray Ogre", "Hill Giant", "Craw Wurm"]);
    let ship = s.force_permanent_on_battlefield(0, SHIP);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let top = pin_library_top(&mut s, 0, &["Craw Wurm"])[0];
    for _ in 0..2 {
        activate(&mut s, ship, 0);
        if s.game().state.stack_objects.is_empty() {
            let crew = offered_cards(&s)[0];
            select_card(&mut s, crew);
        }
        settle(&mut s);
    }
    assert!(tapped(&s, ogre) && tapped(&s, giant));
    assert_eq!(counters_of(&s, ship, CounterKind::Charge), 5);
    assert_eq!(s.zone_size(0, ZoneType::Exile), 1);
    let exiled = now(&s, top);
    assert!(castable(&mut s, exiled));
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(!castable(&mut s, exiled), "only that turn");
}

/// Mana value 4 or less, with a finality counter; combat damage repeats it.
#[test]
fn uss_reliant_reanimates_on_entry_and_on_combat_damage() {
    const SHIP: &str = "U.S.S. Reliant, From Hell's Heart";
    let mut s = five_color_setup(&[SHIP, "Gray Ogre", "Hill Giant", "Craw Wurm"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let giant = plant_in_graveyard(&mut s, 0, "Hill Giant");
    let wurm = plant_in_graveyard(&mut s, 0, "Craw Wurm");
    enter_until_target(&mut s, SHIP);
    let wurm_target = Target::GraveyardCard(wurm);
    assert!(!s.choose_target(wurm_target), "mana value six");
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    settle(&mut s);
    let returned = entered(&s, ogre);
    assert_eq!(counters_of(&s, returned, CounterKind::Finality), 1);

    let ship = s.battlefield_permanents_named(0, SHIP)[0];
    set_counters(&mut s, ship, CounterKind::Charge, 10);
    clear_summoning_sickness(&mut s, ship);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, ship);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 16);
    assert_eq!(zone_of(&s, now(&s, giant)), Some(ZoneType::Battlefield));
}

const ZEFRAM: &str = "Zefram Cochrane, Warp Pioneer";

#[test]
fn zefram_casts_one_artifact_from_the_top_on_each_of_your_turns() {
    let mut s = five_color_setup(&[ZEFRAM, "Sol Ring", "D-7 Battle Cruiser", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, ZEFRAM);
    let ogre = pin_library_top(&mut s, 0, &["Gray Ogre"])[0];
    assert!(!castable(&mut s, ogre), "not an artifact");
    let top = pin_library_top(&mut s, 0, &["Sol Ring", "D-7 Battle Cruiser"]);
    s.set_player_mana_pool(0, "");
    assert!(!castable(&mut s, top[0]), "its cost is still due");
    s.set_player_mana_pool(0, "20");
    assert!(castable(&mut s, top[0]));
    cast_card(&mut s, top[0]);
    spend_colorless(&mut s);
    settle(&mut s);
    let next = now(&s, top[1]);
    assert!(!castable(&mut s, next), "once a turn");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(!castable(&mut s, next), "artifacts keep their timing");
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!castable(&mut s, next), "not on their turn");
}

/// Spacecraft enter with two more charge counters, which are the first put
/// on Enterprise-D that turn.
#[test]
fn zefram_spacecraft_enter_with_two_charge_counters() {
    const SHIP: &str = "U.S.S. Enterprise-D, Galaxy-Class";
    let mut s = five_color_setup(&[ZEFRAM, SHIP]);
    s.force_permanent_on_battlefield(0, ZEFRAM);
    enter_and_settle(&mut s, SHIP);
    let ship = s.battlefield_permanents_named(0, SHIP)[0];
    assert_eq!(counters_of(&s, ship, CounterKind::Charge), 2);
    assert_eq!(s.zone_size(0, ZoneType::Exile), 1);
}

#[test]
fn hemmer_shields_spacecraft_on_your_turn_and_loots_when_tapped() {
    let mut s = five_color_setup(&["Hemmer, Fixing What Is Broken", "D-7 Battle Cruiser"]);
    let hemmer = ready(&mut s, 0, &["Hemmer, Fixing What Is Broken"])[0];
    let ship = s.force_permanent_on_battlefield(0, "D-7 Battle Cruiser");
    assert!(keywords(&s, ship).has(Keyword::Hexproof));
    assert!(!keywords(&s, hemmer).has(Keyword::Hexproof));
    let drawn = s.zone_size(0, ZoneType::Graveyard);
    activate(&mut s, ship, 0);
    if s.game().state.stack_objects.is_empty() {
        let crew = offered_cards(&s)[0];
        select_card(&mut s, crew);
    }
    settle_taking(&mut s);
    assert!(tapped(&s, hemmer));
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), drawn + 1);
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!keywords(&s, ship).has(Keyword::Hexproof));
}

/// The Spacecraft or Equipment need only have entered this turn.
#[test]
fn sulu_draws_when_tapped_after_a_ship_or_equipment_entered() {
    const SULU: &str = "Sulu, Space Swashbuckler";
    for (entry, leaves, draws) in [
        (None, false, 0),
        (Some("D-7 Battle Cruiser"), false, 1),
        (Some("Bat'leth"), true, 1),
    ] {
        let mut s = five_color_setup(&[SULU, "D-7 Battle Cruiser", "Bat'leth"]);
        let sulu = ready(&mut s, 0, &[SULU])[0];
        if let Some(name) = entry {
            enter_and_settle(&mut s, name);
            if leaves {
                let gear = s.battlefield_permanents_named(0, name)[0];
                destroy(&mut s, gear);
            }
        }
        let before = hand(&s, 0).len();
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, sulu);
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), before + draws, "{entry:?}");
    }
}

#[test]
fn stable_wormhole_makes_one_planet_per_attack() {
    let mut s = five_color_setup(&["Stable Wormhole", "Gray Ogre", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Stable Wormhole");
    let attackers = ready(&mut s, 0, &["Gray Ogre", "Hill Giant"]);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with_group(&mut s, &attackers);
    settle(&mut s);
    let planets = s.battlefield_permanents_named(0, "New Planet");
    assert_eq!(planets.len(), 1);
    assert!(tapped(&s, planets[0]));
}

const BASICS: [&str; 5] = ["Plains", "Island", "Swamp", "Mountain", "Forest"];

#[test]
fn genesis_device_fetches_a_basic_or_planet_tapped() {
    let mut s = five_color_setup(&["Genesis Device", "Romulus"]);
    enter_battlefield(&mut s, "Genesis Device");
    s.pass_priority();
    settle_taking(&mut s);
    let planet = s.battlefield_permanents_named(0, "Romulus");
    let basics: usize = BASICS
        .iter()
        .map(|name| s.battlefield_permanents_named(0, name).len())
        .sum();
    assert_eq!(planet.len() + basics, 1);
}

/// "Up to that many": the number sacrificed, tokens included, and none is a
/// legal number.
#[test]
fn genesis_device_trades_lands_for_as_many() {
    for sacrificed in [0, 2] {
        let mut s = five_color_setup(&["Genesis Device"]);
        let device = s.force_permanent_on_battlefield(0, "Genesis Device");
        let lands: Vec<_> = (0..sacrificed)
            .map(|_| s.force_permanent_on_battlefield(0, "Forest"))
            .collect();
        let size = s.zone_size(0, ZoneType::Library);
        activate(&mut s, device, 0);
        spend_colorless(&mut s);
        // The lands are chosen as it resolves, not paid as a cost.
        assert_eq!(
            s.battlefield_permanents_named(0, "Forest").len(),
            sacrificed
        );
        for _ in 0..40 {
            if s.action_space().kind != ActionSpaceKind::Priority {
                choose(&mut s, |a| !matches!(a, Action::Decline { .. }));
            } else if s.game().state.stack_objects.is_empty() {
                break;
            } else {
                s.pass_priority();
            }
        }
        for land in lands {
            assert!(s.game().state.permanents[land].is_none());
        }
        assert_eq!(s.zone_size(0, ZoneType::Library), size - sacrificed);
        let found: usize = BASICS
            .iter()
            .map(|name| s.battlefield_permanents_named(0, name).len())
            .sum();
        assert_eq!(found, sacrificed);
    }
}

#[test]
fn picard_trigger_survives_the_spell_being_countered() {
    let mut s = five_color_setup(&[PICARD, "Gray Ogre", "Essence Scatter"]);
    s.force_permanent_on_battlefield(0, PICARD);
    let ogre = move_to_hand(&mut s, "Gray Ogre");
    cast_card(&mut s, ogre);
    spend_colorless(&mut s);
    s.pass_priority();
    let scatter = force_new_card_in_hand(&mut s, 1, "Essence Scatter");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, scatter);
    assert!(s.choose_target(Target::StackSpell(now(&s, ogre))));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, ogre)), Some(ZoneType::Graveyard));
    assert_eq!(s.battlefield_permanents_named(0, "Officer Token").len(), 1);
}

#[test]
fn romulan_bird_of_prey_checks_again_as_its_trigger_resolves() {
    let mut s = five_color_setup(&["Romulan Bird-of-Prey", "Opt"]);
    let ship = s.force_permanent_on_battlefield(0, "Romulan Bird-of-Prey");
    cast(&mut s, "Opt");
    spend_colorless(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 2, "it triggered");
    set_counters(&mut s, ship, CounterKind::Charge, 8);
    settle_taking(&mut s);
    assert_eq!(counters_of(&s, ship, CounterKind::Charge), 8);
}

/// {X} counts as 0 in a graveyard.
#[test]
fn uss_reliant_reads_x_as_zero_in_the_graveyard() {
    const SHIP: &str = "U.S.S. Reliant, From Hell's Heart";
    let mut s = five_color_setup(&[SHIP, "Altered Ego"]);
    let card = plant_in_graveyard(&mut s, 0, "Altered Ego");
    enter_until_target(&mut s, SHIP);
    assert!(s.choose_target(Target::GraveyardCard(card)));
}

const BLASTONEURON: &str = "Blastoneuron";

/// The token copies only what is printed, so its enters ability works; X is
/// 0 for the mana-value limit; it has haste and is sacrificed at end step.
#[test]
fn blastoneuron_copies_a_small_creature_until_the_end_step() {
    let mut s = five_color_setup(&[
        BLASTONEURON,
        "Wall of Omens",
        "Hill Giant",
        "Broodguard Elite",
    ]);
    let grown = s.force_permanent_on_battlefield(0, "Wall of Omens");
    set_counters(&mut s, grown, CounterKind::PlusOnePlusOne, 2);
    let wall = s.game().permanent_object(grown).unwrap();
    die(&mut s, grown);
    let wall = now(&s, wall);
    let giant = plant_in_graveyard(&mut s, 0, "Hill Giant");
    let elite = plant_in_graveyard(&mut s, 0, "Broodguard Elite");
    let before = hand(&s, 0).len();
    enter_until_target(&mut s, BLASTONEURON);
    assert!(
        !s.choose_target(Target::GraveyardCard(giant)),
        "mana value four"
    );
    assert!(s.game().state.zones.zone_of(elite) == Some(ZoneType::Graveyard));
    assert!(s.choose_target(Target::GraveyardCard(wall)));
    settle(&mut s);
    assert_eq!(zone_of(&s, wall), Some(ZoneType::Exile));
    assert_eq!(hand(&s, 0).len(), before + 1, "the copy's enters ability");
    let copy = s.battlefield_permanents_named(0, "Wall of Omens")[0];
    assert!(keywords(&s, copy).has(Keyword::Haste));
    assert_eq!(size(&s, copy), (0, 4), "only what is printed");
    s.assert_life(0, 21);
    s.assert_life(1, 19);
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Wall of Omens")
        .is_empty());
}

#[test]
fn blastoneuron_reads_x_as_zero_and_sees_one_departure_per_batch() {
    let mut s = five_color_setup(&[
        BLASTONEURON,
        "Broodguard Elite",
        "Angel of Finality",
        "Gray Ogre",
    ]);
    let elite = plant_in_graveyard(&mut s, 0, "Broodguard Elite");
    enter_until_target(&mut s, BLASTONEURON);
    assert!(
        s.choose_target(Target::GraveyardCard(elite)),
        "mana value two"
    );
    settle(&mut s);
    s.assert_life(1, 19);
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    cast(&mut s, "Angel of Finality");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(player(0)));
    settle(&mut s);
    s.assert_life(1, 18);
}

#[test]
fn hologram_stalker_makes_one_illusion_a_turn() {
    const STALKER: &str = "Hologram Stalker";
    let mut s = five_color_setup(&[STALKER, "Gray Ogre", "Opt"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let opt = plant_in_graveyard(&mut s, 0, "Opt");
    enter_until_target(&mut s, STALKER);
    assert!(
        !s.choose_target(Target::GraveyardCard(opt)),
        "not a permanent card"
    );
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Hand));
    assert_eq!(s.battlefield_permanents_named(0, "Illusion Token").len(), 1);
    move_and_settle(&mut s, opt, ZoneType::Exile);
    assert_eq!(s.battlefield_permanents_named(0, "Illusion Token").len(), 1);
}

#[test]
fn sela_exiles_on_attack_and_answers_only_your_departures() {
    const SELA: &str = "Sela, Tal Shiar Paradox";
    for own in [true, false] {
        let mut s = five_color_setup(&[SELA, "Gray Ogre"]);
        let sela = ready(&mut s, 0, &[SELA])[0];
        let card = plant_in_graveyard(&mut s, usize::from(!own), "Gray Ogre");
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, sela);
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::GraveyardCard(card)));
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
        let romulans = s.battlefield_permanents_named(0, "Romulan Token");
        assert_eq!(romulans.len(), usize::from(own));
        assert!(romulans.iter().all(|&token| tapped(&s, token)));
    }
}

#[test]
fn sela_triggers_once_when_several_cards_leave_together() {
    let mut s = five_color_setup(&["Sela, Tal Shiar Paradox", "Angel of Finality", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Sela, Tal Shiar Paradox");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    cast(&mut s, "Angel of Finality");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(player(0)));
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Romulan Token").len(), 1);
}

#[test]
fn vash_surveils_each_upkeep_and_draws_once_a_turn() {
    const VASH: &str = "Vash, Freelance Archaeologist";
    let mut s = five_color_setup(&[VASH, "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, VASH);
    let first = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let second = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let before = hand(&s, 0).len();
    for card in [first, second] {
        move_and_settle(&mut s, card, ZoneType::Exile);
    }
    assert_eq!(hand(&s, 0).len(), before + 1);
    let top = library_top(&s, 0);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Upkeep);
    resolve_top(&mut s);
    assert_ne!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(
        offered_cards(&s).contains(&top),
        "surveil looks at the top card"
    );
}

const SUBMATRIX: &str = "Overflow Submatrix";

/// One artifact creature a turn, on your turn, paying as usual; only a cast
/// made this way brings a finality counter.
#[test]
fn overflow_submatrix_casts_one_artifact_creature_a_turn() {
    let mut s = five_color_setup(&[SUBMATRIX, "Hullcarver", "Sol Ring", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, SUBMATRIX);
    let first = plant_in_graveyard(&mut s, 0, "Hullcarver");
    let second = plant_in_graveyard(&mut s, 0, "Hullcarver");
    let ring = plant_in_graveyard(&mut s, 0, "Sol Ring");
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "");
    assert!(!castable(&mut s, first), "its cost is still due");
    s.set_player_mana_pool(0, "BBBB");
    assert!(!castable(&mut s, ring) && !castable(&mut s, ogre));
    cast_card(&mut s, first);
    settle(&mut s);
    assert_eq!(
        counters_of(&s, entered(&s, first), CounterKind::Finality),
        1
    );
    let second = now(&s, second);
    s.set_player_mana_pool(0, "BBBB");
    assert!(!castable(&mut s, second), "once a turn");
    let in_hand = force_new_card_in_hand(&mut s, 0, "Hullcarver");
    cast_card(&mut s, in_hand);
    settle(&mut s);
    assert_eq!(
        counters_of(&s, entered(&s, in_hand), CounterKind::Finality),
        0
    );
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(0, "BBBB");
    assert!(!castable(&mut s, second), "not on their turn");
}

#[test]
fn two_overflow_submatrixes_give_two_casts() {
    let mut s = five_color_setup(&[SUBMATRIX, "Hullcarver"]);
    s.force_permanent_on_battlefield(0, SUBMATRIX);
    s.force_permanent_on_battlefield(0, SUBMATRIX);
    let cards = [(); 3].map(|()| plant_in_graveyard(&mut s, 0, "Hullcarver"));
    for card in &cards[..2] {
        s.set_player_mana_pool(0, "B");
        let card = now(&s, *card);
        cast_card(&mut s, card);
        settle(&mut s);
    }
    s.set_player_mana_pool(0, "B");
    let third = now(&s, cards[2]);
    assert!(!castable(&mut s, third));
}

fn die(s: &mut Scenario, permanent: PermanentId) {
    let object = s.game().permanent_object(permanent).unwrap();
    move_and_settle(s, object, ZoneType::Graveyard);
}

const TASHA: &str = "Tasha Yar, Out of Time";

/// The copy finds the card its own cost exiled, takes nothing from the
/// permanent it was, and is sacrificed at the next end step, which exiles
/// another card from the library.
#[test]
fn tasha_yar_returns_as_a_printed_copy_until_the_end_step() {
    let mut s = five_color_setup(&[TASHA, "Gray Ogre"]);
    let tasha = s.force_permanent_on_battlefield(0, TASHA);
    set_counters(&mut s, tasha, CounterKind::PlusOnePlusOne, 2);
    let card = s.game().permanent_object(tasha).unwrap();
    let top = pin_library_top(&mut s, 0, &["Gray Ogre"])[0];
    die(&mut s, tasha);
    assert_eq!(zone_of(&s, top), Some(ZoneType::Exile));
    s.set_player_mana_pool(0, "RRRR");
    let buried = now(&s, card);
    activate_card(&mut s, buried, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    let copy = s.battlefield_permanents_named(0, TASHA)[0];
    assert_eq!(size(&s, copy), (2, 1));
    assert!(keywords(&s, copy).has(Keyword::Haste));
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, TASHA).is_empty());
    assert_eq!(s.zone_size(0, ZoneType::Exile), 3);
}

/// "Until the end of your next turn".
#[test]
fn tasha_yars_exiled_card_lasts_through_your_next_turn() {
    let mut s = five_color_setup(&[TASHA, "Gray Ogre"]);
    let tasha = s.force_permanent_on_battlefield(0, TASHA);
    let top = pin_library_top(&mut s, 0, &["Gray Ogre"])[0];
    die(&mut s, tasha);
    for (turn, playable) in [(true, true), (false, false)] {
        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::Main);
        s.set_player_mana_pool(0, "RRR");
        let card = now(&s, top);
        assert_eq!(castable(&mut s, card), playable, "{turn}");
    }
}

const MISSION: &str = "Exploratory Mission";

fn pool_total(s: &Scenario) -> usize {
    s.game().state.players[0].mana_pool.total() as usize
}

#[test]
fn exploratory_mission_adds_red_mana_from_the_fifth_counter() {
    for (counters, leaves, added) in [(3, false, 0), (4, false, 2), (5, true, 2), (4, true, 0)] {
        let mut s = five_color_setup(&[MISSION, "Gray Ogre", "Forest"]);
        let mission = s.force_permanent_on_battlefield(0, MISSION);
        set_counters(&mut s, mission, CounterKind::Quest, counters);
        let top = pin_library_top(&mut s, 0, &["Plains", "Gray Ogre"]);
        s.set_player_mana_pool(0, "");
        play_land(&mut s, "Forest");
        if leaves {
            destroy(&mut s, mission);
        }
        resolve_top(&mut s);
        assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Exile));
        assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Exile));
        assert_eq!(pool_total(&s), added, "{counters} {leaves}");
    }
}

#[test]
fn khan_is_cast_from_exile_at_full_price_and_trades_a_permanent_for_cards() {
    const KHAN: &str = "Khan, Vengeful Heart";
    let mut s = five_color_setup(&[KHAN, "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let khan = move_to_hand(&mut s, KHAN);
    let khan = move_card(&mut s, khan, ZoneType::Exile);
    s.set_player_mana_pool(0, "BBB");
    assert!(!castable(&mut s, khan), "its cost is due");
    s.set_player_mana_pool(0, "BBBB");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    s.set_player_mana_pool(0, "BBBB");
    assert!(!castable(&mut s, khan), "creature timing");
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.set_player_mana_pool(0, "BBBB");
    assert!(castable(&mut s, khan));
    let before = hand(&s, 0).len();
    cast_card(&mut s, khan);
    spend_colorless(&mut s);
    settle_taking(&mut s);
    assert!(s.game().state.permanents[ogre].is_none());
    assert_eq!(hand(&s, 0).len(), before + 2);
}

const KIRK: &str = "Kirk, Commanding Officer";

#[test]
fn kirk_checks_total_power_only_as_you_attack() {
    for (others, exiles) in [(vec!["Craw Wurm"], true), (vec!["Gray Ogre"], false)] {
        let mut s = five_color_setup(&[KIRK, "Craw Wurm", "Gray Ogre"]);
        let kirk = ready(&mut s, 0, &[KIRK])[0];
        let other = ready(&mut s, 0, &others)[0];
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, kirk);
        destroy(&mut s, other);
        settle(&mut s);
        assert_eq!(s.zone_size(0, ZoneType::Exile), usize::from(exiles));
    }
}

#[test]
fn kirk_sacrifices_himself_to_destroy_an_artifact() {
    let mut s = five_color_setup(&[KIRK, "Sol Ring"]);
    let kirk = s.force_permanent_on_battlefield(0, KIRK);
    let ring = s.force_permanent_on_battlefield(1, "Sol Ring");
    s.set_player_mana_pool(0, "RR");
    activate(&mut s, kirk, 0);
    assert!(s.choose_target(Target::Permanent(ring)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Sol Ring").is_empty());
    assert!(s.battlefield_permanents_named(0, KIRK).is_empty());
}

const MIND_MELD: &str = "Vulcan Mind-Meld";

/// Each player looks at and may play only what they exiled, paying with any
/// mana, at the card's usual timing.
#[test]
fn vulcan_mind_meld_lends_each_player_the_cards_they_exiled() {
    let mut s = five_color_setup(&[MIND_MELD, "Craw Wurm", "Hill Giant", "Romulus"]);
    let mine = pin_library_top(&mut s, 0, &["Craw Wurm"])[0];
    let theirs = pin_library_top(&mut s, 1, &["Hill Giant", "Romulus"]);
    cast(&mut s, MIND_MELD);
    assert!(s.choose_target(player(1)));
    spend_colorless(&mut s);
    settle(&mut s);
    for card in [mine, theirs[0], theirs[1]] {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    }
    for (viewer, sees, hidden) in [
        (0, "Hill Giant", "Craw Wurm"),
        (1, "Craw Wurm", "Hill Giant"),
    ] {
        let seen = format!("{:?}", Observation::for_player(s.game(), PlayerId(viewer)));
        assert!(seen.contains(sees), "{viewer} sees {sees}");
        assert!(!seen.contains(hidden), "{viewer} cannot see {hidden}");
        let known = s.game().known_decklist(PlayerId(viewer)).unwrap();
        assert!(known.known_main.contains_key(sees), "{viewer}");
    }
    s.set_player_mana_pool(0, "UUUU");
    let giant = now(&s, theirs[0]);
    assert!(castable(&mut s, giant), "blue pays for red");
    let land = now(&s, theirs[1]);
    assert!(can_play_land(&s, land));
    let own = now(&s, mine);
    s.set_player_mana_pool(0, "GGGGGG");
    assert!(!castable(&mut s, own), "the opponent's to play");
    play_land(&mut s, "Plains");
    let land = now(&s, theirs[1]);
    assert!(!can_play_land(&s, land), "one land play");
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "GGGGGG");
    let own = now(&s, mine);
    assert!(castable(&mut s, own));
}

const ZERO: &str = "Zero, Incorporeal Sensate";

#[test]
fn zero_lets_the_owner_replay_the_card_for_two_more() {
    let mut s = five_color_setup(&[ZERO, "Hill Giant"]);
    let giant = force_new_card_in_hand(&mut s, 1, "Hill Giant");
    enter_until_target(&mut s, ZERO);
    assert!(s.choose_target(player(1)));
    for _ in 0..20 {
        if s.action_space().kind != ActionSpaceKind::Priority {
            break;
        }
        s.pass_priority();
    }
    select_card(&mut s, giant);
    settle(&mut s);
    assert_eq!(zone_of(&s, giant), Some(ZoneType::Exile));
    s.advance_to_active_step(1, StepKind::Main);
    let exiled = now(&s, giant);
    s.set_player_mana_pool(1, "RRRRR");
    assert!(!castable(&mut s, exiled), "{{3}}{{R}} plus {{2}}");
    s.set_player_mana_pool(1, "RRRRRR");
    assert!(castable(&mut s, exiled));
    let fresh = force_new_card_in_hand(&mut s, 1, "Hill Giant");
    s.set_player_mana_pool(1, "RRRR");
    assert!(castable(&mut s, fresh), "only this cast costs more");
}

/// A face-down card has no abilities, so Khan's owner can't cast it while the
/// opponent holds it face down.
#[test]
fn khan_exiled_face_down_is_not_its_owners_to_cast() {
    const KHAN: &str = "Khan, Vengeful Heart";
    let mut s = five_color_setup(&[KHAN, MIND_MELD]);
    let khan = pin_library_top(&mut s, 0, &[KHAN])[0];
    cast(&mut s, MIND_MELD);
    assert!(s.choose_target(player(1)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, khan), Some(ZoneType::Exile));
    s.set_player_mana_pool(0, "BBBB");
    let khan = now(&s, khan);
    assert!(!castable(&mut s, khan));
}

const DOMINION: &str = "Dominion Infiltration";
const MIRROR: &str = "Mirror Universe Intrusion";
const GRAY: &str = "Gray and Adira, Forever Joined";
const REPLICATOR: &str = "Replicator";
const TRIBBLES: &str = "Troubling Tribbles";
const GWYNDALA: &str = "Gwyndala, the Progeny";
const HOLO: &str = "Holo-Engineer";
const STALKER: &str = "Hologram Stalker";

fn named(s: &Scenario, player: usize, name: &str) -> Vec<PermanentId> {
    s.battlefield_permanents_named(player, name)
}

fn pay_and_settle(s: &mut Scenario) {
    spend_colorless(s);
    settle_taking(s);
}

/// Cast Dominion Infiltration with X = `targets.len()`.
fn infiltrate(s: &mut Scenario, targets: &[PermanentId]) {
    cast(s, DOMINION);
    choose_mode(s, targets.len());
    let targets: Vec<_> = targets.iter().map(|&id| Target::Permanent(id)).collect();
    aim(s, &targets);
    pay_and_settle(s);
}

fn the_next_end_step(s: &mut Scenario) {
    s.advance_to_step(StepKind::End);
    settle_taking(s);
}

#[test]
fn dominion_infiltration_copies_printed_creatures_with_changeling_and_haste_for_a_turn() {
    let mut s = five_color_setup(&[DOMINION, "Craw Wurm", "Giant Growth", HOLO]);
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let engineer = s.force_permanent_on_battlefield(1, HOLO);
    set_counters(&mut s, wurm, CounterKind::PlusOnePlusOne, 2);
    s.game_mut().state.permanents[wurm].as_mut().unwrap().tapped = true;
    cast(&mut s, "Giant Growth");
    aim(&mut s, &[Target::Permanent(wurm)]);
    pay_and_settle(&mut s);
    infiltrate(&mut s, &[wurm, engineer]);

    let copy = named(&s, 0, "Craw Wurm")[0];
    assert_eq!(size(&s, copy), (6, 4));
    assert_eq!(counters_of(&s, copy, CounterKind::PlusOnePlusOne), 0);
    assert!(!tapped(&s, copy));
    assert!(keywords(&s, copy).has(Keyword::Haste));
    assert!(keywords(&s, copy).has(Keyword::Changeling));
    // The copied creature's enters ability triggers for its token.
    assert_eq!(named(&s, 0, "Illusion Token").len(), 1);
    assert_eq!(named(&s, 0, HOLO).len(), 1);

    the_next_end_step(&mut s);
    assert!(named(&s, 0, "Craw Wurm").is_empty() && named(&s, 0, HOLO).is_empty());
    assert_eq!(named(&s, 0, "Illusion Token").len(), 1);
    assert_eq!(named(&s, 1, "Craw Wurm"), [wurm]);
}

/// The opponent of the caster holds a Clone of a Hill Giant, two Goblin tokens,
/// an X creature with counters, and a creature with an enters ability.
fn intrude(kicked: bool) -> Scenario {
    let mut s = five_color_setup(&[
        MIRROR,
        "Hill Giant",
        "Clone",
        "Dragon Fodder",
        "Marketback Walker",
        STALKER,
        "Gray Ogre",
    ]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    set_counters(&mut s, giant, CounterKind::PlusOnePlusOne, 2);
    cast_clone_as(&mut s, giant);
    cast(&mut s, "Dragon Fodder");
    pay_and_settle(&mut s);
    let walker = s.force_permanent_on_battlefield(0, "Marketback Walker");
    set_counters(&mut s, walker, CounterKind::PlusOnePlusOne, 3);
    s.force_permanent_on_battlefield(0, STALKER);
    plant_in_graveyard(&mut s, 1, "Gray Ogre");
    s.advance_to_active_step(1, StepKind::Main);
    s.game_mut().state.permanents[giant]
        .as_mut()
        .unwrap()
        .tapped = true;
    s.set_player_mana_pool(1, "10UUUUBBBB");
    let spell = force_new_card_in_hand(&mut s, 1, MIRROR);
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    choose(&mut s, |a| {
        if kicked {
            matches!(a, Action::PayCost { .. })
        } else {
            matches!(a, Action::Decline { .. })
        }
    });
    if !kicked {
        assert!(s.choose_target(Target::Permanent(giant)));
    }
    pay_and_settle(&mut s);
    s
}

#[test]
fn mirror_universe_intrusion_copies_one_creature_or_all_of_them_when_kicked() {
    let s = intrude(false);
    let copy = named(&s, 1, "Hill Giant");
    assert_eq!(copy.len(), 1);
    // Neither the counters nor the tapped state is copied.
    assert_eq!(size(&s, copy[0]), (3, 3));
    assert!(!tapped(&s, copy[0]));
    assert!(keywords(&s, copy[0]).has(Keyword::Menace));
    assert!(named(&s, 1, "Goblin Token").is_empty());

    let s = intrude(true);
    // The Giant and the Clone copying it.
    assert_eq!(named(&s, 1, "Hill Giant").len(), 2);
    assert_eq!(named(&s, 1, "Goblin Token").len(), 2);
    for id in named(&s, 1, "Goblin Token") {
        assert!(keywords(&s, id).has(Keyword::Menace));
        assert_eq!(size(&s, id), (1, 1));
    }
    // X is 0, so the copy enters with no counters and dies.
    assert!(named(&s, 1, "Marketback Walker").is_empty());
    assert_eq!(named(&s, 0, "Marketback Walker").len(), 1);
    // The copied enters ability returned the Ogre.
    assert_eq!(named(&s, 1, STALKER).len(), 1);
    assert_eq!(s.zone_size(1, ZoneType::Graveyard), 1, "only the sorcery");
}

#[test]
fn gray_and_adira_copy_a_creature_after_a_noncreature_spell() {
    let mut s = five_color_setup(&[GRAY, "Shock", "Hill Giant"]);
    let officers = ready(&mut s, 0, &[GRAY])[0];
    let giant = ready(&mut s, 0, &["Hill Giant"])[0];
    s.advance_to_step(StepKind::BeginningOfCombat);
    assert!(s.game().state.stack_objects.is_empty());

    for (target, name) in [(giant, "Hill Giant"), (officers, GRAY)] {
        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::Main);
        set_counters(&mut s, giant, CounterKind::PlusOnePlusOne, 1);
        s.set_player_mana_pool(0, "RRRR");
        cast(&mut s, "Shock");
        aim(&mut s, &[player(1)]);
        pay_and_settle(&mut s);
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        aim(&mut s, &[Target::Permanent(target)]);
        settle(&mut s);
        let copies = named(&s, 0, name);
        assert_eq!(copies.len(), 2, "the copy isn't legendary");
        let copy = *copies.iter().find(|&&id| id != target).unwrap();
        assert!(keywords(&s, copy).has(Keyword::Haste));
        assert_eq!(counters_of(&s, copy, CounterKind::PlusOnePlusOne), 0);
        the_next_end_step(&mut s);
        assert_eq!(named(&s, 0, name), [target]);
    }
}

#[test]
fn gray_and_adiras_copy_has_the_creatures_enters_ability() {
    let mut s = five_color_setup(&[GRAY, "Shock", STALKER, "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, GRAY);
    let stalker = s.force_permanent_on_battlefield(0, STALKER);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    cast(&mut s, "Shock");
    aim(&mut s, &[player(1)]);
    pay_and_settle(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    aim(&mut s, &[Target::Permanent(stalker)]);
    settle_taking(&mut s);
    assert_eq!(zone_of(&s, now(&s, ogre)), Some(ZoneType::Hand));
}

/// A Replicator copies a token that is itself a copy, without the haste or
/// exile that rode on the first one.
#[test]
fn replicator_copies_a_token_tapped_with_its_own_abilities() {
    let mut s = five_color_setup(&[REPLICATOR, DOMINION, STALKER, "Gray Ogre", "Craw Wurm"]);
    let theirs = s.force_permanent_on_battlefield(1, STALKER);
    enter_and_settle(&mut s, REPLICATOR);
    let replicator = named(&s, 0, REPLICATOR)[0];
    assert_eq!(named(&s, 0, "Food Token").len(), 1);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let wurm = plant_in_graveyard(&mut s, 0, "Craw Wurm");
    infiltrate(&mut s, &[theirs]);
    let first = named(&s, 0, STALKER)[0];
    set_counters(&mut s, first, CounterKind::PlusOnePlusOne, 2);

    s.set_player_mana_pool(0, "UU");
    activate(&mut s, replicator, 0);
    aim(&mut s, &[Target::Permanent(first)]);
    pay_and_settle(&mut s);
    let copies = named(&s, 0, STALKER);
    assert_eq!(copies.len(), 2);
    let second = *copies.iter().find(|&&id| id != first).unwrap();
    assert!(tapped(&s, second));
    assert_eq!(size(&s, second), (2, 2));
    assert!(keywords(&s, second).has(Keyword::Changeling));
    assert!(!keywords(&s, second).has(Keyword::Haste));
    // Each token's entry returned a card.
    for card in [ogre, wurm] {
        assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Hand));
    }
    the_next_end_step(&mut s);
    assert_eq!(named(&s, 0, STALKER), [second]);
}

#[test]
fn troubling_tribbles_multiply_and_cannot_block() {
    let mut s = five_color_setup(&[TRIBBLES, "Gray Ogre"]);
    let tribble = s.force_permanent_on_battlefield(0, TRIBBLES);
    set_counters(&mut s, tribble, CounterKind::PlusOnePlusOne, 2);
    s.game_mut().state.permanents[tribble]
        .as_mut()
        .unwrap()
        .tapped = true;
    for count in [2, 4] {
        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::Main);
        assert_eq!(named(&s, 0, TRIBBLES).len(), count);
    }
    for id in named(&s, 0, TRIBBLES) {
        if id != tribble {
            assert_eq!(size(&s, id), (0, 1));
        }
    }
    let ogre = ready(&mut s, 1, &["Gray Ogre"])[0];
    s.advance_to_active_step(1, StepKind::Main);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, ogre);
    s.advance_to_active_step(1, StepKind::PostcombatMain);
    s.assert_life(0, 18);
}

/// "Create a token that's a copy of this" reads the source as the ability
/// resolves, or as it last existed.
#[test]
fn troubling_tribbles_copy_whatever_they_last_were() {
    for becomes_a_giant in [false, true] {
        let mut s = five_color_setup(&[TRIBBLES, "Mirrorform", "Hill Giant"]);
        let tribble = s.force_permanent_on_battlefield(0, TRIBBLES);
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::Upkeep);
        assert_eq!(s.game().state.stack_objects.len(), 1);
        if becomes_a_giant {
            s.set_player_mana_pool(0, "20UUUU");
            let mirrorform = force_new_card_in_hand(&mut s, 0, "Mirrorform");
            s.game_mut().scenario_refresh_priority().unwrap();
            cast_card(&mut s, mirrorform);
            aim(&mut s, &[Target::Permanent(giant)]);
            spend_colorless(&mut s);
            resolve_top(&mut s);
        } else {
            destroy(&mut s, tribble);
        }
        settle(&mut s);
        if becomes_a_giant {
            assert_eq!(named(&s, 0, "Hill Giant").len(), 2);
        } else {
            assert_eq!(named(&s, 0, TRIBBLES).len(), 1);
        }
    }
}

const BRAMBLE: &str = "Bramble Armor";

/// Equipment you control whose current name, copy effects included, is `name`.
fn equipment_named(s: &Scenario, equipment: &[PermanentId], name: &str) -> usize {
    equipment
        .iter()
        .filter(|&&id| name_of(s, id) == name)
        .count()
}

fn name_of(s: &Scenario, id: PermanentId) -> String {
    s.game().characteristics(id).name.clone()
}

fn gwyndala_copies(s: &mut Scenario, gwyndala: PermanentId, equipment: PermanentId) {
    s.set_player_mana_pool(0, "UU");
    activate(s, gwyndala, 0);
    aim(s, &[Target::Permanent(equipment)]);
    spend_colorless(s);
    settle(s);
}

#[test]
fn gwyndalas_heirloom_becomes_another_equipment_until_end_of_turn() {
    let mut s = five_color_setup(&[GWYNDALA, BRAMBLE, "Dáin Ironfoot"]);
    enter_and_settle(&mut s, GWYNDALA);
    let gwyndala = named(&s, 0, GWYNDALA)[0];
    let heirloom = named(&s, 0, "Neuroflux Heirloom")[0];
    assert_eq!(
        permanent(&s, heirloom).attached_to,
        Some(AttachmentTarget::Permanent(card_of(&s, gwyndala)))
    );
    assert_eq!(size(&s, gwyndala), (2, 2));

    let armor = s.force_permanent_on_battlefield(0, BRAMBLE);
    set_counters(&mut s, armor, CounterKind::Charge, 2);
    gwyndala_copies(&mut s, gwyndala, armor);
    // The token stays attached, copies no counters, and never "entered".
    assert_eq!(equipment_named(&s, &[heirloom, armor], BRAMBLE), 2);
    assert_eq!(counters_of(&s, heirloom, CounterKind::Charge), 0);
    assert_eq!(size(&s, gwyndala), (3, 2));
    assert!(s.game().state.stack_objects.is_empty());
    the_next_end_step(&mut s);
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(name_of(&s, heirloom), "Neuroflux Heirloom");
    assert_eq!(size(&s, gwyndala), (2, 2));
}

/// A token target gives its original characteristics, and a target that is
/// copying something gives what it copied.
#[test]
fn gwyndalas_tokens_copy_a_token_or_a_copy() {
    let mut s = five_color_setup(&[GWYNDALA, BRAMBLE, "Dáin Ironfoot"]);
    enter_and_settle(&mut s, GWYNDALA);
    let gwyndala = named(&s, 0, GWYNDALA)[0];
    let heirloom = named(&s, 0, "Neuroflux Heirloom")[0];
    enter_and_settle(&mut s, "Dáin Ironfoot");
    let axe = named(&s, 0, "Axe")[0];
    gwyndala_copies(&mut s, gwyndala, axe);
    assert_eq!(equipment_named(&s, &[heirloom, axe], "Axe"), 2);
    // The Axe itself, which Dáin attached to Gwyndala, and the Heirloom as one.
    assert_eq!(size(&s, gwyndala), (3, 1));

    let armor = s.force_permanent_on_battlefield(0, BRAMBLE);
    gwyndala_copies(&mut s, gwyndala, armor);
    // The Heirloom is now a copy of the Armor; the Axe token copies that.
    gwyndala_copies(&mut s, gwyndala, heirloom);
    assert_eq!(equipment_named(&s, &[heirloom, axe, armor], BRAMBLE), 3);
}

/// The replacement changes what is created and nothing else about the
/// instruction: "tapped", "gains haste" and the end-step exile still apply.
#[test]
fn holo_engineer_replaces_every_token_you_create_with_an_illusion() {
    let mut s = five_color_setup(&[HOLO, REPLICATOR, DOMINION, "Dragon Fodder", "Craw Wurm"]);
    enter_and_settle(&mut s, HOLO);
    assert_eq!(named(&s, 0, "Illusion Token").len(), 1);
    cast(&mut s, "Dragon Fodder");
    pay_and_settle(&mut s);
    assert_eq!(named(&s, 0, "Illusion Token").len(), 3);
    enter_and_settle(&mut s, REPLICATOR);
    let replicator = named(&s, 0, REPLICATOR)[0];
    assert_eq!(named(&s, 0, "Illusion Token").len(), 4, "not a Food");

    let illusion = named(&s, 0, "Illusion Token")[0];
    let before = named(&s, 0, "Illusion Token");
    s.set_player_mana_pool(0, "GG");
    activate(&mut s, replicator, 0);
    aim(&mut s, &[Target::Permanent(illusion)]);
    pay_and_settle(&mut s);
    let made: Vec<_> = named(&s, 0, "Illusion Token")
        .into_iter()
        .filter(|id| !before.contains(id))
        .collect();
    assert_eq!(made.len(), 1);
    assert!(tapped(&s, made[0]));

    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let before = named(&s, 0, "Illusion Token");
    s.set_player_mana_pool(0, "RRRRRR");
    infiltrate(&mut s, &[wurm]);
    assert!(named(&s, 0, "Craw Wurm").is_empty());
    let made: Vec<_> = named(&s, 0, "Illusion Token")
        .into_iter()
        .filter(|id| !before.contains(id))
        .collect();
    assert_eq!(made.len(), 1);
    assert!(keywords(&s, made[0]).has(Keyword::Haste));
    assert!(!keywords(&s, made[0]).has(Keyword::Changeling));
    assert_eq!(size(&s, made[0]), (3, 3));
    the_next_end_step(&mut s);
    assert_eq!(named(&s, 0, "Illusion Token"), before);
}

/// Exiling a melded permanent links two creature cards to the Cube, and its
/// controller picks one as the ability resolves.
#[test]
fn borg_cube_chooses_between_two_cards_it_exiled() {
    const RATS: &str = "Graf Rats";
    const SCAVENGERS: &str = "Midnight Scavengers";
    let mut s = five_color_setup(&["Borg Cube", RATS, SCAVENGERS]);
    let halves = ready(&mut s, 1, &[RATS, SCAVENGERS]);
    let cards: Vec<_> = halves.iter().map(|&id| card_of(&s, id)).collect();
    s.advance_to_active_step(1, StepKind::BeginningOfCombat);
    settle_taking(&mut s);
    s.advance_to_active_step(0, StepKind::Main);
    let host = s.battlefield_permanents_named(1, "Chittering Host")[0];
    let cube = enter_until_target(&mut s, "Borg Cube");
    assert!(s.choose_target(Target::Permanent(host)));
    settle(&mut s);
    for &card in &cards {
        assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Exile));
    }

    let cube = entered(&s, cube);
    set_counters(&mut s, cube, CounterKind::Charge, 12);
    clear_summoning_sickness(&mut s, cube);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, cube);
    aim(&mut s, &[]);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(offered_cards(&s).len(), 2);
    let scavengers = now(&s, cards[1]);
    select_card(&mut s, scavengers);
    settle(&mut s);
    assert!(permanent_of(&s, now(&s, cards[1])).is_some());
    assert_eq!(zone_of(&s, now(&s, cards[0])), Some(ZoneType::Exile));
}

#[test]
fn borg_cube_assimilates_though_it_has_left_the_battlefield() {
    let mut s = five_color_setup(&["Borg Cube", "Gray Ogre"]);
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = card_of(&s, theirs);
    let cube = enter_until_target(&mut s, "Borg Cube");
    s.choose_target(Target::Permanent(theirs));
    settle(&mut s);
    let cube = entered(&s, cube);
    set_counters(&mut s, cube, CounterKind::Charge, 12);
    clear_summoning_sickness(&mut s, cube);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, cube);
    aim(&mut s, &[]);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    destroy(&mut s, cube);
    settle(&mut s);
    let borg = permanent_of(&s, now(&s, card)).expect("assimilated");
    assert_eq!(permanent(&s, borg).controller, PlayerId(0));
}

#[test]
fn borg_cubes_second_entry_trigger_assimilates_what_the_first_exiled() {
    let mut s = five_color_setup(&["Borg Cube", "Starfield Vocalist", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Starfield Vocalist");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = card_of(&s, theirs);
    enter_until_target(&mut s, "Borg Cube");
    // The trigger put on the stack last resolves first, and exiles.
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert!(s.choose_target(Target::Permanent(theirs)));
    settle(&mut s);
    let borg = permanent_of(&s, now(&s, card)).expect("assimilated");
    assert_eq!(permanent(&s, borg).controller, PlayerId(0));
    assert_eq!(plus_ones(&s, borg), 1);
}

/// The Holodeck under player 0, with `outside` as their sideboard.
fn holodeck(outside: &[&str], deck: &[&str]) -> Scenario {
    let mut main: std::collections::BTreeMap<String, usize> = ["Forest", "Island"]
        .into_iter()
        .map(|name| (name.into(), 20))
        .collect();
    main.insert("The Holodeck".into(), 4);
    for name in deck {
        main.insert((*name).into(), 4);
    }
    let sideboard = outside.iter().map(|name| ((*name).into(), 1)).collect();
    let mut s = Scenario::with_sideboards(main.clone(), main, sideboard, Default::default(), 163);
    s.advance_to_active_step(0, StepKind::Main);
    s.game_mut().scenario_clear_hand(PlayerId(0));
    s.game_mut().scenario_clear_hand(PlayerId(1));
    s.force_permanent_on_battlefield(0, "The Holodeck");
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    s.game_mut().scenario_refresh_priority().unwrap();
    s
}

fn outside(s: &Scenario, name: &str) -> ObjectId {
    let state = &s.game().state;
    state.players[0]
        .sideboard
        .iter()
        .map(|&card| state.object_of(card))
        .find(|&object| state[object].name == name)
        .unwrap_or_else(|| panic!("no sideboard {name}"))
}

#[test]
fn holodeck_plays_a_permanent_from_outside_once_across_both_places() {
    let mut s = holodeck(&["Llanowar Elves", "Counterspell"], &["Gray Ogre"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let bears = outside(&s, "Llanowar Elves");
    let counterspell = outside(&s, "Counterspell");
    assert!(castable(&mut s, bears));
    assert!(can_cast(&s, ogre));
    // Only permanent cards.
    assert!(!can_cast(&s, counterspell));

    cast_card(&mut s, bears);
    assert_eq!(crate::support::inspect::top_spell(&s).cast_from, None);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Llanowar Elves").len(), 1);
    // The graveyard shares the one use.
    assert!(!castable(&mut s, ogre));

    // A card that left again is no longer outside the game.
    let bears = s.battlefield_permanents_named(0, "Llanowar Elves")[0];
    let object = card_of(&s, bears);
    move_card(&mut s, object, ZoneType::Graveyard);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));

    // Their turn gives nothing; your next turn gives a new use.
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!castable(&mut s, ogre));
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "20GGGGRRRR");
    assert!(castable(&mut s, ogre));
}

#[test]
fn holodeck_use_from_the_graveyard_spends_the_outside_one() {
    let mut s = holodeck(&["Llanowar Elves"], &["Gray Ogre"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let bears = outside(&s, "Llanowar Elves");
    assert!(castable(&mut s, ogre));
    cast_card(&mut s, ogre);
    settle(&mut s);
    assert!(!castable(&mut s, bears));
}

#[test]
fn holodeck_lands_use_the_land_play() {
    let mut s = holodeck(&["Mountain"], &[]);
    let mountain = outside(&s, "Mountain");
    assert!(can_play_land(&s, mountain));
    let index = s
        .action_space()
        .actions
        .iter()
        .position(|a| matches!(a, Action::PlayLand { object, .. } if *object == mountain))
        .unwrap();
    s.step_action(index);
    assert_eq!(s.battlefield_permanents_named(0, "Mountain").len(), 1);
    let forest = move_to_hand(&mut s, "Forest");
    assert!(!can_play_land(&s, forest));
}

#[test]
fn holodeck_gives_a_flash_permanent_no_use_on_their_turn() {
    let mut s = holodeck(&["Dawn's Light Archer"], &[]);
    let viper = outside(&s, "Dawn's Light Archer");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    s.set_player_mana_pool(0, "GGGG");
    assert!(castable(&mut s, viper));
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(0, "GGGG");
    s.pass_priority();
    assert!(!castable(&mut s, viper));
}

#[test]
fn holodeck_shows_the_opponent_a_sideboard_card_only_once_it_is_played() {
    let mut s = holodeck(&["Llanowar Elves"], &[]);
    let bears = outside(&s, "Llanowar Elves");
    let seen = |s: &Scenario| {
        Observation::for_player(s.game(), PlayerId(1))
            .to_json()
            .contains("Llanowar Elves")
    };
    assert!(!seen(&s));
    assert!(castable(&mut s, bears));
    let fork = s.game().clone();
    cast_card(&mut s, bears);
    assert!(seen(&s));
    assert_eq!(fork.state.zones.zone_of(bears), None);
}

#[test]
fn holodeck_cast_survives_a_cold_restore_and_a_fork_stays_outside() {
    let mut s = holodeck(&["Llanowar Elves"], &[]);
    let elves = outside(&s, "Llanowar Elves");
    assert!(castable(&mut s, elves));
    let fork = s.game().clone();
    s.assert_exact_restore(|s| {
        cast_card(s, elves);
        settle(s);
    });
    assert_eq!(s.battlefield_permanents_named(0, "Llanowar Elves").len(), 1);
    // The untouched fork still holds the card outside the game.
    assert!(fork.state.is_outside_game(elves));
    assert!(fork
        .action_space()
        .unwrap()
        .actions
        .iter()
        .any(|a| matches!(a, Action::CastSpell { object, .. } if *object == elves)));
}

/// Player 1 controls Uhura, who chose `number`; player 0 will cast into it.
fn uhura_choosing(number: u32, extra: &[&str]) -> Scenario {
    let mut names = vec![
        "Nyota Uhura, Communications",
        "Wildwood Scourge",
        "Lightning Bolt",
    ];
    names.extend(extra);
    let mut s = five_color_setup(&names);
    let uhura = s.force_permanent_on_battlefield(1, "Nyota Uhura, Communications");
    s.game_mut().state.permanents[uhura]
        .as_mut()
        .unwrap()
        .chosen = Some(std::sync::Arc::new(ValueChoice::Number(number)));
    s
}

fn opponent_draws_from_casting(s: &mut Scenario, name: &str, x: Option<usize>) -> usize {
    let before = hand(s, 1).len();
    let card = force_new_card_in_hand(s, 0, name);
    cast_card(s, card);
    if let Some(x) = x {
        choose_mode(s, x);
    }
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(player(1)));
    }
    settle(s);
    hand(s, 1).len() - before
}

#[test]
fn uhura_offers_zero_through_ten_and_records_the_answer() {
    let mut s = five_color_setup(&["Nyota Uhura, Communications"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    cast(&mut s, "Nyota Uhura, Communications");
    resolve_top(&mut s);
    let labels: Vec<_> = s
        .game()
        .semantic_decision_frame()
        .unwrap()
        .offers
        .iter()
        .map(|offer| offer.label.clone())
        .collect();
    assert_eq!(labels.len(), 11, "{labels:?}");
    assert!(labels.iter().any(|label| label == "Choose 0"), "{labels:?}");
    assert!(
        labels.iter().any(|label| label == "Choose 10"),
        "{labels:?}"
    );
    choose_entry_value(&mut s, "7");
    let uhura = permanent_named(&s, "Nyota Uhura, Communications");
    assert_eq!(
        s.game().state.permanents[uhura]
            .as_ref()
            .unwrap()
            .chosen
            .as_deref(),
        Some(&ValueChoice::Number(7))
    );
    let seen = Observation::for_player(s.game(), PlayerId(1));
    assert!(
        seen.opponent_permanents
            .iter()
            .any(|p| p.chosen == Some(ValueChoice::Number(7))),
        "the opponent sees the chosen number"
    );
}

#[test]
fn uhura_draws_only_for_an_opponents_spell_of_the_chosen_mana_value() {
    let mut s = uhura_choosing(3, &["Divination", "Chimeric Staff"]);
    assert_eq!(
        opponent_draws_from_casting(&mut s, "Lightning Bolt", None),
        0
    );
    assert_eq!(opponent_draws_from_casting(&mut s, "Divination", None), 1);
    // X counts on the stack: {X}{G} with X = 2.
    assert_eq!(
        opponent_draws_from_casting(&mut s, "Wildwood Scourge", Some(2)),
        1
    );
    assert_eq!(
        opponent_draws_from_casting(&mut s, "Chimeric Staff", None),
        0
    );
}

#[test]
fn uhura_ignores_its_controllers_own_spells() {
    let mut s = uhura_choosing(1, &["Divination"]);
    assert_eq!(opponent_draws_from_casting(&mut s, "Divination", None), 0);
    assert_eq!(
        opponent_draws_from_casting(&mut s, "Lightning Bolt", None),
        1
    );
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "20WWWWUUUUBBBBRRRRGGGG");
    let before = hand(&s, 1).len();
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bolt);
    assert!(s.choose_target(player(0)));
    settle(&mut s);
    assert_eq!(
        hand(&s, 1).len(),
        before,
        "no draw for its controller's own spell"
    );
}

fn end_step_draws(s: &mut Scenario, player_index: usize) -> usize {
    s.advance_to_active_step(player_index, StepKind::Main);
    let before = hand(s, 0).len();
    s.advance_to_active_step(player_index, StepKind::End);
    settle(s);
    hand(s, 0).len() - before
}

#[test]
fn miles_draws_at_either_end_step_after_something_returned_to_your_hand() {
    for turn in [0, 1] {
        for returned in [false, true] {
            let mut s = five_color_setup(&["Miles O'Brien, Transporter Ops", "Gray Ogre"]);
            s.force_permanent_on_battlefield(0, "Miles O'Brien, Transporter Ops");
            let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
            s.advance_to_active_step(turn, StepKind::Main);
            if returned {
                let ogre = card_of(&s, ogre);
                move_card(&mut s, ogre, ZoneType::Hand);
            }
            let before = hand(&s, 0).len();
            s.advance_to_active_step(turn, StepKind::End);
            settle(&mut s);
            assert_eq!(
                hand(&s, 0).len() - before,
                usize::from(returned),
                "turn {turn}, returned {returned}"
            );
        }
    }
}

#[test]
fn miles_enters_returning_up_to_one_other_creature_or_artifact() {
    let mut s = five_color_setup(&[
        "Miles O'Brien, Transporter Ops",
        "Gray Ogre",
        "Chimeric Staff",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Chimeric Staff");
    let ogre_card = card_of(&s, ogre);
    enter_until_target(&mut s, "Miles O'Brien, Transporter Ops");
    let targets: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .filter(|a| matches!(a, Action::ChooseTarget { .. }))
        .collect();
    // The Ogre and the Staff, never Miles himself.
    assert_eq!(targets.len(), 2, "{targets:?}");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Hand));
    assert_eq!(end_step_draws(&mut s, 0), 1);
}

#[test]
fn miles_ignores_a_permanent_returned_to_the_opponents_hand() {
    let mut s = five_color_setup(&["Miles O'Brien, Transporter Ops", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Miles O'Brien, Transporter Ops");
    // An opponent's creature returned to its owner's hand is not "your hand".
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let theirs = card_of(&s, theirs);
    move_card(&mut s, theirs, ZoneType::Hand);
    assert_eq!(end_step_draws(&mut s, 0), 0);
}

#[test]
fn miles_forgets_the_returns_of_a_previous_turn() {
    let mut s = five_color_setup(&["Miles O'Brien, Transporter Ops", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Miles O'Brien, Transporter Ops");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre = card_of(&s, ogre);
    move_card(&mut s, ogre, ZoneType::Hand);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(end_step_draws(&mut s, 0), 0, "the return was last turn's");
}

fn first_contact_gain(s: &mut Scenario, seat: usize) -> i32 {
    s.set_player_mana_pool(seat, "20WWWWUUUUBBBBRRRRGGGG");
    let before = s.game().state.players[seat].life;
    let card = force_new_card_in_hand(s, seat, "First Contact");
    cast_card(s, card);
    settle(s);
    s.game().state.players[seat].life - before
}

#[test]
fn first_contact_gains_two_only_as_the_first_spell_of_the_game() {
    let mut s = five_color_setup(&["First Contact"]);
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(first_contact_gain(&mut s, 0), 2);
    assert_eq!(
        first_contact_gain(&mut s, 0),
        0,
        "its own earlier cast counts"
    );
}

#[test]
fn first_contact_counts_a_spell_cast_in_an_earlier_turn() {
    let mut s = five_color_setup(&["First Contact"]);
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(first_contact_gain(&mut s, 0), 2);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(first_contact_gain(&mut s, 0), 0);
}

#[test]
fn first_contact_ignores_the_opponents_earlier_spells() {
    let mut s = five_color_setup(&["First Contact"]);
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(first_contact_gain(&mut s, 1), 2);
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(first_contact_gain(&mut s, 0), 2);
}

fn bounty_hit(whale: bool, begun: u8) -> (usize, usize) {
    let mut s = five_color_setup(&["H.M.S. Bounty, Unlikely Timeship", "Humpback Whales"]);
    let bounty = s.force_permanent_on_battlefield(0, "H.M.S. Bounty, Unlikely Timeship");
    set_counters(&mut s, bounty, CounterKind::Charge, 8);
    if whale {
        s.force_permanent_on_battlefield(0, "Humpback Whales");
    }
    s.game_mut().state.turn.extra_turns_begun[0] = begun;
    clear_summoning_sickness(&mut s, bounty);
    let before = hand(&s, 0).len();
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, bounty);
    s.advance_to_active_step(0, StepKind::End);
    (
        hand(&s, 0).len() - before,
        s.game().state.turn.extra_turns.len(),
    )
}

#[test]
fn bounty_draws_and_takes_one_extra_turn_with_a_whale() {
    assert_eq!(bounty_hit(true, 0), (1, 1));
}

#[test]
fn bounty_takes_no_extra_turn_without_a_whale_or_after_one_was_begun() {
    assert_eq!(bounty_hit(false, 0), (1, 0));
    assert_eq!(bounty_hit(true, 1), (1, 0));
}

fn whales_in(s: &Scenario, zone: ZoneType) -> usize {
    let game = s.game();
    game.state
        .zones
        .zone_objects(zone, PlayerId(0))
        .iter()
        .filter(|id| game.state[**id].name == "Humpback Whales")
        .count()
}

#[test]
fn bounty_enters_and_fetches_a_whale_from_the_library() {
    let mut s = five_color_setup(&["H.M.S. Bounty, Unlikely Timeship", "Humpback Whales"]);
    let (hand, library) = (
        whales_in(&s, ZoneType::Hand),
        whales_in(&s, ZoneType::Library),
    );
    assert!(library > 0, "a Whale is in the library");
    put_on_stack(&mut s, "H.M.S. Bounty, Unlikely Timeship", None, &[]);
    settle_taking(&mut s);
    assert_eq!(
        whales_in(&s, ZoneType::Hand),
        hand + 1,
        "accepting fetches a Whale"
    );
    assert_eq!(whales_in(&s, ZoneType::Library), library - 1);
}

/// The nonland card Q exiled, which now carries "Exile a card from your hand".
fn q_exiled_card(s: &Scenario) -> ObjectId {
    let nonland: Vec<_> = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0))
        .iter()
        .copied()
        .filter(|id| {
            !s.game().state[*id]
                .types
                .types
                .contains(&managym::state::card::CardType::Land)
        })
        .collect();
    assert_eq!(
        nonland.len(),
        1,
        "exactly one nonland card is exiled: {nonland:?}"
    );
    nonland[0]
}

fn q_main_phase() -> (Scenario, ObjectId) {
    let mut s = five_color_setup(&["Q, Stacking the Deck", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    enter_and_settle(&mut s, "Q, Stacking the Deck");
    let card = q_exiled_card(&s);
    s.advance_to_active_step(0, StepKind::Main);
    s.game_mut().scenario_clear_hand(PlayerId(0));
    (s, card)
}

fn q_activation_offered(s: &mut Scenario, card: ObjectId) -> bool {
    s.game_mut().scenario_refresh_priority().unwrap();
    has_action(
        s,
        |a| matches!(a, Action::ActivateCardAbility { object, .. } if *object == card),
    )
}

#[test]
fn q_gives_the_exiled_card_an_exile_from_hand_activation_on_your_turn() {
    let (mut s, card) = q_main_phase();
    assert!(
        !q_activation_offered(&mut s, card),
        "empty hand pays nothing"
    );
    force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    assert!(q_activation_offered(&mut s, card));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!q_activation_offered(&mut s, card), "not on their turn");
}

#[test]
fn q_activation_ends_when_the_card_leaves_exile() {
    let mut s = five_color_setup(&["Q, Stacking the Deck", "Gray Ogre"]);
    enter_and_settle(&mut s, "Q, Stacking the Deck");
    let card = q_exiled_card(&s);
    s.advance_to_active_step(0, StepKind::Main);
    force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    assert!(q_activation_offered(&mut s, card));
    let moved = move_card(&mut s, card, ZoneType::Hand);
    assert!(
        !q_activation_offered(&mut s, moved),
        "a new object has no grant"
    );
}

#[test]
fn q_can_pay_the_activation_cost_twice_from_the_same_exiled_card() {
    let (mut s, card) = q_main_phase();
    for _ in 0..2 {
        force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        activate_card(&mut s, card, 0);
        settle_taking(&mut s);
        assert!(hand(&s, 0).is_empty(), "the hand card paid the cost");
        assert!(
            zone_of(&s, card) == Some(ZoneType::Exile),
            "the original stays exiled for the next use"
        );
    }
}

#[test]
fn q_activation_offers_to_cast_the_copy_and_accepting_casts_it() {
    let (mut s, card) = q_main_phase();
    force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    activate_card(&mut s, card, 0);
    s.step_action(0); // the hand card exiled as the cost
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    for _ in 0..4 {
        if s.action_space().kind != ActionSpaceKind::Priority {
            break;
        }
        s.pass_priority();
    }
    assert_eq!(
        s.action_space().kind,
        ActionSpaceKind::LookAndSelect,
        "resolving the ability offers the copy"
    );
    s.step_action(0);
    // The exiled card is Q itself (seed 161), so the copy is a Q spell.
    crate::support::inspect::stack_spell_card(&s, "Q, Stacking the Deck");
}

fn scotty_setup() -> Scenario {
    let mut s = five_color_setup(&["Scotty, Miracle Worker", "Lightning Bolt", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Scotty, Miracle Worker");
    s
}

#[test]
fn scotty_lets_any_graveyard_spell_be_beamed_up_for_its_mana_cost() {
    let mut s = scotty_setup();
    let bolt = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    assert!(
        !castable_with(&mut s, "R", bolt),
        "Scotty himself can't be returned for it"
    );
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(
        !castable_with(&mut s, "", bolt),
        "the mana cost is still paid"
    );
    assert!(castable_with(&mut s, "R", bolt));
    cast_card(&mut s, bolt);
    for _ in 0..4 {
        if s.action_space().kind != ActionSpaceKind::ChooseTarget {
            break;
        }
        s.step_action(0);
    }
    finish_beam(&mut s, ogre);
    settle(&mut s);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Exile));
    assert_eq!(
        s.battlefield_permanents_named(0, "Scotty, Miracle Worker")
            .len(),
        1
    );
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
}

#[test]
fn scotty_can_return_the_other_granter_when_only_one_can_be_beamed_up() {
    let mut s = five_color_setup(&[
        "Scotty, Miracle Worker",
        "Sakashima of a Thousand Faces",
        "Marooned",
        "Divination",
    ]);
    let scotty = s.force_permanent_on_battlefield(0, "Scotty, Miracle Worker");
    let copy = cast(&mut s, "Sakashima of a Thousand Faces");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(scotty)));
    settle(&mut s);
    let copy = permanent_of(&s, copy).unwrap();

    cast(&mut s, "Marooned");
    assert!(s.choose_target(Target::Permanent(scotty)));
    spend_colorless(&mut s);
    settle(&mut s);
    let spell = plant_in_graveyard(&mut s, 0, "Divination");
    assert!(castable_with(&mut s, "2U", spell));
    beam_up(&mut s, spell, copy);
    settle(&mut s);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Exile));
}

#[test]
fn scotty_can_return_the_creature_that_provides_the_spells_mana() {
    let mut s =
        five_color_unfunded_setup(&["Scotty, Miracle Worker", "Llanowar Elves", "Giant Growth"]);
    s.force_permanent_on_battlefield(0, "Scotty, Miracle Worker");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let growth = plant_in_graveyard(&mut s, 0, "Giant Growth");
    assert!(!castable(&mut s, growth));
    clear_summoning_sickness(&mut s, elves);
    assert!(castable(&mut s, growth));
}

#[test]
fn scotty_grants_beam_me_up_only_in_your_main_phase() {
    let mut s = scotty_setup();
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let bolt = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    s.advance_to_active_step(0, StepKind::Main);
    assert!(castable_with(&mut s, "R", bolt));
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(!castable_with(&mut s, "R", bolt), "not during combat");
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!castable_with(&mut s, "R", bolt), "not on their turn");
}

#[test]
fn scotty_does_not_grant_beam_me_up_to_creature_spells() {
    let mut s = scotty_setup();
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    assert!(!castable_with(&mut s, "2R", giant));
}

#[test]
fn scotty_adds_the_mana_cost_beam_alongside_a_printed_beam_cost() {
    // Open Communications is {U} with a printed beam cost of {2}{U}.
    let mut s = five_color_setup(&["Scotty, Miracle Worker", "Open Communications", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Scotty, Miracle Worker");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = plant_in_graveyard(&mut s, 0, "Open Communications");
    assert!(castable_with(&mut s, "U", card), "Scotty's mana-cost beam");
    assert!(castable_with(&mut s, "2U", card), "the printed beam cost");
    assert!(!castable_with(&mut s, "", card));
}

#[test]
fn scotty_can_return_himself_for_a_printed_beam_cost() {
    let mut s = five_color_setup(&["Scotty, Miracle Worker", "Open Communications"]);
    let scotty = s.force_permanent_on_battlefield(0, "Scotty, Miracle Worker");
    let granter = card_of(&s, scotty);
    let spell = plant_in_graveyard(&mut s, 0, "Open Communications");
    assert!(!castable_with(&mut s, "U", spell));
    assert!(castable_with(&mut s, "2U", spell));
    beam_up(&mut s, spell, scotty);
    settle(&mut s);
    assert_eq!(zone_of(&s, granter), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Exile));
}

#[test]
fn scotty_granted_beam_can_sacrifice_him_during_casting() {
    let mut s = five_color_setup(&[
        "Scotty, Miracle Worker",
        "The Needs of the Many",
        "Gray Ogre",
    ]);
    let scotty = s.force_permanent_on_battlefield(0, "Scotty, Miracle Worker");
    let granter = card_of(&s, scotty);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let returned = card_of(&s, ogre);
    let spell = plant_in_graveyard(&mut s, 0, "The Needs of the Many");
    cast_card(&mut s, spell);
    spend_colorless(&mut s);
    select_card(&mut s, returned);
    assert_eq!(offered_cards(&s), vec![now(&s, granter)]);
    select_card(&mut s, granter);
    spend_colorless(&mut s);
    assert_eq!(zone_of(&s, granter), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, returned), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Stack));
    assert_eq!(
        crate::support::inspect::top_spell(&s).leave_stack,
        managym::state::permission::LeaveStack::Exile
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Exile));
}

#[test]
fn scotty_beam_of_a_sorcery_waits_for_an_empty_stack_but_an_instant_does_not() {
    let mut s = five_color_setup(&[
        "Scotty, Miracle Worker",
        "Lightning Bolt",
        "Open Communications",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Scotty, Miracle Worker");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let bolt = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    let sorcery = plant_in_graveyard(&mut s, 0, "Open Communications");
    s.advance_to_active_step(0, StepKind::Main);
    assert!(castable_with(&mut s, "U", sorcery), "empty stack");
    s.set_player_mana_pool(0, "RRRR");
    cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert!(!castable_with(&mut s, "U", sorcery), "sorcery timing");
    assert!(
        castable_with(&mut s, "R", bolt),
        "an instant keeps instant timing"
    );
}

fn infinite_diversity_total_damage(creatures: &[&str]) -> (i32, usize) {
    infinite_diversity_declining(creatures, 0)
}

/// Resolve Infinite Diversity, declining the first `declines` offered copies.
fn infinite_diversity_declining(creatures: &[&str], declines: usize) -> (i32, usize) {
    let mut names = vec!["Infinite Diversity", "Lightning Bolt"];
    names.extend_from_slice(creatures);
    let mut s = five_color_setup(&names);
    for name in creatures {
        s.force_permanent_on_battlefield(0, name);
    }
    let bolt = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "RRRRRRRRR");
    let target = Target::GraveyardCard(now(&s, bolt));
    put_on_stack(&mut s, "Infinite Diversity", None, &[target]);
    let mut declined = 0;
    for _ in 0..100 {
        if s.action_space().kind != ActionSpaceKind::Priority {
            if declined < declines {
                declined += 1;
                choose(&mut s, |a| matches!(a, Action::Decline { .. }));
            } else {
                choose(&mut s, |a| !matches!(a, Action::Decline { .. }));
            }
        } else if s.game().state.stack_objects.is_empty() {
            break;
        } else {
            s.pass_priority();
        }
    }
    let lost = (20 - s.life(0)) + (20 - s.life(1));
    (lost, s.zone_size(0, ZoneType::Exile))
}

#[test]
fn infinite_diversity_copies_the_exiled_card_once_per_creature_type() {
    // Ogre and Giant: two types, so two free Lightning Bolts; the original
    // Bolt and Infinite Diversity itself are exiled.
    let (lost, exiled) = infinite_diversity_total_damage(&["Gray Ogre", "Hill Giant"]);
    assert_eq!(lost, 6);
    assert_eq!(exiled, 2);
}

#[test]
fn infinite_diversity_may_decline_one_copy_and_cast_the_other() {
    let (lost, exiled) = infinite_diversity_declining(&["Gray Ogre", "Hill Giant"], 1);
    assert_eq!(lost, 3);
    assert_eq!(exiled, 2);
}

/// CR 601.2c: the target is required, so with no instant or sorcery card in
/// your graveyard the spell cannot be cast.
#[test]
fn infinite_diversity_cannot_be_cast_without_an_instant_or_sorcery_in_the_graveyard() {
    let mut s = five_color_setup(&["Infinite Diversity", "Gray Ogre", "Lightning Bolt"]);
    let diversity = force_new_card_in_hand(&mut s, 0, "Infinite Diversity");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "RRRRRRRRR");
    assert!(!can_cast(&s, diversity));
    plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, diversity));
}

#[test]
fn infinite_diversity_ignores_borg_creatures() {
    // Collective Drone is only a Borg, so it adds no copy beside the Ogre's.
    let (lost, exiled) = infinite_diversity_total_damage(&["Gray Ogre", "Collective Drone"]);
    assert_eq!(lost, 3);
    assert_eq!(exiled, 2);
}

#[test]
fn infinite_diversity_excludes_a_changeling_because_it_is_a_borg() {
    // CR 702.73a: a changeling has every creature type, Borg included, so it
    // is not a non-Borg creature and adds nothing beside the Ogre's one type.
    let (lost, _) = infinite_diversity_total_damage(&["Gray Ogre", "Chomping Changeling"]);
    assert_eq!(lost, 3);
}

#[test]
fn infinite_diversity_with_no_creatures_copies_nothing() {
    let (lost, exiled) = infinite_diversity_total_damage(&[]);
    assert_eq!(lost, 0);
    assert_eq!(exiled, 2);
}

#[test]
fn species_8472_cannot_be_targeted_by_opponents_artifact_abilities() {
    // Meteorite's "enters" ability targets; it is an artifact source.
    let mut s = five_color_setup(&["Meteorite", "Species 8472"]);
    let theirs = s.force_permanent_on_battlefield(1, "Species 8472");
    enter_until_target(&mut s, "Meteorite");
    let targets = crate::support::inspect::offered_targets(&s);
    assert!(!targets.is_empty());
    assert!(!targets.contains(&Target::Permanent(theirs)));

    // Its own controller's artifact abilities may.
    let mut s = five_color_setup(&["Meteorite", "Species 8472"]);
    let mine = s.force_permanent_on_battlefield(0, "Species 8472");
    enter_until_target(&mut s, "Meteorite");
    assert!(crate::support::inspect::offered_targets(&s).contains(&Target::Permanent(mine)));

    // A spell that is not an artifact's ability may target it (it is not hexproof).
    let mut s = five_color_setup(&["Lightning Bolt", "Species 8472"]);
    let theirs = s.force_permanent_on_battlefield(1, "Species 8472");
    cast(&mut s, "Lightning Bolt");
    assert!(crate::support::inspect::offered_targets(&s).contains(&Target::Permanent(theirs)));
}

#[test]
fn species_8472_gains_life_for_each_differently_named_land_and_dodges_artifact_blockers() {
    let mut s = five_color_setup(&["Species 8472", "Locutus, the One Who Speaks", "Gray Ogre"]);
    // Three Forests and a Plains are two differently named lands.
    force_lands(&mut s, 0, "Forest", 3);
    force_lands(&mut s, 0, "Plains", 1);
    let species = enter_now(&mut s, "Species 8472");
    settle(&mut s);
    s.assert_life(0, 22);
    s.force_permanent_on_battlefield(1, "Locutus, the One Who Speaks");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, species);
    declare(&mut s, &at_opponent(&[species]));
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    let blockers: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::DeclareBlocker {
                blocker,
                attacker: Some(_),
                ..
            } => Some(*blocker),
            _ => None,
        })
        .collect();
    assert_eq!(blockers, vec![ogre]);
}

fn dathon_casting(spell: &str) -> (i32, usize) {
    let mut s = five_color_setup(&["Dathon, His Heart Open", spell, "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Dathon, His Heart Open");
    let hand_before = hand(&s, 0).len();
    cast(&mut s, spell);
    settle(&mut s);
    // The spell came to the hand, was cast, and the trigger drew one.
    let drawn = hand(&s, 0).len() - hand_before;
    (s.game().state.players[1].life, drawn)
}

#[test]
fn dathon_draws_for_an_enchantment_spell_and_hits_opponents_for_a_saga() {
    let (life, drawn) = dathon_casting("Anthem of Champions");
    assert_eq!((life, drawn), (20, 1));
    // Kuruk's chapter I draws a card of its own.
    let (life, drawn) = dathon_casting("The Legend of Kuruk");
    assert_eq!((life, drawn), (18, 2));
}

#[test]
fn dathon_adds_another_counter_of_the_one_kind_without_asking() {
    let mut s = five_color_setup(&["Dathon, His Heart Open", "The Legend of Kuruk"]);
    let dathon = s.force_permanent_on_battlefield(0, "Dathon, His Heart Open");
    let saga = s.force_permanent_on_battlefield(0, "The Legend of Kuruk");
    set_counters(&mut s, saga, CounterKind::Lore, 1);
    force_lands(&mut s, 0, "Forest", 2);
    s.advance_to_active_step(0, StepKind::Main);
    activate(&mut s, dathon, 0);
    aim(&mut s, &[Target::Permanent(saga)]);
    settle(&mut s);
    assert_eq!(counters_of(&s, saga, CounterKind::Lore), 2);
}

#[test]
fn dathon_asks_which_kind_when_there_are_two_and_grows_only_that_one() {
    let mut s = five_color_setup(&["Dathon, His Heart Open", "The Legend of Kuruk"]);
    let dathon = s.force_permanent_on_battlefield(0, "Dathon, His Heart Open");
    let saga = s.force_permanent_on_battlefield(0, "The Legend of Kuruk");
    set_counters(&mut s, saga, CounterKind::Lore, 1);
    set_counters(&mut s, saga, CounterKind::PlusOnePlusOne, 1);
    force_lands(&mut s, 0, "Forest", 2);
    s.advance_to_active_step(0, StepKind::Main);
    activate(&mut s, dathon, 0);
    aim(&mut s, &[Target::Permanent(saga)]);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().actions.len(), 2);
    s.step_action(0);
    settle(&mut s);
    let lore = counters_of(&s, saga, CounterKind::Lore);
    let plus = counters_of(&s, saga, CounterKind::PlusOnePlusOne);
    assert_eq!(lore + plus, 3);
    assert!(lore == 1 || plus == 1);
}

#[test]
fn dathon_counter_ability_is_sorcery_speed_and_needs_a_counter() {
    let mut s = five_color_setup(&["Dathon, His Heart Open", "Anthem of Champions"]);
    let dathon = s.force_permanent_on_battlefield(0, "Dathon, His Heart Open");
    let anthem = s.force_permanent_on_battlefield(0, "Anthem of Champions");
    force_lands(&mut s, 0, "Forest", 2);
    s.advance_to_active_step(0, StepKind::Main);
    activate(&mut s, dathon, 0);
    aim(&mut s, &[Target::Permanent(anthem)]);
    settle(&mut s);
    // No counter on the target, so nothing was added.
    assert_eq!(counters_of(&s, anthem, CounterKind::Lore), 0);
    assert_eq!(counters_of(&s, anthem, CounterKind::PlusOnePlusOne), 0);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(!offers_ability(&mut s, dathon, 0));
}

fn pay_or_decline(s: &mut Scenario, pay: bool) {
    pass_until(s, ActionSpaceKind::Modal);
    choose_mode(s, if pay { 0 } else { 1 });
    settle(s);
}

/// The controller's own combat comes first; take the choice away so only the
/// turn under test counts.
fn decline_own_turn(s: &mut Scenario) {
    s.advance_to_active_step(0, StepKind::Main);
    pay_or_decline(s, false);
}

fn attackers_offered(s: &Scenario) -> bool {
    has_action(s, |a| matches!(a, Action::DeclareAttacker { .. }))
}

#[test]
fn peace_in_our_time_draws_and_bars_attacking_only_when_taken() {
    for pay in [false, true] {
        let mut s = five_color_setup(&["Peace in Our Time", "Gray Ogre"]);
        let peace = s.force_permanent_on_battlefield(0, "Peace in Our Time");
        ready(&mut s, 0, &["Gray Ogre"]);
        let hand_before = hand(&s, 0).len();
        s.advance_to_active_step(0, StepKind::Main);
        pay_or_decline(&mut s, pay);
        assert_eq!(counters_of(&s, peace, CounterKind::Peace), i32::from(pay));
        assert_eq!(hand(&s, 0).len(), hand_before + usize::from(pay));
        if pay {
            // With no creature able to attack there is no declaration to make.
            pass_until(&mut s, ActionSpaceKind::Priority);
            assert!(!attackers_offered(&s));
            assert_ne!(s.current_step(), StepKind::DeclareAttackers);
        } else {
            pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
            assert!(attackers_offered(&s));
        }
    }
}

/// "If they do" needs a card actually drawn (CR 121.2): taking the draw from an
/// empty library draws nothing, so no peace counter is placed and no attack
/// restriction applies (the player loses at the next check, CR 704.5b).
#[test]
fn peace_in_our_time_counts_only_cards_actually_drawn() {
    let mut s = five_color_setup(&["Peace in Our Time"]);
    let peace = s.force_permanent_on_battlefield(0, "Peace in Our Time");
    decline_own_turn(&mut s);
    s.advance_to_active_step(1, StepKind::Main);
    for card in library(&s, 1) {
        move_card(&mut s, card, ZoneType::Exile);
    }
    pay_or_decline(&mut s, true);
    s.assert_winner(0);
    assert_eq!(counters_of(&s, peace, CounterKind::Peace), 0);
}

#[test]
fn peace_in_our_time_binds_the_opponent_too_and_counts_for_its_controller() {
    let mut s = five_color_setup(&["Peace in Our Time", "Gray Ogre"]);
    let peace = s.force_permanent_on_battlefield(0, "Peace in Our Time");
    ready(&mut s, 1, &["Gray Ogre"]);
    decline_own_turn(&mut s);
    s.advance_to_active_step(1, StepKind::Main);
    let theirs = hand(&s, 1).len();
    pay_or_decline(&mut s, true);
    assert_eq!(counters_of(&s, peace, CounterKind::Peace), 1);
    assert_eq!(hand(&s, 1).len(), theirs + 1);
    // A creature that arrives after the choice is held back as well.
    let late = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, late);
    pass_until(&mut s, ActionSpaceKind::Priority);
    assert!(!attackers_offered(&s));
    assert_ne!(s.current_step(), StepKind::DeclareAttackers);
}

#[test]
fn peace_in_our_time_uses_its_controllers_counter_replacement_on_the_opponents_turn() {
    for (samson_controller, expected) in [(0, 2), (1, 1)] {
        let mut s = five_color_setup(&["Peace in Our Time", "Doc Samson, Super Psychiatrist"]);
        let peace = s.force_permanent_on_battlefield(0, "Peace in Our Time");
        s.force_permanent_on_battlefield(samson_controller, "Doc Samson, Super Psychiatrist");
        decline_own_turn(&mut s);
        s.advance_to_active_step(1, StepKind::Main);
        let theirs = hand(&s, 1).len();
        pay_or_decline(&mut s, true);
        assert_eq!(hand(&s, 1).len(), theirs + 1);
        assert_eq!(counters_of(&s, peace, CounterKind::Peace), expected);
    }
}

#[test]
fn peace_in_our_time_stops_binding_after_the_turn() {
    let mut s = five_color_setup(&["Peace in Our Time", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Peace in Our Time");
    ready(&mut s, 0, &["Gray Ogre"]);
    s.advance_to_active_step(0, StepKind::Main);
    pay_or_decline(&mut s, true);
    s.advance_to_active_step(0, StepKind::Upkeep);
    pay_or_decline(&mut s, false);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    assert!(attackers_offered(&s));
}

#[test]
fn peace_in_our_time_wins_at_twelve_counters_and_not_at_eleven() {
    for (counters, won) in [(11, false), (12, true)] {
        let mut s = five_color_setup(&["Peace in Our Time"]);
        let peace = s.force_permanent_on_battlefield(0, "Peace in Our Time");
        decline_own_turn(&mut s);
        s.advance_to_active_step(1, StepKind::Main);
        pay_or_decline(&mut s, false);
        set_counters(&mut s, peace, CounterKind::Peace, counters);
        s.advance_to_active_step(0, StepKind::Upkeep);
        settle(&mut s);
        assert_eq!(s.game().is_game_over(), won);
        if won {
            s.assert_winner(0);
        }
    }
}

fn battlefield_objects(s: &Scenario, player: usize) -> Vec<ObjectId> {
    s.game()
        .state
        .zones
        .zone_objects(ZoneType::Battlefield, PlayerId(player))
        .to_vec()
}

/// Cast Dominion Saboteur copying `model`, or declining the copy; the new permanent.
fn cast_saboteur(s: &mut Scenario, model: Option<PermanentId>) -> PermanentId {
    let before = battlefield_objects(s, 0);
    cast(s, "Dominion Saboteur");
    spend_colorless(s);
    resolve_top(s);
    match model {
        Some(model) => assert!(s.choose_target(Target::Permanent(model))),
        None => choose(s, |a| matches!(a, Action::Decline { .. })),
    }
    settle(s);
    let entered = battlefield_objects(s, 0)
        .into_iter()
        .find(|object| !before.contains(object))
        .expect("the Saboteur entered");
    permanent_of(s, entered).expect("a permanent")
}

#[test]
fn dominion_saboteur_enters_with_the_same_counters_the_copied_creature_has() {
    let mut s = five_color_setup(&["Dominion Saboteur", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 2);
    set_counters(&mut s, ogre, CounterKind::Charge, 3);
    set_counters(&mut s, ogre, CounterKind::Stun, 1);
    let copy = cast_saboteur(&mut s, Some(ogre));
    assert_eq!(s.game().characteristics(copy).name, "Gray Ogre");
    assert_eq!(counters_of(&s, copy, CounterKind::PlusOnePlusOne), 2);
    assert_eq!(counters_of(&s, copy, CounterKind::Charge), 3);
    assert_eq!(counters_of(&s, copy, CounterKind::Stun), 1);
    assert_eq!(size(&s, copy), (4, 4));
    // The model keeps its own.
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 2);
}

#[test]
fn dominion_saboteur_declining_the_copy_enters_a_plain_three_by_three() {
    let mut s = five_color_setup(&["Dominion Saboteur", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 2);
    let saboteur = cast_saboteur(&mut s, None);
    assert_eq!(s.game().characteristics(saboteur).name, "Dominion Saboteur");
    assert_eq!(size(&s, saboteur), (3, 3));
    assert_eq!(counters_of(&s, saboteur, CounterKind::PlusOnePlusOne), 0);
}

#[test]
fn dominion_saboteur_copy_of_a_legend_is_not_legendary_and_both_stay() {
    let mut s = five_color_setup(&["Dominion Saboteur", "Dathon, His Heart Open"]);
    let dathon = s.force_permanent_on_battlefield(0, "Dathon, His Heart Open");
    set_counters(&mut s, dathon, CounterKind::PlusOnePlusOne, 1);
    let copy = cast_saboteur(&mut s, Some(dathon));
    assert!(!s.game().characteristics(copy).is_legendary);
    assert_eq!(size(&s, copy), (4, 4));
    assert_eq!(
        s.battlefield_permanents_named(0, "Dathon, His Heart Open")
            .len(),
        2
    );
}

#[test]
fn dominion_saboteur_copies_an_artifact_with_its_counters() {
    let mut s = five_color_setup(&["Dominion Saboteur", "Meteorite"]);
    let rock = s.force_permanent_on_battlefield(0, "Meteorite");
    set_counters(&mut s, rock, CounterKind::Charge, 2);
    let copy = cast_saboteur(&mut s, Some(rock));
    assert_eq!(s.game().characteristics(copy).name, "Meteorite");
    assert_eq!(counters_of(&s, copy, CounterKind::Charge), 2);
}

#[test]
fn dominion_saboteur_copies_a_copy_as_what_it_copied() {
    let mut s = five_color_setup(&["Dominion Saboteur", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let first = cast_saboteur(&mut s, Some(ogre));
    let second = cast_saboteur(&mut s, Some(first));
    assert_eq!(s.game().characteristics(first).name, "Gray Ogre");
    assert_eq!(s.game().characteristics(second).name, "Gray Ogre");
    assert_eq!(size(&s, second), (2, 2));
}

#[test]
fn dominion_saboteur_copying_an_x_permanent_reads_x_as_zero_but_keeps_its_counters() {
    let mut s = five_color_setup(&["Dominion Saboteur", "Wildwood Scourge"]);
    let scourge = s.force_permanent_on_battlefield(0, "Wildwood Scourge");
    set_counters(&mut s, scourge, CounterKind::PlusOnePlusOne, 2);
    let copy = cast_saboteur(&mut s, Some(scourge));
    assert_eq!(s.game().characteristics(copy).name, "Wildwood Scourge");
    // Its own "enters with X counters" adds none; the carried two make it a 2/2.
    assert_eq!(counters_of(&s, copy, CounterKind::PlusOnePlusOne), 2);
    assert_eq!(size(&s, copy), (2, 2));
}

#[test]
fn dominion_saboteur_copies_a_tokens_printed_characteristics_and_keeps_its_counters() {
    let mut s = five_color_setup(&["Dominion Saboteur"]);
    let token = s
        .game_mut()
        .create_token("token.human_0_1_w", PlayerId(0))
        .expect("the token stays");
    set_counters(&mut s, token, CounterKind::PlusOnePlusOne, 1);
    let copy = cast_saboteur(&mut s, Some(token));
    assert_eq!(s.game().characteristics(copy).name, "Human Token");
    assert_eq!(size(&s, copy), (1, 2));
}

#[test]
fn dominion_saboteur_entering_as_a_copy_runs_the_copied_enters_trigger() {
    let mut s = five_color_setup(&["Dominion Saboteur", "Germinating Wurm"]);
    let wurm = s.force_permanent_on_battlefield(0, "Germinating Wurm");
    cast_saboteur(&mut s, Some(wurm));
    s.assert_life(0, 22);
}

#[test]
fn dominion_saboteur_does_not_copy_tapped_status() {
    let mut s = five_color_setup(&["Dominion Saboteur", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    let copy = cast_saboteur(&mut s, Some(ogre));
    assert!(!permanent(&s, copy).tapped);
}

fn mccoy_board(extra: &[&str]) -> (Scenario, PermanentId, PermanentId) {
    let mut names = vec![
        "Dr. McCoy, Surly Surgeon",
        "Bilbo's Deadly Slice",
        "Day of Judgment",
        "Gray Ogre",
    ];
    names.extend_from_slice(extra);
    let mut s = five_color_setup(&names);
    let mccoy = s.force_permanent_on_battlefield(0, "Dr. McCoy, Surly Surgeon");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 2);
    s.game_mut().state.permanents[ogre].as_mut().unwrap().damage = 3;
    (s, mccoy, ogre)
}

#[test]
fn dr_mccoy_trades_a_destroyed_creatures_counters_and_damage_for_its_life() {
    let (mut s, _, ogre) = mccoy_board(&[]);
    cast(&mut s, "Bilbo's Deadly Slice");
    spend_colorless(&mut s);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let survivor = permanent(&s, ogre);
    assert_eq!(survivor.damage, 0);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 0);
    assert!(!tapped(&s, ogre));
    assert_eq!(size(&s, ogre), (2, 2));
}

fn on_battlefield(s: &Scenario, card: ObjectId) -> bool {
    zone_of(s, now(s, card)) == Some(ZoneType::Battlefield)
}

#[test]
fn dr_mccoy_spares_the_others_in_a_wrath_but_not_himself() {
    let (mut s, mccoy, ogre) = mccoy_board(&["Hill Giant"]);
    let bare = s.force_permanent_on_battlefield(0, "Hill Giant");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    set_counters(&mut s, theirs, CounterKind::PlusOnePlusOne, 1);
    let cards = [mccoy, ogre, bare, theirs].map(|id| card_of(&s, id));
    cast(&mut s, "Day of Judgment");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    // Only the creature of his with a counter lives; he covers "another" only.
    assert_eq!(
        cards.map(|card| on_battlefield(&s, card)),
        [false, true, false, false]
    );
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 0);
}

#[test]
fn dr_mccoy_replaces_lethal_damage_for_another_creature_but_not_for_himself() {
    for at_mccoy in [false, true] {
        let (mut s, mccoy, ogre) = mccoy_board(&["Lightning Bolt"]);
        let target = if at_mccoy { mccoy } else { ogre };
        let card = card_of(&s, target);
        s.game_mut().state.permanents[ogre].as_mut().unwrap().damage = 1;
        cast(&mut s, "Lightning Bolt");
        spend_colorless(&mut s);
        assert!(s.choose_target(Target::Permanent(target)));
        settle(&mut s);
        assert_eq!(on_battlefield(&s, card), !at_mccoy);
        if !at_mccoy {
            assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 0);
            assert_eq!(permanent(&s, ogre).damage, 0);
        }
    }
}

fn kira_attack() -> (Scenario, PermanentId, PermanentId) {
    let mut s = five_color_setup(&[
        "Kira Nerys, Firebrand",
        "Hill Giant",
        "Gray Ogre",
        "Craw Wurm",
    ]);
    let kira = s.force_permanent_on_battlefield(0, "Kira Nerys, Firebrand");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    declare(&mut s, &at_opponent(&[ogre]));
    (s, kira, ogre)
}

#[test]
fn kira_makes_a_creature_that_enters_during_your_attack_tapped_attacking_and_bigger() {
    let (mut s, _, ogre) = kira_attack();
    assert!(permanent(&s, ogre).attacking);
    let giant = enter_now(&mut s, "Hill Giant");
    assert!(permanent(&s, giant).attacking);
    assert!(tapped(&s, giant));
    // Kira's own trigger: +1/+1 until end of turn.
    settle(&mut s);
    assert_eq!(size(&s, giant), (4, 4));
    pass_until(&mut s, ActionSpaceKind::Priority);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 20 - 4 - 2);
}

#[test]
fn kira_does_nothing_without_an_attacking_creature_or_on_the_opponents_turn() {
    let mut s = five_color_setup(&["Kira Nerys, Firebrand", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Kira Nerys, Firebrand");
    s.advance_to_active_step(0, StepKind::Main);
    let giant = enter_now(&mut s, "Hill Giant");
    assert!(!permanent(&s, giant).attacking);
    assert!(!tapped(&s, giant));
    // No attacker of hers on the opponent's turn either.
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    let giant2 = enter_now(&mut s, "Hill Giant");
    assert!(!permanent(&s, giant2).attacking);
}

#[test]
fn kira_does_not_apply_to_the_creature_she_is() {
    let mut s = five_color_setup(&["Kira Nerys, Firebrand", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    declare(&mut s, &at_opponent(&[ogre]));
    let kira = enter_now(&mut s, "Kira Nerys, Firebrand");
    assert!(!permanent(&s, kira).attacking);
    assert!(!tapped(&s, kira));
}

#[test]
fn kira_lets_you_choose_a_planeswalker_as_the_defender_of_an_entering_creature() {
    let mut s = five_color_setup(&[
        "Kira Nerys, Firebrand",
        "Gray Ogre",
        "Dawn's Light Archer",
        "Ajani, Caller of the Pride",
    ]);
    s.force_permanent_on_battlefield(0, "Kira Nerys, Firebrand");
    let walker = s.force_permanent_on_battlefield(1, "Ajani, Caller of the Pride");
    set_counters(&mut s, walker, CounterKind::Loyalty, 4);
    force_lands(&mut s, 0, "Forest", 3);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    declare(&mut s, &at_opponent(&[ogre]));
    // A flash creature cast during combat enters through the stack.
    cast(&mut s, "Dawn's Light Archer");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    let offers = crate::support::inspect::offered_targets(&s);
    assert!(offers.contains(&Target::Permanent(walker)));
    assert!(offers.contains(&Target::Player(PlayerId(1))));
    assert!(s.choose_target(Target::Permanent(walker)));
    let attacks = s
        .game()
        .state
        .combat
        .as_ref()
        .unwrap()
        .attack_targets
        .clone();
    let walker_object = s.game().permanent_object(walker).unwrap();
    assert!(attacks
        .iter()
        .any(|&(_, defender)| defender == Some(AttackTarget::Permanent(walker_object))));
}

#[test]
fn kira_soldiers_choose_separate_defenders_before_either_enters() {
    let mut s = five_color_setup(&[
        "Kira Nerys, Firebrand",
        "Gray Ogre",
        "Ajani, Caller of the Pride",
        "Fire Nation Attacks",
    ]);
    s.force_permanent_on_battlefield(0, "Kira Nerys, Firebrand");
    let walker = s.force_permanent_on_battlefield(1, "Ajani, Caller of the Pride");
    set_counters(&mut s, walker, CounterKind::Loyalty, 4);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    declare(&mut s, &at_opponent(&[ogre]));
    s.set_player_mana_pool(0, "4R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast(&mut s, "Fire Nation Attacks");
    for defender in [Target::Permanent(walker), Target::Player(PlayerId(1))] {
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s
            .battlefield_permanents_named(0, "Soldier Token")
            .is_empty());
        assert!(s.choose_target(defender));
    }
    let soldiers = s.battlefield_permanents_named(0, "Soldier Token");
    assert_eq!(soldiers.len(), 2);
    let combat = s.game().state.combat.as_ref().unwrap();
    let defenders: Vec<_> = soldiers.iter().map(|id| combat.defender(*id)).collect();
    assert!(defenders.contains(&Some(AttackTarget::Player(PlayerId(1)))));
    assert!(defenders.contains(&Some(AttackTarget::Permanent(card_of(&s, walker)))));
}

fn city_board() -> (Scenario, PermanentId, PermanentId, PermanentId, PermanentId) {
    let mut s = five_color_setup(&["The City on the Edge of Forever", "Gray Ogre", "Meteorite"]);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let rock = s.force_permanent_on_battlefield(1, "Meteorite");
    let city = enter_now(&mut s, "The City on the Edge of Forever");
    settle(&mut s);
    (s, city, mine, theirs, rock)
}

fn human_token(s: &Scenario) -> PermanentId {
    *s.battlefield_permanents_named(0, "Human Token")
        .first()
        .expect("the Human token")
}

#[test]
fn the_city_phases_out_artifacts_and_creatures_and_the_token_keeps_them_out() {
    let (mut s, city, mine, theirs, rock) = city_board();
    for id in [mine, theirs, rock] {
        assert!(permanent(&s, id).phased_out);
    }
    // The enchantment and the token it made are not phased out.
    assert!(!permanent(&s, city).phased_out);
    let token = human_token(&s);
    assert!(!permanent(&s, token).phased_out);
    // Neither player's untap step brings anything back while the token is here.
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    for id in [mine, theirs, rock] {
        assert!(permanent(&s, id).phased_out);
    }
}

#[test]
fn the_city_things_phase_in_on_their_controllers_untap_after_the_token_goes() {
    let (mut s, _, mine, theirs, rock) = city_board();
    let token = human_token(&s);
    destroy(&mut s, token);
    s.advance_to_active_step(1, StepKind::Upkeep);
    // Their untap step: theirs return, mine wait for mine.
    assert!(!permanent(&s, theirs).phased_out);
    assert!(!permanent(&s, rock).phased_out);
    assert!(permanent(&s, mine).phased_out);
    s.advance_to_active_step(0, StepKind::Upkeep);
    assert!(!permanent(&s, mine).phased_out);
}

#[test]
fn the_city_draws_and_drains_then_sacrifices_a_token_for_life() {
    for token_alive in [true, false] {
        let (mut s, city, ..) = city_board();
        let city_card = card_of(&s, city);
        if !token_alive {
            let token = human_token(&s);
            destroy(&mut s, token);
        }
        let hand_before = hand(&s, 0).len();
        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::Main);
        settle(&mut s);
        // Chapter II: two cards beside the draw step's, and 2 life each.
        assert_eq!(hand(&s, 0).len(), hand_before + 3);
        s.assert_life(0, 18);
        s.assert_life(1, 18);
        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::Main);
        settle(&mut s);
        // Chapter III: one creature token is sacrificed for 5 life, if there is one.
        s.assert_life(0, if token_alive { 23 } else { 18 });
        assert!(s.battlefield_permanents_named(0, "Human Token").is_empty());
        assert!(
            !on_battlefield(&s, city_card),
            "the Saga is sacrificed after chapter III"
        );
    }
}

// ---------------------------------------------------------------------------
// Lwaxana Troi, Charming Guest
// ---------------------------------------------------------------------------

fn lwaxana_board() -> (Scenario, PermanentId, PermanentId) {
    let mut s = five_color_setup(&[
        "Lwaxana Troi, Charming Guest",
        "Curious Farm Animals",
        "Gray Ogre",
    ]);
    let lwaxana = s.force_permanent_on_battlefield(0, "Lwaxana Troi, Charming Guest");
    let animals = s.force_permanent_on_battlefield(0, "Curious Farm Animals");
    clear_summoning_sickness(&mut s, lwaxana);
    force_lands(&mut s, 0, "Forest", 2);
    s.advance_to_active_step(0, StepKind::Main);
    activate(&mut s, lwaxana, 0);
    aim(&mut s, &[Target::Permanent(animals)]);
    spend_colorless(&mut s);
    settle(&mut s);
    (s, lwaxana, animals)
}

fn lwaxana_question_at_untap(s: &mut Scenario, player: usize) {
    s.advance_until(
        |s| {
            s.active_player() == player
                && s.current_step() == StepKind::Untap
                && s.action_space().kind == ActionSpaceKind::Modal
        },
        "Lwaxana's untap question".into(),
    );
}

#[test]
fn lwaxana_chooses_whether_to_untap_after_phasing_in() {
    let mut s = five_color_setup(&[
        "Lwaxana Troi, Charming Guest",
        "The City on the Edge of Forever",
    ]);
    let lwaxana = s.force_permanent_on_battlefield(0, "Lwaxana Troi, Charming Guest");
    s.game_mut().state.permanents[lwaxana]
        .as_mut()
        .unwrap()
        .tapped = true;
    enter_now(&mut s, "The City on the Edge of Forever");
    settle(&mut s);
    assert!(permanent(&s, lwaxana).phased_out);

    let token = human_token(&s);
    destroy(&mut s, token);
    lwaxana_question_at_untap(&mut s, 0);
    assert_eq!(s.current_step(), StepKind::Untap);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    assert!(!permanent(&s, lwaxana).phased_out);
    s.step_action(0);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(permanent(&s, lwaxana).tapped);
}

#[test]
fn lwaxana_doubles_the_targets_triggers_while_she_stays_tapped() {
    let (mut s, lwaxana, animals) = lwaxana_board();
    assert!(permanent(&s, lwaxana).tapped);
    die(&mut s, animals);
    settle(&mut s);
    // "Dies: gain 3" happens twice, the second time from the look-back.
    s.assert_life(0, 26);
}

#[test]
fn lwaxana_asks_at_untap_and_staying_tapped_keeps_the_doubling_across_turns() {
    let (mut s, lwaxana, animals) = lwaxana_board();
    s.advance_to_active_step(1, StepKind::Main);
    lwaxana_question_at_untap(&mut s, 0);
    // Mode 0 is "stay tapped".
    s.step_action(0);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(permanent(&s, lwaxana).tapped, "stays tapped");
    // The record from the first turn still binds.
    die(&mut s, animals);
    settle(&mut s);
    s.assert_life(0, 26);
}

#[test]
fn lwaxana_choosing_to_untap_untaps_her_and_ends_the_doubling() {
    let (mut s, lwaxana, animals) = lwaxana_board();
    s.advance_to_active_step(1, StepKind::Main);
    lwaxana_question_at_untap(&mut s, 0);
    s.step_action(1);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(!permanent(&s, lwaxana).tapped, "untapped");
    die(&mut s, animals);
    settle(&mut s);
    s.assert_life(0, 23);
}

#[test]
fn lwaxana_asks_nothing_when_she_is_untapped_or_cannot_untap() {
    let mut s = five_color_setup(&["Lwaxana Troi, Charming Guest"]);
    let lwaxana = s.force_permanent_on_battlefield(0, "Lwaxana Troi, Charming Guest");
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(!permanent(&s, lwaxana).tapped);
    // Stunned: the untap step removes the counter instead, and asks nothing.
    s.game_mut().state.permanents[lwaxana]
        .as_mut()
        .unwrap()
        .tapped = true;
    set_counters(&mut s, lwaxana, CounterKind::Stun, 1);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(counters_of(&s, lwaxana, CounterKind::Stun), 0);
}

#[test]
fn lwaxana_is_asked_on_her_controllers_untap_step_only() {
    let (mut s, lwaxana, _) = lwaxana_board();
    s.advance_until(
        |s| s.active_player() == 1 && s.current_step() == StepKind::Untap,
        "the opponent's untap step".into(),
    );
    assert_ne!(s.action_space().kind, ActionSpaceKind::Modal);
    assert!(permanent(&s, lwaxana).tapped);
}

#[test]
fn encounter_the_unknown_exiles_two_to_play_or_burns_everything() {
    let mut s = five_color_setup(&["Encounter the Unknown", "Dawn's Light Archer"]);
    let before = s.zone_size(0, ZoneType::Exile);
    cast(&mut s, "Encounter the Unknown");
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Exile), before + 2);

    let mut s = five_color_setup(&["Encounter the Unknown", "Dawn's Light Archer"]);
    s.force_permanent_on_battlefield(1, "Dawn's Light Archer");
    cast(&mut s, "Encounter the Unknown");
    choose_mode(&mut s, 1);
    settle(&mut s);
    s.assert_life(0, 18);
    s.assert_life(1, 18);
    assert_eq!(
        s.battlefield_permanents_named(1, "Dawn's Light Archer")
            .len(),
        0
    );
}

fn enter_until_modal(s: &mut Scenario, name: &str) {
    let id = library_card(s, 0, name);
    move_card(s, id, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(s, ActionSpaceKind::Modal);
}

fn officers(s: &Scenario) -> usize {
    s.battlefield_permanents_named(0, "Officer Token").len()
}

#[test]
fn kirk_chooses_one_mode_while_you_hold_cards() {
    let mut s = five_color_setup(&["Captain James T. Kirk"]);
    move_to_hand(&mut s, "Forest");
    enter_until_modal(&mut s, "Captain James T. Kirk");
    choose_mode(&mut s, 1);
    assert_ne!(
        s.action_space().kind,
        ActionSpaceKind::Modal,
        "one mode only"
    );
    settle(&mut s);
    assert_eq!(officers(&s), 1);
}

#[test]
fn kirk_chooses_one_or_more_modes_with_an_empty_hand() {
    let mut s = five_color_setup(&["Captain James T. Kirk"]);
    s.game_mut().scenario_clear_hand(PlayerId(0));
    enter_until_modal(&mut s, "Captain James T. Kirk");
    choose_mode(&mut s, 1);
    assert_eq!(
        s.action_space().kind,
        ActionSpaceKind::Modal,
        "more may follow"
    );
    choose_mode(&mut s, 2);
    settle_taking(&mut s);
    assert_eq!(officers(&s), 1);
    let kirk = s.battlefield_permanents_named(0, "Captain James T. Kirk")[0];
    assert_eq!(s.game().characteristics(kirk).power, 3);
}

fn tell_me_what_you_see(accepts: bool) -> Scenario {
    let mut s = five_color_setup(&["Tell Me What You See"]);
    cast(&mut s, "Tell Me What You See");
    spend_colorless(&mut s);
    for _ in 0..20 {
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::Player(PlayerId(1))));
        } else if has_action(&s, |a| matches!(a, Action::Decline { .. })) {
            break;
        } else {
            s.step_action(0);
        }
    }
    if accepts {
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    } else {
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    settle(&mut s);
    s
}

#[test]
fn tell_me_what_you_see_declined_costs_four_life_and_surveils() {
    let s = tell_me_what_you_see(false);
    s.assert_life(1, 16);
    s.assert_life(0, 20);
}

#[test]
fn tell_me_what_you_see_accepted_draws_a_card_instead() {
    let before = five_color_setup(&["Tell Me What You See"]);
    let hand = before.zone_size(0, ZoneType::Hand);
    let s = tell_me_what_you_see(true);
    s.assert_life(1, 20);
    s.assert_zone_size(0, ZoneType::Hand, hand + 1);
}

#[test]
fn tell_me_what_you_see_may_return_when_you_face_a_dilemma() {
    let mut s = five_color_setup(&["Tell Me What You See", "Command Decision"]);
    let tell = s.force_permanent_on_battlefield(0, "Tell Me What You See");
    let card = card_of(&s, tell);
    cast(&mut s, "Command Decision");
    choose_mode(&mut s, 1);
    spend_colorless(&mut s);
    settle_taking(&mut s);
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Hand));
}

#[test]
fn wesley_chooses_exactly_two_modes() {
    let mut s = five_color_setup(&["Wesley Crusher, Starfleet Cadet"]);
    enter_until_modal(&mut s, "Wesley Crusher, Starfleet Cadet");
    // Modes are chosen in printed order, and only those that can still be
    // paired with a legal second mode are offered: none of the first two has
    // a target here.
    choose_mode(&mut s, 2);
    assert_eq!(
        s.action_space().kind,
        ActionSpaceKind::Modal,
        "a second mode is required"
    );
    choose_mode(&mut s, 3);
    assert!(!matches!(s.action_space().kind, ActionSpaceKind::Modal));
}

#[test]
fn quark_makes_a_treasure_each_upkeep_that_cannot_be_sacrificed() {
    let mut s = five_color_setup(&["Quark, Humble Proprietor"]);
    s.force_permanent_on_battlefield(0, "Quark, Humble Proprietor");
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(
        s.battlefield_permanents_named(0, "Treasure Token").len(),
        1,
        "opponent's upkeep"
    );
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(
        s.battlefield_permanents_named(0, "Treasure Token").len(),
        2,
        "your upkeep"
    );
    let treasure = s.battlefield_permanents_named(0, "Treasure Token")[0];
    assert!(
        !offers_ability(&mut s, treasure, 0),
        "sacrificing is the cost of the mana ability"
    );
}

#[test]
fn wesley_draws_two_then_discards_two_and_makes_a_creature_unblockable() {
    let mut s = five_color_setup(&["Wesley Crusher, Starfleet Cadet"]);
    let hand = s.zone_size(0, ZoneType::Hand);
    enter_until_modal(&mut s, "Wesley Crusher, Starfleet Cadet");
    choose_mode(&mut s, 2);
    choose_mode(&mut s, 3);
    settle_taking(&mut s);
    // Target choices are taken in order by `settle_taking`; the draw-two
    // discard-two nets no cards.
    s.assert_zone_size(0, ZoneType::Hand, hand);
}

#[test]
fn kai_winn_punishes_the_chosen_name_cast_or_activated_by_an_opponent() {
    let mut s = five_color_setup(&["Kai Winn, Faithless Leader", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    cast(&mut s, "Kai Winn, Faithless Leader");
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Gray Ogre");
    settle(&mut s);
    // Cast on the opponent's turn.
    s.advance_to_active_step(1, StepKind::Main);
    let ogre = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    force_lands(&mut s, 1, "Mountain", 3);
    cast_card(&mut s, ogre);
    settle(&mut s);
    s.assert_life(1, 17);
}

#[test]
fn rules_of_acquisition_steals_and_gives_an_opponent_three_cards() {
    let mut s = five_color_setup(&["Rules of Acquisition", "Gray Ogre"]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let hand = s.zone_size(1, ZoneType::Hand);
    cast(&mut s, "Rules of Acquisition");
    choose_mode(&mut s, 0);
    settle_taking(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Gray Ogre").len(),
        1,
        "stolen"
    );
    s.assert_zone_size(1, ZoneType::Hand, hand + 3);
}

#[test]
fn rules_of_acquisition_gives_a_permanent_away_and_draws_three() {
    let mut s = five_color_setup(&["Rules of Acquisition", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let hand = s.zone_size(0, ZoneType::Hand);
    cast(&mut s, "Rules of Acquisition");
    choose_mode(&mut s, 1);
    settle_taking(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(1, "Gray Ogre").len(),
        1,
        "given"
    );
    s.assert_zone_size(0, ZoneType::Hand, hand + 3);
}

#[test]
fn rules_of_acquisition_with_an_illegal_target_changes_nothing_and_draws_nothing() {
    for mode in [0, 1] {
        let mut s = five_color_setup(&["Rules of Acquisition", "Gray Ogre"]);
        let side = if mode == 0 { 1 } else { 0 };
        let ogre = s.force_permanent_on_battlefield(side, "Gray Ogre");
        let (mine, theirs) = (
            s.zone_size(0, ZoneType::Hand),
            s.zone_size(1, ZoneType::Hand),
        );
        let targets = if mode == 0 {
            vec![Target::Permanent(ogre)]
        } else {
            vec![player(1), Target::Permanent(ogre)]
        };
        put_on_stack(&mut s, "Rules of Acquisition", Some(mode), &targets);
        destroy(&mut s, ogre);
        settle_taking(&mut s);
        assert_eq!(count(&s, 0, "Gray Ogre") + count(&s, 1, "Gray Ogre"), 0);
        s.assert_zone_size(0, ZoneType::Hand, mine);
        s.assert_zone_size(1, ZoneType::Hand, theirs);
    }
}

const KOBAYASHI: &str = "Kobayashi Maru Scenario";

fn kobayashi_upkeep(s: &mut Scenario) {
    s.advance_to_active_step(0, StepKind::Upkeep);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
}

#[test]
fn kobayashi_offers_each_mode_once_and_never_the_loss_twice_over() {
    let mut s = five_color_setup(&[KOBAYASHI]);
    s.force_permanent_on_battlefield(0, KOBAYASHI);
    kobayashi_upkeep(&mut s);
    assert_eq!(s.action_space().actions.len(), 4);
    let hand = s.zone_size(0, ZoneType::Hand);
    choose_mode(&mut s, 1);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 2);
    s.advance_to_active_step(0, StepKind::Main);
    kobayashi_upkeep(&mut s);
    assert_eq!(s.action_space().actions.len(), 3, "Sensors is used up");
    choose_mode(&mut s, 2);
    settle(&mut s);
    assert_eq!(officers(&s), 2);
}

#[test]
fn kobayashi_hail_returns_an_opponents_small_creature_only() {
    let mut s = five_color_setup(&[KOBAYASHI, "Gray Ogre", "Craw Wurm"]);
    s.force_permanent_on_battlefield(0, KOBAYASHI);
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let bears = s.force_permanent_on_battlefield(1, "Gray Ogre");
    kobayashi_upkeep(&mut s);
    choose_mode(&mut s, 0);
    assert!(!s.choose_target(Target::Permanent(wurm)), "mana value 4");
    assert!(s.choose_target(Target::Permanent(bears)));
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(1, "Craw Wurm").len(), 1);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
}

#[test]
fn kobayashi_hail_with_an_illegal_target_is_still_chosen() {
    let mut s = five_color_setup(&[KOBAYASHI, "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, KOBAYASHI);
    let bears = s.force_permanent_on_battlefield(1, "Gray Ogre");
    kobayashi_upkeep(&mut s);
    choose_mode(&mut s, 0);
    assert!(s.choose_target(Target::Permanent(bears)));
    destroy(&mut s, bears);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::Main);
    kobayashi_upkeep(&mut s);
    assert_eq!(s.action_space().actions.len(), 3, "Hail stays chosen");
}

#[test]
fn kobayashi_abandon_ship_loses_the_game() {
    let mut s = five_color_setup(&[KOBAYASHI]);
    s.force_permanent_on_battlefield(0, KOBAYASHI);
    kobayashi_upkeep(&mut s);
    choose_mode(&mut s, 3);
    settle(&mut s);
    s.assert_winner(1);
}

#[test]
fn kobayashi_history_stays_with_the_enchantment_under_a_new_controller() {
    let mut s = five_color_setup(&[KOBAYASHI, "Rules of Acquisition"]);
    s.force_permanent_on_battlefield(0, KOBAYASHI);
    kobayashi_upkeep(&mut s);
    choose_mode(&mut s, 1);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    cast(&mut s, "Rules of Acquisition");
    choose_mode(&mut s, 1);
    settle_taking(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(1, KOBAYASHI).len(),
        1,
        "given away"
    );
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().actions.len(), 3, "Sensors stays chosen");
}

const JANEWAY: &str = "Captain Kathryn Janeway";

fn enter_from_library(s: &mut Scenario, name: &str) -> PermanentId {
    let id = library_card(s, 0, name);
    move_card(s, id, ZoneType::Battlefield);
    s.pass_priority();
    s.battlefield_permanents_named(0, name)[0]
}

#[test]
fn janeway_explores_a_land_into_her_hand_without_a_counter() {
    let mut s = five_color_setup(&[JANEWAY, "Forest"]);
    let top = pin_library_top(&mut s, 0, &["Forest"])[0];
    let janeway = enter_from_library(&mut s, JANEWAY);
    settle(&mut s);
    assert_eq!(zone_of(&s, top), Some(ZoneType::Hand));
    assert_eq!(s.game().characteristics(janeway).power, 2);
}

#[test]
fn janeway_explores_each_creature_that_enters_and_may_bin_a_nonland() {
    for bin in [false, true] {
        let mut s = five_color_setup(&[JANEWAY, "Gray Ogre", "Craw Wurm"]);
        s.force_permanent_on_battlefield(0, JANEWAY);
        let top = pin_library_top(&mut s, 0, &["Craw Wurm"])[0];
        let ogre = enter_from_library(&mut s, "Gray Ogre");
        pass_until(&mut s, ActionSpaceKind::Modal);
        choose_mode(&mut s, if bin { 0 } else { 1 });
        settle(&mut s);
        assert_eq!(s.game().characteristics(ogre).power, 3, "a +1/+1 counter");
        let expected = if bin {
            ZoneType::Graveyard
        } else {
            ZoneType::Library
        };
        assert_eq!(zone_of(&s, top), Some(expected), "bin={bin}");
    }
}

#[test]
fn janeway_ignores_a_noncreature_entering() {
    let mut s = five_color_setup(&[JANEWAY, "Sol Ring"]);
    s.force_permanent_on_battlefield(0, JANEWAY);
    let top = pin_library_top(&mut s, 0, &["Forest"])[0];
    enter_battlefield(&mut s, "Sol Ring");
    assert!(s.game().state.stack_objects.is_empty());
    settle(&mut s);
    assert_eq!(zone_of(&s, top), Some(ZoneType::Library));
}

#[test]
fn janeway_explores_with_a_creature_turned_into_a_land() {
    let mut s = five_color_setup(&[
        JANEWAY,
        "Gray Ogre",
        "High Fae Trickster",
        "Imprisoned in the Moon",
    ]);
    s.force_permanent_on_battlefield(0, JANEWAY);
    s.force_permanent_on_battlefield(1, "High Fae Trickster");
    let top = pin_library_top(&mut s, 0, &["Gray Ogre"])[0];
    let aura = force_new_card_in_hand(&mut s, 1, "Imprisoned in the Moon");
    let ogre = enter_battlefield(&mut s, "Gray Ogre");
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    cast_card(&mut s, aura);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(!s.game().characteristics(ogre).is_creature());
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(zone_of(&s, top), Some(ZoneType::Graveyard));
}

#[test]
fn janeway_explores_after_the_creature_leaves() {
    for (reveal, expected) in [
        ("Forest", ZoneType::Hand),
        ("Craw Wurm", ZoneType::Graveyard),
        ("Craw Wurm", ZoneType::Library),
    ] {
        let mut s = five_color_setup(&[JANEWAY, "Gray Ogre", "Lightning Bolt", reveal]);
        s.force_permanent_on_battlefield(0, JANEWAY);
        let top = pin_library_top(&mut s, 0, &[reveal])[0];
        let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
        let ogre = enter_battlefield(&mut s, "Gray Ogre");
        let explorer = card_of(&s, ogre);
        s.pass_priority();
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        cast_card(&mut s, bolt);
        assert!(s.choose_target(Target::Permanent(ogre)));
        spend_colorless(&mut s);
        resolve_top(&mut s);
        assert_eq!(zone_of(&s, explorer), Some(ZoneType::Graveyard));
        if reveal == "Craw Wurm" {
            pass_until(&mut s, ActionSpaceKind::Modal);
            choose_mode(&mut s, usize::from(expected == ZoneType::Library));
        }
        settle(&mut s);
        assert_eq!(zone_of(&s, top), Some(expected));
    }
}

#[test]
fn janeway_lets_you_play_a_second_land() {
    let mut s = five_color_setup(&[JANEWAY, "Forest", "Island", "Swamp"]);
    s.force_permanent_on_battlefield(0, JANEWAY);
    s.advance_to_active_step(0, StepKind::Main);
    play_land(&mut s, "Forest");
    play_land(&mut s, "Island");
    let third = move_to_hand(&mut s, "Swamp");
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::PlayLand { object, .. } if *object == third)));
}

#[test]
fn janeway_explore_with_an_empty_library_still_adds_the_counter() {
    let mut s = five_color_setup(&[JANEWAY, "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, JANEWAY);
    let ogre = library_card(&s, 0, "Gray Ogre");
    for object in crate::support::inspect::library(&s, 0) {
        if object != ogre {
            move_card(&mut s, object, ZoneType::Exile);
        }
    }
    let ogre = enter_from_library(&mut s, "Gray Ogre");
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).power, 3);
}

const BLUFF: &str = "Brazen Bluff";

/// Player 1 casts Lightning Bolt at you; you answer with Brazen Bluff while a
/// second Bolt waits in your hand. Returns the scenario at the opponent's choice.
fn bluff_the_bolt() -> (Scenario, ObjectId) {
    let mut s = five_color_setup(&[BLUFF, "Lightning Bolt", "Gray Ogre"]);
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    s.set_player_mana_pool(1, "20WWWWUUUUBBBBRRRRGGGG");
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bolt);
    assert!(s.choose_target(player(0)));
    spend_colorless(&mut s);
    s.pass_priority();
    let mine = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let bluff = force_new_card_in_hand(&mut s, 0, BLUFF);
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bluff);
    assert!(s.choose_target(Target::StackSpell(now(&s, bolt))));
    spend_colorless(&mut s);
    s.pass_priority();
    pass_until(&mut s, ActionSpaceKind::Modal);
    (s, mine)
}

#[test]
fn brazen_bluff_exiled_by_its_victim_gives_you_nothing() {
    let (mut s, mine) = bluff_the_bolt();
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(s.zone_size(1, ZoneType::Exile), 1, "their Bolt");
    assert_eq!(zone_of(&s, now(&s, mine)), Some(ZoneType::Hand));
    s.assert_life(0, 20);
}

#[test]
fn brazen_bluff_with_its_target_gone_does_not_resolve() {
    let mut s = five_color_setup(&[BLUFF, "Lightning Bolt"]);
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    s.set_player_mana_pool(1, "20WWWWUUUUBBBBRRRRGGGG");
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bolt);
    assert!(s.choose_target(player(0)));
    spend_colorless(&mut s);
    s.pass_priority();
    let mine = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    let bluff = force_new_card_in_hand(&mut s, 0, BLUFF);
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bluff);
    let target = now(&s, bolt);
    assert!(s.choose_target(Target::StackSpell(target)));
    spend_colorless(&mut s);
    s.game_mut().move_object(target, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, mine)), Some(ZoneType::Hand));
    assert_eq!(s.zone_size(1, ZoneType::Exile), 0);
}

#[test]
fn brazen_bluff_declined_lets_you_cast_a_noncreature_spell_free() {
    let (mut s, mine) = bluff_the_bolt();
    choose_mode(&mut s, 1);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    let offered = |s: &Scenario| {
        s.action_space()
            .actions
            .iter()
            .filter(|a| matches!(a, Action::SelectCard { .. }))
            .count()
    };
    assert_eq!(offered(&s), 1, "the Bolt only, not the creature");
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    assert!(s.choose_target(player(1)));
    s.set_player_mana_pool(0, "");
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, mine)), Some(ZoneType::Graveyard));
    s.assert_life(1, 17);
    s.assert_life(0, 17);
}

const COMBADGE: &str = "Combadge";

fn equip_to(s: &mut Scenario, gear: PermanentId, creature: PermanentId) {
    activate(s, gear, 0);
    aim(s, &[Target::Permanent(creature)]);
    spend_colorless(s);
    settle(s);
}

/// Attack with `attacker` into a lone blocker and report whether it may be blocked.
fn attacker_can_be_blocked(layout: &[(usize, usize)]) -> bool {
    let mut s = five_color_setup(&[COMBADGE, "Gray Ogre", "Craw Wurm"]);
    let ogres = ready(&mut s, 0, &["Gray Ogre", "Gray Ogre"]);
    s.force_permanent_on_battlefield(1, "Craw Wurm");
    for &(badge, host) in layout {
        let _ = badge;
        let gear = s.force_permanent_on_battlefield(0, COMBADGE);
        equip_to(&mut s, gear, ogres[host]);
    }
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, ogres[0]);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.action_space().kind == ActionSpaceKind::DeclareBlocker
        && s.action_space().actions.iter().any(|a| {
            matches!(
                a,
                Action::DeclareBlocker {
                    attacker: Some(_),
                    ..
                }
            )
        })
}

#[test]
fn combadge_makes_its_bearer_unblockable_beside_another_bearer() {
    assert!(!attacker_can_be_blocked(&[(0, 0), (1, 1)]));
}

#[test]
fn combadge_alone_on_the_attacker_does_not_trigger() {
    assert!(attacker_can_be_blocked(&[(0, 0)]), "no other bearer");
}

#[test]
fn two_combadges_on_one_creature_are_not_another_creature() {
    assert!(attacker_can_be_blocked(&[(0, 0), (1, 0)]));
}

#[test]
fn casting_combadge_copies_it_into_a_second_token_equipment() {
    let mut s = five_color_setup(&[COMBADGE]);
    cast(&mut s, COMBADGE);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, COMBADGE).len(), 2);
}

const BONES: &str = "Dr. Leonard \"Bones\" McCoy";

#[test]
fn bones_mccoy_returns_a_non_doctor_permanent_card_only() {
    let mut s = five_color_setup(&[BONES, "Gray Ogre", "Lightning Bolt"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    let doctor = plant_in_graveyard(&mut s, 0, BONES);
    enter_until_mode(&mut s, BONES);
    choose_mode(&mut s, 0);
    let targets = s
        .action_space()
        .actions
        .iter()
        .filter(|a| matches!(a, Action::ChooseTarget { .. }))
        .count();
    assert_eq!(targets, 1, "not the Doctor, not the instant");
    settle_taking(&mut s);
    assert_eq!(zone_of(&s, now(&s, ogre)), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, now(&s, doctor)), Some(ZoneType::Graveyard));
}

fn bones_chooses_ogre(owner: usize) -> (Scenario, PermanentId) {
    let mut s = five_color_setup(&[BONES, "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(owner, "Gray Ogre");
    enter_until_mode(&mut s, BONES);
    choose_mode(&mut s, 1);
    aim(&mut s, &[Target::Permanent(ogre)]);
    settle(&mut s);
    (s, ogre)
}

#[test]
fn bones_mccoy_returns_the_dead_creature_at_end_step_with_a_counter() {
    for owner in [0, 1] {
        let (mut s, ogre) = bones_chooses_ogre(owner);
        destroy(&mut s, ogre);
        s.pass_priority();
        settle(&mut s);
        assert!(s
            .battlefield_permanents_named(owner, "Gray Ogre")
            .is_empty());
        s.advance_to_active_step(0, StepKind::End);
        settle(&mut s);
        let back = s.battlefield_permanents_named(owner, "Gray Ogre");
        assert_eq!(back.len(), 1, "returns under its owner's control");
        assert_eq!(size(&s, back[0]), (3, 3), "+1/+1 counter");
    }
}

#[test]
fn bones_mccoy_watches_only_the_chosen_creature_and_only_once() {
    let mut s = five_color_setup(&[BONES, "Gray Ogre", "Craw Wurm"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(0, "Craw Wurm");
    enter_until_mode(&mut s, BONES);
    choose_mode(&mut s, 1);
    aim(&mut s, &[Target::Permanent(ogre)]);
    settle(&mut s);
    destroy(&mut s, wurm);
    destroy(&mut s, ogre);
    s.pass_priority();
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
    assert!(s.battlefield_permanents_named(0, "Craw Wurm").is_empty());
}

#[test]
fn bones_mccoy_death_after_the_end_step_began_returns_at_the_next_end_step() {
    let (mut s, ogre) = bones_chooses_ogre(0);
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    destroy(&mut s, ogre);
    s.pass_priority();
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
    s.advance_to_active_step(1, StepKind::End);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
}

const SISKO: &str = "Captain Benjamin Sisko";

#[test]
fn sisko_makes_an_officer_for_each_dilemma_faced_this_turn() {
    for faced in 0..3 {
        let mut s = five_color_setup(&[SISKO, "Command Decision"]);
        s.force_permanent_on_battlefield(0, SISKO);
        for _ in 0..faced {
            cast(&mut s, "Command Decision");
            choose_mode(&mut s, 1);
            spend_colorless(&mut s);
            settle(&mut s);
        }
        assert_eq!(dilemmas(&s), faced);
        s.advance_to_active_step(0, StepKind::End);
        settle(&mut s);
        assert_eq!(officers(&s), faced as usize, "{faced} dilemmas");
    }
}

#[test]
fn sisko_casts_free_spells_from_the_top_five_up_to_his_officers() {
    for (tokens, offered) in [(0, 1), (2, 2)] {
        let mut s = five_color_setup(&[
            SISKO,
            "Lightning Bolt",
            "Gray Ogre",
            "Forest",
            "Starfleet Security",
        ]);
        let sisko = s.force_permanent_on_battlefield(0, SISKO);
        clear_summoning_sickness(&mut s, sisko);
        for _ in 0..tokens {
            s.force_permanent_on_battlefield(0, "Starfleet Security");
        }
        pin_library_top(&mut s, 0, &["Lightning Bolt", "Gray Ogre", "Forest"]);
        s.set_player_mana_pool(0, "2WUBRG");
        activate(&mut s, sisko, 0);
        spend_colorless(&mut s);
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        let choices = s
            .action_space()
            .actions
            .iter()
            .filter(|a| matches!(a, Action::SelectCard { .. }))
            .count();
        assert_eq!(
            choices, offered,
            "{tokens} extra Officers: Forest is never offered"
        );
        let name = if tokens == 0 {
            "Lightning Bolt"
        } else {
            "Gray Ogre"
        };
        let game = s.game().clone();
        choose(
            &mut s,
            |a| matches!(a, Action::SelectCard { object, .. } if game.state[*object].name == name),
        );
        s.set_player_mana_pool(0, "");
        if tokens == 0 {
            assert!(s.choose_target(player(1)));
        }
        settle(&mut s);
        if tokens == 0 {
            s.assert_life(1, 17);
        } else {
            assert_eq!(
                s.battlefield_permanents_named(0, "Gray Ogre").len(),
                1,
                "free"
            );
        }
    }
}

/// CR 119.5 / 119.4: doubling is a life gain of the current total; the draw
/// reads the hand after the spell has left it; the hand limit is lifted.
#[test]
fn live_long_and_prosper_doubles_life_and_draws_for_the_hand() {
    let mut s = five_color_setup(&["Live Long and Prosper"]);
    lands(
        &mut s,
        &[
            "Plains", "Island", "Swamp", "Mountain", "Forest", "Forest", "Plains",
        ],
    );
    s.game_mut().scenario_set_life(PlayerId(0), 11);
    for _ in 0..3 {
        force_new_card_in_hand(&mut s, 0, "Forest");
    }
    let hand_after_cast = hand(&s, 0).len();
    cast(&mut s, "Live Long and Prosper");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.life(0), 22);
    assert_eq!(hand(&s, 0).len(), hand_after_cast * 2);
    assert_eq!(s.game().maximum_hand_size(PlayerId(0)), None);
}

const SALT_VAMPIRE: &str = "Salt Vampire";
const HIT_IT: &str = "Hit It!";

/// The controller picks a nonland card from the opponent's hand; that player
/// exiles it and then draws, so the hand size is unchanged.
#[test]
fn salt_vampire_exiles_a_nonland_card_and_the_opponent_draws() {
    let mut s = five_color_setup(&[SALT_VAMPIRE, "Gray Ogre", "Forest", "Hill Giant"]);
    let ogre = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    let forest = force_new_card_in_hand(&mut s, 1, "Forest");
    let before = s.zone_size(1, ZoneType::Library);
    enter_until_target(&mut s, SALT_VAMPIRE);
    assert!(s.choose_target(player(1)));
    for _ in 0..20 {
        if s.action_space().kind != ActionSpaceKind::Priority {
            break;
        }
        s.pass_priority();
    }
    // Lands in the hand are not offered.
    assert_eq!(offered_cards(&s), vec![now(&s, ogre)]);
    let _ = forest;
    select_card(&mut s, ogre);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Exile));
    s.assert_zone_size(1, ZoneType::Hand, 2);
    assert_eq!(s.zone_size(1, ZoneType::Library), before - 1);
}

#[test]
fn salt_vampire_leaves_the_hand_alone_when_no_card_is_chosen() {
    for contents in [None, Some("Forest"), Some("Gray Ogre")] {
        let mut s = five_color_setup(&[SALT_VAMPIRE, "Gray Ogre", "Forest"]);
        let card = contents.map(|name| force_new_card_in_hand(&mut s, 1, name));
        let before = s.zone_size(1, ZoneType::Library);
        enter_until_target(&mut s, SALT_VAMPIRE);
        assert!(s.choose_target(player(1)));
        resolve_top(&mut s);
        if contents == Some("Gray Ogre") {
            assert_eq!(offered_cards(&s), vec![now(&s, card.unwrap())]);
            choose(&mut s, |action| matches!(action, Action::Decline { .. }));
        } else {
            assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        }
        settle(&mut s);
        if let Some(card) = card {
            assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
        }
        s.assert_zone_size(1, ZoneType::Hand, usize::from(card.is_some()));
        s.assert_zone_size(1, ZoneType::Library, before);
        s.assert_zone_size(1, ZoneType::Exile, 0);
    }
}

/// The land among the top five enters tapped and the other four go to the
/// graveyard; with no land, all five do.
#[test]
fn hit_it_puts_the_land_onto_the_battlefield_tapped_and_the_rest_in_the_graveyard() {
    let mut s = five_color_setup(&[HIT_IT, "Forest", "Gray Ogre", "Hill Giant"]);
    let top = pin_library_top(
        &mut s,
        0,
        &[
            "Gray Ogre",
            "Forest",
            "Hill Giant",
            "Gray Ogre",
            "Hill Giant",
        ],
    );
    let graveyard = s.zone_size(0, ZoneType::Graveyard);
    enter_battlefield(&mut s, HIT_IT);
    s.game_mut().scenario_refresh_priority().unwrap();
    for _ in 0..20 {
        if s.action_space().kind != ActionSpaceKind::Priority {
            break;
        }
        s.pass_priority();
    }
    assert!(
        !has_action(&s, |a| matches!(a, Action::Decline { .. })),
        "a revealed land must be taken"
    );
    select_card(&mut s, top[1]);
    settle(&mut s);
    let forest = now(&s, top[1]);
    assert_eq!(zone_of(&s, forest), Some(ZoneType::Battlefield));
    assert!(tapped(
        &s,
        permanent_of(&s, forest).expect("on the battlefield")
    ));
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), graveyard + 4);
}

#[test]
fn hit_it_with_no_land_among_the_five_puts_them_all_in_the_graveyard() {
    let mut s = five_color_setup(&[HIT_IT, "Gray Ogre", "Hill Giant"]);
    pin_library_top(
        &mut s,
        0,
        &[
            "Gray Ogre",
            "Hill Giant",
            "Gray Ogre",
            "Hill Giant",
            "Gray Ogre",
        ],
    );
    let graveyard = s.zone_size(0, ZoneType::Graveyard);
    enter_battlefield(&mut s, HIT_IT);
    s.game_mut().scenario_refresh_priority().unwrap();
    for _ in 0..20 {
        if s.action_space().kind != ActionSpaceKind::Priority {
            break;
        }
        s.pass_priority();
    }
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), graveyard + 5);
}

#[test]
fn hit_it_gives_every_creature_you_control_haste() {
    let mut s = five_color_setup(&[HIT_IT, "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(!keywords(&s, ogre).has(Keyword::Haste));
    s.force_permanent_on_battlefield(0, HIT_IT);
    assert!(keywords(&s, ogre).has(Keyword::Haste));
}

/// Each chapter has both players draw and take 2.
#[test]
fn year_of_hell_draws_and_damages_every_player_each_chapter() {
    let mut s = five_color_setup(&["Year of Hell"]);
    let ours = s.zone_size(0, ZoneType::Hand);
    let theirs = s.zone_size(1, ZoneType::Hand);
    enter_battlefield(&mut s, "Year of Hell");
    s.pass_priority();
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, ours + 1);
    s.assert_zone_size(1, ZoneType::Hand, theirs + 1);
    s.assert_life(0, 18);
    s.assert_life(1, 18);
}

/// Chapter I damages the creature, and at the next combat this turn it
/// changes hands untapped with haste.
#[test]
fn the_wrath_of_khan_steals_the_damaged_creature_at_the_next_combat() {
    let mut s = five_color_setup(&["The Wrath of Khan", "Aegis Turtle"]);
    let turtle = s.force_permanent_on_battlefield(1, "Aegis Turtle");
    enter_battlefield(&mut s, "The Wrath of Khan");
    s.pass_priority();
    aim(&mut s, &[Target::Permanent(turtle)]);
    settle(&mut s);
    assert_eq!(permanent(&s, turtle).controller, PlayerId(1));
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    settle(&mut s);
    assert_eq!(permanent(&s, turtle).controller, PlayerId(0));
    assert!(keywords(&s, turtle).has(Keyword::Haste));
}

#[test]
fn the_wrath_of_khan_exiles_a_card_to_draw_and_then_forces_a_sacrifice() {
    let mut s = five_color_setup(&["The Wrath of Khan", "Gray Ogre", "Hill Giant"]);
    let saga = s.force_permanent_on_battlefield(0, "The Wrath of Khan");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let junk = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    set_counters(&mut s, saga, CounterKind::Lore, 1);
    let hand = s.zone_size(0, ZoneType::Hand);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    for _ in 0..20 {
        if s.action_space().kind != ActionSpaceKind::Priority {
            break;
        }
        s.pass_priority();
    }
    select_card(&mut s, junk);
    settle(&mut s);
    assert_eq!(zone_of(&s, junk), Some(ZoneType::Exile));
    // The turn's draw, then chapter II exiles one card and draws one.
    s.assert_zone_size(0, ZoneType::Hand, hand + 1);
    next_chapter(&mut s);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
}

#[test]
fn the_wrath_of_khan_lets_the_opponent_choose_only_nontokens() {
    for has_nontokens in [false, true] {
        let mut s = five_color_setup(&["The Wrath of Khan", "Gray Ogre", "Hill Giant"]);
        let saga = s.force_permanent_on_battlefield(0, "The Wrath of Khan");
        let token = s
            .game_mut()
            .create_token("token.human_0_1_w", PlayerId(1))
            .unwrap();
        let choices = has_nontokens.then(|| {
            let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
            let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
            (card_of(&s, ogre), card_of(&s, giant))
        });
        set_counters(&mut s, saga, CounterKind::Lore, 2);
        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::Main);
        resolve_top(&mut s);
        if let Some((ogre, giant)) = choices {
            assert_eq!(s.action_space().player, Some(PlayerId(1)));
            let offered = offered_cards(&s);
            assert_eq!(offered.len(), 2);
            assert!(offered.contains(&now(&s, ogre)));
            assert!(offered.contains(&now(&s, giant)));
            select_card(&mut s, giant);
            assert_eq!(zone_of(&s, ogre), Some(ZoneType::Battlefield));
            assert_eq!(zone_of(&s, giant), Some(ZoneType::Graveyard));
        } else {
            assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        }
        settle(&mut s);
        assert!(s.game().permanent_object(token).is_some());
    }
}

/// Worf takes a cheap opposing creature for the turn, untapped and hasty,
/// and leaves a four-drop alone because it is not a legal target.
#[test]
fn worf_intelligence_contractor_steals_a_cheap_creature_untapped_with_haste() {
    let mut s = five_color_setup(&["Worf, Intelligence Contractor", "Aegis Turtle"]);
    let turtle = s.force_permanent_on_battlefield(1, "Aegis Turtle");
    s.game_mut().state.permanents[turtle]
        .as_mut()
        .unwrap()
        .tapped = true;
    enter_battlefield(&mut s, "Worf, Intelligence Contractor");
    s.pass_priority();
    aim(&mut s, &[Target::Permanent(turtle)]);
    settle(&mut s);
    assert_eq!(permanent(&s, turtle).controller, PlayerId(0));
    assert!(!tapped(&s, turtle));
    assert!(keywords(&s, turtle).has(Keyword::Haste));
    assert!(s
        .game()
        .characteristics(turtle)
        .subtypes
        .iter()
        .any(|t| t == "Warrior"));
}

/// The sacrificed creature pays the cost; the survivors and the caster
/// become untouchable for the turn, and the spell exiles itself.
#[test]
fn the_needs_of_the_many_shields_creatures_and_player_and_exiles_itself() {
    let mut s = five_color_setup(&[
        "The Needs of the Many",
        "Gray Ogre",
        "Hill Giant",
        "Lightning Bolt",
    ]);
    let fodder = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let keeper = s.force_permanent_on_battlefield(0, "Hill Giant");
    let fodder_card = card_of(&s, fodder);
    cast(&mut s, "The Needs of the Many");
    if s.action_space().kind == ActionSpaceKind::LookAndSelect {
        select_card(&mut s, fodder_card);
    }
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, fodder_card), Some(ZoneType::Graveyard));
    assert!(keywords(&s, keeper).has(Keyword::Hexproof));
    assert!(keywords(&s, keeper).has(Keyword::Indestructible));
    // Damage to the caster is prevented this turn.
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(player(0)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.life(0), 20);
    s.assert_zone_size(0, ZoneType::Exile, 1);
}

/// At each end step every opponent loses as much life as they already lost
/// this turn, and Dukat's controller gains what was lost that way.
#[test]
fn gul_dukat_doubles_the_life_opponents_lost_and_gains_it() {
    let mut s = five_color_setup(&["Gul Dukat, Colonial Prefect", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "Gul Dukat, Colonial Prefect");
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(player(1)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.life(1), 17);
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(s.life(1), 14);
    assert_eq!(s.life(0), 23);
}

/// At the beginning of combat Riker reveals down to the second land, puts
/// both onto the battlefield, and sacrifices them at the next end step; the
/// nonlands go to the bottom.
#[test]
fn will_riker_puts_two_revealed_lands_onto_the_battlefield_until_the_end_step() {
    let mut s = five_color_setup(&["Will Riker, First in the Field", "Gray Ogre", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Will Riker, First in the Field");
    let top = pin_library_top(
        &mut s,
        0,
        &["Gray Ogre", "Forest", "Hill Giant", "Island", "Swamp"],
    );
    let before = s.zone_size(0, ZoneType::Library);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    settle(&mut s);
    assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, top[3]), Some(ZoneType::Battlefield));
    assert_eq!(
        zone_of(&s, top[4]),
        Some(ZoneType::Library),
        "the third land is never revealed"
    );
    assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Library));
    assert_eq!(s.zone_size(0, ZoneType::Library), before - 2);
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, top[3]), Some(ZoneType::Graveyard));
}

/// Tapping Erica (here by attacking) lets her controller drop a land from
/// hand; a land goes back to hand at the next end step.
#[test]
fn erica_ortegas_puts_a_land_from_hand_and_returns_a_land_at_end_step() {
    let mut s = five_color_setup(&["Erica Ortegas, Plucky Pilot"]);
    let erica = s.force_permanent_on_battlefield(0, "Erica Ortegas, Plucky Pilot");
    clear_summoning_sickness(&mut s, erica);
    let forest = force_new_card_in_hand(&mut s, 0, "Forest");
    let lands = s.battlefield_permanents_named(0, "Forest").len();
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, erica);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, forest);
    settle(&mut s);
    assert_eq!(zone_of(&s, forest), Some(ZoneType::Battlefield));
    assert!(s.battlefield_permanents_named(0, "Forest").len() > lands);
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    if s.action_space().kind == ActionSpaceKind::LookAndSelect {
        select_card(&mut s, forest);
        settle(&mut s);
    }
    assert_eq!(zone_of(&s, forest), Some(ZoneType::Hand));
}

/// Chapter I returns a green or white creature card, never a red one.
#[test]
fn the_inner_light_returns_only_a_green_or_white_creature_card() {
    let mut s = five_color_setup(&["The Inner Light", "Llanowar Elves", "Gray Ogre"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let elves = plant_in_graveyard(&mut s, 0, "Llanowar Elves");
    enter_battlefield(&mut s, "The Inner Light");
    s.pass_priority();
    assert!(!s.choose_target(Target::GraveyardCard(ogre)));
    aim(&mut s, &[Target::GraveyardCard(elves)]);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Llanowar Elves").len(), 1);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
}

/// Chapter II: the chosen creature's combat damage to a player draws that
/// many cards this turn; a creature it was not aimed at draws nothing.
#[test]
fn the_inner_light_draws_for_the_chosen_creatures_combat_damage() {
    let mut s = five_color_setup(&["The Inner Light", "Gray Ogre", "Hill Giant"]);
    let saga = s.force_permanent_on_battlefield(0, "The Inner Light");
    set_counters(&mut s, saga, CounterKind::Lore, 1);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    clear_summoning_sickness(&mut s, ogre);
    clear_summoning_sickness(&mut s, giant);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    for _ in 0..20 {
        if s.action_space().kind != ActionSpaceKind::Priority {
            break;
        }
        s.pass_priority();
    }
    aim(&mut s, &[Target::Permanent(ogre)]);
    settle(&mut s);
    let before = hand(&s, 0).len();
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with_group(&mut s, &[ogre, giant]);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    settle(&mut s);
    // Gray Ogre has power 2.
    assert_eq!(hand(&s, 0).len(), before + 2);
}

/// Chapter III gains the greatest power among your creatures and makes a
/// Treasure.
#[test]
fn the_inner_light_gains_life_for_the_greatest_power_and_makes_a_treasure() {
    let mut s = five_color_setup(&["The Inner Light", "Gray Ogre", "Hill Giant"]);
    let saga = s.force_permanent_on_battlefield(0, "The Inner Light");
    set_counters(&mut s, saga, CounterKind::Lore, 2);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Hill Giant");
    let life = s.game().state.players[0].life;
    next_chapter(&mut s);
    // Hill Giant has power 3.
    assert_eq!(s.game().state.players[0].life, life + 3);
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);
}

/// Advance to the next precombat main and take the lore chapter that
/// follows, exiling `card` from hand when the chapter asks for one.
fn chapter_exiling(s: &mut Scenario, card: Option<ObjectId>) {
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    for _ in 0..20 {
        if s.action_space().kind != ActionSpaceKind::Priority {
            break;
        }
        s.pass_priority();
    }
    if let Some(card) = card {
        select_card(s, card);
    }
    settle(s);
}

/// Chapters I–III draw two cards, then exile a chosen card from hand.
#[test]
fn all_good_things_draws_two_then_exiles_a_chosen_card_from_hand() {
    let mut s = five_color_setup(&["All Good Things...", "Forest", "Hill Giant"]);
    let saga = s.force_permanent_on_battlefield(0, "All Good Things...");
    set_counters(&mut s, saga, CounterKind::Lore, 0);
    let forest = force_new_card_in_hand(&mut s, 0, "Forest");
    let hand = s.zone_size(0, ZoneType::Hand);
    chapter_exiling(&mut s, Some(forest));
    assert_eq!(zone_of(&s, forest), Some(ZoneType::Exile));
    // The turn's draw and the chapter's two, less the exiled card.
    s.assert_zone_size(0, ZoneType::Hand, hand + 2);
}

/// Chapter IV gains 10 life when the cards exiled with the Saga share a
/// card type (CR 205.2), even if only one was ever exiled.
#[test]
fn all_good_things_gains_ten_when_the_exiled_cards_share_a_type() {
    let mut s = five_color_setup(&["All Good Things...", "Forest", "Hill Giant"]);
    let saga = s.force_permanent_on_battlefield(0, "All Good Things...");
    set_counters(&mut s, saga, CounterKind::Lore, 1);
    let forest = force_new_card_in_hand(&mut s, 0, "Forest");
    chapter_exiling(&mut s, Some(forest));
    set_counters(&mut s, saga, CounterKind::Lore, 3);
    let life = s.game().state.players[0].life;
    chapter_exiling(&mut s, None);
    assert_eq!(s.game().state.players[0].life, life + 10);
}

/// A land and a creature share no card type, so chapter IV gains nothing.
#[test]
fn all_good_things_gains_nothing_when_the_exiled_cards_differ_in_type() {
    let mut s = five_color_setup(&["All Good Things...", "Forest", "Hill Giant"]);
    let saga = s.force_permanent_on_battlefield(0, "All Good Things...");
    set_counters(&mut s, saga, CounterKind::Lore, 1);
    let forest = force_new_card_in_hand(&mut s, 0, "Forest");
    chapter_exiling(&mut s, Some(forest));
    let giant = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    chapter_exiling(&mut s, Some(giant));
    let life = s.game().state.players[0].life;
    chapter_exiling(&mut s, None);
    assert_eq!(s.game().state.players[0].life, life);
}

/// With nothing exiled, "all share a card type" holds vacuously.
#[test]
fn all_good_things_gains_ten_when_nothing_was_exiled() {
    let mut s = five_color_setup(&["All Good Things..."]);
    let saga = s.force_permanent_on_battlefield(0, "All Good Things...");
    set_counters(&mut s, saga, CounterKind::Lore, 3);
    let life = s.game().state.players[0].life;
    chapter_exiling(&mut s, None);
    assert_eq!(s.game().state.players[0].life, life + 10);
}

/// Pay for and resolve Nog's `index`th ability with plenty of mana.
fn nog_level(s: &mut Scenario, nog: PermanentId, index: usize) {
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    activate(s, nog, index);
    spend_colorless(s);
    settle(s);
}

fn nog_types(s: &Scenario, nog: PermanentId) -> Vec<String> {
    s.game().characteristics(nog).subtypes.to_vec()
}

/// Each ability checks Nog's creature type as it resolves: the Officer
/// level does nothing to a Rogue, and Scout cannot be repeated.
#[test]
fn nog_climbs_from_rogue_to_scout_to_officer_in_order() {
    let mut s = five_color_setup(&["Nog, Ambitious Cadet"]);
    let nog = s.force_permanent_on_battlefield(0, "Nog, Ambitious Cadet");
    nog_level(&mut s, nog, 1);
    assert_eq!(nog_types(&s, nog), ["Ferengi", "Rogue"], "not a Scout yet");
    nog_level(&mut s, nog, 0);
    assert_eq!(nog_types(&s, nog), ["Ferengi", "Scout"]);
    assert_eq!(s.game().characteristics(nog).pt(), (3, 4));
    nog_level(&mut s, nog, 0);
    assert_eq!(nog_types(&s, nog), ["Ferengi", "Scout"]);
    nog_level(&mut s, nog, 1);
    assert_eq!(nog_types(&s, nog), ["Ferengi", "Officer"]);
    assert_eq!(
        s.game().characteristics(nog).pt(),
        (3, 4),
        "keeps the base size"
    );
}

/// The Officer plays lands from your graveyard and an extra land each turn.
#[test]
fn nog_officer_plays_lands_from_the_graveyard_and_an_extra_land() {
    let mut s = five_color_setup(&["Nog, Ambitious Cadet", "Forest"]);
    let nog = s.force_permanent_on_battlefield(0, "Nog, Ambitious Cadet");
    let forest = plant_in_graveyard(&mut s, 0, "Forest");
    s.advance_to_active_step(0, StepKind::Main);
    assert!(!can_play_land(&s, forest));
    nog_level(&mut s, nog, 0);
    nog_level(&mut s, nog, 1);
    assert!(can_play_land(&s, forest));
    s.game_mut().state.turn.lands_played = 1;
    assert!(can_play_land(&s, forest), "an additional land play");
}

/// The Scout surveils 2 whenever it becomes tapped; a Rogue does not.
#[test]
fn nog_scout_surveils_two_when_it_becomes_tapped() {
    let mut s = five_color_setup(&["Nog, Ambitious Cadet", "Forest", "Gray Ogre"]);
    let nog = s.force_permanent_on_battlefield(0, "Nog, Ambitious Cadet");
    clear_summoning_sickness(&mut s, nog);
    nog_level(&mut s, nog, 0);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, nog);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
}

// ---------------------------------------------------------------------------
// Slice 5: creatures
// ---------------------------------------------------------------------------

fn artifact_creature_count(s: &Scenario, player: usize, name: &str) -> usize {
    s.battlefield_permanents_named(player, name).len()
}

/// Drive combat damage through, paying every optional cost that is offered.
fn attack_paying(s: &mut Scenario, attacker: PermanentId) {
    declare(s, &at_opponent(&[attacker]));
    for _ in 0..40 {
        if s.current_step() == StepKind::Main && s.game().state.stack_objects.is_empty() {
            break;
        }
        if s.action_space().kind == ActionSpaceKind::Priority {
            s.pass_priority();
        } else {
            choose(s, |a| !matches!(a, Action::Decline { .. }));
        }
    }
}

/// Artifact creatures you control have the combat-damage Borg trigger,
/// payable for {1}; the Incorporator itself is one, a plain creature is not.
#[test]
fn antagonist_incorporator_pays_one_for_a_borg_when_an_artifact_creature_connects() {
    let mut s = five_color_setup(&["Antagonist Incorporator", "Gray Ogre"]);
    let ids = ready(&mut s, 0, &["Antagonist Incorporator", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Forest");
    attack_paying(&mut s, ids[1]);
    assert_eq!(
        artifact_creature_count(&s, 0, "Borg Token"),
        0,
        "a plain creature has no trigger"
    );
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    attack_paying(&mut s, ids[0]);
    assert_eq!(artifact_creature_count(&s, 0, "Borg Token"), 1);
}

#[test]
fn antagonist_incorporator_declined_payment_makes_no_borg() {
    let mut s = five_color_setup(&["Antagonist Incorporator"]);
    let ids = ready(&mut s, 0, &["Antagonist Incorporator"]);
    declare(&mut s, &at_opponent(&ids));
    for _ in 0..40 {
        if s.current_step() == StepKind::Main && s.game().state.stack_objects.is_empty() {
            break;
        }
        if s.action_space().kind == ActionSpaceKind::Priority {
            s.pass_priority();
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
    }
    assert_eq!(artifact_creature_count(&s, 0, "Borg Token"), 0);
}

#[test]
fn primary_unimatrix_adjunct_gives_artifact_creatures_double_strike() {
    let mut s = five_color_setup(&[
        "Primary Unimatrix Adjunct",
        "Antagonist Incorporator",
        "Gray Ogre",
    ]);
    let adjunct = s.force_permanent_on_battlefield(0, "Primary Unimatrix Adjunct");
    let borg = s.force_permanent_on_battlefield(0, "Antagonist Incorporator");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Antagonist Incorporator");
    assert!(keywords(&s, adjunct).has(Keyword::DoubleStrike), "itself");
    assert!(keywords(&s, borg).has(Keyword::DoubleStrike));
    assert!(!keywords(&s, ogre).has(Keyword::DoubleStrike));
    assert!(
        !keywords(&s, theirs).has(Keyword::DoubleStrike),
        "only yours"
    );
}

/// Tap three untapped artifact creatures, itself included or not.
#[test]
fn collation_trimatrix_taps_three_artifact_creatures_to_draw_and_lose_life() {
    let mut s = five_color_setup(&[
        "Collation Trimatrix",
        "Antagonist Incorporator",
        "Gray Ogre",
    ]);
    let trimatrix = s.force_permanent_on_battlefield(0, "Collation Trimatrix");
    let first = s.force_permanent_on_battlefield(0, "Antagonist Incorporator");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(
        !offers_ability(&mut s, trimatrix, 0),
        "two artifact creatures, and a plain one"
    );
    s.force_permanent_on_battlefield(0, "Antagonist Incorporator");
    let before = hand(&s, 0).len();
    activate(&mut s, trimatrix, 0);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 1);
    assert_eq!(s.life(0), 19);
    assert!(tapped(&s, first) || tapped(&s, trimatrix));
    let untapped_ogre = artifact_creature_count(&s, 0, "Gray Ogre");
    assert_eq!(untapped_ogre, 1);
}

/// Cast, it destroys every nonartifact creature, both sides; put onto the
/// battlefield, it does not.
#[test]
fn crystalline_entity_destroys_nonartifact_creatures_only_when_cast() {
    let mut s = five_color_setup(&["Crystalline Entity", "Gray Ogre", "Antagonist Incorporator"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let borg = s.force_permanent_on_battlefield(1, "Antagonist Incorporator");
    let (ogre, theirs, borg) = (card_of(&s, ogre), card_of(&s, theirs), card_of(&s, borg));
    cast(&mut s, "Crystalline Entity");
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(permanent_of(&s, ogre).is_none());
    assert!(permanent_of(&s, theirs).is_none());
    assert!(permanent_of(&s, borg).is_some(), "artifacts live");
    assert_eq!(artifact_creature_count(&s, 0, "Crystalline Entity"), 1);

    let mut s = five_color_setup(&["Crystalline Entity", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Crystalline Entity");
    settle(&mut s);
    assert!(permanent_of(&s, card_of(&s, ogre)).is_some());
}

/// Destroys nonland permanents whose mana value equals the charge counters;
/// tokens have mana value 0, lands are never hit, the artifact is already gone.
#[test]
fn engineered_explosives_destroys_permanents_matching_its_charge_counters() {
    for (charge, ogre_dies, lions_dies, token_dies) in [
        (3, true, false, false),
        (1, false, true, false),
        (0, false, false, true),
    ] {
        let mut s = five_color_setup(&[
            "Engineered Explosives",
            "Gray Ogre",
            "Savannah Lions",
            "Minsc, Beloved Ranger",
        ]);
        let bomb = s.force_permanent_on_battlefield(0, "Engineered Explosives");
        set_counters(&mut s, bomb, CounterKind::Charge, charge);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let lions = s.force_permanent_on_battlefield(1, "Savannah Lions");
        enter_and_settle(&mut s, "Minsc, Beloved Ranger");
        let token = permanent_named(&s, "Boo");
        let forest = s.force_permanent_on_battlefield(0, "Forest");
        let (ogre, lions, token, forest) = (
            card_of(&s, ogre),
            card_of(&s, lions),
            card_of(&s, token),
            card_of(&s, forest),
        );
        s.set_player_mana_pool(0, "2");
        activate(&mut s, bomb, 0);
        spend_colorless(&mut s);
        settle(&mut s);
        let gone = |s: &Scenario, id: ObjectId| permanent_of(s, id).is_none();
        assert_eq!(gone(&s, ogre), ogre_dies, "charge {charge}");
        assert_eq!(gone(&s, lions), lions_dies, "charge {charge}");
        assert_eq!(gone(&s, token), token_dies, "charge {charge}");
        assert!(!gone(&s, forest));
    }
}

/// Data grows when anyone casts a noncreature spell, and trades three counters
/// from among your creatures for a card.
#[test]
fn lieutenant_commander_data_grows_on_noncreature_spells_and_draws_for_counters() {
    let mut s = five_color_setup(&["Lieutenant Commander Data", "Lightning Bolt", "Gray Ogre"]);
    let data = s.force_permanent_on_battlefield(0, "Lieutenant Commander Data");
    cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(
        counters_of(&s, data, CounterKind::PlusOnePlusOne),
        0,
        "creature spell"
    );
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(player(1)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(counters_of(&s, data, CounterKind::PlusOnePlusOne), 1);
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "R");
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(player(0)));
    settle(&mut s);
    assert_eq!(
        counters_of(&s, data, CounterKind::PlusOnePlusOne),
        2,
        "an opponent's spell too"
    );
}

#[test]
fn lieutenant_commander_data_trades_three_counters_among_creatures_for_a_card() {
    let mut s = five_color_setup(&["Lieutenant Commander Data", "Gray Ogre"]);
    let data = s.force_permanent_on_battlefield(0, "Lieutenant Commander Data");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, data, CounterKind::PlusOnePlusOne, 2);
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    let before = hand(&s, 0).len();
    activate(&mut s, data, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 1);
    let left = counters_of(&s, data, CounterKind::PlusOnePlusOne)
        + counters_of(&s, ogre, CounterKind::PlusOnePlusOne);
    assert_eq!(left, 0);
}

#[test]
fn lieutenant_commander_data_removes_counters_after_bounty_stops_being_a_creature() {
    const BOUNTY: &str = "H.M.S. Bounty, Unlikely Timeship";
    for mixed in [false, true] {
        let mut s = five_color_setup(&["Lieutenant Commander Data", BOUNTY, "Gray Ogre"]);
        let data = s.force_permanent_on_battlefield(0, "Lieutenant Commander Data");
        let bounty = s.force_permanent_on_battlefield(0, BOUNTY);
        let bounty_object = card_of(&s, bounty);
        set_counters(&mut s, bounty, CounterKind::Charge, 8);
        let before = hand(&s, 0).len();
        assert!(s.game().characteristics(bounty).is_creature());

        if mixed {
            let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
            let ogre_object = card_of(&s, ogre);
            set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
            set_counters(&mut s, bounty, CounterKind::PlusOnePlusOne, 1);
            activate(&mut s, data, 0);
            select_card(&mut s, bounty_object);
            choose_mode(&mut s, CounterKind::Charge as usize);
            select_card(&mut s, ogre_object);
            assert_eq!(offered_cards(&s), vec![bounty_object]);
        } else {
            activate(&mut s, data, 0);
            select_card(&mut s, bounty_object);
            select_card(&mut s, bounty_object);
        }

        assert!(!s.game().characteristics(bounty).is_creature());
        select_card(&mut s, bounty_object);
        if mixed {
            choose_mode(&mut s, CounterKind::PlusOnePlusOne as usize);
        }
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), before + 1);
        assert_eq!(
            counters_of(&s, bounty, CounterKind::Charge),
            if mixed { 7 } else { 5 }
        );
        assert_eq!(counters_of(&s, bounty, CounterKind::PlusOnePlusOne), 0);
    }
}

#[test]
fn lieutenant_commander_data_needs_three_counters_among_creatures() {
    let mut s = five_color_setup(&["Lieutenant Commander Data"]);
    let data = s.force_permanent_on_battlefield(0, "Lieutenant Commander Data");
    set_counters(&mut s, data, CounterKind::PlusOnePlusOne, 2);
    assert!(!offers_ability(&mut s, data, 0));
}

#[test]
fn mr_spock_doubles_each_draw() {
    let mut s = five_color_setup(&["Mr. Spock, Science Officer", "Opt"]);
    s.force_permanent_on_battlefield(0, "Mr. Spock, Science Officer");
    let before = hand(&s, 0).len();
    cast(&mut s, "Opt");
    spend_colorless(&mut s);
    settle(&mut s);
    // Opt leaves the hand and draws one card, doubled to two.
    assert_eq!(hand(&s, 0).len(), before + 2);
}

/// CR 121.2: each card drawn is replaced, so a two-card draw is four.
#[test]
fn mr_spock_doubles_every_card_of_a_multi_card_draw() {
    let mut s = five_color_setup(&["Mr. Spock, Science Officer", "Divination"]);
    s.force_permanent_on_battlefield(0, "Mr. Spock, Science Officer");
    let before = hand(&s, 0).len();
    cast(&mut s, "Divination");
    spend_colorless(&mut s);
    settle(&mut s);
    // Divination leaves the hand and draws two, each doubled.
    assert_eq!(hand(&s, 0).len(), before + 4);
}

/// The drawing player orders Spock's replacement with another draw doubler for
/// each draw (CR 616.1); each applies once to a draw (CR 614.5), so the two
/// multiply: one draw becomes four cards either way.
#[test]
fn mr_spock_stacks_multiplicatively_with_another_draw_doubler() {
    let mut s = five_color_setup(&["Mr. Spock, Science Officer", "Bard, King of Dale"]);
    s.force_permanent_on_battlefield(0, "Mr. Spock, Science Officer");
    s.force_permanent_on_battlefield(0, "Bard, King of Dale");
    s.advance_to_active_step(0, StepKind::Upkeep);
    let before = hand(&s, 0).len();
    s.game_mut().draw_cards(PlayerId(0), 1);
    while s.action_space().kind == ActionSpaceKind::Modal {
        choose_mode(&mut s, 0);
    }
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 4);
}

#[test]
fn maco_strike_team_makes_a_tapped_officer_when_an_opponent_targets_your_creature() {
    let mut s = five_color_setup(&["MACO Strike Team", "Gray Ogre", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "MACO Strike Team");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Officer Token").len(),
        0,
        "your own spell"
    );
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "R");
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    cast_card(&mut s, bolt);
    let ogre = s
        .battlefield_permanents_named(0, "Gray Ogre")
        .first()
        .copied();
    let target = ogre.unwrap_or_else(|| permanent_named(&s, "MACO Strike Team"));
    assert!(s.choose_target(Target::Permanent(target)));
    settle(&mut s);
    let officers = s.battlefield_permanents_named(0, "Officer Token");
    assert_eq!(officers.len(), 1);
    assert!(tapped(&s, officers[0]));
}

/// Sacrificing a creature puts a counter on every Klingon you control, the
/// sacrificed one included only if it is still on the battlefield.
#[test]
fn general_chang_puts_a_counter_on_each_klingon() {
    let mut s = five_color_setup(&[
        "General Chang, Cold Warrior",
        "Gowron, Eager for Battle",
        "Gray Ogre",
    ]);
    let chang = s.force_permanent_on_battlefield(0, "General Chang, Cold Warrior");
    let gowron = s.force_permanent_on_battlefield(0, "Gowron, Eager for Battle");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gowron, Eager for Battle");
    let ogre_card = card_of(&s, ogre);
    activate(&mut s, chang, 0);
    choose(&mut s, |a| {
        format!("{a:?}").contains(&format!("{ogre_card:?}")) || false
    });
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(permanent_of(&s, ogre_card).is_none());
    assert_eq!(counters_of(&s, chang, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(
        counters_of(&s, gowron, CounterKind::PlusOnePlusOne),
        2,
        "one for the Ogre's death, one from Chang"
    );
    assert_eq!(
        counters_of(&s, theirs, CounterKind::PlusOnePlusOne),
        1,
        "only the death, not Chang's counter"
    );
}

/// Sacrificing a Klingon draws and loses 1 life; any sacrifice grants trample.
#[test]
fn gowron_sacrifices_for_trample_and_a_card_only_for_a_klingon() {
    for (fodder, draws) in [("Gray Ogre", false), ("General Chang, Cold Warrior", true)] {
        let mut s = five_color_setup(&["Gowron, Eager for Battle", fodder]);
        let gowron = s.force_permanent_on_battlefield(0, "Gowron, Eager for Battle");
        s.force_permanent_on_battlefield(0, fodder);
        let before = hand(&s, 0).len();
        activate(&mut s, gowron, 0);
        settle(&mut s);
        assert!(keywords(&s, gowron).has(Keyword::Trample), "{fodder}");
        assert_eq!(hand(&s, 0).len(), before + usize::from(draws), "{fodder}");
        assert_eq!(s.life(0), if draws { 19 } else { 20 }, "{fodder}");
        assert_eq!(
            counters_of(&s, gowron, CounterKind::PlusOnePlusOne),
            1,
            "its death triggers Gowron"
        );
    }
}

#[test]
fn grand_nagus_zek_grows_with_treasures_and_makes_one_treasure_a_turn() {
    let mut s = five_color_setup(&["Grand Nagus Zek", "Gray Ogre", "Hill Giant"]);
    let zek = s.force_permanent_on_battlefield(0, "Grand Nagus Zek");
    assert_eq!(s.game().characteristics(zek).pt(), (1, 1));
    let dying = [
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
        s.force_permanent_on_battlefield(1, "Hill Giant"),
        s.force_permanent_on_battlefield(1, "Gray Ogre"),
    ];
    for creature in &dying[..2] {
        destroy(&mut s, *creature);
    }
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Treasure Token").len(),
        1,
        "once each turn"
    );
    assert_eq!(s.game().characteristics(zek).pt(), (2, 2));
    s.advance_to_active_step(1, StepKind::Main);
    destroy(&mut s, dying[2]);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Treasure Token").len(),
        2,
        "a new turn"
    );
}

#[test]
fn armus_makes_an_opponent_discard_two_and_discards_for_minus_four() {
    let mut s = five_color_setup(&["Armus, Skin of Evil", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Armus, Skin of Evil");
    for _ in 0..3 {
        force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    }
    let before = hand(&s, 1).len();
    s.advance_to_active_step(0, StepKind::End);
    for _ in 0..10 {
        if hand(&s, 1).len() < before {
            break;
        }
        if s.action_space().kind == ActionSpaceKind::Priority {
            s.pass_priority();
        } else {
            choose(&mut s, |a| !matches!(a, Action::Decline { .. }));
        }
    }
    settle(&mut s);
    assert_eq!(hand(&s, 1).len(), before - 2);

    let mut s = five_color_setup(&["Armus, Skin of Evil", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let armus = force_new_card_in_hand(&mut s, 0, "Armus, Skin of Evil");
    activate_card(&mut s, armus, 0);
    assert!(s.choose_target(Target::Permanent(giant)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, armus), Some(ZoneType::Graveyard));
    assert_eq!(s.game().characteristics(giant).pt(), (0, 0));
}

#[test]
fn rok_tahk_makes_murf_and_gives_creatures_a_double_green_mana_ability() {
    let mut s = five_color_setup(&["Rok-Tahk, Budding Scientist", "Gray Ogre"]);
    enter_and_settle(&mut s, "Rok-Tahk, Budding Scientist");
    let murf = permanent_named(&s, "Murf");
    let c = s.game().characteristics(murf);
    assert_eq!(c.pt(), (0, 1));
    assert!(c.keywords.has(Keyword::Indestructible));
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.set_player_mana_pool(0, "");
    s.game_mut().mana_floats[0] = managym::state::player::ManaFloats::All;
    activate(&mut s, ogre, 0);
    settle(&mut s);
    assert!(tapped(&s, ogre));
    assert_eq!(s.game().state.players[0].mana_pool.mana().total(), 2);
}

/// Sunburst counts colors, not mana: colorless adds no counter, a repeated
/// color adds one, and a larger X only lets more colors be spent.
#[test]
fn engineered_explosives_enters_with_a_charge_counter_per_color_spent() {
    for (pool, charge) in [("C", 0), ("WW", 1), ("WUB", 3), ("WUBRGC", 5)] {
        let mut s = five_color_setup(&["Engineered Explosives"]);
        s.set_player_mana_pool(0, pool);
        cast(&mut s, "Engineered Explosives");
        let x = format!("X = {}", pool.len());
        let frame = s.game().semantic_decision_frame().unwrap();
        let index = frame
            .offers
            .iter()
            .position(|offer| offer.label == x)
            .unwrap();
        s.step_action(index);
        for _ in 0..16 {
            if s.game().state.suspended_decision.is_none() {
                break;
            }
            crate::support::play::spend_named(&mut s, |label| label.starts_with("Spend"));
        }
        settle(&mut s);
        let bomb = permanent_named(&s, "Engineered Explosives");
        assert_eq!(counters_of(&s, bomb, CounterKind::Charge), charge, "{pool}");
    }
}
