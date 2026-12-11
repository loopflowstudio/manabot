//! Tests for cards filed in `data/trk.json`.

use crate::support::{
    game::{
        clear_summoning_sickness, five_color_setup, five_color_unfunded_setup, force_lands,
        pin_library_top, plant_in_graveyard, Scenario,
    },
    inspect::{counters_of, has_action, now, tapped},
    play::{
        activate, attack_with, cast, cast_card, castable, choose, choose_mode, enter_and_settle,
        pass_until, resolve_top, select_card, settle, spend_colorless, target_opponent,
    },
};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    flow::turn::StepKind,
    state::{
        card::Keyword,
        game_object::{ObjectId, PermanentId, PlayerId, Target},
        permanent::CounterKind,
        zone::ZoneType,
    },
};

fn dilemmas(s: &Scenario) -> u16 {
    s.game().state.turn.history[0].dilemmas_faced
}

/// Cast `name`, take bullet `mode`, and aim at `targets` in order.
fn cast_mode(s: &mut Scenario, name: &str, mode: usize, targets: &[Target]) {
    cast(s, name);
    choose_mode(s, mode);
    for &target in targets {
        assert!(s.choose_target(target), "{name}: {target:?}");
    }
    spend_colorless(s);
    settle(s);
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

    cast_mode(&mut s, "Command Decision", 1, &[]);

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
    cast_mode(&mut s, "Command Decision", 1, &[]);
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
    cast_mode(&mut s, "Command Decision", 1, &[]);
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
    cast_mode(&mut s, "Perils of the Past", 0, &[Target::Permanent(ogre)]);
    assert_eq!(s.game().characteristics(ogre).power, 5);
    cast_mode(&mut s, "Perils of the Past", 1, &[Target::Permanent(ring)]);
    s.assert_zone_size(1, ZoneType::Graveyard, 1);
}

#[test]
fn dathon_and_picard_pumps_or_takes_a_nontoken_artifact() {
    let mut s = five_color_setup(&["Dathon and Picard at El-Adrel", "Gray Ogre", "Sol Ring"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Sol Ring");
    cast_mode(
        &mut s,
        "Dathon and Picard at El-Adrel",
        0,
        &[Target::Permanent(ogre)],
    );
    assert_eq!(s.game().characteristics(ogre).power, 5);
    cast_mode(&mut s, "Dathon and Picard at El-Adrel", 1, &[]);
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

#[test]
fn dominion_assault_force_exiles_a_card_from_a_graveyard() {
    let mut s = five_color_setup(&["Dominion Assault Force", "Gray Ogre"]);
    let ogre = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    cast(&mut s, "Dominion Assault Force");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(
        s.game()
            .state
            .zones
            .zone_of(crate::support::inspect::now(&s, ogre)),
        Some(ZoneType::Exile)
    );
}

#[test]
fn make_it_so_draws_with_an_officer_or_an_untap() {
    let mut s = five_color_setup(&["Make It So", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let hand = s.zone_size(0, ZoneType::Hand);
    cast_mode(&mut s, "Make It So", 1, &[]);
    assert_eq!(s.battlefield_permanents_named(0, "Officer Token").len(), 1);
    s.assert_zone_size(0, ZoneType::Hand, hand + 2);
    cast_mode(
        &mut s,
        "Make It So",
        0,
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
    cast_mode(&mut s, "Test of Conviction", 0, &[]);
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
    cast_mode(&mut s, "Command Decision", 1, &[]);
    assert_eq!(counters_of(&s, jett, CounterKind::PlusOnePlusOne), 1);
    crate::support::game::set_counters(&mut s, jett, CounterKind::PlusOnePlusOne, 3);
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
    assert_eq!(
        s.game()
            .state
            .zones
            .zone_of(crate::support::inspect::now(&s, lorca)),
        Some(ZoneType::Hand)
    );
}

#[test]
fn the_caretaker_casts_an_opponents_card_after_a_dilemma() {
    let mut s = five_color_setup(&["The Caretaker", "Command Decision", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "The Caretaker");
    force_lands(&mut s, 0, "Island", 1);
    crate::support::game::pin_library_top(&mut s, 1, &["Gray Ogre"]);
    cast_mode(&mut s, "Command Decision", 1, &[]);
    s.advance_to_active_step(0, StepKind::End);
    settle_accepting(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
}

fn settle_accepting(s: &mut Scenario) {
    for _ in 0..40 {
        if !s.battlefield_permanents_named(0, "Gray Ogre").is_empty() {
            return;
        }
        let index = s
            .action_space()
            .actions
            .iter()
            .position(|a| !matches!(a, Action::PassPriority { .. } | Action::Decline { .. }))
            .filter(|_| s.action_space().kind != ActionSpaceKind::Priority)
            .unwrap_or_else(|| {
                s.action_space()
                    .actions
                    .iter()
                    .position(|a| matches!(a, Action::PassPriority { .. }))
                    .unwrap_or(0)
            });
        s.step_action(index);
    }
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
    let mut s = five_color_setup(&["Jett Reno, Problem Solver", "Unsummon"]);
    let jett = s.force_permanent_on_battlefield(0, "Jett Reno, Problem Solver");
    crate::support::game::set_counters(&mut s, jett, CounterKind::PlusOnePlusOne, 3);
    clear_summoning_sickness(&mut s, jett);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, jett);
    let hand = s.zone_size(0, ZoneType::Hand);
    s.set_player_mana_pool(0, "U");
    cast(&mut s, "Unsummon");
    s.choose_target(Target::Permanent(jett));
    settle(&mut s);
    // Jett returns, and the surveil trigger draws.
    s.assert_zone_size(0, ZoneType::Hand, hand + 2);
}

#[test]
fn the_caretaker_ignores_a_dilemma_faced_during_the_end_step() {
    let mut s = five_color_setup(&["The Caretaker", "Perils of the Past"]);
    let caretaker = s.force_permanent_on_battlefield(0, "The Caretaker");
    s.advance_to_active_step(0, StepKind::End);
    let library = s.zone_size(1, ZoneType::Library);
    s.set_player_mana_pool(0, "RR");
    cast_mode(
        &mut s,
        "Perils of the Past",
        0,
        &[Target::Permanent(caretaker)],
    );
    assert_eq!(dilemmas(&s), 1);
    s.assert_zone_size(1, ZoneType::Library, library);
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
    assert_eq!(
        s.game()
            .state
            .zones
            .zone_of(crate::support::inspect::now(&s, lorca)),
        Some(ZoneType::Graveyard)
    );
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
        if s.game().state.zones.zone_of(returned) != Some(ZoneType::Battlefield) {
            break;
        }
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

fn zone_of(s: &Scenario, card: ObjectId) -> Option<ZoneType> {
    s.game().state.zones.zone_of(now(s, card))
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
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = cast(&mut s, "Open Communications");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
    let card = now(&s, card);
    assert!(castable(&mut s, card));
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(!castable(&mut s, card));
    let _ = ogre;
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
