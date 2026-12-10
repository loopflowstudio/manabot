//! Tests for cards filed in `src/wwk.rs`, in card order.
use crate::support::{
    game::{five_color_setup, force_new_card_in_hand, until_end_of_turn, Scenario},
    inspect::{card_of, hand, offered_cards_with_aliases, zone_of},
    play::{activate, bolt, cast_card, castable, choose_mode, select_card, settle},
};
use managym::agent::action::{Action, ActionSpaceKind, ActionType};
use managym::state::effect::Modification;
use managym::state::game_object::PlayerId;
use managym::state::target::Target;
use managym::state::zone::ZoneType;

/// Place every Kalastria trigger, targeting the opponent; return how many.
fn place_targeting_opponent(s: &mut crate::support::game::Scenario) -> usize {
    for _ in 0..20 {
        match s.action_space().kind {
            ActionSpaceKind::ChooseTarget => {
                assert!(s.choose_target(Target::Player(PlayerId(1))));
            }
            ActionSpaceKind::OrderTriggers => s.step_action(0),
            _ => break,
        }
    }
    s.game().state.stack_objects.len()
}

/// Kalastria Highborn's target player is announced as the trigger is put on
/// the stack (CR 603.3d), before the optional {B} is offered on resolution.
#[test]
fn kalastria_highborn_targets_before_offering_its_payment() {
    let mut s = five_color_setup(&["Kalastria Highborn", "Lightning Bolt"]);
    let highborn = s.force_permanent_on_battlefield(0, "Kalastria Highborn");
    bolt(&mut s, highborn);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert_eq!(place_targeting_opponent(&mut s), 1);
    s.set_player_mana_pool(0, "BBB");
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    let pending = s.game().clone();
    for pay in [true, false] {
        *s.game_mut() = pending.clone();
        if pay {
            assert!(s.take_action_by_type(ActionType::PayCost));
        } else {
            crate::support::play::choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        s.assert_life(1, if pay { 18 } else { 20 });
        s.assert_life(0, if pay { 22 } else { 20 });
    }
}

/// The Vampire test reads the dying creature as it last existed: a copy of
/// Kalastria and a creature granted Vampire trigger it; a Vampire whose
/// creature types were replaced does not.
#[test]
fn kalastria_highborn_reads_a_dying_creatures_last_known_types() {
    for (case, expected) in [("copy", 2), ("granted", 1), ("stripped", 0)] {
        let mut s = five_color_setup(&[
            "Kalastria Highborn",
            "Gray Ogre",
            "Stromkirk Bloodthief",
            "Lightning Bolt",
        ]);
        let highborn = s.force_permanent_on_battlefield(0, "Kalastria Highborn");
        let victim = match case {
            "copy" => {
                let island = s.force_permanent_on_battlefield(0, "Island");
                let original = s.game().state[card_of(&s, highborn)].clone();
                let copy = card_of(&s, island);
                s.game_mut().state[copy].become_copy_of(&original, &[]);
                island
            }
            "granted" => {
                let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
                until_end_of_turn(
                    &mut s,
                    ogre,
                    Modification::AddSubtypes(vec!["Vampire".into()]),
                );
                ogre
            }
            _ => {
                let thief = s.force_permanent_on_battlefield(0, "Stromkirk Bloodthief");
                until_end_of_turn(
                    &mut s,
                    thief,
                    Modification::SetCreatureTypes(vec!["Citizen".into()]),
                );
                thief
            }
        };
        bolt(&mut s, victim);
        assert_eq!(place_targeting_opponent(&mut s), expected, "{case}");
    }
}

/// Dragonmaster Outcast makes a 5/5 flying Dragon at its controller's
/// upkeep only while that player controls six or more lands.
#[test]
fn dragonmaster_outcast_makes_a_dragon_with_six_lands() {
    use crate::support::game::{five_color_setup, force_lands};
    use managym::{flow::turn::StepKind, state::card::Keyword};
    for (lands, dragons) in [(5, 0), (6, 1)] {
        let mut s = five_color_setup(&["Dragonmaster Outcast"]);
        s.force_permanent_on_battlefield(0, "Dragonmaster Outcast");
        let have = s.zone_size(0, managym::state::zone::ZoneType::Battlefield) - 1;
        force_lands(&mut s, 0, "Mountain", lands - have.min(lands));
        force_lands(&mut s, 1, "Forest", 6);
        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::Draw);
        let made = s.battlefield_permanents_named(0, "Dragon Token");
        assert_eq!(made.len(), dragons, "{lands} lands");
        if let Some(&dragon) = made.first() {
            let view = s.game().characteristics(dragon);
            assert_eq!((view.power, view.toughness), (5, 5));
            assert!(view.keywords.has(Keyword::Flying));
        }
    }
}

#[test]
fn foundations_grant_basilisk_collar() {
    use managym::state::card::Keyword;
    crate::check_attachment_grant(
        "Basilisk Collar",
        Some("2"),
        (2, 2),
        &[Keyword::Deathtouch, Keyword::Lifelink],
    );
}

#[test]
fn foundations_5f_pulse_tracker() {
    use managym::flow::turn::StepKind;
    let (mut s, ..) = crate::attack_and_resolve("Pulse Tracker");
    assert_eq!((s.life(0), s.life(1)), (20, 19));
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!((s.life(0), s.life(1)), (20, 18));
}

fn eye_of_ugin_setup() -> Scenario {
    five_color_setup(&[
        "Eye of Ugin",
        "Void Winnower",
        "Three Tree Mascot",
        "Taurean Mauler",
        "Shivan Dragon",
        "Sol Ring",
        "Consign to Memory",
    ])
}

/// "Colorless Eldrazi spells you cast cost {2} less": Void Winnower
/// ({9}) is castable from seven mana and the changeling Three Tree
/// Mascot ({2}, every creature type) from none. Colorless Sol Ring and
/// red Shivan Dragon are not reduced, nor are the opponent's spells.
/// The discounted Winnower is still a colorless spell Consign to Memory
/// can counter.
#[test]
fn eye_of_ugin_reduces_only_your_colorless_eldrazi_spells() {
    let mut s = eye_of_ugin_setup();
    let winnower = force_new_card_in_hand(&mut s, 0, "Void Winnower");
    s.set_player_mana_pool(0, "7");
    assert!(!castable(&mut s, winnower), "no Eye yet");
    s.force_permanent_on_battlefield(0, "Eye of Ugin");
    assert!(castable(&mut s, winnower));

    s.set_player_mana_pool(0, "");
    let mascot = force_new_card_in_hand(&mut s, 0, "Three Tree Mascot");
    let sol_ring = force_new_card_in_hand(&mut s, 0, "Sol Ring");
    assert!(castable(&mut s, mascot));
    assert!(!castable(&mut s, sol_ring));
    s.set_player_mana_pool(0, "2RR");
    let dragon = force_new_card_in_hand(&mut s, 0, "Shivan Dragon");
    assert!(!castable(&mut s, dragon));
    let mauler = force_new_card_in_hand(&mut s, 0, "Taurean Mauler");
    s.set_player_mana_pool(0, "R");
    assert!(!castable(&mut s, mauler), "colored changeling");
    s.game_mut().state[mauler].color_override = Some(Default::default());
    assert!(
        castable(&mut s, mauler),
        "colorless changeling with a red cost"
    );

    let mut theirs = eye_of_ugin_setup();
    theirs.force_permanent_on_battlefield(1, "Eye of Ugin");
    let winnower_mine = force_new_card_in_hand(&mut theirs, 0, "Void Winnower");
    theirs.set_player_mana_pool(0, "7");
    assert!(!castable(&mut theirs, winnower_mine), "the opponent's Eye");

    s.set_player_mana_pool(0, "7");
    cast_card(&mut s, winnower);
    let consign = force_new_card_in_hand(&mut s, 1, "Consign to Memory");
    s.pass_priority();
    cast_card(&mut s, consign);
    choose_mode(&mut s, 0);
    assert!(
        s.choose_target(Target::StackSpell(crate::support::inspect::now(
            &s, winnower
        )))
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, winnower), Some(ZoneType::Graveyard));
}

/// "{7}, {T}: Search your library for a colorless creature card":
/// the search uses cards' current colors, not their printed mana costs.
#[test]
fn eye_of_ugin_tutors_a_colorless_creature_card() {
    let mut s = eye_of_ugin_setup();
    let eye = s.force_permanent_on_battlefield(0, "Eye of Ugin");
    s.set_player_mana_pool(0, "");
    s.allow_priority_floats();
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!s.action_space().actions.iter().any(|action| matches!(
        action, Action::ActivateAbility { permanent, .. } | Action::TapForMana { permanent, .. }
            if *permanent == eye
    )));
    // Use one real library card's effective color to model a color-changing effect.
    for card in crate::support::inspect::library(&s, 0) {
        if s.game().state[card].name == "Shivan Dragon" {
            s.game_mut().state[card].color_override = Some(Default::default());
        }
    }
    s.set_player_mana_pool(0, "7");
    activate(&mut s, eye, 0);
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "the tutor is not a mana ability"
    );
    s.pass_priority();
    s.pass_priority();
    let offered = offered_cards_with_aliases(&s);
    let mut names: Vec<String> = offered
        .iter()
        .map(|&card| s.game().state[card].name.clone())
        .collect();
    names.sort();
    names.dedup();
    assert_eq!(
        names,
        ["Shivan Dragon", "Three Tree Mascot", "Void Winnower"]
    );
    let winnower = *offered
        .iter()
        .find(|&&card| s.game().state[card].name == "Void Winnower")
        .unwrap();
    select_card(&mut s, winnower);
    settle(&mut s);
    assert_eq!(zone_of(&s, winnower), Some(ZoneType::Hand));
    assert_eq!(hand(&s, 0).len(), 1);
}

#[test]
fn kalastria_highborn_counts_simultaneous_deaths_but_cannot_pay_for_an_illegal_target() {
    use crate::support::play::{cast, resolve_top, settle, spend_colorless};

    let mut s = five_color_setup(&[
        "Kalastria Highborn",
        "Stromkirk Bloodthief",
        "Day of Judgment",
        "Crystal Barricade",
    ]);
    for name in ["Kalastria Highborn", "Stromkirk Bloodthief"] {
        s.force_permanent_on_battlefield(0, name);
    }
    cast(&mut s, "Day of Judgment");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(place_targeting_opponent(&mut s), 2);

    s.force_permanent_on_battlefield(1, "Crystal Barricade");
    s.set_player_mana_pool(0, "BB");
    for _ in 0..2 {
        resolve_top(&mut s);
        assert_eq!(
            s.action_space().kind,
            ActionSpaceKind::Priority,
            "no PayOrNot"
        );
    }
    settle(&mut s);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(s.game().state.players[0].mana_pool.total(), 2);
    s.assert_life(0, 20);
    s.assert_life(1, 20);
}

/// Nature's Claim destroys the artifact and its controller, not the caster,
/// gains 4 life.
#[test]
fn natures_claim_gives_the_destroyed_permanents_controller_four_life() {
    let mut s = five_color_setup(&["Nature's Claim", "Sol Ring"]);
    let ring = s.force_permanent_on_battlefield(1, "Sol Ring");
    let card = card_of(&s, ring);
    s.game_mut().scenario_refresh_priority().unwrap();
    crate::support::play::cast_owned(&mut s, "Nature's Claim");
    assert!(s.choose_target(Target::Permanent(ring)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    s.assert_life(1, 24);
    s.assert_life(0, 20);
}

/// If the target is illegal on resolution the spell does nothing: no life.
#[test]
fn natures_claim_with_an_illegal_target_gains_no_life() {
    use crate::support::game::until_end_of_turn;
    use managym::state::{
        card::{Keyword, Keywords},
        effect::Modification,
    };
    let mut s = five_color_setup(&["Nature's Claim", "Sol Ring"]);
    let ring = s.force_permanent_on_battlefield(1, "Sol Ring");
    s.game_mut().scenario_refresh_priority().unwrap();
    crate::support::play::cast_owned(&mut s, "Nature's Claim");
    assert!(s.choose_target(Target::Permanent(ring)));
    until_end_of_turn(
        &mut s,
        ring,
        Modification::AddKeywords(Keywords::of(&[Keyword::Hexproof])),
    );
    settle(&mut s);
    assert!(s.game().state.permanents[ring].is_some());
    s.assert_life(1, 20);
}
