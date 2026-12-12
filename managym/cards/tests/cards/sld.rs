//! Tests for cards filed in `src/sld.rs`, in card order.

use crate::support::inspect::{card_of, counters_of};
use crate::support::{
    game::{five_color_setup, set_counters, Scenario},
    play::{
        activate, cast, choose, choose_mode, resolve_top, select_card, settle, spend_colorless,
        target_opponent,
    },
};
use managym::{
    agent::action::Action,
    state::{
        game_object::{AttachmentTarget, ObjectId, PermanentId, Target},
        permanent::CounterKind,
        zone::ZoneType,
    },
};

fn captain_with_equipment(equipment: &[&str]) -> (Scenario, PermanentId, Vec<PermanentId>) {
    let mut names = vec!["Captain America, First Avenger", "Hill Giant", "Mountain"];
    names.extend_from_slice(equipment);
    let mut s = five_color_setup(&names);
    let captain = s.force_permanent_on_battlefield(0, "Captain America, First Avenger");
    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Mountain");
    }
    let attached = equipment
        .iter()
        .map(|name| {
            let id = s.force_permanent_on_battlefield(0, name);
            let host = card_of(&s, captain);
            s.game_mut().state.permanents[id]
                .as_mut()
                .unwrap()
                .attached_to = Some(AttachmentTarget::Permanent(host));
            id
        })
        .collect();
    s.game_mut().scenario_refresh_priority().unwrap();
    (s, captain, attached)
}

fn throw(s: &mut Scenario, captain: PermanentId) {
    choose(
        s,
        |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == captain),
    );
}

/// Throw announces the Equipment before targets, so its mana value is the
/// amount divided; the other Equipment stays attached (CR 602.2b, 601.2d).
#[test]
fn captain_america_throws_the_chosen_equipment_and_divides_its_mana_value() {
    let (mut s, captain, equipment) = captain_with_equipment(&["Buster Sword", "Swiftfoot Boots"]);
    let [sword, boots] = [equipment[0], equipment[1]];
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    throw(&mut s, captain);
    let sword_object: ObjectId = card_of(&s, sword);
    select_card(&mut s, sword_object);
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == giant),
    );
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Player(p), .. } if p.0 == 1),
    );
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    choose_mode(&mut s, 2);
    spend_colorless(&mut s);
    settle(&mut s);
    let permanents = &s.game().state.permanents;
    assert!(permanents[sword].as_ref().unwrap().attached_to.is_none());
    assert!(permanents[boots].as_ref().unwrap().attached_to.is_some());
    assert_eq!(permanents[giant].as_ref().map_or(0, |p| p.damage), 2);
    s.assert_life(1, 19);
}

/// Rolling back to the announcement of Throw restores the Equipment's
/// attachment; replaying the same choices reaches the identical state
/// (CR 602.2b, 732.1).
#[test]
fn captain_america_throw_rolls_back_to_the_announcement() {
    let (mut s, captain, equipment) = captain_with_equipment(&["Buster Sword"]);
    let sword = equipment[0];
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    throw(&mut s, captain);
    let sword_object: ObjectId = card_of(&s, sword);
    s.assert_exact_restore(|s| {
        select_card(s, sword_object);
        choose(
            s,
            |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == giant),
        );
        // CR 601.2h: the Equipment is unattached with the cost, not at
        // announcement.
        assert!(s.game().state.permanents[sword]
            .as_ref()
            .unwrap()
            .attached_to
            .is_some());
    });
}

/// Equipment is unattached as a cost, so a target that leaves before
/// resolution does not bring it back and the remaining target is still hit
/// (CR 608.2b, 601.2h).
#[test]
fn captain_america_throw_still_hits_the_remaining_target_after_one_is_lost() {
    let (mut s, captain, equipment) = captain_with_equipment(&["Buster Sword"]);
    let sword = equipment[0];
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let giant_object: ObjectId = card_of(&s, giant);
    throw(&mut s, captain);
    let sword_object: ObjectId = card_of(&s, sword);
    select_card(&mut s, sword_object);
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == giant),
    );
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Player(p), .. } if p.0 == 1),
    );
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    choose_mode(&mut s, 2);
    spend_colorless(&mut s);
    crate::support::game::move_card(
        &mut s,
        giant_object,
        managym::state::zone::ZoneType::Graveyard,
    );
    settle(&mut s);
    let permanents = &s.game().state.permanents;
    assert!(permanents[sword].as_ref().unwrap().attached_to.is_none());
    s.assert_life(1, 19);
}

/// Only Equipment worth at least one damage per target can be thrown.
#[test]
fn captain_america_cannot_throw_without_attached_equipment() {
    let (mut s, captain, _) = captain_with_equipment(&[]);
    s.force_permanent_on_battlefield(1, "Hill Giant");
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == captain)));
}

/// An attached Aura is not Equipment, so it cannot pay Throw's cost.
#[test]
fn captain_america_cannot_throw_an_attached_aura() {
    let (mut s, captain, _) = captain_with_equipment(&["Pacifism"]);
    s.force_permanent_on_battlefield(1, "Hill Giant");
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == captain)));
}

/// "... Catch" at the beginning of combat on your turn attaches an Equipment
/// you control to Captain America without paying its equip cost, taking it off
/// another creature; "up to one" may choose nothing and leave it where it was.
#[test]
fn captain_america_catch_attaches_equipment_for_free_or_declines() {
    use managym::flow::turn::StepKind;
    for decline in [false, true] {
        let mut s = five_color_setup(&[
            "Captain America, First Avenger",
            "Hill Giant",
            "Buster Sword",
        ]);
        let captain = s.force_permanent_on_battlefield(0, "Captain America, First Avenger");
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        let sword = s.force_permanent_on_battlefield(0, "Buster Sword");
        let giant_card = card_of(&s, giant);
        s.game_mut().state.permanents[sword]
            .as_mut()
            .unwrap()
            .attached_to = Some(AttachmentTarget::Permanent(giant_card));
        s.advance_to_step(StepKind::BeginningOfCombat);
        if decline {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        } else {
            assert!(s.choose_target(Target::Permanent(sword)));
        }
        settle(&mut s);
        let host = s.game().state.permanents[sword]
            .as_ref()
            .unwrap()
            .attached_to;
        let expected = if decline { giant } else { captain };
        assert_eq!(
            host,
            Some(AttachmentTarget::Permanent(card_of(&s, expected)))
        );
    }
}

fn storm_grant(s: &mut Scenario) {
    use crate::support::game::player_effect;
    use managym::state::{
        effect::{EffectDuration, Modification},
        predicate::CardPredicate,
    };
    let predicate = CardPredicate {
        card_types_any: vec![
            managym::state::card::CardType::Instant,
            managym::state::card::CardType::Sorcery,
        ]
        .into(),
        ..Default::default()
    };
    player_effect(
        s,
        0,
        Modification::NextSpellHasStorm(Box::new(predicate)),
        EffectDuration::EndOfTurn,
    );
}

fn bolt_opponent(s: &mut Scenario) {
    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Mountain");
    }
    cast(s, "Lightning Bolt");
    target_opponent(s);
    settle(s);
}

/// CR 702.40a, 707.10: storm granted to the next instant copies it once per
/// spell cast before it this turn; the copy is not itself counted.
#[test]
fn storm_grant_copies_the_next_instant_once_per_earlier_spell() {
    let mut s = five_color_setup(&["Lightning Bolt", "Mountain"]);
    bolt_opponent(&mut s);
    s.assert_life(1, 17);
    storm_grant(&mut s);
    bolt_opponent(&mut s);
    // The second bolt and one copy.
    s.assert_life(1, 11);
    // The grant is spent: a third bolt is not copied.
    bolt_opponent(&mut s);
    s.assert_life(1, 8);
}

/// With no earlier spell, the granted storm copies nothing.
#[test]
fn storm_grant_with_no_earlier_spell_makes_no_copies() {
    let mut s = five_color_setup(&["Lightning Bolt", "Mountain"]);
    storm_grant(&mut s);
    bolt_opponent(&mut s);
    s.assert_life(1, 17);
}

/// Ceaseless Tempest: combat damage to a player grants storm to the next
/// instant, which is copied once for the bolt cast before it.
#[test]
fn storm_force_of_nature_combat_damage_grants_storm_to_the_next_instant() {
    use crate::support::{game::clear_summoning_sickness, play::attack_with};
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Storm, Force of Nature", "Lightning Bolt", "Mountain"]);
    let storm = s.force_permanent_on_battlefield(0, "Storm, Force of Nature");
    clear_summoning_sickness(&mut s, storm);
    bolt_opponent(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, storm);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    settle(&mut s);
    s.assert_life(1, 14);
    bolt_opponent(&mut s);
    s.assert_life(1, 8);
}

/// The grant names instants and sorceries: casting a creature spell first
/// leaves it unspent, and the next bolt is still copied once per earlier spell
/// (the creature spell counts toward storm).
#[test]
fn storm_grant_is_not_consumed_by_a_creature_spell() {
    let mut s = five_color_setup(&["Lightning Bolt", "Mountain", "Hill Giant"]);
    for _ in 0..4 {
        s.force_permanent_on_battlefield(0, "Mountain");
    }
    storm_grant(&mut s);
    cast(&mut s, "Hill Giant");
    settle(&mut s);
    cast(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    settle(&mut s);
    // The bolt and one copy for the Hill Giant.
    s.assert_life(1, 14);
}

/// CR 702.40a: storm counts spells cast by any player; an opponent's spell
/// cast in response earlier this turn adds a copy.
#[test]
fn storm_grant_counts_an_opponents_spell() {
    use crate::support::{game::force_new_card_in_hand, play::target_opponent as _t};
    let mut s = five_color_setup(&["Lightning Bolt", "Mountain"]);
    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Mountain");
    }
    cast(&mut s, "Lightning Bolt");
    _t(&mut s);
    // Opponent responds with their own spell before the grant.
    s.pass_priority();
    s.force_permanent_on_battlefield(1, "Mountain");
    let theirs = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    crate::support::play::cast_card(&mut s, theirs);
    assert!(s.choose_target(Target::Player(managym::state::game_object::PlayerId(0))));
    settle(&mut s);
    s.assert_life(0, 17);
    s.assert_life(1, 17);
    storm_grant(&mut s);
    cast(&mut s, "Lightning Bolt");
    _t(&mut s);
    settle(&mut s);
    // The bolt plus a copy per earlier spell, one of them the opponent's.
    s.assert_life(1, 8);
}

/// CR 702.40b: a spell with multiple instances of storm triggers once for
/// each; two grants on one spell copy it twice per earlier spell.
#[test]
fn storm_grants_stack_on_the_same_spell() {
    let mut s = five_color_setup(&["Lightning Bolt", "Mountain"]);
    bolt_opponent(&mut s);
    s.assert_life(1, 17);
    storm_grant(&mut s);
    storm_grant(&mut s);
    bolt_opponent(&mut s);
    // The bolt and two copies.
    s.assert_life(1, 8);
}

/// CR 702.40a, 608.2b: the storm trigger is independent of its spell, so
/// countering the original before the trigger resolves still yields the
/// copies (made from last known information), and they resolve.
#[test]
fn storm_grant_copies_survive_the_original_being_countered() {
    use crate::support::game::move_from_library;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Lightning Bolt", "Mountain", "Counterspell"]);
    let counter = move_from_library(&mut s, 1, "Counterspell", ZoneType::Hand);
    bolt_opponent(&mut s);
    s.assert_life(1, 17);
    storm_grant(&mut s);
    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Mountain");
    }
    cast(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    s.pass_priority();
    choose(
        &mut s,
        |a| matches!(a, Action::CastSpell { object, .. } if *object == counter),
    );
    let target = s
        .action_space()
        .actions
        .iter()
        .find_map(|a| match a {
            Action::ChooseTarget {
                target: t @ Target::StackSpell(_),
                ..
            } => Some(*t),
            _ => None,
        })
        .expect("Counterspell can target the bolt");
    assert!(s.choose_target(target));
    settle(&mut s);
    // The original bolt was countered; the storm copy still hit for 3.
    s.assert_life(1, 14);
}

/// Black Panther, a land to take counters from and a creature to give them to.
fn panther_board() -> (Scenario, PermanentId, PermanentId, PermanentId) {
    let mut s = five_color_setup(&[
        "Black Panther, Wakandan King",
        "Forest",
        "Gray Ogre",
        "Dryad Arbor",
        "Llanowar Elves",
    ]);
    let panther = s.force_permanent_on_battlefield(0, "Black Panther, Wakandan King");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "3");
    s.game_mut().scenario_refresh_priority().unwrap();
    (s, panther, forest, ogre)
}

fn mine_vibranium(s: &mut Scenario, panther: PermanentId, land: PermanentId, to: PermanentId) {
    activate(s, panther, 0);
    for target in [land, to] {
        if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::Permanent(target)));
        }
    }
    resolve_top(s);
}

/// Mine Vibranium moves every counter, gains that much life and draws.
#[test]
fn black_panther_mine_vibranium_moves_all_counters_gains_life_and_draws() {
    let (mut s, panther, forest, ogre) = panther_board();
    set_counters(&mut s, forest, CounterKind::PlusOnePlusOne, 3);
    let hand = s.zone_size(0, ZoneType::Hand);
    mine_vibranium(&mut s, panther, forest, ogre);
    assert_eq!(counters_of(&s, forest, CounterKind::PlusOnePlusOne), 0);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 3);
    s.assert_life(0, 23);
    s.assert_zone_size(0, ZoneType::Hand, hand + 1);
}

/// A land without counters moves nothing: no life, no card.
#[test]
fn black_panther_mine_vibranium_with_no_counters_gains_and_draws_nothing() {
    let (mut s, panther, forest, ogre) = panther_board();
    let hand = s.zone_size(0, ZoneType::Hand);
    mine_vibranium(&mut s, panther, forest, ogre);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 0);
    s.assert_life(0, 20);
    s.assert_zone_size(0, ZoneType::Hand, hand);
}

/// CR 122.5: a land that is also the chosen creature cannot give counters to
/// itself, so nothing moves.
#[test]
fn black_panther_mine_vibranium_onto_the_same_animated_land_moves_nothing() {
    let (mut s, panther, _forest, _ogre) = panther_board();
    let arbor = s.force_permanent_on_battlefield(0, "Dryad Arbor");
    set_counters(&mut s, arbor, CounterKind::PlusOnePlusOne, 2);
    let hand = s.zone_size(0, ZoneType::Hand);
    mine_vibranium(&mut s, panther, arbor, arbor);
    assert_eq!(counters_of(&s, arbor, CounterKind::PlusOnePlusOne), 2);
    s.assert_life(0, 20);
    s.assert_zone_size(0, ZoneType::Hand, hand);
}

/// Survey the Realm: Black Panther or another creature entering puts a
/// +1/+1 counter on a land.
#[test]
fn black_panther_survey_the_realm_counts_another_creature_entering() {
    let (mut s, _panther, forest, _ogre) = panther_board();
    s.set_player_mana_pool(0, "G");
    cast(&mut s, "Llanowar Elves");
    settle(&mut s);
    if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(forest)));
    }
    settle(&mut s);
    assert_eq!(counters_of(&s, forest, CounterKind::PlusOnePlusOne), 1);
}

/// Iron Man, Titan of Innovation: attacking makes a Treasure, and sacrificing
/// it fetches an artifact of mana value one higher (Treasure is mana value 0).
#[test]
fn iron_man_titan_of_innovation_trades_the_treasure_up_one() {
    use crate::support::game::clear_summoning_sickness;
    use crate::support::play::attack_with;
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Iron Man, Titan of Innovation", "Sol Ring"]);
    let iron = s.force_permanent_on_battlefield(0, "Iron Man, Titan of Innovation");
    clear_summoning_sickness(&mut s, iron);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, iron);
    crate::support::play::resolve_top(&mut s);
    // First prompt: sacrifice the Treasure; second: pick the mana value 1 artifact.
    for _ in 0..2 {
        let pick = crate::support::inspect::offered_cards(&s)[0];
        crate::support::play::select_card(&mut s, pick);
    }
    crate::support::play::settle(&mut s);
    let names: Vec<String> = s
        .game()
        .state
        .permanents
        .iter()
        .flatten()
        .map(|p| s.game().state[p.object].name.to_string())
        .collect();
    assert!(!names.iter().any(|n| n == "Treasure Token"), "{names:?}");
    assert!(names.iter().any(|n| n == "Sol Ring"), "{names:?}");
}

/// Wolverine doubles the damage he deals, then grows at the end step only if
/// he damaged another creature that turn (CR 120.2).
#[test]
fn wolverine_doubles_damage_and_grows_after_damaging_another_creature() {
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Wolverine, Best There Is", "Bushwhack", "Wall of Omens"]);
    let wolverine = s.force_permanent_on_battlefield(0, "Wolverine, Best There Is");
    let enemy = s.force_permanent_on_battlefield(1, "Wall of Omens");
    let wall = card_of(&s, enemy);
    cast(&mut s, "Bushwhack");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(wolverine)));
    assert!(s.choose_target(Target::Permanent(enemy)));
    settle(&mut s);
    // Doubled 2 damage kills the 0/4 Wall of Omens.
    assert_eq!(
        crate::support::inspect::zone_of(&s, wall),
        Some(ZoneType::Graveyard)
    );
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(counters_of(&s, wolverine, CounterKind::PlusOnePlusOne), 1);
}

#[test]
fn wolverine_without_damaging_a_creature_does_not_grow() {
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Wolverine, Best There Is"]);
    let wolverine = s.force_permanent_on_battlefield(0, "Wolverine, Best There Is");
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(counters_of(&s, wolverine, CounterKind::PlusOnePlusOne), 0);
}

/// Damage dealt to Wolverine is not damage Wolverine dealt, so he does not
/// grow; a regeneration shield (CR 701.19a) saves him from lethal damage
/// by tapping him and healing him.
#[test]
fn wolverine_regenerates_and_damage_dealt_to_him_does_not_make_him_grow() {
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Wolverine, Best There Is", "Lightning Strike"]);
    let wolverine = s.force_permanent_on_battlefield(0, "Wolverine, Best There Is");
    s.set_player_mana_pool(0, "1G");
    activate(&mut s, wolverine, 0);
    resolve_top(&mut s);
    s.set_player_mana_pool(0, "1R");
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(wolverine)));
    spend_colorless(&mut s);
    settle(&mut s);
    let permanent = s.game().state.permanents[wolverine].as_ref().unwrap();
    assert!(permanent.tapped);
    assert_eq!(permanent.damage, 0);
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(counters_of(&s, wolverine, CounterKind::PlusOnePlusOne), 0);
}
