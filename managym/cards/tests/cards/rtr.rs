//! Tests for cards filed in `src/rtr.rs`, in card order.

use crate::support::{
    game::{clear_summoning_sickness, five_color_unfunded_setup, force_new_card_in_hand},
    inspect::{offered_targets, top_spell},
    play::{
        activate, cast_profile, cast_profiles, choose_mode, settle,
        tapped_dual_land_pays_either_color,
    },
};
use managym::agent::action::ActionSpaceKind;
use managym::state::{
    card::{SpellProfile, TextSwap},
    game_object::{PlayerId, Target},
    mana::Mana,
};

/// Return to Ravnica's five Guildgates enter tapped, do nothing else as they
/// enter, are Gates and pay either of their two colors, and no other.
#[test]
fn guildgates_enter_tapped_and_supply_either_color() {
    for (name, colors) in [
        ("Azorius Guildgate", "WU"),
        ("Golgari Guildgate", "BG"),
        ("Izzet Guildgate", "UR"),
        ("Rakdos Guildgate", "BR"),
        ("Selesnya Guildgate", "GW"),
    ] {
        tapped_dual_land_pays_either_color(name, colors, |s, land| {
            assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
            assert!(s.game().state.stack_objects.is_empty());
            assert_eq!(s.game().characteristics(land).subtypes, ["Gate"]);
        });
    }
}

#[test]
fn foundations_permanent_guttersnipe() {
    use crate::support::game::five_color_setup;
    use crate::support::play::play_and_settle;
    let mut s = five_color_setup(&["Guttersnipe", "Gray Ogre", "Sol Ring", "Scout's Warning"]);
    s.force_permanent_on_battlefield(0, "Guttersnipe");
    play_and_settle(&mut s, "Gray Ogre");
    s.assert_life(1, 20);
    play_and_settle(&mut s, "Sol Ring");
    s.assert_life(1, 20);
    play_and_settle(&mut s, "Scout's Warning");
    s.assert_life(1, 18);
    s.assert_life(0, 20);
}

#[test]
fn foundations_permanent_rogues_passage() {
    use crate::support::game::five_color_setup;
    use crate::support::play::{activate, settle};
    use managym::flow::turn::StepKind;
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Rogue's Passage", "Gray Ogre", "Sol Ring"]);
    let source = s.force_permanent_on_battlefield(0, "Rogue's Passage");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let mut mana = s.clone();
    mana.set_player_mana_pool(0, "");
    crate::support::play::play_and_settle(&mut mana, "Sol Ring");
    assert!(crate::support::inspect::tapped(&mana, source));
    assert_eq!(mana.battlefield_permanents_named(0, "Sol Ring").len(), 1);
    s.set_player_mana_pool(0, "4");
    activate(&mut s, source, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(s.game().cant_be_blocked(ogre));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!s.game().cant_be_blocked(ogre));
}

#[test]
fn desecration_demon_combat_trigger_taps_and_grows_only_if_opponent_sacrifices() {
    use crate::support::{
        game::five_color_setup,
        inspect::{card_of, counters, tapped, zone_of},
        play::{choose, pass_until, select_card, settle},
    };
    use managym::{
        agent::action::Action,
        flow::turn::StepKind,
        state::{game_object::PlayerId, zone::ZoneType},
    };

    for sacrifice in [true, false] {
        let mut s = five_color_setup(&["Desecration Demon", "Gray Ogre"]);
        let demon = s.force_permanent_on_battlefield(0, "Desecration Demon");
        let fodder = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let fodder_card = card_of(&s, fodder);
        s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        assert_eq!(s.current_step(), StepKind::BeginningOfCombat);
        assert_eq!(s.game().state.combat.as_ref().unwrap().attackers().len(), 0);
        if sacrifice {
            select_card(&mut s, fodder_card);
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        assert_eq!(tapped(&s, demon), sacrifice);
        assert_eq!(counters(&s, demon), i32::from(sacrifice));
        assert_eq!(
            zone_of(&s, fodder_card),
            Some(if sacrifice {
                ZoneType::Graveyard
            } else {
                ZoneType::Battlefield
            })
        );
    }
}

/// Fencing Ace's double strike deals its damage twice in one combat.
#[test]
fn fencing_ace_deals_double_strike_damage() {
    crate::printed_creature_combat(
        "Fencing Ace",
        1,
        1,
        &[managym::state::card::Keyword::DoubleStrike],
    );
}

#[test]
fn guttersnipe_hits_before_the_triggering_spell_and_when_it_is_countered() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::zone_of,
        play::{cast_card, resolve_top, settle},
    };
    use managym::state::{player::ManaPayment, zone::ZoneType};

    let mut s = five_color_setup(&["Guttersnipe", "Day of Judgment", "Counterspell"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    s.force_permanent_on_battlefield(0, "Guttersnipe");
    let day = force_new_card_in_hand(&mut s, 0, "Day of Judgment");
    cast_card(&mut s, day);
    let mut uncountered = s.clone();
    resolve_top(&mut uncountered);
    uncountered.assert_life(1, 18);
    assert_eq!(zone_of(&uncountered, day), Some(ZoneType::Stack));

    crate::counter_pending_spell(&mut s, day, 1);
    s.assert_life(1, 20);
    settle(&mut s);
    s.assert_life(1, 18);
}

#[test]
fn rogues_passage_cannot_undo_an_already_declared_block() {
    use crate::support::{
        game::{clear_summoning_sickness, combat_priority_setup},
        play::{activate, attack_with, settle, spend_colorless},
    };
    use managym::{flow::turn::StepKind, state::game_object::Target};

    let mut s = combat_priority_setup(&["Rogue's Passage", "Hill Giant", "Gray Ogre"]);
    let passage = s.force_permanent_on_battlefield(0, "Rogue's Passage");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, giant);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, giant);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    s.set_player_mana_pool(0, "4");
    activate(&mut s, passage, 0);
    assert!(s.choose_target(Target::Permanent(giant)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.game().cant_be_blocked(giant));
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    s.assert_life(1, 20);
    assert!(s.game().state.permanents[ogre].is_none());
}

/// Chromatic Lantern taps for any color itself and gives each land you
/// control the same ability, but not the opponent's lands.
#[test]
fn chromatic_lantern_gives_you_and_your_lands_any_color() {
    let mut s = five_color_unfunded_setup(&["Chromatic Lantern", "Mountain"]);
    s.allow_priority_floats();
    let lantern = s.force_permanent_on_battlefield(0, "Chromatic Lantern");
    let mountain = s.force_permanent_on_battlefield(0, "Mountain");
    clear_summoning_sickness(&mut s, lantern);
    activate(&mut s, mountain, 0);
    choose_mode(&mut s, 1);
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("U"));
    activate(&mut s, lantern, 0);
    choose_mode(&mut s, 2);
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("UB"));
    // Give the opponent priority so their land's own ability is really
    // offered, then check it is still only Forest's {G}.
    let theirs = s.force_permanent_on_battlefield(1, "Forest");
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    crate::support::play::tap_for_mana(&mut s, theirs);
    assert_eq!(s.game().state.players[1].mana_pool, Mana::parse("G"));
}

/// Without the Lantern a land keeps its own mana ability and loses the grant.
#[test]
fn chromatic_lantern_leaving_removes_only_the_granted_ability() {
    use crate::support::{game::move_card, inspect::card_of};
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Chromatic Lantern", "Mountain"]);
    s.allow_priority_floats();
    let lantern = s.force_permanent_on_battlefield(0, "Chromatic Lantern");
    let mountain = s.force_permanent_on_battlefield(0, "Mountain");
    let object = card_of(&s, lantern);
    move_card(&mut s, object, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    crate::support::play::tap_for_mana(&mut s, mountain);
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("R"));
}

/// Chromatic Lantern adds an ability to lands but changes neither their land
/// types nor their own mana abilities.
#[test]
fn chromatic_lantern_leaves_land_types_alone() {
    let mut s = five_color_unfunded_setup(&["Chromatic Lantern", "Mountain"]);
    s.force_permanent_on_battlefield(0, "Chromatic Lantern");
    let mountain = s.force_permanent_on_battlefield(0, "Mountain");
    let subtypes = s.game().characteristics(mountain).subtypes.clone();
    assert_eq!(subtypes, ["Mountain"]);
}

/// CR 702.96a: the printed text returns one opposing nonland permanent; the
/// overload cost changes "target" to "each", so hexproof doesn't help.
#[test]
fn cyclonic_rift_overload_returns_each_opposing_nonland_permanent() {
    for profile in [
        SpellProfile::Front,
        SpellProfile::Swapped(TextSwap::Overload),
    ] {
        let mut s = five_color_unfunded_setup(&[
            "Cyclonic Rift",
            "The Terror of Serpent's Pass",
            "Sol Ring",
            "Bear Cub",
            "Island",
        ]);
        let scout = s.force_permanent_on_battlefield(1, "The Terror of Serpent's Pass");
        let ring = s.force_permanent_on_battlefield(1, "Sol Ring");
        let island = s.force_permanent_on_battlefield(1, "Island");
        let own = s.force_permanent_on_battlefield(0, "Bear Cub");
        let rift = force_new_card_in_hand(&mut s, 0, "Cyclonic Rift");
        s.set_player_mana_pool(0, "6U");
        cast_profile(&mut s, rift, profile);
        if !profile.is_front() {
            let spell = top_spell(&s).object;
            assert_eq!(s.game().state[spell].mana_value_with_x(0), 2);
            assert!(top_spell(&s).answers.chosen.is_empty());
        } else {
            assert_eq!(offered_targets(&s), [Target::Permanent(ring)]);
            assert!(s.choose_target(Target::Permanent(ring)));
        }
        settle(&mut s);
        let overloaded = !profile.is_front();
        assert!(s.game().state.permanents[ring].is_none());
        assert_eq!(s.game().state.permanents[scout].is_none(), overloaded);
        assert!(s.game().state.permanents[island].is_some());
        assert!(s.game().state.permanents[own].is_some());
    }
}

/// CR 702.96b: an overloaded spell needs no target, so it is offered when the
/// printed text has none.
#[test]
fn cyclonic_rift_overload_is_castable_with_no_legal_target() {
    let mut s = five_color_unfunded_setup(&["Cyclonic Rift"]);
    let rift = force_new_card_in_hand(&mut s, 0, "Cyclonic Rift");
    s.set_player_mana_pool(0, "6U");
    assert_eq!(
        cast_profiles(&mut s, rift),
        [SpellProfile::Swapped(TextSwap::Overload)]
    );
}

/// Sundering Growth: destroy target artifact or enchantment, then populate
/// (CR 701.36). Returns the scenario after the spell has been cast at `target`
/// and resolved, with `tokens` Goblin tokens already controlled.
fn sundering_growth_against(artifact: &str, tokens: bool) -> crate::support::game::Scenario {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        play::{cast_card, settle},
    };
    let mut s =
        five_color_unfunded_setup(&["Sundering Growth", "Dragon Fodder", "Bear Cub", artifact]);
    s.force_permanent_on_battlefield(0, "Bear Cub");
    let target = s.force_permanent_on_battlefield(1, artifact);
    if tokens {
        let fodder = force_new_card_in_hand(&mut s, 0, "Dragon Fodder");
        s.set_player_mana_pool(0, "1R");
        cast_card(&mut s, fodder);
        settle(&mut s);
        assert_eq!(s.battlefield_permanents_named(0, "Goblin Token").len(), 2);
    }
    let growth = force_new_card_in_hand(&mut s, 0, "Sundering Growth");
    s.set_player_mana_pool(0, "GW");
    cast_card(&mut s, growth);
    assert!(s.choose_target(Target::Permanent(target)));
    settle(&mut s);
    s
}

/// The populated token copies only the original's copiable values: it enters
/// untapped, without counters, and is not enlarged by the original's
/// non-copy effects (CR 707.2, CR 701.36a).
#[test]
fn sundering_growth_populate_copies_only_copiable_values_of_the_token() {
    use crate::support::inspect::counters_of;
    use managym::state::permanent::CounterKind;
    let mut s = five_color_unfunded_setup(&["Sundering Growth", "Dragon Fodder", "Sol Ring"]);
    let fodder = force_new_card_in_hand(&mut s, 0, "Dragon Fodder");
    s.set_player_mana_pool(0, "1R");
    crate::support::play::cast_card(&mut s, fodder);
    settle(&mut s);
    let originals = s.battlefield_permanents_named(0, "Goblin Token");
    for &id in &originals {
        let p = s.game_mut().state.permanents[id].as_mut().unwrap();
        p.tapped = true;
        p.change_counters(CounterKind::PlusOnePlusOne, 2);
    }
    let ring = s.force_permanent_on_battlefield(1, "Sol Ring");
    let growth = force_new_card_in_hand(&mut s, 0, "Sundering Growth");
    s.set_player_mana_pool(0, "GW");
    crate::support::play::cast_card(&mut s, growth);
    assert!(s.choose_target(Target::Permanent(ring)));
    settle(&mut s);
    let all = s.battlefield_permanents_named(0, "Goblin Token");
    let copies: Vec<_> = all.iter().filter(|id| !originals.contains(id)).collect();
    assert_eq!(copies.len(), 1);
    let copy = *copies[0];
    assert!(!s.game().state.permanents[copy].as_ref().unwrap().tapped);
    assert_eq!(counters_of(&s, copy, CounterKind::PlusOnePlusOne), 0);
    assert_eq!(s.game().characteristics(copy).pt(), (1, 1));
    assert_eq!(s.game().characteristics(originals[0]).pt(), (3, 3));
}

/// A legal but indestructible target is not destroyed, and the spell still
/// populates: the copy is another Goblin token, not the Bear Cub.
#[test]
fn sundering_growth_populates_when_the_target_survives_destruction() {
    let s = sundering_growth_against("Nutrient Block", true);
    assert_eq!(s.battlefield_permanents_named(1, "Nutrient Block").len(), 1);
    assert_eq!(s.battlefield_permanents_named(0, "Goblin Token").len(), 3);
    assert_eq!(s.battlefield_permanents_named(0, "Bear Cub").len(), 1);
}

#[test]
fn sundering_growth_destroys_target_then_populates() {
    let s = sundering_growth_against("Sol Ring", true);
    assert!(s.battlefield_permanents_named(1, "Sol Ring").is_empty());
    assert_eq!(s.battlefield_permanents_named(0, "Goblin Token").len(), 3);
}

/// With no creature token (a nontoken creature is not one), populate does
/// nothing after the destruction.
#[test]
fn sundering_growth_without_a_creature_token_only_destroys() {
    let s = sundering_growth_against("Sol Ring", false);
    assert!(s.battlefield_permanents_named(1, "Sol Ring").is_empty());
    assert_eq!(s.battlefield_permanents_named(0, "Bear Cub").len(), 1);
    assert_eq!(s.game().state.permanents.iter().flatten().count(), 1);
}

/// CR 608.2b: with its only target gone, the spell fizzles without populating.
#[test]
fn sundering_growth_fizzles_without_populating_when_its_target_is_illegal() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand, move_card},
        inspect::card_of,
        play::{cast_card, settle},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Sundering Growth", "Dragon Fodder", "Sol Ring"]);
    let fodder = force_new_card_in_hand(&mut s, 0, "Dragon Fodder");
    s.set_player_mana_pool(0, "1R");
    cast_card(&mut s, fodder);
    settle(&mut s);
    let ring = s.force_permanent_on_battlefield(1, "Sol Ring");
    let growth = force_new_card_in_hand(&mut s, 0, "Sundering Growth");
    s.set_player_mana_pool(0, "GW");
    cast_card(&mut s, growth);
    assert!(s.choose_target(Target::Permanent(ring)));
    let ring_card = card_of(&s, ring);
    move_card(&mut s, ring_card, ZoneType::Exile);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Goblin Token").len(), 2);
}

/// Populating a token that is itself a copy of another creature copies that
/// creature (CR 707.2), and the new token's "enters with" counters and enters
/// trigger work as for any permanent that enters (CR 614.1c, CR 603.6a).
#[test]
fn sundering_growth_populates_a_token_copy_of_a_creature_and_it_enters_normally() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::counters_of,
        play::{cast_card, choose_mode, settle},
    };
    use managym::state::permanent::CounterKind;
    let mut s = five_color_setup(&[
        "Sundering Growth",
        "Devastating Onslaught",
        "Dockworker Drone",
        "Sol Ring",
    ]);
    let drone = s.force_permanent_on_battlefield(0, "Dockworker Drone");
    let onslaught = force_new_card_in_hand(&mut s, 0, "Devastating Onslaught");
    cast_card(&mut s, onslaught);
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(drone)));
    settle(&mut s);
    let drones = s.battlefield_permanents_named(0, "Dockworker Drone");
    assert_eq!(drones.len(), 2);
    let token = *drones.iter().find(|&&id| id != drone).unwrap();
    let token_counters = counters_of(&s, token, CounterKind::PlusOnePlusOne);
    assert!(token_counters >= 1);

    let ring = s.force_permanent_on_battlefield(1, "Sol Ring");
    let growth = force_new_card_in_hand(&mut s, 0, "Sundering Growth");
    cast_card(&mut s, growth);
    assert!(s.choose_target(Target::Permanent(ring)));
    settle(&mut s);
    let drones = s.battlefield_permanents_named(0, "Dockworker Drone");
    assert_eq!(drones.len(), 3);
    let populated = *drones
        .iter()
        .find(|&&id| id != drone && id != token)
        .unwrap();
    assert!(!s.game().state[crate::support::inspect::card_of(&s, populated)].is_card());
    assert_eq!(
        counters_of(&s, populated, CounterKind::PlusOnePlusOne),
        token_counters
    );
}
