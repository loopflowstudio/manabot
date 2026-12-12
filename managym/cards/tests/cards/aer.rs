//! Tests for cards filed in `src/aer.rs`, in card order.

use crate::support::{
    game::{five_color_setup, five_color_setup_counts, set_counters},
    inspect::keywords,
    play::{cast_owned, settle},
};
use managym::state::{card::Keyword, game_object::Target, permanent::CounterKind, zone::ZoneType};

#[test]
fn heroic_intervention_protects_only_your_permanents() {
    let mut s = five_color_setup(&["Heroic Intervention", "Gray Ogre", "Sol Ring"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
    let foe = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_owned(&mut s, "Heroic Intervention");
    settle(&mut s);
    for id in [ogre, ring] {
        assert!(keywords(&s, id).has(Keyword::Hexproof));
        assert!(keywords(&s, id).has(Keyword::Indestructible));
    }
    assert!(!keywords(&s, foe).has(Keyword::Hexproof));
    let late = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(!keywords(&s, late).has(Keyword::Hexproof));
    assert!(!keywords(&s, late).has(Keyword::Indestructible));
}

#[test]
fn heroic_intervention_does_not_save_a_planeswalker_at_zero_loyalty() {
    use crate::support::{
        inspect::{card_of, zone_of},
        play::cast,
    };

    let mut s = five_color_setup(&[
        "Heroic Intervention",
        "Lightning Bolt",
        "Chandra, Torch of Defiance",
    ]);
    let walker = s.force_permanent_on_battlefield(0, "Chandra, Torch of Defiance");
    let card = card_of(&s, walker);
    set_counters(&mut s, walker, CounterKind::Loyalty, 3);
    cast_owned(&mut s, "Heroic Intervention");
    settle(&mut s);
    assert!(keywords(&s, walker).has(Keyword::Indestructible));
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(walker)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

/// "{T}: Add {G}": a 1/3 that taps for green once it is no longer
/// summoning-sick.
#[test]
fn foundations_5f_druid_of_the_cowl() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup},
        inspect::tapped,
        play::tap_for_mana,
    };
    use managym::{
        flow::turn::StepKind,
        state::{mana::Mana, player::ManaFloats},
    };
    let mut s = five_color_unfunded_setup(&["Druid of the Cowl"]);
    s.game_mut().mana_floats[0] = ManaFloats::All;
    let druid = s.force_permanent_on_battlefield(0, "Druid of the Cowl");
    assert_eq!(s.game().characteristics(druid).pt(), (1, 3));
    clear_summoning_sickness(&mut s, druid);
    s.advance_to_active_step(0, StepKind::Upkeep);
    tap_for_mana(&mut s, druid);
    assert!(tapped(&s, druid));
    assert_eq!(
        s.game().state.players[0].mana_pool.mana(),
        &Mana::parse("G")
    );
}

/// Fatal Push: mana value 2 or less always; with revolt (any permanent left
/// the battlefield under your control this turn) mana value 4 or less.
fn push_into(creature: &str, revolt: bool) -> Option<managym::state::zone::ZoneType> {
    use crate::support::{
        inspect::{card_of, zone_of},
        play::bolt,
    };
    let mut s = five_color_setup(&["Fatal Push", creature, "Llanowar Elves", "Lightning Bolt"]);
    let victim = s.force_permanent_on_battlefield(1, creature);
    let card = card_of(&s, victim);
    if revolt {
        let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
        s.game_mut().scenario_refresh_priority().unwrap();
        bolt(&mut s, elves);
        settle(&mut s);
    }
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_owned(&mut s, "Fatal Push");
    assert!(s.choose_target(Target::Permanent(victim)));
    settle(&mut s);
    zone_of(&s, card)
}

#[test]
fn fatal_push_destroys_mana_value_two_or_less_without_revolt() {
    assert_eq!(
        push_into("Llanowar Elves", false),
        Some(ZoneType::Graveyard)
    );
}

#[test]
fn fatal_push_spares_mana_value_three_without_revolt_and_kills_it_with() {
    assert_eq!(push_into("Gray Ogre", false), Some(ZoneType::Battlefield));
    assert_eq!(push_into("Gray Ogre", true), Some(ZoneType::Graveyard));
}

#[test]
fn fatal_push_with_revolt_still_spares_mana_value_five_or_more() {
    assert_eq!(push_into("Siege Wurm", true), Some(ZoneType::Battlefield));
}

/// Sram draws for each Aura, Equipment or Vehicle spell its controller
/// casts, and for nothing else.
#[test]
fn sram_draws_for_aura_equipment_and_vehicle_spells_only() {
    use crate::support::{inspect::hand, play::cast};
    for (spell, draws) in [
        ("Swiftfoot Boots", 1),
        ("Pacifism", 1),
        ("Cultivator's Caravan", 1),
        ("Gray Ogre", 0),
    ] {
        let mut s = five_color_setup(&["Sram, Senior Edificer", spell, "Gray Ogre"]);
        s.force_permanent_on_battlefield(0, "Sram, Senior Edificer");
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        let before = hand(&s, 0).len();
        cast(&mut s, spell);
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), before + draws, "{spell}");
    }
}

/// Revolt counts a token leaving the battlefield, whatever moved it: a
/// sacrificed Treasure turns Fatal Push up to mana value 4.
#[test]
fn fatal_push_revolt_counts_a_sacrificed_token() {
    use crate::support::{
        inspect::{card_of, permanent_named, zone_of},
        play::{activate_first, choose},
    };
    use managym::{agent::action::Action, state::game_object::PlayerId};
    let mut s = five_color_setup(&["Fatal Push", "Gray Ogre"]);
    s.allow_priority_floats();
    let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = card_of(&s, victim);
    s.game_mut().create_token("token.treasure", PlayerId(0));
    let treasure = permanent_named(&s, "Treasure Token");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate_first(&mut s, treasure);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { .. }));
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Treasure Token")
        .is_empty());
    cast_owned(&mut s, "Fatal Push");
    assert!(s.choose_target(Target::Permanent(victim)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

/// Sram's draw trigger resolves while the Equipment spell that caused it is
/// still on the stack.
#[test]
fn sram_trigger_resolves_before_the_spell_that_caused_it() {
    use crate::support::{
        inspect::{hand, zone_of},
        play::{cast, resolve_top, spend_colorless},
    };
    let mut s = five_color_setup(&["Sram, Senior Edificer", "Swiftfoot Boots"]);
    s.force_permanent_on_battlefield(0, "Sram, Senior Edificer");
    let before = hand(&s, 0).len();
    let boots = cast(&mut s, "Swiftfoot Boots");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    // `cast` conjures the card into the stack, so the draw is the only gain.
    assert_eq!(hand(&s, 0).len(), before + 1);
    assert_eq!(zone_of(&s, boots), Some(ZoneType::Stack));
}

/// Revolt counts only permanents that left under your control: an opposing
/// permanent dying leaves Fatal Push at mana value 2 or less.
#[test]
fn fatal_push_revolt_ignores_an_opponents_permanent_leaving() {
    use crate::support::{
        inspect::{card_of, zone_of},
        play::bolt,
    };
    let mut s = five_color_setup(&[
        "Fatal Push",
        "Gray Ogre",
        "Llanowar Elves",
        "Lightning Bolt",
    ]);
    let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = card_of(&s, victim);
    let elves = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    s.game_mut().scenario_refresh_priority().unwrap();
    bolt(&mut s, elves);
    settle(&mut s);
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_owned(&mut s, "Fatal Push");
    assert!(s.choose_target(Target::Permanent(victim)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
}

#[test]
fn metallic_mimic_adds_a_counter_only_to_later_chosen_type_creatures_you_control() {
    use crate::support::{
        inspect::{counters, permanent_named},
        play::{cast, choose_entry_value, enter_and_settle, resolve_top, spend_colorless},
    };

    let mut s = five_color_setup(&["Metallic Mimic", "Llanowar Elves", "Gray Ogre"]);
    let early = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    cast(&mut s, "Metallic Mimic");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Elf");
    let mimic = permanent_named(&s, "Metallic Mimic");
    assert!(s.game().characteristics(mimic).has_subtype("Elf"));
    assert!(s.game().characteristics(mimic).has_subtype("Shapeshifter"));
    assert_eq!(counters(&s, mimic), 0);
    assert_eq!(counters(&s, early), 0);

    s.force_permanent_on_battlefield(1, "Llanowar Elves");
    enter_and_settle(&mut s, "Llanowar Elves");
    let mine: Vec<_> = s.battlefield_permanents_named(0, "Llanowar Elves");
    assert_eq!(mine.len(), 2);
    assert_eq!(mine.iter().map(|&id| counters(&s, id)).sum::<i32>(), 1);
    for id in s.battlefield_permanents_named(1, "Llanowar Elves") {
        assert_eq!(counters(&s, id), 0);
    }

    enter_and_settle(&mut s, "Gray Ogre");
    assert_eq!(counters(&s, permanent_named(&s, "Gray Ogre")), 0);
}

/// CR 702.136a, 614.12: Riot's counter-or-haste answer is separate from the
/// entry's own creature-type choice, so Metallic Mimic under Rhythm of the
/// Wild makes both.
#[test]
fn metallic_mimic_under_rhythm_of_the_wild_makes_both_choices() {
    use crate::support::{
        inspect::{counters, permanent_named},
        play::{cast, choose_entry_value, choose_mode, resolve_top, settle, spend_colorless},
    };

    let mut s = five_color_setup(&["Metallic Mimic", "Rhythm of the Wild"]);
    s.force_permanent_on_battlefield(0, "Rhythm of the Wild");
    cast(&mut s, "Metallic Mimic");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Elf");
    choose_mode(&mut s, 0);
    settle(&mut s);
    let mimic = permanent_named(&s, "Metallic Mimic");
    assert!(s.game().characteristics(mimic).has_subtype("Elf"));
    assert_eq!(counters(&s, mimic), 1);
}

#[test]
fn metallic_mimic_offers_only_creature_types() {
    let types = managym::state::subtype::creature_type_names();
    assert!(types.contains(&"Shapeshifter"));
    assert!(!types.contains(&"Artifact"));
    assert!(!types.contains(&"Vehicle"));
}

#[test]
fn metallic_mimic_counts_a_copy_by_the_types_it_enters_with() {
    use crate::support::{
        inspect::{counters, permanent_named},
        play::{cast, cast_clone_as, choose_entry_value, resolve_top, spend_colorless},
    };

    let mut s = five_color_setup(&["Metallic Mimic", "Clone", "Clone", "Llanowar Elves"]);
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    cast(&mut s, "Metallic Mimic");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Shapeshifter");
    let mimic = permanent_named(&s, "Metallic Mimic");

    let copy = cast_clone_as(&mut s, elves);
    let copy = crate::support::inspect::permanent_of(&s, copy).unwrap();
    assert_eq!(counters(&s, copy), 0);
    assert_eq!(counters(&s, mimic), 0);
}

/// Mechanized Production copies the enchanted artifact each upkeep, and
/// wins once eight artifacts share a name (CR 201.2, 707.2).
fn cast_mechanized_production(
    s: &mut crate::support::game::Scenario,
    host: managym::state::game_object::PermanentId,
) {
    use crate::support::play::{cast, spend_colorless};
    cast(s, "Mechanized Production");
    assert!(s.choose_target(Target::Permanent(host)));
    spend_colorless(s);
    settle(s);
}

#[test]
fn mechanized_production_copies_the_enchanted_artifact_each_upkeep() {
    let mut s = five_color_setup(&["Mechanized Production", "Sol Ring"]);
    let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
    mechanized_production_at_upkeep(&mut s, ring);
    settle(&mut s);
    let rings = s.battlefield_permanents_named(0, "Sol Ring");
    assert_eq!(rings.len(), 2);
    assert!(!s.game().is_game_over());
}

#[test]
fn mechanized_production_wins_with_eight_artifacts_of_one_name() {
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Mechanized Production", "Sol Ring"]);
    let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Sol Ring");
    }
    cast_mechanized_production(&mut s, ring);
    let mut upkeeps = 0;
    while !s.game().is_game_over() && upkeeps < 6 {
        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::Upkeep);
        settle(&mut s);
        upkeeps += 1;
    }
    // Four Sol Rings plus one token per upkeep: the fourth upkeep makes the
    // eighth, and the same resolution wins ("Then if you control eight...").
    assert!(s.game().is_game_over());
    assert_eq!(upkeeps, 4);
    assert_eq!(s.battlefield_permanents_named(0, "Sol Ring").len(), 8);
}

/// Put Mechanized Production on `host` and stop at the opening player's
/// upkeep with its trigger on the stack.
fn mechanized_production_at_upkeep(
    s: &mut crate::support::game::Scenario,
    host: managym::state::game_object::PermanentId,
) {
    use managym::flow::turn::StepKind;
    cast_mechanized_production(s, host);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Upkeep);
}

/// The eight same-name artifacts need not share the enchanted artifact's name.
#[test]
fn mechanized_production_wins_with_eight_of_a_name_other_than_the_enchanted_one() {
    let mut s = five_color_setup_counts(&[
        ("Mechanized Production", 1),
        ("Burnished Hart", 1),
        ("Sol Ring", 8),
    ]);
    let hart = s.force_permanent_on_battlefield(0, "Burnished Hart");
    for _ in 0..8 {
        s.force_permanent_on_battlefield(0, "Sol Ring");
    }
    assert_eq!(s.battlefield_permanents_named(0, "Sol Ring").len(), 8);
    mechanized_production_at_upkeep(&mut s, hart);
    settle(&mut s);
    assert!(s.game().is_game_over());
    assert_eq!(s.battlefield_permanents_named(0, "Burnished Hart").len(), 2);
}

/// Eight same-name permanents that are not artifacts do not win.
#[test]
fn mechanized_production_does_not_count_same_name_nonartifacts() {
    let mut s = five_color_setup_counts(&[
        ("Mechanized Production", 1),
        ("Sol Ring", 1),
        ("Gray Ogre", 8),
    ]);
    let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
    for _ in 0..8 {
        s.force_permanent_on_battlefield(0, "Gray Ogre");
    }
    mechanized_production_at_upkeep(&mut s, ring);
    settle(&mut s);
    assert!(!s.game().is_game_over());
    assert_eq!(s.battlefield_permanents_named(0, "Sol Ring").len(), 2);
}

/// With the enchanted artifact gone in response, the Aura falls off as a
/// state-based action, no token is made, and the win check still happens.
#[test]
fn mechanized_production_still_checks_for_a_win_after_its_artifact_dies() {
    use crate::support::{inspect::card_of, play::bolt};
    let mut s = five_color_setup_counts(&[
        ("Mechanized Production", 1),
        ("Burnished Hart", 1),
        ("Lightning Bolt", 1),
        ("Sol Ring", 8),
    ]);
    let hart = s.force_permanent_on_battlefield(0, "Burnished Hart");
    for _ in 0..8 {
        s.force_permanent_on_battlefield(0, "Sol Ring");
    }
    mechanized_production_at_upkeep(&mut s, hart);
    let aura = s.battlefield_permanents_named(0, "Mechanized Production")[0];
    let production = card_of(&s, aura);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    bolt(&mut s, hart);
    assert!(s
        .battlefield_permanents_named(0, "Burnished Hart")
        .is_empty());
    assert_eq!(
        crate::support::inspect::zone_of(&s, production),
        Some(ZoneType::Graveyard)
    );
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Burnished Hart")
        .is_empty());
    assert!(s.game().is_game_over());
}

/// When the Aura and its artifact leave together, the token is a copy of the
/// artifact as it last existed (CR 608.2h).
#[test]
fn mechanized_production_copies_the_last_known_artifact_when_both_leave_together() {
    use crate::support::play::cast_profile;
    use managym::state::card::{SpellProfile, TextSwap};
    let mut s = five_color_setup(&["Mechanized Production", "Sol Ring", "Cyclonic Rift"]);
    let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
    mechanized_production_at_upkeep(&mut s, ring);
    s.pass_priority();
    let rift = crate::support::game::force_new_card_in_hand(&mut s, 1, "Cyclonic Rift");
    s.set_player_mana_pool(1, "5UU");
    cast_profile(&mut s, rift, SpellProfile::Swapped(TextSwap::Overload));
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Mechanized Production")
        .is_empty());
    assert_eq!(s.battlefield_permanents_named(0, "Sol Ring").len(), 1);
}

/// The win check follows the token's creation in the same resolution, before
/// any enters-the-battlefield trigger of the token resolves.
#[test]
fn mechanized_production_wins_before_the_token_enters_trigger_resolves() {
    let mut s = five_color_setup_counts(&[("Mechanized Production", 1), ("Well-Worn Spatula", 7)]);
    let spatulas: Vec<_> = (0..7)
        .map(|_| s.force_permanent_on_battlefield(0, "Well-Worn Spatula"))
        .collect();
    mechanized_production_at_upkeep(&mut s, spatulas[0]);
    settle(&mut s);
    assert!(s.game().is_game_over());
    assert_eq!(
        s.life(0),
        20,
        "the token's life-gain trigger never resolved"
    );
}

/// The token has the copied artifact's enters-the-battlefield ability.
#[test]
fn mechanized_production_token_triggers_the_copied_enters_ability() {
    let mut s = five_color_setup(&["Mechanized Production", "Well-Worn Spatula"]);
    let spatula = s.force_permanent_on_battlefield(0, "Well-Worn Spatula");
    mechanized_production_at_upkeep(&mut s, spatula);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Well-Worn Spatula").len(),
        2
    );
    assert_eq!(s.life(0), 22);
}

/// The token copies printed characteristics only: no tapped status or counters.
#[test]
fn mechanized_production_token_copies_neither_counters_nor_tapped_status() {
    use crate::support::inspect::{counters, tapped};
    let mut s = five_color_setup(&["Mechanized Production", "Burnished Hart"]);
    let hart = s.force_permanent_on_battlefield(0, "Burnished Hart");
    set_counters(&mut s, hart, CounterKind::PlusOnePlusOne, 2);
    s.game_mut().state.permanents[hart].as_mut().unwrap().tapped = true;
    mechanized_production_at_upkeep(&mut s, hart);
    settle(&mut s);
    let harts = s.battlefield_permanents_named(0, "Burnished Hart");
    assert_eq!(harts.len(), 2);
    let token = *harts.iter().find(|id| **id != hart).unwrap();
    assert_eq!(counters(&s, token), 0);
    assert!(!tapped(&s, token));
}

/// A copied {X} cost counts X as zero, so an X-counter creature enters as 0/0.
#[test]
fn mechanized_production_copies_an_x_cost_artifact_with_x_zero() {
    let mut s = five_color_setup(&["Mechanized Production", "Marketback Walker"]);
    let walker = s.force_permanent_on_battlefield(0, "Marketback Walker");
    set_counters(&mut s, walker, CounterKind::PlusOnePlusOne, 3);
    mechanized_production_at_upkeep(&mut s, walker);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Marketback Walker").len(),
        1
    );
}

/// Enchanting a token copies the token's original characteristics.
#[test]
fn mechanized_production_copies_an_enchanted_token() {
    use crate::support::play::enter_and_settle;
    let mut s = five_color_setup(&["Mechanized Production", "Blood Fountain"]);
    enter_and_settle(&mut s, "Blood Fountain");
    let blood = s.battlefield_permanents_named(0, "Blood Token")[0];
    mechanized_production_at_upkeep(&mut s, blood);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Blood Token").len(), 2);
}

/// Enchanting a copy of something else makes a token of what it copied.
#[test]
fn mechanized_production_copies_what_an_enchanted_clone_copied() {
    use crate::support::play::cast_clone_as;
    let mut s = five_color_setup(&["Mechanized Production", "Burnished Hart", "Clone"]);
    let hart = s.force_permanent_on_battlefield(0, "Burnished Hart");
    cast_clone_as(&mut s, hart);
    let clone = s
        .battlefield_permanents_named(0, "Burnished Hart")
        .into_iter()
        .find(|id| *id != hart)
        .expect("Clone entered as a Burnished Hart");
    mechanized_production_at_upkeep(&mut s, clone);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Clone").is_empty());
    assert_eq!(s.battlefield_permanents_named(0, "Burnished Hart").len(), 3);
}

/// Whir of Invention: Improvise pays generic only and the search is capped by X.
#[test]
fn whir_of_invention_fetches_an_artifact_up_to_x_with_improvise() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::{offered_cards, tapped, zone_of},
        play::{cast_card, castable_with_pool, choose, select_card, settle},
    };
    use managym::{agent::action::Action, state::zone::ZoneType};
    let mut s = five_color_unfunded_setup(&["Whir of Invention", "Sol Ring", "Glider Staff"]);
    let rings: Vec<_> = (0..2)
        .map(|_| s.force_permanent_on_battlefield(0, "Sol Ring"))
        .collect();
    let whir = force_new_card_in_hand(&mut s, 0, "Whir of Invention");
    assert!(
        !castable_with_pool(&mut s, "UU", whir),
        "UUU is never improvised"
    );
    s.set_player_mana_pool(0, "UUU");
    cast_card(&mut s, whir);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
    // {X}=1 is paid by tapping one artifact to improvise.
    choose(
        &mut s,
        |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == rings[0]),
    );
    assert!(tapped(&s, rings[0]));
    assert!(!tapped(&s, rings[1]));
    settle_until_offer(&mut s);
    let offered = offered_cards(&s);
    let names: Vec<_> = offered
        .iter()
        .map(|o| s.game().state[*o].name.clone())
        .collect();
    assert!(
        names.iter().all(|n| n == "Sol Ring"),
        "MV <= 1 only: {names:?}"
    );
    assert!(!offered.is_empty());
    select_card(&mut s, offered[0]);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Sol Ring").len(), 3);
    assert_eq!(zone_of(&s, whir), Some(ZoneType::Graveyard));
}

/// Whir of Invention rulings 2017-02-09: improvising an Equipment taps only the
/// Equipment (not its creature), the tapped artifact keeps its static ability,
/// and improvise leaves the spell's mana value at {X}{U}{U}{U}.
#[test]
fn whir_of_invention_improvising_an_equipment_taps_neither_its_creature_nor_its_static() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::{observed, stack_spell_card, tapped},
        play::{cast_card, choose, equip_hammer},
    };
    use managym::agent::action::Action;
    let mut s = five_color_unfunded_setup(&["Whir of Invention", "Colossus Hammer", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let hammer = s.force_permanent_on_battlefield(0, "Colossus Hammer");
    equip_hammer(&mut s, hammer, ogre);
    let before = observed(&s, ogre).power;
    let whir = force_new_card_in_hand(&mut s, 0, "Whir of Invention");
    s.set_player_mana_pool(0, "UUU");
    cast_card(&mut s, whir);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
    choose(
        &mut s,
        |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == hammer),
    );
    assert!(tapped(&s, hammer));
    assert!(
        !tapped(&s, ogre),
        "tapping the Equipment does not tap its creature"
    );
    assert_eq!(
        observed(&s, ogre).power,
        before,
        "a tapped Equipment still applies"
    );
    let spell = stack_spell_card(&s, "Whir of Invention");
    assert_eq!(s.game().state[spell].mana_value_with_x(1), 4);
}

fn settle_until_offer(s: &mut crate::support::game::Scenario) {
    for _ in 0..4 {
        if !crate::support::inspect::offered_cards(s).is_empty() {
            return;
        }
        s.pass_priority();
    }
}
