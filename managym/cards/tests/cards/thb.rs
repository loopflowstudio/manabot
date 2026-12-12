//! Tests for cards filed in `src/thb.rs`, in card order.

#[test]
fn nessian_hornbeetle_excludes_itself_and_rechecks_other_power() {
    use crate::support::game::five_color_setup;
    use crate::support::game::move_card;
    use crate::support::inspect::card_of;
    use crate::support::play::settle;
    use crate::support::{game::set_counters, inspect::counters};
    use managym::flow::turn::StepKind;
    use managym::state::permanent::CounterKind;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Nessian Hornbeetle", "Gray Ogre", "Craw Wurm"]);
    let beetle = s.force_permanent_on_battlefield(0, "Nessian Hornbeetle");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, beetle, CounterKind::PlusOnePlusOne, 2);
    let root = s.game().clone();
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(s.game().state.stack_objects.is_empty());
    *s.game_mut() = root;
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 2);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    let pending = s.game().clone();
    for (keep_ogre, add_wurm) in [(true, false), (false, false), (false, true), (true, true)] {
        *s.game_mut() = pending.clone();
        if !keep_ogre {
            let obj = card_of(&s, ogre);
            move_card(&mut s, obj, ZoneType::Hand);
        }
        if add_wurm {
            s.force_permanent_on_battlefield(0, "Craw Wurm");
        }
        settle(&mut s);
        assert_eq!(counters(&s, beetle), 2 + i32::from(keep_ogre || add_wurm));
    }
}

#[test]
fn foundations_permanent_soul_guide_lantern() {
    use crate::support::game::{five_color_setup, plant_in_graveyard};
    use crate::support::inspect::{card_of, permanent_named, zone_of};
    use crate::support::play::{activate, cast, pass_until, settle, spend_colorless};
    use managym::agent::action::ActionSpaceKind;
    use managym::state::game_object::Target;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Soul-Guide Lantern", "Giant Growth"]);
    let card = plant_in_graveyard(&mut s, 0, "Giant Growth");
    cast(&mut s, "Soul-Guide Lantern");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::GraveyardCard(card)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    let lantern = permanent_named(&s, "Soul-Guide Lantern");
    let source = card_of(&s, lantern);
    let own = plant_in_graveyard(&mut s, 0, "Forest");
    let other = plant_in_graveyard(&mut s, 1, "Island");
    let mut fork = s.clone();
    activate(&mut s, lantern, 0);
    assert_eq!(zone_of(&s, source), Some(ZoneType::Graveyard));
    settle(&mut s);
    assert_eq!(zone_of(&s, other), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, own), Some(ZoneType::Graveyard));
    let hand = fork.zone_size(0, ZoneType::Hand);
    fork.set_player_mana_pool(0, "1");
    activate(&mut fork, lantern, 1);
    assert_eq!(zone_of(&fork, source), Some(ZoneType::Graveyard));
    settle(&mut fork);
    assert_eq!(fork.zone_size(0, ZoneType::Hand), hand + 1);
    assert_eq!(zone_of(&fork, other), Some(ZoneType::Graveyard));
}

/// "Creatures you control gain double strike until end of turn": the
/// controller's creatures, the Dragon included, for this turn only.
#[test]
fn foundations_5f_terror_of_mount_velus() {
    use crate::support::game::five_color_setup;
    use crate::support::inspect::{keywords, permanent_of};
    use crate::support::play::enter_and_settle;
    use managym::flow::turn::StepKind;
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Terror of Mount Velus", "Gray Ogre"]);
    let ours = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = enter_and_settle(&mut s, "Terror of Mount Velus");
    let terror = permanent_of(&s, card).unwrap();
    assert!(keywords(&s, ours).has(Keyword::DoubleStrike));
    assert!(!keywords(&s, theirs).has(Keyword::DoubleStrike));
    let late = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert_ne!(late, ours);
    assert!(!keywords(&s, late).has(Keyword::DoubleStrike));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!keywords(&s, ours).has(Keyword::DoubleStrike));
    assert!(keywords(&s, terror).has(Keyword::DoubleStrike));
    assert!(keywords(&s, terror).has(Keyword::Flying));
}

#[test]
fn terror_of_mount_velus_grants_no_extra_damage_steps_to_a_double_striker() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::permanent_of,
        play::{attack_with, enter_and_settle},
    };
    use managym::flow::turn::StepKind;

    let mut s = five_color_setup(&["Terror of Mount Velus"]);
    let card = enter_and_settle(&mut s, "Terror of Mount Velus");
    let terror = permanent_of(&s, card).unwrap();
    clear_summoning_sickness(&mut s, terror);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, terror);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    s.assert_life(1, 10);
}

/// Nyxbloom Ancient triples a land's mana and a mana creature's mana alike.
#[test]
fn nyxbloom_ancient_triples_land_and_creature_mana() {
    use crate::support::game::{clear_summoning_sickness, five_color_unfunded_setup};
    use crate::support::play::choose;
    use managym::agent::action::Action;
    use managym::state::mana::Mana;
    let mut s = five_color_unfunded_setup(&["Nyxbloom Ancient", "Llanowar Elves", "Forest"]);
    for permanent in s.game_mut().state.permanents.iter_mut().flatten() {
        permanent.tapped = true;
    }
    s.force_permanent_on_battlefield(0, "Nyxbloom Ancient");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    clear_summoning_sickness(&mut s, elves);
    s.allow_priority_floats();
    choose(
        &mut s,
        |a| matches!(a, Action::TapForMana { permanent, .. } if *permanent == forest),
    );
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("GGG"));
    choose(
        &mut s,
        |a| matches!(a, Action::TapForMana { permanent, .. } if *permanent == elves),
    );
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("GGGGGG"));
}

/// An opponent's Nyxbloom Ancient does not triple your mana.
#[test]
fn nyxbloom_ancient_only_triples_its_controllers_mana() {
    use crate::support::game::five_color_unfunded_setup;
    use crate::support::play::choose;
    use managym::agent::action::Action;
    use managym::state::mana::Mana;
    let mut s = five_color_unfunded_setup(&["Nyxbloom Ancient", "Forest"]);
    for permanent in s.game_mut().state.permanents.iter_mut().flatten() {
        permanent.tapped = true;
    }
    s.force_permanent_on_battlefield(1, "Nyxbloom Ancient");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    s.allow_priority_floats();
    choose(
        &mut s,
        |a| matches!(a, Action::TapForMana { permanent, .. } if *permanent == forest),
    );
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("G"));
}

/// A Forest can pay {2}{R} with Chromatic Lantern's grant while its
/// controller has Nyxbloom. Removing that Nyxbloom in a fork leaves only
/// the opponent's replacement, so the same Forest produces one mana.
#[test]
fn nyxbloom_payment_offer_follows_the_replacement_in_each_game() {
    use crate::support::game::{five_color_unfunded_setup, move_card, move_to_hand};
    use crate::support::inspect::{can_cast, card_of};
    use managym::state::{game_object::PlayerId, mana::Mana, zone::ZoneType};

    let mut s = five_color_unfunded_setup(&["Nyxbloom Ancient", "Chromatic Lantern", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Chromatic Lantern");
    for permanent in s.game_mut().state.permanents.iter_mut().flatten() {
        permanent.tapped = true;
    }
    s.force_permanent_on_battlefield(0, "Forest");
    s.force_permanent_on_battlefield(1, "Nyxbloom Ancient");
    let nyxbloom = s.force_permanent_on_battlefield(0, "Nyxbloom Ancient");
    let source = card_of(&s, nyxbloom);
    let ogre = move_to_hand(&mut s, "Gray Ogre");
    assert!(can_cast(&s, ogre));

    let mut fork = s.clone();
    move_card(&mut fork, source, ZoneType::Graveyard);
    fork.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&fork, ogre));
    assert_eq!(fork.game().producible_mana(PlayerId(0)), Mana::parse("G"));
    assert_eq!(s.game().producible_mana(PlayerId(0)), Mana::parse("GGG"));
}

/// CR 614.1: two Nyxbloom Ancients multiply, so one Forest taps for nine.
#[test]
fn two_nyxbloom_ancients_multiply_a_tap_ninefold() {
    use crate::support::game::five_color_unfunded_setup;
    use crate::support::play::choose;
    use managym::agent::action::Action;
    use managym::state::mana::Mana;
    let mut s = five_color_unfunded_setup(&["Nyxbloom Ancient", "Forest"]);
    for permanent in s.game_mut().state.permanents.iter_mut().flatten() {
        permanent.tapped = true;
    }
    s.force_permanent_on_battlefield(0, "Nyxbloom Ancient");
    s.force_permanent_on_battlefield(0, "Nyxbloom Ancient");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    s.allow_priority_floats();
    choose(
        &mut s,
        |a| matches!(a, Action::TapForMana { permanent, .. } if *permanent == forest),
    );
    assert_eq!(
        s.game().state.players[0].mana_pool,
        Mana::parse("GGGGGGGGG")
    );
}

/// Kinnan's bonus is added after the tap's mana is tripled and is not
/// itself tripled (CR 106.12a): three from the elf plus one.
#[test]
fn nyxbloom_ancient_triples_before_kinnan_adds_its_bonus() {
    use crate::support::game::{clear_summoning_sickness, five_color_unfunded_setup};
    use crate::support::play::choose;
    use managym::agent::action::Action;
    let mut s = five_color_unfunded_setup(&[
        "Nyxbloom Ancient",
        "Kinnan, Bonder Prodigy",
        "Llanowar Elves",
    ]);
    for permanent in s.game_mut().state.permanents.iter_mut().flatten() {
        permanent.tapped = true;
    }
    s.force_permanent_on_battlefield(0, "Nyxbloom Ancient");
    s.force_permanent_on_battlefield(0, "Kinnan, Bonder Prodigy");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    clear_summoning_sickness(&mut s, elves);
    s.allow_priority_floats();
    choose(
        &mut s,
        |a| matches!(a, Action::TapForMana { permanent, .. } if *permanent == elves),
    );
    assert_eq!(s.game().state.players[0].mana_pool.total(), 4);
}

/// CR 614.1: an automatic payment that taps a choice-mana source scales its
/// output once. One Nyxbloom Ancient turns Chromatic Lantern's mana into three,
/// so paying {G} leaves two, never eight.
#[test]
fn nyxbloom_ancient_scales_an_automatic_payment_once() {
    use crate::support::game::five_color_unfunded_setup;
    use crate::support::play::{cast, pay_rest};
    let mut s =
        five_color_unfunded_setup(&["Nyxbloom Ancient", "Chromatic Lantern", "Llanowar Elves"]);
    for permanent in s.game_mut().state.permanents.iter_mut().flatten() {
        permanent.tapped = true;
    }
    s.force_permanent_on_battlefield(0, "Nyxbloom Ancient");
    let birds = s.force_permanent_on_battlefield(0, "Chromatic Lantern");
    s.game_mut().state.permanents[birds]
        .as_mut()
        .unwrap()
        .tapped = false;
    s.game_mut().scenario_refresh_priority().unwrap();
    cast(&mut s, "Llanowar Elves");
    pay_rest(&mut s);
    assert!(s.game().state.permanents[birds].as_ref().unwrap().tapped);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 2);
}

/// CR 106.6 + 614.1: tripled mana keeps the tapped source's origin and its
/// spending restriction on every unit. A Powerstone under Nyxbloom Ancient
/// makes three restricted {C}, all credited to the Powerstone.
#[test]
fn nyxbloom_ancient_triples_restricted_mana_keeping_origin() {
    use crate::support::game::five_color_unfunded_setup;
    use managym::state::mana::Color;
    let mut s = five_color_unfunded_setup(&["Nyxbloom Ancient"]);
    for permanent in s.game_mut().state.permanents.iter_mut().flatten() {
        permanent.tapped = true;
    }
    let nyx = s.force_permanent_on_battlefield(0, "Nyxbloom Ancient");
    let stone = s
        .game_mut()
        .create_token("token.powerstone", managym::state::game_object::PlayerId(0))
        .unwrap();
    s.game_mut().state.permanents[stone]
        .as_mut()
        .unwrap()
        .tapped = false;
    s.game_mut().scenario_refresh_priority().unwrap();
    s.allow_priority_floats();
    crate::support::play::activate(&mut s, stone, 0);
    // A mana ability surfaces its single printed mode as a Modal choice.
    s.step_action(0);
    let pool = &s.game().state.players[0].mana_pool;
    assert_eq!(pool.total(), 3);
    assert_eq!(pool.unrestricted_colors()[Color::Colorless as usize], 0);
    let class = pool.classes()[0].0.clone();
    let origins: Vec<_> = pool.origins(Some(&class), Color::Colorless).collect();
    assert_eq!(origins.len(), 3);
    let stone_object = s.game().state.permanents[stone].as_ref().unwrap().object;
    let nyx_object = s.game().state.permanents[nyx].as_ref().unwrap().object;
    for origin in origins {
        let origin = origin.expect("every unit has an origin");
        assert_eq!(origin.object, stone_object);
        assert_ne!(origin.object, nyx_object);
    }
}

/// CR 106.12a: Nyxbloom Ancient affects only a permanent tapped for mana via
/// {T}. Ramos's counter-removal mana ability makes its printed ten mana.
#[test]
fn nyxbloom_ancient_does_not_multiply_a_non_tap_mana_ability() {
    use crate::support::game::five_color_unfunded_setup;
    use managym::state::permanent::CounterKind;
    let mut s = five_color_unfunded_setup(&["Nyxbloom Ancient", "Ramos, Dragon Engine"]);
    s.force_permanent_on_battlefield(0, "Nyxbloom Ancient");
    let ramos = s.force_permanent_on_battlefield(0, "Ramos, Dragon Engine");
    crate::support::game::set_counters(&mut s, ramos, CounterKind::PlusOnePlusOne, 5);
    s.allow_priority_floats();
    crate::support::play::activate(&mut s, ramos, 0);
    s.step_action(0);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 10);
}

/// CR 106.12a + 614.1: tapping an any-color source by hand under one
/// Nyxbloom Ancient asks for the color once and floats three of it.
#[test]
fn nyxbloom_ancient_manual_any_color_tap_floats_three_of_the_chosen_color() {
    use crate::support::game::five_color_unfunded_setup;
    use crate::support::play::choose;
    use managym::agent::action::Action;
    let mut s = five_color_unfunded_setup(&["Nyxbloom Ancient", "Chromatic Lantern"]);
    for permanent in s.game_mut().state.permanents.iter_mut().flatten() {
        permanent.tapped = true;
    }
    s.force_permanent_on_battlefield(0, "Nyxbloom Ancient");
    let lantern = s.force_permanent_on_battlefield(0, "Chromatic Lantern");
    s.game_mut().state.permanents[lantern]
        .as_mut()
        .unwrap()
        .tapped = false;
    s.game_mut().scenario_refresh_priority().unwrap();
    s.allow_priority_floats();
    crate::support::play::activate(&mut s, lantern, 0);
    // WUBRG order: mode 4 is green.
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 4, .. }));
    assert_eq!(
        s.game().state.players[0].mana_pool,
        managym::state::mana::Mana::parse("GGG")
    );
}

/// Shadowspear grants +1/+1, trample and lifelink to the equipped creature.
#[test]
fn shadowspear_equips_plus_one_trample_and_lifelink() {
    use crate::support::{
        game::five_color_setup,
        inspect::keywords,
        play::{activate, settle},
    };
    use managym::state::{card::Keyword, target::Target};
    let mut s = five_color_setup(&["Shadowspear", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let spear = s.force_permanent_on_battlefield(0, "Shadowspear");
    assert!(!keywords(&s, ogre).has(Keyword::Lifelink));
    s.set_player_mana_pool(0, "2");
    activate(&mut s, spear, 1);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).power, 3);
    assert_eq!(s.game().characteristics(ogre).toughness, 3);
    assert!(keywords(&s, ogre).has(Keyword::Trample));
    assert!(keywords(&s, ogre).has(Keyword::Lifelink));
}

/// The {1} ability works unattached, strips indestructible from the
/// permanents opponents control at resolution so already-marked lethal damage
/// kills them, and leaves later entrants indestructible.
#[test]
fn shadowspear_removes_indestructible_from_opponent_permanents_at_resolution() {
    use crate::support::{
        game::five_color_setup,
        inspect::{keywords, permanent_of},
        play::{activate, bolt, settle},
    };
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Shadowspear", "Predator Ooze", "Lightning Bolt"]);
    let spear = s.force_permanent_on_battlefield(0, "Shadowspear");
    let ooze = s.force_permanent_on_battlefield(1, "Predator Ooze");
    let ooze_card = crate::support::inspect::card_of(&s, ooze);
    bolt(&mut s, ooze);
    settle(&mut s);
    assert!(
        permanent_of(&s, ooze_card).is_some(),
        "indestructible survives lethal damage"
    );
    s.set_player_mana_pool(0, "1");
    activate(&mut s, spear, 0);
    settle(&mut s);
    assert!(
        permanent_of(&s, ooze_card).is_none(),
        "losing indestructible with lethal damage marked destroys it"
    );
    let late = s.force_permanent_on_battlefield(1, "Predator Ooze");
    assert!(
        keywords(&s, late).has(Keyword::Indestructible),
        "later entrants are unaffected"
    );
}

/// CR 702.138a: Underworld Breach gives each nonland graveyard card escape,
/// its mana cost plus exiling three other graveyard cards; a card with no
/// mana cost can't pay it, and Breach is sacrificed at the end step.
#[test]
fn underworld_breach_grants_escape_for_mana_plus_three_other_cards() {
    use crate::support::game::{five_color_setup, plant_in_graveyard};
    use crate::support::inspect::{can_cast, card_of, now, top_spell, zone_of};
    use crate::support::play::{cast_card, pay_rest, select_card, settle};
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&[
        "Underworld Breach",
        "Lightning Bolt",
        "Gray Ogre",
        "Craw Wurm",
        "Hill Giant",
        "Forest",
    ]);
    s.force_permanent_on_battlefield(0, "Mountain");
    let breach = s.force_permanent_on_battlefield(0, "Underworld Breach");
    let breach_card = card_of(&s, breach);
    let bolt = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let wurm = plant_in_graveyard(&mut s, 0, "Craw Wurm");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, bolt), "only two other cards to exile");

    let giant = plant_in_graveyard(&mut s, 0, "Hill Giant");
    let land = plant_in_graveyard(&mut s, 0, "Forest");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, bolt));
    assert!(!can_cast(&s, land), "escape is granted to nonland cards");

    cast_card(&mut s, bolt);
    crate::support::play::target_opponent(&mut s);
    assert_eq!(top_spell(&s).cast_from, Some(ZoneType::Graveyard));
    for card in [ogre, wurm, giant] {
        select_card(&mut s, card);
    }
    pay_rest(&mut s);
    for card in [ogre, wurm, giant] {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    }
    assert_eq!(zone_of(&s, land), Some(ZoneType::Graveyard));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, bolt)), Some(ZoneType::Graveyard));
    s.advance_to_step(managym::flow::turn::StepKind::End);
    settle(&mut s);
    assert_eq!(zone_of(&s, breach_card), Some(ZoneType::Graveyard));
}

/// Escape's permission leaves timing alone: a graveyard creature is not
/// castable in combat even with Breach, while an instant is. The escaped
/// instant keeps its printed mana value and a permanent that escapes stays on
/// the battlefield and returns to the graveyard when it dies.
#[test]
fn underworld_breach_escape_keeps_timing_mana_value_and_zone_rules() {
    use crate::support::game::{five_color_setup, plant_in_graveyard};
    use crate::support::inspect::{can_cast, now, zone_of};
    use crate::support::play::{bolt, cast_card, pay_rest, select_card, settle};
    use managym::flow::turn::StepKind;
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&[
        "Underworld Breach",
        "Lightning Bolt",
        "Gray Ogre",
        "Craw Wurm",
        "Hill Giant",
        "Forest",
    ]);
    s.force_permanent_on_battlefield(0, "Mountain");
    s.force_permanent_on_battlefield(0, "Mountain");
    s.force_permanent_on_battlefield(0, "Mountain");
    s.force_permanent_on_battlefield(0, "Underworld Breach");
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let bolt_card = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    let wurm = plant_in_graveyard(&mut s, 0, "Craw Wurm");
    let giant = plant_in_graveyard(&mut s, 0, "Hill Giant");
    let forest = plant_in_graveyard(&mut s, 0, "Forest");
    s.game_mut().scenario_refresh_priority().unwrap();
    s.advance_to_step(StepKind::BeginningOfCombat);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, ogre), "escape does not grant flash");
    assert!(can_cast(&s, bolt_card), "instants stay castable");

    s.advance_to_step(StepKind::PostcombatMain);
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, ogre);
    for card in [bolt_card, wurm, giant] {
        select_card(&mut s, card);
    }
    pay_rest(&mut s);
    assert_eq!(
        s.game().state[crate::support::inspect::top_spell(&s).object].mana_value_with_x(0),
        3,
        "spent cost does not change mana value"
    );
    settle(&mut s);
    let escaped = crate::support::inspect::permanent_of(&s, now(&s, ogre)).expect("ogre entered");
    bolt(&mut s, escaped);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, ogre)), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, forest), Some(ZoneType::Graveyard));
}

/// With Breach and a flashback card in the graveyard, the card offers both
/// permissions as separate casts; choosing one leaves the other unused.
#[test]
fn underworld_breach_and_flashback_offer_separate_casts() {
    use crate::support::game::{five_color_setup, plant_in_graveyard};
    use crate::support::inspect::now;
    use managym::agent::action::Action;

    let mut s = five_color_setup(&["Underworld Breach", "Bulk Up", "Gray Ogre", "Forest"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    for _ in 0..6 {
        s.force_permanent_on_battlefield(0, "Mountain");
    }
    s.force_permanent_on_battlefield(0, "Underworld Breach");
    let bulk = plant_in_graveyard(&mut s, 0, "Bulk Up");
    for _ in 0..3 {
        plant_in_graveyard(&mut s, 0, "Forest");
    }
    s.game_mut().scenario_refresh_priority().unwrap();
    let _ = now(&s, bulk);
    let routes: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::CastSpell { route, .. } => Some(route.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(
        routes.len(),
        2,
        "escape and flashback are separate casts: {routes:?}"
    );
    assert_ne!(routes[0], routes[1]);
}

/// An adventurer card in the graveyard may escape as the creature or as its
/// Adventure half; each half pays its own mana cost plus the three exiles.
#[test]
fn underworld_breach_offers_each_half_of_an_adventure_card() {
    use crate::support::game::{five_color_setup, plant_in_graveyard};
    use managym::agent::action::Action;

    let mut s = five_color_setup(&["Underworld Breach", "Giant Killer", "Forest", "Craw Wurm"]);
    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Plains");
    }
    s.force_permanent_on_battlefield(0, "Underworld Breach");
    s.force_permanent_on_battlefield(0, "Craw Wurm");
    plant_in_graveyard(&mut s, 0, "Giant Killer");
    for _ in 0..3 {
        plant_in_graveyard(&mut s, 0, "Forest");
    }
    s.game_mut().scenario_refresh_priority().unwrap();
    let profiles: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::CastSpell { profile, .. } => Some(*profile),
            _ => None,
        })
        .collect();
    assert_eq!(profiles.len(), 2, "creature and Chop Down: {profiles:?}");
    assert_ne!(profiles[0], profiles[1]);
}

/// CR 601.2h: costs are paid in any order, so the card an escaped Thrill of
/// Possibility discards can be one of the three cards escape exiles.
#[test]
fn underworld_breach_escape_exiles_the_card_its_discard_cost_adds() {
    use crate::support::game::{
        five_color_unfunded_setup, force_new_card_in_hand, plant_in_graveyard,
    };
    use crate::support::inspect::{can_cast, now, offered_cards, zone_of};
    use crate::support::play::{cast_card, pay_rest, select_card, settle};
    use managym::state::zone::ZoneType;

    let mut s = five_color_unfunded_setup(&[
        "Underworld Breach",
        "Thrill of Possibility",
        "Gray Ogre",
        "Craw Wurm",
        "Hill Giant",
    ]);
    s.force_permanent_on_battlefield(0, "Mountain");
    s.force_permanent_on_battlefield(0, "Mountain");
    s.force_permanent_on_battlefield(0, "Underworld Breach");
    let thrill = plant_in_graveyard(&mut s, 0, "Thrill of Possibility");
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let wurm = plant_in_graveyard(&mut s, 0, "Craw Wurm");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, thrill), "nothing to discard");
    let giant = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, thrill), "the discard is the third exiled card");

    cast_card(&mut s, thrill);
    select_card(&mut s, giant);
    for card in [ogre, wurm] {
        select_card(&mut s, card);
    }
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), 1, "{offered:?}");
    select_card(&mut s, giant);
    pay_rest(&mut s);
    for card in [ogre, wurm, giant] {
        assert_eq!(
            zone_of(&s, now(&s, card)),
            Some(ZoneType::Exile),
            "{card:?}"
        );
    }
    settle(&mut s);
}
