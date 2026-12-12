//! Morningtide card behavior.

#[test]
fn foundations_spell_negate() {
    crate::check_counterspell("Negate", "Sol Ring", "Gray Ogre");
    crate::check_counterspell("Negate", "Sol Ring", "Solemn Simulacrum");
}

#[test]
fn foundations_5e_kindled_fury() {
    use managym::state::card::Keyword;
    crate::assert_targeted_pump(
        "Kindled Fury",
        "Gray Ogre",
        0,
        (3, 2),
        &[Keyword::FirstStrike],
        0,
        0,
    );
}

#[test]
fn kindled_fury_after_first_strike_still_allows_regular_damage() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{attack_with_group, cast, settle},
    };
    use managym::{flow::turn::StepKind, state::game_object::Target};
    let mut s = five_color_setup(&["Kindled Fury", "Youthful Knight", "Gray Ogre"]);
    let knight = s.force_permanent_on_battlefield(0, "Youthful Knight");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    for attacker in [knight, ogre] {
        clear_summoning_sickness(&mut s, attacker);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[knight, ogre]);
    s.advance_until(
        |s| {
            s.game()
                .state
                .combat
                .as_ref()
                .is_some_and(|combat| combat.in_first_strike_damage_step())
        },
        "missing priority after first-strike combat damage".into(),
    );
    s.assert_life(1, 18);
    s.set_player_mana_pool(0, "R");
    cast(&mut s, "Kindled Fury");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 15);
}

#[test]
fn ballyrush_banneret_reduces_kithkin_or_soldier_once() {
    use crate::support::game::{five_color_unfunded_setup, move_to_hand};
    use crate::support::inspect::can_cast;
    use crate::support::play::{cast_card, settle};

    let mut s = five_color_unfunded_setup(&["Ballyrush Banneret", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Ballyrush Banneret");
    // Second Ballyrush Banneret is both Kithkin and Soldier ({1}{W}): costs {W}, not free!
    let second = move_to_hand(&mut s, "Ballyrush Banneret");
    let ogre = move_to_hand(&mut s, "Gray Ogre");

    s.set_player_mana_pool(0, "");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, second), "Kithkin Soldier is not free");

    s.set_player_mana_pool(0, "W");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, second), "Kithkin Soldier costs 1 less");
    assert!(!can_cast(&s, ogre), "Gray Ogre gets no discount");

    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    cast_card(&mut s, second);
    let spell = crate::support::inspect::top_spell(&s);
    assert_eq!(spell.spent.total(), 1);
    assert_eq!(s.game().state[spell.object].mana_value_with_x(spell.x), 2);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Ballyrush Banneret")
            .len(),
        2
    );
}

#[test]
fn taurean_mauler_is_revealed_as_an_ally_and_can_grow_on_an_opposing_cast() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, pin_top},
        inspect::{counters, zone_of},
        play::{cast_card, pass_until, select_card, settle},
    };
    use managym::{
        agent::action::{ActionSpaceKind, ActionType},
        flow::turn::StepKind,
        state::zone::ZoneType,
    };
    let mut s = five_color_setup(&[
        "Taurean Mauler",
        "Master Piandao",
        "Sol Ring",
        "Counterspell",
    ]);
    s.game_mut().mana_payment = [managym::state::player::ManaPayment::Auto; 2];
    let master = s.force_permanent_on_battlefield(0, "Master Piandao");
    clear_summoning_sickness(&mut s, master);
    let top = pin_top(&mut s, &["Island", "Taurean Mauler", "Plains", "Swamp"]);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    s.declare_attack();
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, top[1]);
    settle(&mut s);
    assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Hand));

    let mauler = s.force_permanent_on_battlefield(0, "Taurean Mauler");
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "1");
    let ring = crate::support::game::move_from_library(&mut s, 1, "Sol Ring", ZoneType::Hand);
    cast_card(&mut s, ring);
    let mut countered = s.clone();
    countered.set_player_mana_pool(0, "UU");
    crate::counter_pending_spell(&mut countered, ring, 0);
    pass_until(&mut countered, ActionSpaceKind::PayOrNot);
    assert!(countered.take_action_by_type(ActionType::PayCost));
    settle(&mut countered);
    assert_eq!(counters(&countered, mauler), 1);
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    let mut decline = s.clone();
    settle(&mut decline);
    assert_eq!(counters(&decline, mauler), 0);
    assert!(s.take_action_by_type(ActionType::PayCost));
    assert_eq!(counters(&s, mauler), 1);
    assert_eq!(zone_of(&s, ring), Some(ZoneType::Stack));
    settle(&mut s);
}

#[test]
fn changeling_defines_types_before_later_type_and_ability_changes() {
    use crate::support::game::{five_color_setup, until_end_of_turn};
    use managym::state::{card::Keyword, effect::Modification};
    let mut s = five_color_setup(&["Taurean Mauler"]);
    let mauler = s.force_permanent_on_battlefield(0, "Taurean Mauler");
    until_end_of_turn(&mut s, mauler, Modification::LoseAllAbilities);
    let face = s.game().characteristics(mauler);
    assert!(!face.keywords.has(Keyword::Changeling));
    assert!(face.has_subtype("Time Lord"));
    assert!(!face.has_subtype("Forest"));
    until_end_of_turn(
        &mut s,
        mauler,
        Modification::SetCreatureTypes(vec!["Elf".into()]),
    );
    let face = s.game().characteristics(mauler);
    assert!(face.has_subtype("Elf"));
    assert!(!face.has_subtype("Vampire"));
}

#[test]
fn mauler_counts_as_an_angel_elf_advisor_and_attacking_vampire() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::{counters, counters_of, mode_labels, permanent_named},
        play::{attack_with, cast, choose_mode, pass_until, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        flow::turn::StepKind,
        state::{card::Keyword, permanent::CounterKind, player::ManaPayment},
    };

    let mut s = five_color_setup(&[
        "Giada, Font of Hope",
        "Dwynen, Gilt-Leaf Daen",
        "Crossway Troublemakers",
        "Taurean Mauler",
        "Banner of Kinship",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    for name in [
        "Giada, Font of Hope",
        "Dwynen, Gilt-Leaf Daen",
        "Crossway Troublemakers",
    ] {
        s.force_permanent_on_battlefield(0, name);
    }
    cast(&mut s, "Taurean Mauler");
    settle(&mut s);
    let mauler = permanent_named(&s, "Taurean Mauler");
    assert_eq!(counters(&s, mauler), 1);
    assert_eq!(s.game().characteristics(mauler).pt(), (4, 4));

    cast(&mut s, "Banner of Kinship");
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    let advisor = mode_labels(&s)
        .iter()
        .position(|name| name == "Choose Advisor")
        .unwrap();
    choose_mode(&mut s, advisor);
    settle(&mut s);
    let banner = permanent_named(&s, "Banner of Kinship");
    assert_eq!(counters_of(&s, banner, CounterKind::Fellowship), 1);
    assert_eq!(s.game().characteristics(mauler).pt(), (5, 5));
    assert!(!s
        .game()
        .characteristics(mauler)
        .keywords
        .has(Keyword::Lifelink));

    clear_summoning_sickness(&mut s, mauler);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, mauler);
    for keyword in [Keyword::Lifelink, Keyword::Deathtouch] {
        assert!(s.game().characteristics(mauler).keywords.has(keyword));
    }
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(0, 25);
    s.assert_life(1, 15);
}

#[test]
fn cr_107_1b_chameleon_colossus_negative_power_adds_no_bonus() {
    use crate::support::{
        game::{five_color_setup, until_end_of_turn},
        play::{activate, settle, spend_colorless},
    };
    use managym::state::effect::Modification;

    let mut s = five_color_setup(&["Chameleon Colossus"]);
    let colossus = s.force_permanent_on_battlefield(0, "Chameleon Colossus");
    let resolve_bonus = |s: &mut _| {
        activate(s, colossus, 0);
        spend_colorless(s);
        settle(s);
    };

    let mut unmodified = s.clone();
    resolve_bonus(&mut unmodified);
    assert_eq!(unmodified.game().characteristics(colossus).pt(), (8, 8));

    until_end_of_turn(
        &mut s,
        colossus,
        Modification::ModifyPt {
            power: -6,
            toughness: 0,
        },
    );
    assert_eq!(s.game().characteristics(colossus).pt(), (-2, 4));
    resolve_bonus(&mut s);
    assert_eq!(s.game().characteristics(colossus).pt(), (-2, 4));
}

/// 2025-07-25 ruling and CR 702.73a: every creature type, still a land.
#[test]
fn mutavault_becomes_a_2_2_with_every_creature_type() {
    use crate::support::{game::five_color_setup, play::animate_land};
    use managym::flow::turn::StepKind;

    let mut s = five_color_setup(&["Mutavault"]);
    let land = s.force_permanent_on_battlefield(0, "Mutavault");
    animate_land(&mut s, land, 0, "1");
    let view = s.game().characteristics(land);
    assert!(view.is_creature() && view.is_land() && view.creature_types.is_all());
    assert_eq!(view.pt(), (2, 2));
    drop(view);
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(!s.game().characteristics(land).is_creature());
}

#[test]
fn mutavault_summoning_sickness_binds_once_it_is_a_creature() {
    crate::support::play::manland_summoning_sickness("Mutavault", 0, "1");
}

/// Kinsbaile Cavalier gives double strike to every Knight creature its
/// controller controls, itself included, and to nothing else.
#[test]
fn kinsbaile_cavalier_gives_your_knights_double_strike() {
    use crate::support::game::five_color_setup;
    use managym::state::{card::Keyword, game_object::PlayerId};
    let mut s = five_color_setup(&["Kinsbaile Cavalier", "Gray Ogre"]);
    let cavalier = s.force_permanent_on_battlefield(0, "Kinsbaile Cavalier");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let knight = s
        .game_mut()
        .create_token("token.knight_2_2_w", PlayerId(0))
        .unwrap();
    let enemy = s
        .game_mut()
        .create_token("token.knight_2_2_w", PlayerId(1))
        .unwrap();
    let ds = |s: &crate::support::game::Scenario, id| {
        s.game()
            .characteristics(id)
            .keywords
            .has(Keyword::DoubleStrike)
    };
    assert!(ds(&s, cavalier));
    assert!(ds(&s, knight));
    assert!(!ds(&s, ogre));
    assert!(!ds(&s, enemy));
}

/// Bitterblossom is a Kindred Enchantment Faerie that costs 1 life and makes
/// a 1/1 flying Faerie Rogue at each of its controller's upkeeps.
#[test]
fn bitterblossom_costs_life_and_makes_a_faerie_rogue_each_upkeep() {
    use crate::support::{
        game::five_color_setup,
        play::{resolve_top, settle},
    };
    use managym::flow::turn::StepKind;

    let mut s = five_color_setup(&["Bitterblossom"]);
    s.force_permanent_on_battlefield(0, "Bitterblossom");
    s.advance_to_active_step(0, StepKind::Upkeep);
    resolve_top(&mut s);
    settle(&mut s);
    s.assert_life(0, 19);
    assert_eq!(
        s.battlefield_permanents_named(0, "Faerie Rogue Token")
            .len(),
        1
    );
}

/// Bitterblossom's life loss is mandatory and not a cost: at 1 life the
/// controller still makes the token, then loses the game as a state-based
/// action (CR 603.4, 704.5a).
#[test]
fn bitterblossom_loses_the_last_life_and_still_makes_its_token() {
    use crate::support::{
        game::five_color_setup,
        play::{resolve_top, settle},
    };
    use managym::flow::turn::StepKind;

    let mut s = five_color_setup(&["Bitterblossom"]);
    s.force_permanent_on_battlefield(0, "Bitterblossom");
    s.game_mut().state.players[0].life = 1;
    s.advance_to_active_step(0, StepKind::Upkeep);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(s.game().state.players[0].life, 0);
    assert_eq!(
        s.battlefield_permanents_named(0, "Faerie Rogue Token")
            .len(),
        1
    );
}

/// Idyllic Tutor finds only an enchantment, reveals it to hand, and shuffles.
#[test]
fn idyllic_tutor_fetches_an_enchantment() {
    use crate::support::{
        game::five_color_setup,
        inspect::{library_card, offered_cards, zone_of},
        play::{cast, pass_until, resolve_top, select_card, settle, spend_colorless},
    };
    use managym::{agent::action::ActionSpaceKind, state::zone::ZoneType};

    let mut s = five_color_setup(&["Idyllic Tutor", "Bitterblossom", "Gray Ogre"]);
    cast(&mut s, "Idyllic Tutor");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let target = library_card(&s, 0, "Bitterblossom");
    assert!(offered_cards(&s).contains(&target));
    assert!(!offered_cards(&s).contains(&library_card(&s, 0, "Gray Ogre")));
    select_card(&mut s, target);
    settle(&mut s);
    assert_eq!(zone_of(&s, target), Some(ZoneType::Hand));
}
