//! Tests for cards filed in `src/mrd.rs`, in card order.

#[test]
fn seething_song_turns_three_mana_into_five_red() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, settle, spend_colorless},
    };
    use managym::state::mana::Mana;

    let mut s = five_color_setup(&["Seething Song"]);
    s.set_player_mana_pool(0, "2R");
    cast(&mut s, "Seething Song");
    spend_colorless(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    settle(&mut s);
    assert_eq!(
        s.game().state.players[0].mana_pool.mana(),
        &Mana::parse("RRRRR")
    );
}

/// Gilded Lotus adds three mana of one chosen color: alone it casts a spell
/// with two pips of one color, and never one that needs three colors.
#[test]
fn gilded_lotus_adds_three_mana_of_one_color() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_lands, force_new_card_in_hand},
        inspect::tapped,
        play::{cast_card, castable, settle},
    };
    use managym::state::player::ManaPayment;
    let mut s =
        five_color_unfunded_setup(&["Gilded Lotus", "Wall of Stone", "Teval, Arbiter of Virtue"]);
    let lotus = s.force_permanent_on_battlefield(0, "Gilded Lotus");
    force_lands(&mut s, 0, "Plains", 1);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    // {1}{R}{R} from the Lotus alone; {2}{B}{G}{U} needs three colors.
    let wall = force_new_card_in_hand(&mut s, 0, "Wall of Stone");
    let teval = force_new_card_in_hand(&mut s, 0, "Teval, Arbiter of Virtue");
    assert!(castable(&mut s, wall));
    assert!(!castable(&mut s, teval));
    cast_card(&mut s, wall);
    settle(&mut s);
    assert!(tapped(&s, lotus));
    assert_eq!(s.battlefield_permanents_named(0, "Wall of Stone").len(), 1);
    assert_eq!(s.untapped_permanents_named(0, "Plains"), 1);
}

#[test]
fn printed_creature_leonin_skyhunter() {
    use managym::state::card::Keyword;
    crate::printed_creature_combat("Leonin Skyhunter", 2, 2, &[Keyword::Flying]);
}

#[test]
fn foundations_grant_fireshrieker() {
    use managym::state::card::Keyword;
    crate::check_attachment_grant("Fireshrieker", Some("2"), (2, 2), &[Keyword::DoubleStrike]);
}

#[test]
fn foundations_5d_solemn_simulacrum() {
    use crate::support::game::{five_color_setup, move_card, put_onto_battlefield};
    use crate::support::inspect::{
        card_of, library, library_card, library_top, offered_cards, permanent_of, tapped, zone_of,
    };
    use crate::support::play::{choose_mode, pass_until, select_card, settle};
    use managym::agent::action::ActionSpaceKind;
    use managym::state::game_object::PlayerId;
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Solemn Simulacrum", "Gray Ogre"]);
    let golem = put_onto_battlefield(&mut s, 0, "Solemn Simulacrum");
    pass_until(&mut s, ActionSpaceKind::Modal);
    let order = library(&s, 0);
    assert_eq!(
        crate::support::inspect::mode_labels(&s),
        ["Search your library", "Decline"]
    );
    let mut decline = s.clone();
    choose_mode(&mut decline, 1);
    settle(&mut decline);
    assert_eq!(library(&decline, 0), order);
    choose_mode(&mut s, 0);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    let forest = library_card(&s, 0, "Forest");
    let ogre = library_card(&s, 0, "Gray Ogre");
    assert!(!offered_cards(&s).contains(&ogre));
    select_card(&mut s, forest);
    settle(&mut s);
    assert!(tapped(&s, permanent_of(&s, forest).unwrap()));
    let card = card_of(&s, golem);
    move_card(&mut s, card, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::Modal);
    let top = library_top(&s, 0);
    assert_eq!(
        crate::support::inspect::mode_labels(&s),
        ["Draw 1 cards", "Decline"]
    );
    let mut keep = s.clone();
    choose_mode(&mut keep, 1);
    settle(&mut keep);
    assert_eq!(library_top(&keep, 0), top);
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, top), Some(ZoneType::Hand));
}

#[test]
fn cr_107_1b_viridian_joiner_negative_power_adds_no_mana() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup, until_end_of_turn},
        inspect::tapped,
        play::tap_for_mana,
    };
    use managym::state::{effect::Modification, mana::Mana};

    let mut s = five_color_unfunded_setup(&["Viridian Joiner"]);
    let joiner = s.force_permanent_on_battlefield(0, "Viridian Joiner");
    clear_summoning_sickness(&mut s, joiner);
    s.allow_priority_floats();
    s.game_mut().scenario_refresh_priority().unwrap();

    let mut unmodified = s.clone();
    tap_for_mana(&mut unmodified, joiner);
    assert_eq!(
        unmodified.game().state.players[0].mana_pool.mana(),
        &Mana::parse("G")
    );

    until_end_of_turn(
        &mut s,
        joiner,
        Modification::ModifyPt {
            power: -2,
            toughness: 0,
        },
    );
    assert_eq!(s.game().characteristics(joiner).pt(), (-1, 2));
    s.game_mut().scenario_refresh_priority().unwrap();
    tap_for_mana(&mut s, joiner);
    assert!(tapped(&s, joiner));
    assert!(
        s.game().state.stack_objects.is_empty(),
        "mana ability resolves immediately"
    );
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
}

/// Viridian Joiner's mana reads its power as the ability resolves: a Giant
/// Growth makes it tap for four green (CR 605.3).
#[test]
fn viridian_joiner_adds_green_equal_to_its_pumped_power() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup, until_end_of_turn},
        play::tap_for_mana,
    };
    use managym::state::{effect::Modification, mana::Mana};

    let mut s = five_color_unfunded_setup(&["Viridian Joiner"]);
    let joiner = s.force_permanent_on_battlefield(0, "Viridian Joiner");
    clear_summoning_sickness(&mut s, joiner);
    s.allow_priority_floats();
    until_end_of_turn(&mut s, joiner, Modification::pump(3, 3));
    assert_eq!(s.game().characteristics(joiner).pt(), (4, 5));
    s.game_mut().scenario_refresh_priority().unwrap();
    tap_for_mana(&mut s, joiner);
    assert_eq!(
        s.game().state.players[0].mana_pool.mana(),
        &Mana::parse("GGGG")
    );
}

/// Thirst for Knowledge draws three, then discards one artifact card or two
/// cards, which may both be artifacts (WotC ruling 2020-11-10).
#[test]
fn thirst_for_knowledge_discards_one_artifact_or_two_cards_including_two_artifacts() {
    use crate::support::{
        game::{five_color_setup, pin_top},
        inspect::{hand, zone_of},
        play::{cast, choose, resolve_top, settle, spend_colorless},
    };
    use managym::agent::action::Action;
    use managym::state::zone::ZoneType;
    // (top three, pay with an artifact, expected hand size)
    for (top, pay, kept) in [
        (["Glider Staff", "Gray Ogre", "Hill Giant"], true, 2),
        (["Glider Staff", "Gray Ogre", "Hill Giant"], false, 1),
        (["Gray Ogre", "Hill Giant", "Gray Ogre"], false, 1),
    ] {
        let mut s = five_color_setup(&[
            "Thirst for Knowledge",
            "Glider Staff",
            "Gray Ogre",
            "Hill Giant",
        ]);
        pin_top(&mut s, &top);
        cast(&mut s, "Thirst for Knowledge");
        spend_colorless(&mut s);
        resolve_top(&mut s);
        if top[0] == "Glider Staff" {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }) != pay);
        }
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), kept, "{top:?} {pay}");
    }
    // Two artifact cards may be discarded as the two cards.
    let mut s = five_color_setup(&["Thirst for Knowledge", "Glider Staff"]);
    let drawn = pin_top(&mut s, &["Glider Staff", "Glider Staff", "Glider Staff"]);
    cast(&mut s, "Thirst for Knowledge");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 1);
    let gone = drawn
        .iter()
        .filter(|o| zone_of(&s, crate::support::inspect::now(&s, **o)) == Some(ZoneType::Graveyard))
        .count();
    assert_eq!(gone, 2);
}

/// Imprint: Chrome Mox exiles a nonartifact, nonland card from hand, and `{T}`
/// adds a color of the exiled card (CR 607.2a). A multicolor card offers each
/// of its colors.
#[test]
fn chrome_mox_adds_a_color_of_the_imprinted_card() {
    use crate::support::{
        game::{
            clear_hand, enters_battlefield_with_triggers, five_color_unfunded_setup,
            force_new_card_in_hand,
        },
        inspect::{tapped, zone_of},
        play::{select_card, settle, tap_for_mana},
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_unfunded_setup(&["Chrome Mox", "Gray Ogre", "Plains", "Serra Angel"]);
    s.allow_priority_floats();
    clear_hand(&mut s, 0);
    force_new_card_in_hand(&mut s, 0, "Chrome Mox");
    force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    force_new_card_in_hand(&mut s, 0, "Plains");
    force_new_card_in_hand(&mut s, 0, "Serra Angel");
    let mox = enters_battlefield_with_triggers(&mut s, 0, "Chrome Mox");
    for _ in 0..4 {
        if s.action_space()
            .actions
            .iter()
            .any(|a| matches!(a, managym::agent::action::Action::SelectCard { .. }))
        {
            break;
        }
        s.pass_priority();
    }
    let ogre = crate::support::inspect::find_owned_card_off_battlefield(&s, 0, "Gray Ogre");
    select_card(&mut s, ogre);
    settle(&mut s);
    assert_eq!(
        zone_of(&s, crate::support::inspect::now(&s, ogre)),
        Some(ZoneType::Exile)
    );
    s.game_mut().scenario_refresh_priority().unwrap();
    tap_for_mana(&mut s, mox);
    assert!(tapped(&s, mox));
    assert_eq!(
        s.game().state.players[0].mana_pool.mana(),
        &managym::state::mana::Mana::parse("R")
    );
}

/// Declining the imprint leaves Chrome Mox with nothing to add, and it never
/// adds `{C}` (rulings 2025-02-07).
#[test]
fn chrome_mox_without_an_imprint_adds_no_mana() {
    use crate::support::{
        game::{clear_hand, enters_battlefield_with_triggers, five_color_unfunded_setup},
        play::settle,
    };
    use managym::agent::action::Action;

    let mut s = five_color_unfunded_setup(&["Chrome Mox", "Gray Ogre"]);
    s.allow_priority_floats();
    clear_hand(&mut s, 0);
    let mox = enters_battlefield_with_triggers(&mut s, 0, "Chrome Mox");
    settle(&mut s);
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::TapForMana { permanent, .. } | Action::ActivateAbility { permanent, .. } if *permanent == mox)));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
}

/// Chrome Mox on the battlefield imprinting `imprint`, with one spell of each
/// color in hand; report which of `spells` the Mox alone can pay for.
fn chrome_mox_pays_for(imprint: &str, spells: &[&str]) -> Vec<bool> {
    use crate::support::{
        game::{
            clear_hand, enters_battlefield_with_triggers, five_color_unfunded_setup,
            force_new_card_in_hand,
        },
        inspect::find_owned_card_off_battlefield,
        play::{castable, select_card, settle},
    };

    let mut names = vec!["Chrome Mox", imprint];
    names.extend_from_slice(spells);
    let mut s = five_color_unfunded_setup(&names);
    s.allow_priority_floats();
    clear_hand(&mut s, 0);
    force_new_card_in_hand(&mut s, 0, "Chrome Mox");
    force_new_card_in_hand(&mut s, 0, imprint);
    for spell in spells {
        force_new_card_in_hand(&mut s, 0, spell);
    }
    enters_battlefield_with_triggers(&mut s, 0, "Chrome Mox");
    for _ in 0..4 {
        if s.action_space()
            .actions
            .iter()
            .any(|a| matches!(a, managym::agent::action::Action::SelectCard { .. }))
        {
            break;
        }
        s.pass_priority();
    }
    let card = find_owned_card_off_battlefield(&s, 0, imprint);
    select_card(&mut s, card);
    settle(&mut s);
    spells
        .iter()
        .map(|spell| {
            let id = find_owned_card_off_battlefield(&s, 0, spell);
            castable(&mut s, id)
        })
        .collect()
}

/// A multicolored imprint lets the Mox pay for either of its colors, one color
/// per activation, and no other (ruling 2025-02-07).
#[test]
fn chrome_mox_multicolor_imprint_pays_for_each_of_its_colors() {
    let spells = ["Lightning Bolt", "Savannah Lions", "Giant Growth"];
    assert_eq!(
        chrome_mox_pays_for("Swiftblade Vindicator", &spells),
        [true, true, false]
    );
}

/// A colorless imprint gives the Mox no color to add, and it never adds {C}
/// to pay even a generic cost (ruling 2025-02-07).
#[test]
fn chrome_mox_colorless_imprint_never_adds_colorless_mana() {
    let spells = ["Lightning Bolt", "Sol Ring"];
    assert_eq!(
        chrome_mox_pays_for("Changeling Wayfinder", &spells),
        [false, false]
    );
}

/// Affinity for artifacts reduces only generic mana: {U} always remains.
#[test]
fn thoughtcast_costs_one_less_per_artifact_but_never_less_than_blue() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        play::castable_with_pool,
    };

    for (artifacts, pool, castable) in [
        (0, "3U", false),
        (0, "4U", true),
        (2, "1U", false),
        (2, "2U", true),
        (4, "U", true),
        (6, "U", true),
        (6, "", false),
    ] {
        let mut s = five_color_unfunded_setup(&["Thoughtcast", "Sol Ring"]);
        for _ in 0..artifacts {
            let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
            s.game_mut().state.permanents[ring].as_mut().unwrap().tapped = true;
        }
        let card = force_new_card_in_hand(&mut s, 0, "Thoughtcast");
        assert_eq!(
            castable_with_pool(&mut s, pool, card),
            castable,
            "{artifacts} artifacts, pool {pool:?}"
        );
    }
}
