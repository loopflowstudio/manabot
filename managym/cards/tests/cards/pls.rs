//! Tests for cards filed in `src/pls.rs`, in card order.

use crate::support::{
    game::five_color_setup,
    inspect::{library_card, offered_cards, zone_of},
    play::{cast_owned, select_card, settle},
};
use managym::state::zone::ZoneType;

#[test]
fn eladamri_s_call_finds_only_a_creature() {
    let mut s = five_color_setup(&["Eladamri's Call", "Gray Ogre", "Sol Ring"]);
    let ogre = library_card(&s, 0, "Gray Ogre");
    let ring = library_card(&s, 0, "Sol Ring");
    cast_owned(&mut s, "Eladamri's Call");
    for _ in 0..4 {
        if offered_cards(&s).contains(&ogre) {
            break;
        }
        s.pass_priority();
    }
    assert!(!offered_cards(&s).contains(&ring));
    select_card(&mut s, ogre);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Hand));
}

fn cast_voice_and_replicate(
    s: &mut crate::support::game::Scenario,
) -> managym::state::game_object::PermanentId {
    use crate::support::play::{cast, choose, choose_mode, resolve_top, spend_colorless};
    use managym::{agent::action::Action, state::game_object::Target};

    cast(s, "Voice of All");
    spend_colorless(s);
    resolve_top(s);
    choose_mode(s, 2); // black, so the blue copy spell can target it
    let original = s.battlefield_permanents_named(0, "Voice of All")[0];
    cast(s, "Rite of Replication");
    choose(s, |action| matches!(action, Action::Decline { .. }));
    assert!(s.choose_target(Target::Permanent(original)));
    spend_colorless(s);
    resolve_top(s);
    original
}

#[test]
fn cr_614_12_voice_of_all_copy_chooses_its_own_color() {
    use crate::support::{
        inspect::{observed, offered_targets},
        play::{cast, choose_mode},
    };
    use managym::state::game_object::Target;

    let mut s = five_color_setup(&["Voice of All", "Rite of Replication", "Lightning Bolt"]);
    let original = cast_voice_and_replicate(&mut s);
    choose_mode(&mut s, 3); // red
    settle(&mut s);
    let copy = s
        .battlefield_permanents_named(0, "Voice of All")
        .into_iter()
        .find(|&id| id != original)
        .unwrap();
    assert_eq!(observed(&s, original).protection_from, ["black"]);
    assert_eq!(observed(&s, copy).protection_from, ["red"]);

    cast(&mut s, "Lightning Bolt");
    let targets = offered_targets(&s);
    assert!(targets.contains(&Target::Permanent(original)));
    assert!(!targets.contains(&Target::Permanent(copy)));
}

#[test]
fn cr_616_1g_token_doublers_double_voice_before_either_entry_choice() {
    use crate::support::{inspect::observed, play::choose_mode};

    for doubler in ["Doubling Season", "Anointed Procession"] {
        let mut s = five_color_setup(&["Voice of All", "Rite of Replication", doubler]);
        s.force_permanent_on_battlefield(0, doubler);
        let original = cast_voice_and_replicate(&mut s);

        // The first offer orders two entrants. Neither token has entered yet.
        assert_eq!(
            s.battlefield_permanents_named(0, "Voice of All"),
            [original]
        );
        assert_eq!(s.action_space().actions.len(), 2);
        choose_mode(&mut s, 1);
        assert_eq!(s.action_space().actions.len(), 5);
        choose_mode(&mut s, 3); // red
        assert_eq!(
            s.battlefield_permanents_named(0, "Voice of All"),
            [original]
        );
        assert_eq!(s.action_space().actions.len(), 5);
        choose_mode(&mut s, 4); // green
        settle(&mut s);

        let mut protections: Vec<_> = s
            .battlefield_permanents_named(0, "Voice of All")
            .into_iter()
            .map(|id| observed(&s, id).protection_from)
            .collect();
        protections.sort();
        assert_eq!(protections, [vec!["black"], vec!["green"], vec!["red"]]);
    }
}

/// Thunderscape Familiar makes black and green spells cost {1} less and
/// leaves red and white ones alone.
#[test]
fn thunderscape_familiar_discounts_only_black_and_green_spells() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand},
        inspect::can_cast,
    };
    let mut s = five_color_unfunded_setup(&[
        "Thunderscape Familiar",
        "Bear Cub",
        "Corrupt Court Official",
        "Glory Seeker",
    ]);
    let cases: Vec<_> = [
        ("Bear Cub", "G", true),
        ("Corrupt Court Official", "B", true),
        ("Glory Seeker", "W", false),
        ("Thunderscape Familiar", "R", false),
    ]
    .iter()
    .map(|(name, pool, cheaper)| (move_to_hand(&mut s, name), *pool, *cheaper))
    .collect();
    s.force_permanent_on_battlefield(0, "Thunderscape Familiar");
    for (card, pool, cheaper) in &cases {
        s.set_player_mana_pool(0, pool);
        s.game_mut().scenario_refresh_priority().unwrap();
        assert_eq!(can_cast(&s, *card), *cheaper, "{pool}");
    }
}

#[test]
fn thunderscape_familiar_discounts_each_spell_once_per_familiar() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand},
        inspect::{can_cast, top_spell},
        play::cast_card,
    };
    use managym::state::mana::Mana;

    for (spell, familiars, insufficient, budget, spent) in [
        ("Lathril, Blade of the Elves", 1, "BG", "2BG", "1BG"),
        ("Lathril, Blade of the Elves", 2, "B", "2BG", "BG"),
        ("Bear Cub", 3, "1", "1G", "G"),
    ] {
        let mut s = five_color_unfunded_setup(&["Thunderscape Familiar", spell]);
        let card = move_to_hand(&mut s, spell);
        for _ in 0..familiars {
            s.force_permanent_on_battlefield(0, "Thunderscape Familiar");
        }
        s.set_player_mana_pool(0, insufficient);
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(!can_cast(&s, card));
        s.set_player_mana_pool(0, budget);
        cast_card(&mut s, card);
        assert_eq!(top_spell(&s).spent.amounts(), Mana::parse(spent).mana);
    }
}

/// Diabolic Intent costs a sacrificed creature and then tutors any card.
#[test]
fn diabolic_intent_sacrifices_a_creature_then_tutors_any_card() {
    use crate::support::{
        game::five_color_setup,
        inspect::{hand, offered_cards_with_aliases},
        play::{cast_owned, select_card},
    };
    use managym::agent::action::Action;
    let mut s = five_color_setup(&["Diabolic Intent", "Gray Ogre", "Forest", "Sol Ring"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_owned(&mut s, "Diabolic Intent");
    let next_selection = |s: &mut crate::support::game::Scenario| {
        for _ in 0..30 {
            if s.action_space()
                .actions
                .iter()
                .any(|a| matches!(a, Action::SelectCard { .. }))
            {
                return;
            }
            let index = s
                .action_space()
                .actions
                .iter()
                .position(|a| matches!(a, Action::PassPriority { .. }))
                .unwrap_or(0);
            s.step_action(index);
        }
        panic!("no selection offered");
    };
    next_selection(&mut s);
    let ogre = offered_cards_with_aliases(&s)[0];
    assert_eq!(s.game().state[ogre].name, "Gray Ogre");
    select_card(&mut s, ogre);
    next_selection(&mut s);
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
    let offered = offered_cards_with_aliases(&s);
    assert!(offered.len() >= 2);
    let before = hand(&s, 0).len();
    select_card(&mut s, offered[0]);
    crate::support::play::settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 1);
}

/// Once a card is on offer, the tutor is mandatory: declining is not an option.
#[test]
fn diabolic_intent_must_choose_a_card_from_a_nonempty_library() {
    use crate::support::{
        game::five_color_setup,
        inspect::offered_cards_with_aliases,
        play::{cast_owned, select_card},
    };
    use managym::agent::action::Action;
    let mut s = five_color_setup(&["Diabolic Intent", "Gray Ogre", "Forest", "Sol Ring"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_owned(&mut s, "Diabolic Intent");
    let mut selections = 0;
    for _ in 0..60 {
        let actions = &s.action_space().actions;
        if actions
            .iter()
            .any(|a| matches!(a, Action::SelectCard { .. }))
        {
            assert!(
                !actions.iter().any(|a| matches!(a, Action::Decline { .. })),
                "selection offers a decline"
            );
            selections += 1;
            if selections == 2 {
                return;
            }
            let card = offered_cards_with_aliases(&s)[0];
            select_card(&mut s, card);
            continue;
        }
        let index = actions
            .iter()
            .position(|a| matches!(a, Action::PassPriority { .. }))
            .unwrap_or(0);
        s.step_action(index);
    }
    panic!("tutor selection never offered");
}

#[test]
fn meteor_crater_adds_a_color_among_your_permanents() {
    use crate::support::game::five_color_unfunded_setup;
    use managym::state::mana::Mana;

    let mut s = five_color_unfunded_setup(&[
        "Meteor Crater",
        "Gray Ogre",
        "Llanowar Elves",
        "Darksteel Colossus",
    ]);
    let crater = s.force_permanent_on_battlefield(0, "Meteor Crater");
    s.force_permanent_on_battlefield(0, "Darksteel Colossus");
    s.force_permanent_on_battlefield(1, "Llanowar Elves");
    let offered = |s: &crate::support::game::Scenario| {
        s.game().characteristics(crater).activated_abilities[0]
            .mana_choices()
            .unwrap()
    };
    // Colorless is not a color, and an opponent's permanents don't count.
    assert_eq!(offered(&s), [Mana::default()]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert_eq!(offered(&s), [Mana::parse("R")]);
    s.force_permanent_on_battlefield(0, "Llanowar Elves");
    assert_eq!(offered(&s), [Mana::parse("R"), Mana::parse("G")]);
}

/// Lord of the Undead pumps other Zombies only, so two Lords pump each other
/// but not themselves; its ability returns a Zombie card to hand.
#[test]
fn lord_of_the_undead_pumps_other_zombies_and_returns_a_zombie() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{activate_first, spend_colorless},
    };

    let mut s = five_color_setup(&["Lord of the Undead", "Death Baron", "Gray Ogre"]);
    let lord = s.force_permanent_on_battlefield(0, "Lord of the Undead");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let power = |s: &crate::support::game::Scenario, id| s.game().characteristics(id).power;
    assert_eq!(power(&s, lord), 2, "does not pump itself");
    assert_eq!(power(&s, ogre), 2, "Ogre is not a Zombie");
    let baron = s.force_permanent_on_battlefield(0, "Death Baron");
    assert_eq!(power(&s, baron), 3, "Baron is a Zombie");
    assert_eq!(power(&s, lord), 3, "Baron's Zombie bonus applies to Lord");

    let card = force_new_card_in_hand(&mut s, 0, "Death Baron");
    crate::support::play::move_and_settle(&mut s, card, ZoneType::Graveyard);
    crate::support::game::clear_summoning_sickness(&mut s, lord);
    s.set_player_mana_pool(0, "1B");
    activate_first(&mut s, lord);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
}

/// 2005-08-01: Lord of the Undead is itself a Zombie, and its pump affects only
/// other Zombies, so two Lords pump each other but never themselves.
#[test]
fn two_lords_of_the_undead_pump_each_other_but_not_themselves() {
    let mut s = five_color_setup(&["Lord of the Undead"]);
    let first = s.force_permanent_on_battlefield(0, "Lord of the Undead");
    let power = |s: &crate::support::game::Scenario, id| s.game().characteristics(id).power;
    assert_eq!(power(&s, first), 2, "alone it does not pump itself");
    let second = s.force_permanent_on_battlefield(0, "Lord of the Undead");
    assert_ne!(first, second);
    assert_eq!(power(&s, first), 3);
    assert_eq!(power(&s, second), 3);
}

/// "Other Zombie creatures get +1/+1" is not limited to the Lord's controller.
#[test]
fn lord_of_the_undead_pumps_opponents_zombies_too() {
    let mut s = five_color_setup(&["Lord of the Undead", "Death Baron"]);
    s.force_permanent_on_battlefield(0, "Lord of the Undead");
    let baron = s.force_permanent_on_battlefield(1, "Death Baron");
    // Death Baron is 2/2 and pumps only its own controller's Zombies and Skeletons.
    assert_eq!(s.game().characteristics(baron).power, 3);
}
