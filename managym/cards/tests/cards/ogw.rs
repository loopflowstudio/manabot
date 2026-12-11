//! Tests for cards filed in `src/ogw.rs`.
use crate::support::{
    game::{five_color_setup, until_end_of_turn, Scenario},
    inspect::{card_of, offered_cards, zone_of},
    play::{activate, offers_ability, select_card, settle},
};
use managym::agent::observation::Observation;
use managym::cards::tokens::{name_value, TokenKind};
use managym::state::{
    effect::Modification, game_object::PlayerId, player::ManaPayment, zone::ZoneType,
};

fn ayli_with(names: &[&str]) -> (Scenario, managym::state::game_object::PermanentId) {
    let mut all = vec!["Ayli, Eternal Pilgrim"];
    all.extend_from_slice(names);
    let mut s = five_color_setup(&all);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let ayli = s.force_permanent_on_battlefield(0, "Ayli, Eternal Pilgrim");
    (s, ayli)
}

/// The gain reads the sacrificed creature's toughness as it last existed
/// (CR 608.2h); a countered ability leaves the creature sacrificed and gains
/// nothing. Ayli cannot sacrifice itself.
#[test]
fn ayli_gains_the_last_known_toughness_of_the_sacrificed_creature() {
    for (buff, countered, gained) in [(0, false, 2), (3, false, 5), (3, true, 0)] {
        let (mut s, ayli) = ayli_with(&["Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        if buff > 0 {
            until_end_of_turn(
                &mut s,
                ogre,
                Modification::ModifyPt {
                    power: 0,
                    toughness: buff,
                },
            );
        }
        let card = card_of(&s, ogre);
        let definition = s.game().state[card].definition_id.0;
        let ayli_card = card_of(&s, ayli);
        activate(&mut s, ayli, 0);
        assert!(!offered_cards(&s).contains(&ayli_card), "another creature");
        select_card(&mut s, card);
        // Both viewers see the toughness the pending gain will read.
        for viewer in [0, 1] {
            let view = Observation::for_player(s.game(), PlayerId(viewer));
            let ability = &view.stack_objects[0];
            assert_eq!(ability.paid_amount, Some(2 + buff));
            let description = ability.description.as_deref().unwrap();
            assert!(description.contains(&format!("paid its cost: {}", 2 + buff)));

            let frame = &view.continuation[0];
            let tokens = &frame.effect_execution;
            let reference = |name| {
                let label = (TokenKind::Text as u16, name_value(name));
                let index = tokens.iter().position(|&token| token == label).unwrap();
                tokens[index + 1].1 as usize - 1
            };
            let payer = reference("paid by");
            assert_eq!(payer, reference("pre-event object"));
            assert_eq!(
                frame.effect_execution_references[payer].definition,
                Some(definition)
            );
            assert!(tokens.contains(&(
                TokenKind::Text as u16,
                name_value("last known characteristics")
            )));
        }
        let actor = s.action_space().player.unwrap();
        let pending = s.game().decision_context(actor).unwrap().pending;
        assert!(pending.iter().any(|line| {
            line.starts_with("Last known Gray Ogre:")
                && line.contains(&format!("toughness {}", 2 + buff))
        }));
        if countered {
            s.game_mut().state.stack_objects.pop();
        }
        settle(&mut s);
        s.assert_life(0, 20 + gained);
        assert_eq!(
            s.battlefield_permanents_named(0, "Gray Ogre").len(),
            0,
            "sacrificed as a cost"
        );
    }
}

/// "Activate only if you have at least 10 life more than your starting life
/// total" is checked as it is activated (CR 602.5b), against the player's
/// own starting total; losing life afterward does not stop it resolving.
#[test]
fn ayli_exiles_only_at_ten_life_above_starting_life() {
    for (starting, life, offered) in [
        (20, 20, false),
        (20, 29, false),
        (20, 30, true),
        (25, 30, false),
        (25, 35, true),
    ] {
        let (mut s, ayli) = ayli_with(&["Gray Ogre", "Hill Giant"]);
        s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.game_mut().state.players[0].starting_life = starting;
        s.game_mut().scenario_set_life(PlayerId(0), life);
        assert_eq!(
            offers_ability(&mut s, ayli, 1),
            offered,
            "{starting}/{life}"
        );
    }

    let (mut s, ayli) = ayli_with(&["Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let giant_card = card_of(&s, giant);
    s.game_mut().scenario_set_life(PlayerId(0), 30);
    activate(&mut s, ayli, 1);
    s.choose_target_named("Hill Giant");
    let ogre_card = card_of(&s, ogre);
    select_card(&mut s, ogre_card);
    s.game_mut().scenario_set_life(PlayerId(0), 20);
    settle(&mut s);
    assert_eq!(
        zone_of(&s, crate::support::inspect::now(&s, giant_card)),
        Some(ZoneType::Exile)
    );
    assert!(s.battlefield_permanents_named(1, "Hill Giant").is_empty());
}

#[test]
fn printed_creature_tajuru_pathwarden() {
    use managym::state::card::Keyword;
    crate::printed_creature_combat(
        "Tajuru Pathwarden",
        5,
        4,
        &[Keyword::Vigilance, Keyword::Trample],
    );
}

#[test]
fn foundations_spell_make_a_stand() {
    use crate::support::game::five_color_setup;
    use crate::support::play::{cast, settle};
    use managym::flow::turn::StepKind;
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Make a Stand", "Hill Giant"]);
    let subject = s.force_permanent_on_battlefield(0, "Hill Giant");
    cast(&mut s, "Make a Stand");
    settle(&mut s);
    assert_eq!(s.game().characteristics(subject).pt(), (4, 3));
    assert!(s
        .game()
        .characteristics(subject)
        .keywords
        .has(Keyword::Indestructible));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(subject).pt(), (3, 3));
    assert!(!s
        .game()
        .characteristics(subject)
        .keywords
        .has(Keyword::Indestructible));
}

#[test]
fn foundations_grant_untamed_hunger() {
    use managym::state::card::Keyword;
    crate::check_attachment_grant("Untamed Hunger", None, (4, 3), &[Keyword::Menace]);
}

#[test]
fn sphinx_keeps_its_controllers_instant_on_the_stack() {
    use crate::support::{
        inspect::now,
        play::{cast, choose, target_opponent},
    };
    use managym::{agent::action::Action, state::game_object::Target};
    for (shield, spell) in [
        (false, "Lightning Bolt"),
        (true, "Lightning Bolt"),
        (false, "Sphinx of the Final Word"),
    ] {
        let mut s =
            five_color_setup(&["Sphinx of the Final Word", "Lightning Bolt", "Counterspell"]);
        s.game_mut().mana_payment = [managym::state::player::ManaPayment::Auto; 2];
        if shield {
            s.force_permanent_on_battlefield(0, "Sphinx of the Final Word");
        }
        s.force_card_in_hand(1, "Counterspell");
        let object = cast(&mut s, spell);
        if spell == "Lightning Bolt" {
            target_opponent(&mut s);
        }
        s.pass_priority();
        choose(&mut s, |a| {
            matches!(
                a,
                Action::CastSpell {
                    player: PlayerId(1),
                    ..
                }
            )
        });
        assert!(s.choose_target(Target::StackSpell(now(&s, object))));
        settle(&mut s);
        if spell == "Lightning Bolt" {
            s.assert_life(1, if shield { 17 } else { 20 });
        } else {
            assert_eq!(s.battlefield_permanents_named(0, spell).len(), 1);
        }
    }
}

/// Wastes is a basic land with no land type (CR 205.3e, CR 205.3i, CR 305.6):
/// basic landcycling finds it, it taps for {C}, losing all abilities
/// removes that, and Constructed allows any number of copies.
#[test]
fn wastes_is_a_typeless_basic_land() {
    use crate::support::{
        game::move_from_library,
        play::{activate_card, pass_until, tap_for_mana},
    };
    use managym::agent::action::ActionSpaceKind;
    use managym::state::mana::Mana;

    let mut s = five_color_setup(&["Wastes", "Hexhaven Battalion"]);
    let wastes = s.force_permanent_on_battlefield(0, "Wastes");
    let view = s.game().characteristics(wastes);
    assert!(view.types.is_land());
    let object = s.game().permanent_object(wastes).unwrap();
    assert!(s.game().state[object]
        .supertypes
        .iter()
        .any(|t| t == "basic"));
    assert!(view.subtypes.is_empty());
    assert_eq!(
        managym::state::subtype::subtype_category("Wastes"),
        None,
        "the card name is not a legal land type"
    );
    s.set_player_mana_pool(0, "");
    s.allow_priority_floats();
    tap_for_mana(&mut s, wastes);
    assert_eq!(
        s.game().state.players[0].mana_pool.mana(),
        &Mana::parse("C")
    );

    let other = s.force_permanent_on_battlefield(0, "Wastes");
    until_end_of_turn(&mut s, other, Modification::LoseAllAbilities);
    assert!(s
        .game()
        .characteristics(other)
        .activated_abilities
        .is_empty());

    s.set_player_mana_pool(0, "2");
    let battalion = move_from_library(&mut s, 0, "Hexhaven Battalion", ZoneType::Hand);
    s.game_mut().scenario_refresh_priority().unwrap();
    let index = s.game().state[battalion]
        .activated_abilities
        .iter()
        .position(|ability| ability.discards_source())
        .unwrap();
    activate_card(&mut s, battalion, index);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let found = offered_cards(&s)
        .into_iter()
        .find(|c| s.game().state[*c].name == "Wastes")
        .expect("basic landcycling finds Wastes");
    select_card(&mut s, found);
    assert_eq!(zone_of(&s, found), Some(ZoneType::Hand));

    // Wastes is basic (CR 205.4a) but has no basic land type, so it is not on
    // the Limited basic land station (MTR 7.3); Constructed still lets a deck
    // run any number of it when the format admits it (CR 100.2a).
    use managym::format::{
        basic_lands, basics, card_count,
        constructed::Constructed,
        limited::{CardPool, Limited},
    };
    let catalog = managym::cards::content_pack::default_content_pack();
    let id = |name: &str| catalog.definition_id(name).expect("defined").0 as usize;
    let wastes = id("Wastes");
    assert!(!basics()[wastes] && basics()[id("Forest")]);
    assert!(!basic_lands().contains(&"Wastes".to_string()));

    let with_wastes = Constructed::new(&["Wastes".into()], 60, 4, Some(15), &[], true).unwrap();
    assert!(with_wastes.cards()[wastes] && with_wastes.unlimited()[wastes]);
    let mut row = vec![0; card_count()];
    row[wastes] = 60;
    assert!(with_wastes.legal(&row).unwrap());
    let without = Constructed::new(&["Gray Ogre".into()], 60, 4, Some(15), &[], true).unwrap();
    assert!(!without.cards()[wastes] && !without.unlimited()[wastes]);

    let pool = CardPool::new([("Wastes".to_string(), 2)].into()).unwrap();
    let offer = Limited::default()
        .available(&vec![0; card_count()], Some(60), Some(pool.counts()))
        .unwrap();
    assert_eq!(offer.copies[wastes], 2);
    assert_eq!(offer.copies[id("Forest")], 60);
    let empty = CardPool::new(Default::default()).unwrap();
    let offer = Limited::default()
        .available(&vec![0; card_count()], Some(60), Some(empty.counts()))
        .unwrap();
    assert_eq!(offer.copies[wastes], 0);
}

#[test]
fn refute_loots_even_when_it_cannot_counter_the_sphinx() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{hand, now, zone_of},
        play::{cast, cast_card, pass_until, select_card},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{game_object::Target, player::ManaPayment},
    };

    let mut s = five_color_setup(&["Sphinx of the Final Word", "Refute"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let refute = force_new_card_in_hand(&mut s, 1, "Refute");
    let forest = force_new_card_in_hand(&mut s, 1, "Forest");
    let sphinx = cast(&mut s, "Sphinx of the Final Word");
    s.pass_priority();
    cast_card(&mut s, refute);
    assert!(s.choose_target(Target::StackSpell(now(&s, sphinx))));
    pass_until(&mut s, ActionSpaceKind::Discard);
    assert_eq!(hand(&s, 1).len(), 2);
    select_card(&mut s, forest);
    assert_eq!(zone_of(&s, sphinx), Some(ZoneType::Stack));
    assert_eq!(zone_of(&s, forest), Some(ZoneType::Graveyard));
    settle(&mut s);
    assert_eq!(zone_of(&s, sphinx), Some(ZoneType::Battlefield));
}

#[test]
fn needle_spires_enters_tapped_and_pays_either_color() {
    crate::support::play::tapped_dual_land_pays_either_color("Needle Spires", "RW", |_, _| {});
}

/// 2015-08-25 and 2010-03-01 rulings: colorless until animated, still a land,
/// and no creature entered the battlefield.
#[test]
fn needle_spires_becomes_an_elemental_until_end_of_turn() {
    crate::support::play::manland_becomes_an_elemental(
        "Needle Spires",
        "2WR",
        (2, 1),
        &[
            managym::state::mana::Color::Red,
            managym::state::mana::Color::White,
        ],
        &[managym::state::card::Keyword::DoubleStrike],
    );
}

#[test]
fn needle_spires_summoning_sickness_binds_once_it_is_a_creature() {
    crate::support::play::manland_summoning_sickness("Needle Spires", 1, "2WR");
}

#[test]
fn needle_spires_sets_base_power_under_counters_and_switches() {
    crate::support::play::manland_sets_base_pt("Needle Spires", "2WR", (2, 1));
}

#[test]
fn wandering_fumarole_enters_tapped_and_pays_either_color() {
    crate::support::play::tapped_dual_land_pays_either_color("Wandering Fumarole", "UR", |_, _| {});
}

/// 2015-08-25 and 2010-03-01 rulings: colorless until animated, still a land,
/// and no creature entered the battlefield.
#[test]
fn wandering_fumarole_becomes_an_elemental_until_end_of_turn() {
    crate::support::play::manland_becomes_an_elemental(
        "Wandering Fumarole",
        "2UR",
        (1, 4),
        &[
            managym::state::mana::Color::Blue,
            managym::state::mana::Color::Red,
        ],
        &[],
    );
}

#[test]
fn wandering_fumarole_summoning_sickness_binds_once_it_is_a_creature() {
    crate::support::play::manland_summoning_sickness("Wandering Fumarole", 1, "2UR");
}

#[test]
fn wandering_fumarole_sets_base_power_under_counters_and_switches() {
    crate::support::play::manland_sets_base_pt("Wandering Fumarole", "2UR", (1, 4));
}

#[test]
fn hissing_quagmire_enters_tapped_and_pays_either_color() {
    crate::support::play::tapped_dual_land_pays_either_color("Hissing Quagmire", "BG", |_, _| {});
}

/// 2015-08-25 and 2010-03-01 rulings: colorless until animated, still a land,
/// and no creature entered the battlefield.
#[test]
fn hissing_quagmire_becomes_an_elemental_until_end_of_turn() {
    crate::support::play::manland_becomes_an_elemental(
        "Hissing Quagmire",
        "1BG",
        (2, 2),
        &[
            managym::state::mana::Color::Black,
            managym::state::mana::Color::Green,
        ],
        &[managym::state::card::Keyword::Deathtouch],
    );
}

#[test]
fn hissing_quagmire_summoning_sickness_binds_once_it_is_a_creature() {
    crate::support::play::manland_summoning_sickness("Hissing Quagmire", 1, "1BG");
}

#[test]
fn hissing_quagmire_sets_base_power_under_counters_and_switches() {
    crate::support::play::manland_sets_base_pt("Hissing Quagmire", "1BG", (2, 2));
}

/// The animated Fumarole after `switches` activations of its granted ability,
/// with a +2/+0 given after the first of them.
fn switched_fumarole(switches: usize) -> (i32, i32) {
    use crate::support::{
        game::{five_color_setup, until_end_of_turn},
        play::animate_land,
    };

    let mut s = five_color_setup(&["Wandering Fumarole"]);
    let land = s.force_permanent_on_battlefield(0, "Wandering Fumarole");
    animate_land(&mut s, land, 1, "2UR");
    for switch in 0..switches {
        // The granted ability follows the two printed ones.
        animate_land(&mut s, land, 2, "0");
        if switch == 0 {
            until_end_of_turn(
                &mut s,
                land,
                managym::state::effect::Modification::pump(2, 0),
            );
        }
    }
    s.game().characteristics(land).pt()
}

/// 2021-03-19 ruling: a switch applies after a pump given later.
#[test]
fn wandering_fumarole_switch_applies_after_later_pumps() {
    assert_eq!(switched_fumarole(1), (4, 3));
}

/// 2021-03-19 ruling: an even number of switches restores the order.
#[test]
fn wandering_fumarole_switched_twice_is_unswitched() {
    assert_eq!(switched_fumarole(2), (3, 4));
    assert_eq!(switched_fumarole(3), (4, 3));
}

/// 2021-03-19 ruling: marked damage that wasn't lethal can become lethal.
#[test]
fn wandering_fumarole_switch_makes_marked_damage_lethal() {
    use crate::support::{
        game::five_color_setup,
        play::{animate_land, bolt},
    };

    let mut s = five_color_setup(&["Wandering Fumarole", "Lightning Bolt"]);
    let land = s.force_permanent_on_battlefield(0, "Wandering Fumarole");
    animate_land(&mut s, land, 1, "2UR");
    s.set_player_mana_pool(0, "R");
    bolt(&mut s, land);
    settle(&mut s);
    assert_eq!(s.game().state.permanents[land].as_ref().unwrap().damage, 3);
    animate_land(&mut s, land, 2, "0");
    assert!(s.game().state.permanents[land].is_none(), "toughness 1");
}

/// 2016-01-22 rulings: the token copies what is printed, so its enter
/// abilities work and an animated land is only a land; a copy of a copy is the
/// copied card.
#[test]
fn mirrorpool_token_copies_printed_values() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        play::{activate, cast_clone_as, settle, spend_colorless},
    };
    use managym::state::{game_object::Target, permanent::CounterKind};

    let copy = |s: &mut crate::support::game::Scenario, creature| {
        let pool = s.force_permanent_on_battlefield(0, "Mirrorpool");
        s.set_player_mana_pool(0, "4C");
        activate(s, pool, 1);
        assert!(s.choose_target(Target::Permanent(creature)));
        spend_colorless(s);
        crate::support::play::pay_rest(s);
        settle(s);
    };

    let mut s = five_color_setup(&["Mirrorpool", "Helpful Hunter", "Mutavault", "Clone"]);
    let visionary = s.force_permanent_on_battlefield(0, "Helpful Hunter");
    set_counters(&mut s, visionary, CounterKind::PlusOnePlusOne, 2);
    let hand = crate::support::inspect::hand(&s, 0).len();
    copy(&mut s, visionary);
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), hand + 1);
    let token = *s
        .battlefield_permanents_named(0, "Helpful Hunter")
        .iter()
        .find(|&&id| id != visionary)
        .unwrap();
    assert_eq!(s.game().characteristics(token).pt(), (1, 1));

    let vault = s.force_permanent_on_battlefield(0, "Mutavault");
    s.set_player_mana_pool(0, "1");
    activate(&mut s, vault, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    copy(&mut s, vault);
    let token = *s
        .battlefield_permanents_named(0, "Mutavault")
        .iter()
        .find(|&&id| id != vault)
        .unwrap();
    assert!(!s.game().characteristics(token).is_creature());

    s.set_player_mana_pool(0, "20UUUU");
    cast_clone_as(&mut s, visionary);
    let clone = *s
        .battlefield_permanents_named(0, "Helpful Hunter")
        .iter()
        .find(|&&id| id != visionary && s.game().state.permanents[id].is_some())
        .unwrap();
    let before = s.battlefield_permanents_named(0, "Helpful Hunter").len();
    copy(&mut s, clone);
    assert_eq!(
        s.battlefield_permanents_named(0, "Helpful Hunter").len(),
        before + 1
    );
}

/// 2016-01-22 ruling: a copied creature's {X} is 0.
#[test]
fn mirrorpool_token_has_x_of_zero() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        play::{activate, settle, spend_colorless},
    };
    use managym::state::{game_object::Target, permanent::CounterKind};

    let mut s = five_color_setup(&["Mirrorpool", "Marketback Walker"]);
    let ballista = s.force_permanent_on_battlefield(0, "Marketback Walker");
    set_counters(&mut s, ballista, CounterKind::PlusOnePlusOne, 3);
    let pool = s.force_permanent_on_battlefield(0, "Mirrorpool");
    s.set_player_mana_pool(0, "4C");
    activate(&mut s, pool, 1);
    assert!(s.choose_target(Target::Permanent(ballista)));
    spend_colorless(&mut s);
    crate::support::play::pay_rest(&mut s);
    settle(&mut s);
    // The X=0 token has no counters and dies as a 0/0.
    assert_eq!(
        s.battlefield_permanents_named(0, "Marketback Walker"),
        [ballista]
    );
}

/// 2016-01-22 rulings: any instant or sorcery can be copied, targets or not;
/// the copy isn't cast and keeps modes, X and paid additional costs.
#[test]
fn mirrorpool_copies_modes_x_and_costs_without_casting() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::hand,
        play::{activate, cast_card, choose, choose_mode, settle, spend_colorless},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{game_object::Target, player::ManaPayment},
    };

    let copy_first = |name: &str, announce: fn(&mut crate::support::game::Scenario)| {
        let mut s = five_color_setup(&["Mirrorpool", name]);
        let pool = s.force_permanent_on_battlefield(0, "Mirrorpool");
        s.game_mut().mana_payment = [ManaPayment::Auto; 2];
        let spell = force_new_card_in_hand(&mut s, 0, name);
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, spell);
        announce(&mut s);
        let casts = |s: &crate::support::game::Scenario| -> usize {
            s.game()
                .state
                .turn
                .casts
                .this_turn
                .iter()
                .map(Vec::len)
                .sum()
        };
        let before = casts(&s);
        s.set_player_mana_pool(0, "2C");
        activate(&mut s, pool, 0);
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            choose(&mut s, |a| matches!(a, Action::ChooseTarget { .. }));
        }
        spend_colorless(&mut s);
        crate::support::play::pay_rest(&mut s);
        let held = hand(&s, 0).len();
        settle(&mut s);
        assert_eq!(casts(&s), before, "a copy is not cast");
        (s, held)
    };

    let (s, held) = copy_first("Divination", |_| {});
    assert_eq!(hand(&s, 0).len(), held + 4);

    let (s, _) = copy_first("Warping Wail", |s| choose_mode(s, 2));
    assert_eq!(
        s.battlefield_permanents_named(0, "Eldrazi Scion Token")
            .len(),
        2
    );

    let (s, _) = copy_first("Choco-Comet", |s| {
        choose_mode(s, 3);
        target_face(s, 1);
    });
    s.assert_life(1, 14);

    let (s, _) = copy_first("Burst Lightning", |s| {
        if s.action_space().kind == ActionSpaceKind::PayOrNot {
            assert!(s.take_action_by_type(managym::agent::action::ActionType::PayCost));
        }
        if s.action_space().kind == ActionSpaceKind::Modal {
            choose_mode(s, 1);
        }
        assert!(s.choose_target(Target::Player(managym::state::game_object::PlayerId(1))));
    });
    s.assert_life(1, 12);
}

fn target_face(s: &mut crate::support::game::Scenario, player: usize) {
    assert!(s.choose_target(managym::state::game_object::Target::Player(
        managym::state::game_object::PlayerId(player)
    )));
}

/// 2016-01-22 ruling: the copy's controller may change its targets or keep
/// them.
#[test]
fn mirrorpool_copy_may_choose_a_new_target() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        play::{activate, cast_card, pass_until, settle, spend_colorless},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{game_object::Target, player::ManaPayment},
    };

    for retarget in [true, false] {
        let mut s = five_color_setup(&["Mirrorpool", "Lightning Bolt"]);
        let pool = s.force_permanent_on_battlefield(0, "Mirrorpool");
        s.game_mut().mana_payment = [ManaPayment::Auto; 2];
        let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, bolt);
        target_face(&mut s, 1);
        s.set_player_mana_pool(0, "2C");
        activate(&mut s, pool, 0);
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::StackSpell(crate::support::inspect::now(&s, bolt))));
        }
        spend_colorless(&mut s);
        crate::support::play::pay_rest(&mut s);
        if retarget {
            pass_until(&mut s, ActionSpaceKind::ChooseTarget);
            target_face(&mut s, 0);
        }
        settle(&mut s);
        s.assert_life(0, if retarget { 17 } else { 20 });
        s.assert_life(1, if retarget { 17 } else { 14 });
    }
}

#[test]
fn warping_wail_exiles_counters_or_makes_a_scion() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::offered_targets,
        play::{cast_card, choose_mode, settle},
    };
    use managym::state::{game_object::Target, player::ManaPayment};

    let mut s = five_color_setup(&[
        "Warping Wail",
        "Typhoid Rats",
        "Hill Giant",
        "Divination",
        "Lightning Bolt",
    ]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    s.set_player_mana_pool(0, "20C");
    let rats = s.force_permanent_on_battlefield(1, "Typhoid Rats");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let wail = force_new_card_in_hand(&mut s, 0, "Warping Wail");
    s.game_mut().scenario_refresh_priority().unwrap();

    let mut exile = s.clone();
    cast_card(&mut exile, wail);
    choose_mode(&mut exile, 0);
    assert!(!offered_targets(&exile).contains(&Target::Permanent(giant)));
    assert!(exile.choose_target(Target::Permanent(rats)));
    settle(&mut exile);
    assert!(exile
        .battlefield_permanents_named(1, "Typhoid Rats")
        .is_empty());

    let mut scion = s.clone();
    cast_card(&mut scion, wail);
    choose_mode(&mut scion, 2);
    settle(&mut scion);
    let token = scion.battlefield_permanents_named(0, "Eldrazi Scion Token")[0];
    assert!(scion.game().state.permanents[token].is_some());
    let second = force_new_card_in_hand(&mut scion, 0, "Warping Wail");
    scion.set_player_mana_pool(0, "1");
    cast_card(&mut scion, second);
    choose_mode(&mut scion, 2);
    settle(&mut scion);
    // The first Scion paid the {C}; the new one is the only Scion left.
    let scions = scion.battlefield_permanents_named(0, "Eldrazi Scion Token");
    assert_eq!(scions.len(), 1);
    assert_ne!(scions[0], token);
}
