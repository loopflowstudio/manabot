//! Tests for cards filed in `src/isd.rs`, in card order.
use crate::support::game::{five_color_setup, five_color_unfunded_setup, move_card};
use crate::support::inspect::{can_cast, owned_card, permanent_of, tapped};
use crate::support::play::{cast_card, cast_owned, resolve_top, settle};
use managym::agent::action::ActionSpaceKind;
use managym::state::game_object::Target;
use managym::state::zone::ZoneType;

#[test]
fn altar_s_reap_and_fling_each_sacrifice_one_creature_before_opponent_priority() {
    use crate::support::{
        game::move_to_hand,
        inspect::{card_of, offered_cards, top_spell, zone_of},
        play::{select_card, target_opponent},
    };
    use managym::state::game_object::PlayerId;

    for (name, pool) in [("Altar's Reap", "1B"), ("Fling", "1R")] {
        let mut s = five_color_unfunded_setup(&[name, "Gray Ogre", "Hill Giant"]);
        let spell = move_to_hand(&mut s, name);
        s.set_player_mana_pool(0, pool);
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(!can_cast(&s, spell));

        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        let [ogre, giant] = [card_of(&s, ogre), card_of(&s, giant)];
        cast_card(&mut s, spell);
        if name == "Fling" {
            target_opponent(&mut s);
        }
        assert_eq!(s.action_space().player, Some(PlayerId(0)));
        let mut offered = offered_cards(&s);
        offered.sort();
        let mut expected = [ogre, giant];
        expected.sort();
        assert_eq!(offered, expected);
        select_card(&mut s, ogre);
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        s.pass_priority();
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
        assert_eq!(zone_of(&s, giant), Some(ZoneType::Battlefield));
        assert_eq!(top_spell(&s).spent.total(), 2);
    }
}

#[test]
fn cr_616_1f_essence_of_the_wild_copies_before_sentinel_enters_tapped() {
    use crate::support::play::play_and_settle;
    use managym::state::card::CardType;

    let mut s = five_color_unfunded_setup(&["Essence of the Wild", "Rusted Sentinel"]);
    s.set_player_mana_pool(0, "3GGG");
    play_and_settle(&mut s, "Essence of the Wild");
    s.set_player_mana_pool(0, "4");
    let sentinel = play_and_settle(&mut s, "Rusted Sentinel");
    let copied = permanent_of(&s, sentinel).unwrap();
    let view = s.game().characteristics(copied);
    assert_eq!(view.name, "Essence of the Wild");
    assert_eq!((view.power, view.toughness), (6, 6));
    assert!(!view.types.types.contains(&CardType::Artifact));
    assert!(!tapped(&s, copied));
}

#[test]
fn essence_of_the_wild_and_clone_offer_both_copy_replacement_orders() {
    use crate::support::{
        inspect::assert_choice_contract,
        play::{cast, choose_mode},
    };
    use managym::state::game_object::Target;

    let mut s = five_color_unfunded_setup(&["Essence of the Wild", "Clone", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Essence of the Wild");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.set_player_mana_pool(0, "3U");
    let clone = cast(&mut s, "Clone");
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().actions.len(), 2);
    assert_choice_contract(&s);

    let mut essence_first = s.clone();
    choose_mode(&mut essence_first, 1);
    let copied = permanent_of(&essence_first, clone).unwrap();
    assert_eq!(
        essence_first.game().characteristics(copied).name,
        "Essence of the Wild"
    );

    choose_mode(&mut s, 0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(giant)));
    let copied = permanent_of(&s, clone).unwrap();
    assert_eq!(s.game().characteristics(copied).name, "Essence of the Wild");
}

#[test]
fn essence_of_the_wild_replaces_saga_lore_and_preserves_instruction_counters() {
    use crate::support::{game::plant_in_graveyard, inspect::counters_of};
    use managym::state::permanent::CounterKind;

    for copy in [false, true] {
        let mut s =
            five_color_unfunded_setup(&["Essence of the Wild", "Esper Origins", "Doubling Season"]);
        s.force_permanent_on_battlefield(0, "Doubling Season");
        if copy {
            s.force_permanent_on_battlefield(0, "Essence of the Wild");
        }
        let origins = plant_in_graveyard(&mut s, 0, "Esper Origins");
        s.set_player_mana_pool(0, "3G");
        cast_card(&mut s, origins);
        settle(&mut s);
        let permanent = permanent_of(&s, origins).unwrap();
        let (name, lore) = if copy {
            ("Essence of the Wild", 0)
        } else {
            ("Summon: Esper Maduin", 2)
        };
        assert_eq!(s.game().characteristics(permanent).name, name);
        let appearance = crate::support::inspect::observed(&s, permanent);
        assert_eq!(appearance.back_face_up, Some(true));
        assert_eq!(appearance.transforms, 0);
        assert_eq!(counters_of(&s, permanent, CounterKind::Lore), lore);
        assert_eq!(counters_of(&s, permanent, CounterKind::Finality), 2);
    }
}

#[test]
fn essence_of_the_wild_preserves_the_face_down_manifest_and_its_printing() {
    use crate::support::{game::pin_top, play::choose};
    use managym::{
        agent::{action::Action, observation::Observation},
        state::game_object::PlayerId,
    };

    let mut s = five_color_unfunded_setup(&["Essence of the Wild", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Essence of the Wild");
    let card = pin_top(&mut s, &["Gray Ogre"])[0];
    let creature = s.game_mut().manifest(card, PlayerId(0));
    let id = permanent_of(&s, creature).unwrap();
    let view = s.game().characteristics(id);
    assert!(view.name.is_empty());
    assert_eq!(view.pt(), (2, 2));
    let seen = Observation::for_player(s.game(), PlayerId(1));
    let hidden = seen
        .opponent_permanents
        .iter()
        .find(|p| p.face_down)
        .unwrap();
    assert!(hidden.characteristics.name.is_empty());

    s.set_player_mana_pool(0, "2R");
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(
        &mut s,
        |a| matches!(a, Action::TurnFaceUp { object, .. } if *object == creature),
    );
    settle(&mut s);
    assert_eq!(permanent_of(&s, creature), Some(id));
    assert_eq!(s.game().characteristics(id).name, "Essence of the Wild");
    let returned = s.game_mut().move_object(creature, ZoneType::Hand);
    assert_eq!(s.game().state[returned].name, "Gray Ogre");
}

#[test]
fn essence_of_the_wild_keeps_a_copied_meld_permanents_components_together() {
    use crate::support::inspect::zone_of;
    use managym::flow::turn::StepKind;

    let mut s =
        five_color_unfunded_setup(&["Essence of the Wild", "Graf Rats", "Midnight Scavengers"]);
    let essence = s.force_permanent_on_battlefield(0, "Essence of the Wild");
    let fronts =
        ["Graf Rats", "Midnight Scavengers"].map(|name| s.force_permanent_on_battlefield(0, name));
    let components = fronts.map(|id| s.game().permanent_object(id).unwrap());
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    settle(&mut s);
    let copies = s.battlefield_permanents_named(0, "Essence of the Wild");
    assert_eq!(copies.len(), 2);
    let melded = copies.into_iter().find(|&copy| copy != essence).unwrap();
    let melded = s.game().permanent_object(melded).unwrap();
    s.game_mut().move_object(melded, ZoneType::Hand);
    for component in components {
        assert_eq!(zone_of(&s, component), Some(ZoneType::Hand));
    }
}

#[test]
fn cr_707_11_copied_olivia_ability_still_names_its_source_after_copy_changes() {
    use crate::support::{
        inspect::{card_of, counters, permanent},
        play::{activate, cast, choose, spend_colorless},
    };
    use managym::{agent::action::Action, state::game_object::Target};

    let mut s = five_color_setup(&[
        "Unstable Shapeshifter",
        "Olivia Voldaren",
        "Hill Giant",
        "Spectral Sailor",
    ]);
    let shifter = s.force_permanent_on_battlefield(0, "Unstable Shapeshifter");
    let victim = s.force_permanent_on_battlefield(1, "Hill Giant");
    let source = card_of(&s, shifter);
    s.set_player_mana_pool(0, "2BR");
    cast(&mut s, "Olivia Voldaren");
    resolve_top(&mut s);
    resolve_top(&mut s);
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == source),
    );
    assert_eq!(s.game().characteristics(shifter).name, "Olivia Voldaren");

    s.set_player_mana_pool(0, "1RU");
    activate(&mut s, shifter, 0);
    assert!(s.choose_target(Target::Permanent(victim)));
    spend_colorless(&mut s);
    cast(&mut s, "Spectral Sailor");
    resolve_top(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.game().characteristics(shifter).name, "Spectral Sailor");

    resolve_top(&mut s);
    assert_eq!(permanent(&s, victim).damage, 1);
    assert!(s.game().characteristics(victim).has_subtype("Vampire"));
    assert_eq!(card_of(&s, shifter), source);
    assert_eq!(counters(&s, shifter), 1);
}

#[test]
fn blasphemous_act_costs_one_less_per_creature_on_the_battlefield() {
    let mut s = five_color_unfunded_setup(&["Blasphemous Act", "Gray Ogre"]);
    let act = owned_card(&s, 0, "Blasphemous Act");
    let act = move_card(&mut s, act, ZoneType::Hand);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    // Four creatures: {4}{R} against five mana's worth less one.
    s.set_player_mana_pool(0, "3R");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, act));
    // Either player's creature reduces the cost.
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, act));
    cast_card(&mut s, act);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    s.assert_zone_size(1, ZoneType::Graveyard, 3);
}

#[test]
fn mentor_of_the_meek_offers_a_draw_for_each_small_creature_entering() {
    use crate::support::{
        game::{five_color_setup, until_end_of_turn},
        inspect::{library_card, permanent_named},
        play::{choose, choose_mode, pay_rest},
    };
    use managym::agent::action::{Action, ActionSpaceKind};
    use managym::state::{effect::Modification, player::ManaPayment};

    let mut s = five_color_setup(&[
        "Mentor of the Meek",
        "Gray Ogre",
        "Wildwood Scourge",
        "Craw Wurm",
        "Fire Nation's Conquest",
    ]);
    s.force_permanent_on_battlefield(0, "Mentor of the Meek");
    let enter = |s: &mut crate::support::game::Scenario, name: &str| {
        let card = library_card(s, 0, name);
        s.game_mut().move_object(card, ZoneType::Battlefield);
        s.game_mut().scenario_refresh_priority().unwrap();
        !s.game().state.pending_triggers.is_empty() || !s.game().state.stack_objects.is_empty()
    };
    let hand = s.zone_size(0, ZoneType::Hand);
    assert!(enter(&mut s, "Gray Ogre"));
    let ogre = permanent_named(&s, "Gray Ogre");
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::ModifyPt {
            power: 1,
            toughness: 0,
        },
    );
    s.set_player_mana_pool(0, "3");
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::PayOrNot,
        "Mentor offers its payment".into(),
    );
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    if s.action_space().kind == ActionSpaceKind::PayOrNot {
        pay_rest(&mut s);
    }
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 2);

    assert!(!enter(&mut s, "Craw Wurm"), "power 6 is too great");
    let wurm = permanent_named(&s, "Craw Wurm");
    until_end_of_turn(
        &mut s,
        wurm,
        Modification::ModifyPt {
            power: -4,
            toughness: 0,
        },
    );
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(s.game().state.stack_objects.is_empty());
    assert!(s.game().state.pending_triggers.is_empty());
    let mut with_counters = s.clone();
    with_counters.game_mut().mana_payment[0] = ManaPayment::Auto;
    with_counters.set_player_mana_pool(0, "3G");
    cast_owned(&mut with_counters, "Wildwood Scourge");
    choose_mode(&mut with_counters, 3);
    resolve_top(&mut with_counters);
    let hydra = permanent_named(&with_counters, "Wildwood Scourge");
    assert_eq!(with_counters.game().characteristics(hydra).pt(), (3, 3));
    assert!(with_counters.game().state.stack_objects.is_empty());
    // Layer 7c: an anthem applies as the creature enters, so a 2/2 enters as
    // a 3/2 and doesn't trigger Mentor.
    s.force_permanent_on_battlefield(0, "Fire Nation's Conquest");
    assert!(!enter(&mut s, "Gray Ogre"));
}

#[test]
fn diregraf_ghoul_enters_tapped() {
    let mut s = five_color_setup(&["Diregraf Ghoul", "Typhoid Rats"]);
    for (name, enters_tapped) in [("Diregraf Ghoul", true), ("Typhoid Rats", false)] {
        let spell = cast_owned(&mut s, name);
        resolve_top(&mut s);
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        let creature = permanent_of(&s, spell).expect("creature spell resolved");
        assert_eq!(tapped(&s, creature), enters_tapped, "{name}");
        assert!(s.game().state.stack_objects.is_empty());
    }
}

/// "This creature can't be blocked by Humans", and a combat-damage counter:
/// a Human blocker is offered no block against it while another creature
/// is; it grows only when its damage reaches the player.
#[test]
fn foundations_5f_stromkirk_noble() {
    use crate::support::game::clear_summoning_sickness;
    use crate::support::inspect::counters;
    use crate::support::play::attack_with;
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Stromkirk Noble", "Gray Ogre", "Glory Seeker"]);
    let noble = s.force_permanent_on_battlefield(0, "Stromkirk Noble");
    clear_summoning_sickness(&mut s, noble);
    let human = s.force_permanent_on_battlefield(1, "Glory Seeker");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, noble);
    let blocks = crate::walk_block_declaration(&mut s);
    assert!(blocks.contains(&(human, vec![])), "{blocks:?}");
    assert!(blocks.contains(&(ogre, vec![noble])), "{blocks:?}");
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 19);
    assert_eq!(counters(&s, noble), 1);
    assert_eq!(s.game().characteristics(noble).pt(), (2, 2));
}

/// "This creature can't block": an untapped Interloper is never asked to
/// block, while its controller's other creature is.
#[test]
fn cr_113_2a_vampire_interloper_cannot_block() {
    use crate::support::cards::{blocks_against, cant_block_sources};
    use crate::support::game::until_end_of_turn;
    use managym::state::card::Keyword;
    use managym::state::effect::Modification;
    let mut s = five_color_setup(&["Vampire Interloper", "Gray Ogre"]);
    let interloper = s.force_permanent_on_battlefield(1, "Vampire Interloper");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(s
        .game()
        .characteristics(interloper)
        .keywords
        .has(Keyword::Flying));
    assert_eq!(cant_block_sources(&s, interloper), [None]);
    let mut stripped = s.clone();
    assert_eq!(blocks_against(&mut s, attacker), [(ogre, vec![attacker])]);

    // Without its abilities it can block again (CR 613.1f).
    until_end_of_turn(&mut stripped, interloper, Modification::LoseAllAbilities);
    assert!(cant_block_sources(&stripped, interloper).is_empty());
    let blocks = blocks_against(&mut stripped, attacker);
    assert!(
        blocks
            .iter()
            .any(|(blocker, offered)| *blocker == interloper && offered == &[attacker]),
        "{blocks:?}"
    );
}

#[test]
fn tribute_to_hunger_gains_the_opponents_chosen_creatures_last_toughness() {
    use crate::support::{
        game::until_end_of_turn,
        inspect::{card_of, offered_cards, zone_of},
        play::{pass_until, select_card, spend_colorless, target_opponent},
    };
    use managym::state::{effect::Modification, game_object::PlayerId};

    let mut s = five_color_setup(&["Tribute to Hunger", "Gray Ogre", "Craw Wurm"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let (ogre_card, wurm_card) = (card_of(&s, ogre), card_of(&s, wurm));
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::ModifyPt {
            power: 0,
            toughness: 4,
        },
    );
    cast_owned(&mut s, "Tribute to Hunger");
    target_opponent(&mut s);
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert_eq!(offered_cards(&s), [ogre_card, wurm_card]);
    select_card(&mut s, ogre_card);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, wurm_card), Some(ZoneType::Battlefield));
    s.assert_life(0, 26);
    s.assert_life(1, 20);
}

#[test]
fn cr_701_27c_village_ironsmith_keeps_the_same_turn_pump() {
    use crate::support::{game::until_end_of_turn, inspect::card_of};
    use managym::{flow::turn::StepKind, state::effect::Modification};

    let mut s = five_color_setup(&["Village Ironsmith"]);
    let smith = s.force_permanent_on_battlefield(0, "Village Ironsmith");
    let object = card_of(&s, smith);
    s.advance_to_active_step(1, StepKind::Upkeep);
    until_end_of_turn(&mut s, smith, Modification::pump(2, 2));
    assert_eq!(s.game().characteristics(smith).pt(), (3, 3));
    settle(&mut s);
    assert_eq!(card_of(&s, smith), object);
    assert_eq!(s.game().state[object].name, "Ironfang");
    assert_eq!(s.game().characteristics(smith).pt(), (5, 3));
    s.advance_to_active_step(0, StepKind::Upkeep);
    assert_eq!(s.game().characteristics(smith).pt(), (3, 1));
}

#[test]
fn cr_701_27d_clone_of_wildblood_pack_cannot_transform() {
    use crate::support::{
        inspect::card_of,
        play::{cast, cast_clone_as},
    };
    use managym::{
        flow::turn::StepKind,
        state::game_object::{PlayerId, Target},
    };

    let mut s = five_color_setup(&["Instigator Gang", "Clone", "Gray Ogre", "Lightning Bolt"]);
    let gang = s.force_permanent_on_battlefield(0, "Instigator Gang");
    let original = card_of(&s, gang);
    s.advance_to_active_step(1, StepKind::Upkeep);
    settle(&mut s);
    assert_eq!(s.game().state[original].name, "Wildblood Pack");

    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "3U");
    let clone = cast_clone_as(&mut s, gang);
    let copy = permanent_of(&s, clone).unwrap();
    let copy_object = card_of(&s, copy);
    assert_eq!(s.game().state[copy_object].name, "Wildblood Pack");

    // One cast by each player is two spells in total, but satisfies neither face.
    let bolt = crate::support::game::force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    s.set_player_mana_pool(1, "R");
    s.pass_priority();
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::Upkeep);
    settle(&mut s);
    assert_eq!(s.game().state[original].name, "Wildblood Pack");
    assert_eq!(s.game().state[copy_object].name, "Wildblood Pack");

    s.advance_to_active_step(0, StepKind::Main);
    for _ in 0..2 {
        s.set_player_mana_pool(0, "2R");
        cast(&mut s, "Gray Ogre");
        settle(&mut s);
    }
    s.advance_to_active_step(1, StepKind::Upkeep);
    settle(&mut s);
    assert_eq!(s.game().state[original].name, "Instigator Gang");
    assert_eq!(card_of(&s, copy), copy_object);
    assert_eq!(s.game().state[copy_object].name, "Wildblood Pack");
    assert_eq!(
        s.game().state.permanents[copy].as_ref().unwrap().transforms,
        0
    );
}

/// CR 707.2: counters on Essence of the Wild are not copiable, and a creature
/// entering beside two Essences becomes a 6/6 Essence either way.
#[test]
fn essence_of_the_wild_copies_ignore_counters_and_a_second_essence() {
    use crate::support::{game::set_counters, play::play_and_settle};
    use managym::state::permanent::CounterKind;

    let mut s = five_color_setup(&["Essence of the Wild", "Runeclaw Bear", "Gray Ogre"]);
    let origin = s.force_permanent_on_battlefield(0, "Essence of the Wild");
    set_counters(&mut s, origin, CounterKind::MinusOneMinusOne, 1);
    let bear = play_and_settle(&mut s, "Runeclaw Bear");
    let first = permanent_of(&s, bear).unwrap();
    assert_eq!(s.game().characteristics(origin).pt(), (5, 5));
    let view = s.game().characteristics(first);
    assert_eq!(view.name, "Essence of the Wild");
    assert_eq!(view.pt(), (6, 6));

    let ogre = play_and_settle(&mut s, "Gray Ogre");
    let second = permanent_of(&s, ogre).unwrap();
    let view = s.game().characteristics(second);
    assert_eq!(view.name, "Essence of the Wild");
    assert_eq!(view.pt(), (6, 6));
    assert_eq!(
        s.battlefield_permanents_named(0, "Essence of the Wild")
            .len(),
        3
    );
}

#[test]
fn essence_of_the_wild_copies_ignore_modifiers_and_battlefield_state() {
    use crate::support::{
        game::{set_counters, until_end_of_turn},
        inspect::card_of,
        play::{cast, play_and_settle, spend_colorless},
    };
    use managym::state::{
        effect::Modification, game_object::Target, mana::Color, permanent::CounterKind,
    };

    let mut s = five_color_setup(&[
        "Essence of the Wild",
        "Runeclaw Bear",
        "Pacifism",
        "Goldvein Pick",
    ]);
    let origin = s.force_permanent_on_battlefield(0, "Essence of the Wild");
    cast(&mut s, "Pacifism");
    assert!(s.choose_target(Target::Permanent(origin)));
    spend_colorless(&mut s);
    settle(&mut s);
    let pick = s.force_permanent_on_battlefield(0, "Goldvein Pick");
    s.game_mut().state.permanents[pick]
        .as_mut()
        .unwrap()
        .attached_to = Some(managym::state::game_object::AttachmentTarget::Permanent(
        card_of(&s, origin),
    ));
    set_counters(&mut s, origin, CounterKind::MinusOneMinusOne, 1);
    until_end_of_turn(
        &mut s,
        origin,
        Modification::SetColors([Color::Blue].into()),
    );
    s.game_mut().state.permanents[origin]
        .as_mut()
        .unwrap()
        .tapped = true;
    assert!(tapped(&s, origin));
    assert_eq!(
        s.game().characteristics(origin).colors,
        [Color::Blue].into()
    );

    let bear = play_and_settle(&mut s, "Runeclaw Bear");
    let copy = permanent_of(&s, bear).unwrap();
    let view = s.game().characteristics(copy);
    assert_eq!(view.name, "Essence of the Wild");
    assert_eq!(view.pt(), (6, 6));
    assert_eq!(view.colors, [Color::Green].into());
    assert!(!tapped(&s, copy));
    let donor = Some(managym::state::game_object::AttachmentTarget::Permanent(
        card_of(&s, origin),
    ));
    for name in ["Pacifism", "Goldvein Pick"] {
        let [attachment] = s.battlefield_permanents_named(0, name)[..] else {
            panic!("expected attached {name}");
        };
        assert_eq!(
            s.game().state.permanents[attachment]
                .as_ref()
                .unwrap()
                .attached_to,
            donor
        );
    }
}

/// Altar's Reap sacrifices a creature as an additional cost and draws two
/// cards; with no creature to sacrifice it cannot be cast.
#[test]
fn altars_reap_sacrifices_a_creature_to_draw_two() {
    use crate::support::{
        game::move_to_hand,
        inspect::{card_of, zone_of},
        play::{cast, select_card, spend_colorless},
    };
    let mut s = five_color_setup(&["Altar's Reap", "Gray Ogre"]);
    let reap = move_to_hand(&mut s, "Altar's Reap");
    assert!(!can_cast(&s, reap));
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    cast(&mut s, "Altar's Reap");
    select_card(&mut s, ogre_card);
    spend_colorless(&mut s);
    let hand = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Hand, managym::state::game_object::PlayerId(0))
        .len();
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Graveyard));
    let after = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Hand, managym::state::game_object::PlayerId(0))
        .len();
    assert_eq!(after, hand + 2);
}

/// Heartless Summoning makes creature spells cost {2} less and gives your
/// creatures -1/-1, so a 2/1 dies.
#[test]
fn heartless_summoning_discounts_creatures_and_shrinks_them() {
    use crate::support::{game::move_to_hand, inspect::zone_of};
    let mut s = five_color_unfunded_setup(&["Heartless Summoning", "Gray Ogre", "Savannah Lions"]);
    s.set_player_mana_pool(0, "R");
    let ogre = move_to_hand(&mut s, "Gray Ogre");
    assert!(!can_cast(&s, ogre));
    s.force_permanent_on_battlefield(0, "Heartless Summoning");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, ogre));
    cast_card(&mut s, ogre);
    settle(&mut s);
    let ogre = permanent_of(&s, ogre).unwrap();
    assert_eq!(s.game().characteristics(ogre).pt(), (1, 1));
    let lions = move_to_hand(&mut s, "Savannah Lions");
    s.set_player_mana_pool(0, "1");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, lions), "the white pip cannot be reduced");
    s.set_player_mana_pool(0, "W");
    cast_card(&mut s, lions);
    settle(&mut s);
    assert_eq!(zone_of(&s, lions), Some(ZoneType::Graveyard));
}

/// Delver of Secrets flips at upkeep when the revealed top card is an instant
/// or sorcery and stays put for any other card.
#[test]
fn delver_of_secrets_flips_only_on_an_instant_or_sorcery() {
    use crate::support::{
        game::pin_top,
        inspect::{library_top, offered_cards},
        play::{choose, pass_until, select_card},
    };
    use managym::{agent::action::Action, flow::event::GameEvent};
    for (top, reveal, flips) in [
        ("Giant Growth", true, true),
        ("Gray Ogre", true, false),
        ("Giant Growth", false, false),
    ] {
        let mut s = five_color_setup(&["Delver of Secrets", top]);
        let delver = s.force_permanent_on_battlefield(0, "Delver of Secrets");
        let tops = pin_top(&mut s, &[top]);
        s.advance_to_active_step(1, managym::flow::turn::StepKind::Main);
        s.advance_to_active_step(0, managym::flow::turn::StepKind::Upkeep);
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        assert_eq!(offered_cards(&s), tops);
        let definition = s.game().state[tops[0]].definition_id;
        s.drain_events();
        if reveal {
            select_card(&mut s, tops[0]);
        } else {
            choose(&mut s, |action| matches!(action, Action::Decline { .. }));
        }
        settle(&mut s);
        assert_eq!(library_top(&s, 0), tops[0]);
        assert_eq!(
            s.drain_events().iter().any(|event| matches!(
                event, GameEvent::CardRevealed { definition: shown, .. } if *shown == definition
            )),
            reveal,
            "{top}"
        );
        let face = s.game().characteristics(delver);
        if flips {
            assert_eq!(face.name, "Insectile Aberration");
            assert_eq!(face.pt(), (3, 2));
        } else {
            assert_eq!(face.name, "Delver of Secrets");
        }
    }
}

#[test]
fn blasphemous_act_keeps_its_discount_after_mana_payment_sacrifices_a_creature() {
    use crate::support::{
        game::{clear_summoning_sickness, move_to_hand},
        inspect::{card_of, top_spell, zone_of},
        play::{activate, choose_mode, pay_rest, select_card},
    };
    let mut s = five_color_unfunded_setup(&[
        "Blasphemous Act",
        "Bolg's Company",
        "Swab Goblin",
        "Gray Ogre",
    ]);
    let company = s.force_permanent_on_battlefield(0, "Bolg's Company");
    let goblin = s.force_permanent_on_battlefield(0, "Swab Goblin");
    let sacrificed = card_of(&s, goblin);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let act = move_to_hand(&mut s, "Blasphemous Act");
    clear_summoning_sickness(&mut s, company);
    s.set_player_mana_pool(0, "4");

    cast_card(&mut s, act);
    activate(&mut s, company, 0);
    if s.action_space().kind == ActionSpaceKind::LookAndSelect {
        select_card(&mut s, sacrificed);
    }
    if s.action_space().kind == ActionSpaceKind::Modal {
        choose_mode(&mut s, 0);
    }
    if s.game().state.stack_objects.is_empty() {
        pay_rest(&mut s);
    }
    assert_eq!(zone_of(&s, sacrificed), Some(ZoneType::Graveyard));
    assert_eq!(top_spell(&s).spent.total(), 6);
}

#[test]
fn blasphemous_act_never_discounts_the_red_pip() {
    use crate::support::game::move_to_hand;
    let mut s = five_color_unfunded_setup(&["Blasphemous Act"]);
    let act = move_to_hand(&mut s, "Blasphemous Act");
    for _ in 0..9 {
        s.game_mut()
            .create_token(
                "token.goblin_1_1_r",
                managym::state::game_object::PlayerId(1),
            )
            .unwrap();
    }
    for (pool, expected) in [("9", false), ("R", true)] {
        s.set_player_mana_pool(0, pool);
        s.game_mut().scenario_refresh_priority().unwrap();
        assert_eq!(can_cast(&s, act), expected);
    }
}

#[test]
fn essence_of_the_wild_suppresses_entry_text_but_not_external_replacements() {
    use crate::support::{inspect::counters, play::play_and_settle};

    let mut s = five_color_setup(&[
        "Essence of the Wild",
        "Authority of the Consuls",
        "Wall of Omens",
        "Mossborn Hydra",
    ]);
    s.force_permanent_on_battlefield(0, "Essence of the Wild");
    s.force_permanent_on_battlefield(1, "Authority of the Consuls");
    let before = s.zone_size(0, ZoneType::Hand);
    let wall = play_and_settle(&mut s, "Wall of Omens");
    s.assert_zone_size(0, ZoneType::Hand, before);
    let wall = permanent_of(&s, wall).unwrap();
    assert_eq!(s.game().characteristics(wall).name, "Essence of the Wild");
    assert!(tapped(&s, wall));

    let hydra = play_and_settle(&mut s, "Mossborn Hydra");
    let hydra = permanent_of(&s, hydra).unwrap();
    assert_eq!(s.game().characteristics(hydra).name, "Essence of the Wild");
    assert_eq!(counters(&s, hydra), 0);
}

#[test]
fn essence_of_the_wild_passes_along_copiable_ability_exceptions() {
    use crate::support::{
        game::move_from_library,
        play::{cast, choose_mode, play_and_settle, spend_colorless},
    };

    let mut s = five_color_setup(&[
        "Essence of the Wild",
        "Unstable Shapeshifter",
        "Runeclaw Bear",
    ]);
    let shifter = s.force_permanent_on_battlefield(0, "Unstable Shapeshifter");
    move_from_library(&mut s, 1, "Essence of the Wild", ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    settle(&mut s);
    let view = s.game().characteristics(shifter);
    assert_eq!(view.name, "Essence of the Wild");
    assert_eq!(view.triggered_abilities.len(), 1);

    let mut compete = s.clone();
    compete.force_permanent_on_battlefield(0, "Essence of the Wild");
    let bear = cast(&mut compete, "Runeclaw Bear");
    spend_colorless(&mut compete);
    resolve_top(&mut compete);
    assert_eq!(compete.action_space().kind, ActionSpaceKind::Modal);
    assert_eq!(compete.action_space().actions.len(), 2);
    let mut last_ability_counts = [0, 1].map(|first| {
        let mut branch = compete.clone();
        choose_mode(&mut branch, first);
        let copy = permanent_of(&branch, bear).unwrap();
        let view = branch.game().characteristics(copy);
        assert_eq!(view.name, "Essence of the Wild");
        view.triggered_abilities.len()
    });
    last_ability_counts.sort_unstable();
    assert_eq!(last_ability_counts, [0, 1]);

    let bear = play_and_settle(&mut s, "Runeclaw Bear");
    let copy = permanent_of(&s, bear).unwrap();
    let view = s.game().characteristics(copy);
    assert_eq!(view.name, "Essence of the Wild");
    assert_eq!(view.triggered_abilities.len(), 1);
}

#[test]
fn olivia_makes_a_lethally_damaged_creature_a_vampire_before_it_dies() {
    use crate::support::play::{activate, pay_rest};
    let mut s =
        five_color_unfunded_setup(&["Olivia Voldaren", "Kalastria Highborn", "Savannah Lions"]);
    let olivia = s.force_permanent_on_battlefield(0, "Olivia Voldaren");
    s.force_permanent_on_battlefield(0, "Kalastria Highborn");
    let lion = s.force_permanent_on_battlefield(0, "Savannah Lions");
    let card = crate::support::inspect::card_of(&s, lion);
    s.set_player_mana_pool(0, "1R");
    activate(&mut s, olivia, 0);
    assert!(s.choose_target(Target::Permanent(lion)));
    pay_rest(&mut s);
    resolve_top(&mut s);
    assert_eq!(
        crate::support::inspect::zone_of(&s, card),
        Some(ZoneType::Graveyard)
    );
    // Kalastria only triggers on a dying Vampire you control.
    assert!(s.choose_target(Target::Player(managym::state::game_object::PlayerId(1))));
    assert_eq!(s.game().state.stack_objects.len(), 1);
}

#[test]
fn olivia_cannot_steal_a_vampire_if_control_of_her_is_lost_before_resolution() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::permanent,
        play::{activate, pay_rest},
    };
    use managym::state::game_object::PlayerId;

    let mut s = five_color_unfunded_setup(&[
        "Olivia Voldaren",
        "Vampire Spawn",
        "Act of Treason",
        "High Fae Trickster",
    ]);
    let olivia = s.force_permanent_on_battlefield(0, "Olivia Voldaren");
    let vampire = s.force_permanent_on_battlefield(1, "Vampire Spawn");
    s.force_permanent_on_battlefield(1, "High Fae Trickster");
    let theft = force_new_card_in_hand(&mut s, 1, "Act of Treason");
    s.set_player_mana_pool(0, "3BB");
    activate(&mut s, olivia, 1);
    assert!(s.choose_target(Target::Permanent(vampire)));
    pay_rest(&mut s);

    let mut control = s.clone();
    resolve_top(&mut control);
    assert_eq!(permanent(&control, vampire).controller, PlayerId(0));

    s.pass_priority();
    s.set_player_mana_pool(1, "2R");
    cast_card(&mut s, theft);
    assert!(s.choose_target(Target::Permanent(olivia)));
    pay_rest(&mut s);
    settle(&mut s);
    assert_eq!(permanent(&s, olivia).controller, PlayerId(1));
    assert_eq!(permanent(&s, vampire).controller, PlayerId(1));
}

/// Laboratory Maniac turns a draw from an empty library into a win.
#[test]
fn laboratory_maniac_wins_instead_of_losing_on_an_empty_library_draw() {
    use crate::support::game::{five_color_setup, shorten_library};
    let mut s = five_color_setup(&["Laboratory Maniac"]);
    s.force_permanent_on_battlefield(0, "Laboratory Maniac");
    shorten_library(&mut s, 0, 0);
    s.game_mut()
        .draw_cards(managym::state::game_object::PlayerId(0), 1);
    crate::support::play::settle(&mut s);
    s.assert_winner(0);
}

/// 2021-03-19: when Angel's Grace stops the Maniac's controller from winning,
/// the empty-library draw neither wins nor loses.
#[test]
fn laboratory_maniac_neither_wins_nor_loses_when_the_opponent_cast_angels_grace() {
    use crate::support::game::{five_color_setup, shorten_library};
    let mut s = five_color_setup(&["Laboratory Maniac", "Angel's Grace"]);
    s.force_permanent_on_battlefield(1, "Laboratory Maniac");
    crate::support::play::cast(&mut s, "Angel's Grace");
    settle(&mut s);
    shorten_library(&mut s, 1, 0);
    s.game_mut()
        .draw_cards(managym::state::game_object::PlayerId(1), 1);
    settle(&mut s);
    assert!(!s.game().is_game_over());
    assert_eq!(s.game().winner_index(), None);
}
