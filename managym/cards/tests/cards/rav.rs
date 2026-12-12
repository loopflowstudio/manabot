//! Doubling Season replaces creation and effect-caused counter placement;
//! Guardian of Vitu-Ghazi convokes with a creature of two owed colors.
use crate::support::game::move_card;
use crate::support::{
    game::{
        enters_battlefield_with_triggers, five_color_setup, five_color_unfunded_setup,
        force_new_card_in_hand, Scenario,
    },
    inspect::{card_of, offer_labels, tapped, top_spell},
    play::{activate, cast_card, choose, choose_mode, pass_until, pay_rest, resolve_everything},
};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    state::{
        game_object::{ObjectId, PlayerId},
        mana::Color,
        payment::{How, Toward},
        permanent::CounterKind,
        player::ManaPayment,
        zone::ZoneType,
    },
};

#[test]
fn doubling_season_doubles_entry_lore_and_tokens_but_not_precombat_lore() {
    let mut s = five_color_setup(&["Doubling Season", "Leaves from the Vine", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Doubling Season");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let saga = enters_battlefield_with_triggers(&mut s, 0, "Leaves from the Vine");
    assert_eq!(
        s.game().state.permanents[saga]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::Lore),
        2
    );
    s.game_mut().scenario_refresh_priority().unwrap();
    resolve_everything(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Food Token").len(), 2);
    // Use a second Saga with enough chapters remaining after its doubled entry.
    // Removing Doubling Season while placing then returning it isolates the
    // actual next precombat turn action from entry replacement.
    let season = s.battlefield_permanents_named(0, "Doubling Season")[0];
    let season_card = s.game().state.permanents[season].as_ref().unwrap().object;
    let season_card = move_card(&mut s, season_card, ZoneType::Hand);
    let second = enters_battlefield_with_triggers(&mut s, 0, "Leaves from the Vine");
    s.game_mut().scenario_refresh_priority().unwrap();
    resolve_everything(&mut s);
    move_card(&mut s, season_card, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    let turn = s.game().state.turn.turn_number;
    s.advance_until(
        |s| s.game().state.turn.turn_number > turn && s.game().active_player() == PlayerId(0),
        "next own turn".into(),
    );
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    assert_eq!(
        s.game().state.permanents[second]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::Lore),
        2
    );
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
}

#[test]
fn doubling_season_doubles_upkeep_counters_and_tokens_from_spending_them() {
    use crate::support::{
        game::combat_priority_setup,
        inspect::counters_of,
        play::{offers_ability, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{
            ability::{
                Ability, Actor, Effect, ObjectSelector, PaymentCost, TriggerCondition, TurnStep,
            },
            card::ActivatedAbilityDefinition,
        },
    };

    let mut s = combat_priority_setup(&["Doubling Season", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Doubling Season");
    let creature = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let object = card_of(&s, creature);
    // Pallid Mycoderm's spore counters have no inherent rules meaning.
    let kind = CounterKind::Incubation;
    s.game_mut().state[object]
        .abilities
        .push(Ability::Triggered {
            condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
            intervening_if: None,
            program: vec![Effect::put_counters(ObjectSelector::This, kind, 1)].into(),
        });
    s.game_mut().state[object]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            costs: vec![PaymentCost::remove_counters(kind, 3)],
            effects: vec![Effect::create_tokens("token.saproling", 1)],
            ..Default::default()
        });

    let next_main = |s: &mut Scenario| {
        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::Main);
    };
    next_main(&mut s);
    assert_eq!(counters_of(&s, creature, kind), 2);
    assert!(!offers_ability(&mut s, creature, 0));
    next_main(&mut s);
    assert_eq!(counters_of(&s, creature, kind), 4);
    activate(&mut s, creature, 0);
    assert_eq!(counters_of(&s, creature, kind), 1);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Saproling Token").len(),
        2
    );
    s.assert_life(0, 20);
    s.assert_life(1, 20);
}

#[test]
fn doubling_season_preserves_all_ten_kicked_copy_enters_triggers() {
    use crate::support::{
        game::response_priority_setup,
        play::{cast, settle},
    };
    use managym::state::game_object::Target;

    let mut s = response_priority_setup(&[
        "Doubling Season",
        "Rite of Replication",
        "Cloudblazer",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Doubling Season");
    let original = s.force_permanent_on_battlefield(1, "Cloudblazer");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let hand = s.zone_size(0, ZoneType::Hand);
    cast(&mut s, "Rite of Replication");
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert!(s.choose_target(Target::Permanent(original)));
    settle(&mut s);

    assert_eq!(s.battlefield_permanents_named(0, "Cloudblazer").len(), 10);
    assert_eq!(s.battlefield_permanents_named(1, "Cloudblazer"), [original]);
    s.assert_life(0, 40);
    s.assert_life(1, 20);
    s.assert_zone_size(0, ZoneType::Hand, hand + 20);
}

#[test]
fn doubling_season_leaves_existing_loyalty_alone() {
    use crate::support::{
        game::response_priority_setup,
        inspect::{counters_of, permanent_of},
        play::{cast, settle},
    };

    let mut s = response_priority_setup(&["Doubling Season", "Chandra, Torch of Defiance"]);
    let spell = cast(&mut s, "Chandra, Torch of Defiance");
    settle(&mut s);
    let walker = permanent_of(&s, spell).unwrap();
    assert_eq!(counters_of(&s, walker, CounterKind::Loyalty), 4);
    cast(&mut s, "Doubling Season");
    settle(&mut s);
    assert_eq!(counters_of(&s, walker, CounterKind::Loyalty), 4);
    s.assert_life(0, 20);
    s.assert_life(1, 20);
}

#[test]
fn additive_counter_replacement_applies_to_entry_and_loyalty_costs() {
    use crate::support::play::settle;

    let (mut s, card) = cast_chandra_with_additive_counter_replacement(false);
    settle(&mut s);
    check_chandra_loyalty_cost(&mut s, card, 5, 2);
}

#[test]
fn doubling_season_rechecks_loyalty_cost_after_an_additive_replacement() {
    use crate::support::inspect::mode_labels;
    use crate::support::play::{resolve_top, settle};

    let (mut s, card) = cast_chandra_with_additive_counter_replacement(true);
    resolve_top(&mut s);
    let labels = mode_labels(&s);
    assert_eq!(labels.len(), 2);
    for (first, entry_loyalty) in [("Doubling Season", 9), ("Gray Ogre", 10)] {
        let mut branch = s.clone();
        let index = labels
            .iter()
            .position(|label| label.contains(first))
            .unwrap();
        branch.step_action(index);
        settle(&mut branch);
        check_chandra_loyalty_cost(&mut branch, card, entry_loyalty, 4);
    }
}

fn cast_chandra_with_additive_counter_replacement(season: bool) -> (Scenario, ObjectId) {
    use crate::support::{game::response_priority_setup, play::cast};
    use managym::state::{card::ReplacementEffect, predicate::CardPredicate};

    let mut s =
        response_priority_setup(&["Doubling Season", "Gray Ogre", "Chandra, Torch of Defiance"]);
    if season {
        s.force_permanent_on_battlefield(0, "Doubling Season");
    }
    let source = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = card_of(&s, source);
    // Pir's replacement applies to all placements, including activation costs.
    s.game_mut().state[card]
        .replacement_effects
        .push(ReplacementEffect::ModifyCounters {
            controlled_by: managym::state::ability::Actor::You,
            effects_only: false,
            kind: None,
            predicate: CardPredicate::default(),
            multiplier: 1,
            additional: 1,
            who: managym::state::ability::Actor::AnyPlayer,
        });
    let spell = cast(&mut s, "Chandra, Torch of Defiance");
    (s, spell)
}

fn check_chandra_loyalty_cost(s: &mut Scenario, card: ObjectId, starting: i32, added: i32) {
    use crate::support::{
        inspect::{counters_of, permanent_of},
        play::settle,
    };

    let walker = permanent_of(s, card).unwrap();
    assert_eq!(counters_of(s, walker, CounterKind::Loyalty), starting);
    activate(s, walker, 1);
    assert_eq!(
        counters_of(s, walker, CounterKind::Loyalty),
        starting + added
    );
    settle(s);
    s.assert_life(0, 20);
    s.assert_life(1, 20);
}

#[test]
fn guardian_of_vitu_ghazi_can_activate_airship_engine_room_before_convoking() {
    for payment in [ManaPayment::Manual, ManaPayment::Auto] {
        let mut s = five_color_unfunded_setup(&["Guardian of Vitu-Ghazi", "Airship Engine Room"]);
        s.allow_priority_floats();
        s.game_mut().mana_payment[0] = payment;
        s.game_mut().skip_trivial = false;
        let convoker = s.force_permanent_on_battlefield(0, "Guardian of Vitu-Ghazi");
        let room = s.force_permanent_on_battlefield(0, "Airship Engine Room");
        for _ in 0..5 {
            s.force_permanent_on_battlefield(0, "Mountain");
        }
        s.force_permanent_on_battlefield(0, "Forest");
        let guardian = force_new_card_in_hand(&mut s, 0, "Guardian of Vitu-Ghazi");

        cast_card(&mut s, guardian);
        activate(&mut s, room, 1);
        if payment == ManaPayment::Manual {
            choose_mode(&mut s, 0); // The Room pays one generic pip with blue.
        }
        choose(
            &mut s,
            |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == convoker),
        );
        pay_rest(&mut s);
        let spent = &top_spell(&s).spent;
        assert_eq!(spent.total(), 7);
        assert_eq!(spent.amounts()[Color::Blue as usize], 1);
        assert_eq!(spent.amounts()[Color::Green as usize], 1);
        assert_eq!(
            spent
                .contributed(How::Tapped, Toward::Convoke)
                .collect::<Vec<_>>(),
            [card_of(&s, convoker)]
        );
    }
}

/// A green-white creature convoking for {6}{G}{W} pays either colored pip
/// or {1}:
/// the player chooses which when mana can pay the other, and is not asked
/// when only one choice leaves the cost payable. The automatic payer pays
/// mana with mana: with lands for the whole cost it asks nothing, and short
/// of mana the convoker and its color are the player's picks.
#[test]
fn guardian_of_vitu_ghazi_convoker_chooses_which_owed_color_it_pays() {
    for (mountains, plains, auto) in [
        (6, true, false),
        (6, false, false),
        (6, true, true),
        (6, false, true),
        (5, true, true),
    ] {
        let mut s = five_color_unfunded_setup(&["Guardian of Vitu-Ghazi"]);
        let convoker = s.force_permanent_on_battlefield(0, "Guardian of Vitu-Ghazi");
        for _ in 0..mountains {
            s.force_permanent_on_battlefield(0, "Mountain");
        }
        s.force_permanent_on_battlefield(0, "Forest");
        if plains {
            s.force_permanent_on_battlefield(0, "Plains");
        }
        let guardian = force_new_card_in_hand(&mut s, 0, "Guardian of Vitu-Ghazi");
        if auto {
            s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
        }
        if auto && mountains == 6 && plains {
            // Eight lands pay it all.
            cast_card(&mut s, guardian);
            let spell = top_spell(&s);
            assert_eq!(spell.spent.total(), 8);
            assert!(spell.spent.contributions().is_empty());
            assert!(!tapped(&s, convoker));
            continue;
        }
        cast_card(&mut s, guardian);
        pass_until(&mut s, ActionSpaceKind::PayOrNot);
        choose(
            &mut s,
            |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == convoker),
        );
        assert!(tapped(&s, convoker));
        let paid = if plains {
            assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
            let labels = offer_labels(&s);
            assert_eq!(
                labels,
                [
                    "Guardian of Vitu-Ghazi pays {W} (convoke)",
                    "Guardian of Vitu-Ghazi pays {G} (convoke)",
                    "Guardian of Vitu-Ghazi pays {1} (convoke)"
                ]
            );
            // {G} by convoke is mode 4.
            choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 4, .. }));
            if !auto {
                pay_rest(&mut s);
            }
            Color::Green
        } else {
            // The Forest is the only green source for the other pip, so
            // the Guardian pays {W} and the seven lands pay the rest.
            assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
            Color::White
        };
        let spell = top_spell(&s);
        assert_eq!(spell.spent.total(), 7);
        if mountains == 6 {
            // A spare land: none of the convoked color is spent.
            assert_eq!(spell.spent.amounts()[paid as usize], 0, "plains {plains}");
        }
        assert_eq!(
            spell
                .spent
                .contributed(How::Tapped, Toward::Convoke)
                .collect::<Vec<_>>(),
            [card_of(&s, convoker)]
        );
    }
}

#[test]
fn cr_613_6_svogthos_keeps_the_additive_modifier_over_live_base_power() {
    use crate::support::{
        game::{deck, move_card, until_end_of_turn, Scenario},
        play::{activate, settle, spend_colorless},
    };
    use managym::{
        flow::turn::StepKind,
        state::{effect::Modification, zone::ZoneType},
    };

    let mut s = Scenario::new(
        deck(&[
            ("Forest", 25),
            ("Swamp", 25),
            ("Gray Ogre", 11),
            ("Svogthos, the Restless Tomb", 1),
        ]),
        deck(&[("Forest", 40)]),
        613_064,
    );
    s.advance_to_active_step(0, StepKind::Main);
    let tomb = s.force_permanent_on_battlefield(0, "Svogthos, the Restless Tomb");
    let creatures: Vec<_> = s
        .game()
        .state
        .latest_objects()
        .filter_map(|(id, object)| (object.name == "Gray Ogre").then_some(id))
        .collect();
    for &card in &creatures[..10] {
        move_card(&mut s, card, ZoneType::Graveyard);
    }
    let animate = |s: &mut Scenario| {
        until_end_of_turn(s, tomb, Modification::BecomeCreature);
        until_end_of_turn(
            s,
            tomb,
            Modification::SetBasePt {
                power: Some(3),
                toughness: Some(3),
            },
        );
    };
    animate(&mut s);
    until_end_of_turn(&mut s, tomb, Modification::pump(1, 1));
    assert_eq!(s.game().characteristics(tomb).pt(), (4, 4));
    s.set_player_mana_pool(0, "3BG");
    activate(&mut s, tomb, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    let land = s.game().characteristics(tomb);
    assert!(land.types.is_land() && land.types.is_creature());
    assert!(land.colors.contains(&Color::Black) && land.colors.contains(&Color::Green));
    assert_eq!(land.pt(), (11, 11));
    move_card(&mut s, creatures[10], ZoneType::Graveyard);
    assert_eq!(s.game().characteristics(tomb).pt(), (12, 12));
    move_card(&mut s, creatures[0], ZoneType::Hand);
    assert_eq!(s.game().characteristics(tomb).pt(), (11, 11));
    animate(&mut s);
    assert_eq!(s.game().characteristics(tomb).pt(), (4, 4));
}

#[test]
fn cr_702_51b_siege_wurm_convokes_after_heartless_summoning() {
    let mut s = five_color_unfunded_setup(&[
        "Heartless Summoning",
        "Siege Wurm",
        "Runeclaw Bear",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Heartless Summoning");
    let convokers = ["Runeclaw Bear", "Runeclaw Bear", "Gray Ogre"]
        .map(|name| s.force_permanent_on_battlefield(0, name));
    for _ in 0..2 {
        s.force_permanent_on_battlefield(0, "Mountain");
    }
    let wurm = force_new_card_in_hand(&mut s, 0, "Siege Wurm");
    cast_card(&mut s, wurm);
    for id in convokers {
        choose(
            &mut s,
            |action| matches!(action, Action::WaterbendTap { permanent, .. } if *permanent == id),
        );
        // If a green creature could pay a generic pip, choose its green pip.
        if offer_labels(&s)
            .iter()
            .any(|label| label.ends_with("pays {G} (convoke)"))
        {
            let index = offer_labels(&s)
                .iter()
                .position(|label| label.ends_with("pays {G} (convoke)"))
                .unwrap();
            s.step_action(index);
        }
    }
    pay_rest(&mut s);
    let spent = &top_spell(&s).spent;
    assert_eq!(spent.total(), 2);
    assert_eq!(
        spent
            .contributed(How::Tapped, Toward::Convoke)
            .collect::<Vec<_>>(),
        convokers.map(|id| card_of(&s, id))
    );
    resolve_everything(&mut s);
    let wurm = s.battlefield_permanents_named(0, "Siege Wurm")[0];
    assert_eq!(s.game().characteristics(wurm).pt(), (4, 4));
}

#[test]
fn last_gasp_is_a_fra_reprint_and_reduces_both_power_and_toughness() {
    use crate::support::{
        game::five_color_setup,
        inspect::pt_modifications,
        play::{cast, settle},
    };
    use managym::state::game_object::Target;

    assert!(managym_cards::cards_printed_in("fra")
        .unwrap()
        .contains("rav.last_gasp"));
    let mut s = five_color_setup(&["Last Gasp", "Undulating Witness", "Gray Ogre"]);
    let witness = s.force_permanent_on_battlefield(1, "Undulating Witness");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Last Gasp");
    assert!(s.choose_target(Target::Permanent(witness)));
    settle(&mut s);
    assert_eq!(pt_modifications(&s, witness), (-3, -3));
    cast(&mut s, "Last Gasp");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_none());
}

/// Dark Confidant reveals the top card at upkeep, puts it into hand without
/// counting as a draw, loses life equal to its mana value (with X=0 for {X}
/// spells), and does nothing on an empty library.
#[test]
fn dark_confidant_upkeep_reveal_hand_life_loss_x_zero_and_empty_library() {
    use crate::support::{
        game::{five_color_setup, pin_top},
        inspect::{hand, zone_of},
        play::resolve_everything,
    };
    use managym::{
        flow::turn::StepKind,
        state::{
            ability::{Ability, Actor, Effect, TriggerCondition},
            game_object::PlayerId,
        },
    };

    // 1) Normal card (Hill Giant, MV 4): moves to hand without firing draw triggers, loses 4 life.
    let mut s = five_color_setup(&["Dark Confidant", "Hill Giant", "Choco-Comet", "Forest"]);
    let bob = s.force_permanent_on_battlefield(0, "Dark Confidant");
    // Attach a "Whenever you draw a card, gain 10 life" trigger to confirm this is NOT a draw.
    let bob_obj = card_of(&s, bob);
    s.game_mut().state[bob_obj]
        .abilities
        .push(Ability::Triggered {
            condition: TriggerCondition::Draws {
                who: Actor::You,
                nth: None,
            },
            intervening_if: None,
            program: vec![Effect::gain_life(10)].into(),
        });

    s.advance_to_active_step(1, StepKind::Main);
    let top_giant = pin_top(&mut s, &["Hill Giant"])[0];
    let life_before = s.life(0);
    s.advance_to_active_step(0, StepKind::Upkeep);
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, top_giant), Some(ZoneType::Hand));
    assert_eq!(
        s.life(0),
        life_before - 4,
        "lost 4 life for Hill Giant and draw trigger did NOT fire"
    );

    // 2) Rulings ee8b9edf995b / 15c4f089f0cb: {X} in mana cost counts as 0 (Choco-Comet {X}{R}{R} -> MV 2).
    s.advance_to_active_step(1, StepKind::Main);
    let top_comet = pin_top(&mut s, &["Choco-Comet"])[0];
    let life_before = s.life(0);
    s.advance_to_active_step(0, StepKind::Upkeep);
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, top_comet), Some(ZoneType::Hand));
    assert_eq!(
        s.life(0),
        life_before - 2,
        "Choco-Comet {{X}}{{R}}{{R}} has MV 2 (X=0)"
    );

    // 3) Land has MV 0 -> 0 life lost.
    s.advance_to_active_step(1, StepKind::Main);
    let top_land = pin_top(&mut s, &["Forest"])[0];
    let life_before = s.life(0);
    s.advance_to_active_step(0, StepKind::Upkeep);
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, top_land), Some(ZoneType::Hand));
    assert_eq!(s.life(0), life_before, "land costs 0 life");

    // 4) Empty library: trigger resolves safely, 0 life lost, game does not end.
    s.advance_to_active_step(1, StepKind::Main);
    let library = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Library, PlayerId(0))
        .to_vec();
    for object in library {
        s.game_mut().move_object(object, ZoneType::Exile);
    }
    let life_before = s.life(0);
    let hand_before = hand(&s, 0).len();
    s.advance_to_active_step(0, StepKind::Upkeep);
    resolve_everything(&mut s);
    assert!(
        !s.game().is_game_over(),
        "empty library does not lose game at upkeep"
    );
    assert_eq!(s.life(0), life_before);
    assert_eq!(hand(&s, 0).len(), hand_before);
}

#[test]
fn doubling_season_multiplies_counters_and_tapped_attacking_tokens() {
    use crate::support::{
        game::five_color_setup,
        inspect::{counters_of, permanent, permanent_of, tapped},
        play::{attack_with, cast, settle, spend_colorless},
    };

    for n in 1..=3 {
        let mut s = five_color_setup(&[
            "Doubling Season",
            "Fire Navy Trebuchet",
            "Gray Ogre",
            "Chandra, Torch of Defiance",
        ]);
        for _ in 0..n {
            s.force_permanent_on_battlefield(0, "Doubling Season");
        }
        s.force_permanent_on_battlefield(0, "Fire Navy Trebuchet");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let chandra = cast(&mut s, "Chandra, Torch of Defiance");
        spend_colorless(&mut s);
        settle(&mut s);
        let chandra = permanent_of(&s, chandra).unwrap();
        assert_eq!(counters_of(&s, chandra, CounterKind::Loyalty), 4 << n);
        crate::support::game::clear_summoning_sickness(&mut s, ogre);
        s.advance_to_active_step(0, managym::flow::turn::StepKind::DeclareAttackers);
        attack_with(&mut s, ogre);
        settle(&mut s);
        let boulders = s.battlefield_permanents_named(0, "Ballistic Boulder");
        assert_eq!(boulders.len(), 1 << n);
        assert!(boulders
            .iter()
            .all(|id| tapped(&s, *id) && permanent(&s, *id).attacking));
    }
}

/// Farseek finds only Plains, Island, Swamp or Mountain cards, and the land
/// enters tapped.
#[test]
fn farseek_fetches_a_tapped_non_green_basic_and_ignores_forests() {
    use crate::support::{
        game::five_color_setup,
        inspect::{offered_cards_with_aliases, permanent_named, tapped},
        play::{cast_owned, select_card, settle},
    };
    let mut s = five_color_setup(&["Farseek", "Forest", "Mountain"]);
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_owned(&mut s, "Farseek");
    for _ in 0..30 {
        if s.action_space()
            .actions
            .iter()
            .any(|a| matches!(a, managym::agent::action::Action::SelectCard { .. }))
        {
            break;
        }
        let index = s
            .action_space()
            .actions
            .iter()
            .position(|a| matches!(a, managym::agent::action::Action::PassPriority { .. }))
            .unwrap_or(0);
        s.step_action(index);
    }
    let offered = offered_cards_with_aliases(&s);
    let names: Vec<_> = offered
        .iter()
        .map(|&card| s.game().state[card].name.clone())
        .collect();
    assert!(names.iter().all(|name| name != "Forest"), "{names:?}");
    assert!(!names.is_empty());
    let pick = *offered
        .iter()
        .find(|&&card| s.game().state[card].name == "Mountain")
        .unwrap();
    select_card(&mut s, pick);
    settle(&mut s);
    let mountain = permanent_named(&s, "Mountain");
    assert!(tapped(&s, mountain));
}

/// A nonbasic land with a listed basic land type is a legal Farseek find.
#[test]
fn farseek_offers_a_nonbasic_land_with_a_listed_land_type() {
    use crate::support::{
        game::five_color_setup,
        inspect::{library_card, offered_cards_with_aliases},
        play::cast_owned,
    };
    let mut s = five_color_setup(&["Farseek", "Theorist's Sanctum"]);
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_owned(&mut s, "Farseek");
    for _ in 0..30 {
        if s.action_space()
            .actions
            .iter()
            .any(|a| matches!(a, managym::agent::action::Action::SelectCard { .. }))
        {
            break;
        }
        let index = s
            .action_space()
            .actions
            .iter()
            .position(|a| matches!(a, managym::agent::action::Action::PassPriority { .. }))
            .unwrap_or(0);
        s.step_action(index);
    }
    let sanctum = library_card(&s, 0, "Theorist's Sanctum");
    assert!(offered_cards_with_aliases(&s).contains(&sanctum));
}

#[test]
fn overgrown_tomb_pays_life_or_enters_tapped() {
    crate::support::play::shockland_pays_life_or_enters_tapped(
        "Overgrown Tomb",
        ["Swamp", "Forest"],
        "BG",
    );
}

#[test]
fn overgrown_tomb_put_onto_the_battlefield_tapped_stays_tapped() {
    crate::support::play::shockland_put_tapped_stays_tapped_when_paid("Overgrown Tomb");
}

#[test]
fn temple_garden_pays_life_or_enters_tapped() {
    crate::support::play::shockland_pays_life_or_enters_tapped(
        "Temple Garden",
        ["Forest", "Plains"],
        "GW",
    );
}

#[test]
fn temple_garden_put_onto_the_battlefield_tapped_stays_tapped() {
    crate::support::play::shockland_put_tapped_stays_tapped_when_paid("Temple Garden");
}

#[test]
fn sacred_foundry_pays_life_or_enters_tapped() {
    crate::support::play::shockland_pays_life_or_enters_tapped(
        "Sacred Foundry",
        ["Mountain", "Plains"],
        "RW",
    );
}

#[test]
fn sacred_foundry_put_onto_the_battlefield_tapped_stays_tapped() {
    crate::support::play::shockland_put_tapped_stays_tapped_when_paid("Sacred Foundry");
}

#[test]
fn watery_grave_pays_life_or_enters_tapped() {
    crate::support::play::shockland_pays_life_or_enters_tapped(
        "Watery Grave",
        ["Island", "Swamp"],
        "UB",
    );
}

#[test]
fn watery_grave_put_onto_the_battlefield_tapped_stays_tapped() {
    crate::support::play::shockland_put_tapped_stays_tapped_when_paid("Watery Grave");
}

/// Concerted Effort shares each listed keyword, and every protection and
/// landwalk quality individually, among the creatures its controller has at
/// resolution (CR 611.2c, 702.1c; rulings 2 and 3): the abilities are not
/// revoked when the source leaves and are not given to later arrivals.
#[test]
fn concerted_effort_shares_listed_abilities_individually_at_both_upkeeps() {
    use crate::support::{
        game::five_color_setup,
        inspect::{card_of, keywords},
        play::resolve_everything,
    };
    use managym::state::card::SourceQuality;
    use managym::{
        flow::turn::StepKind,
        state::{
            card::{Keyword, StaticAbility},
            predicate::CardPredicate,
        },
    };

    let mut s = five_color_setup(&[
        "Concerted Effort",
        "Serra Angel",
        "Gray Ogre",
        "Dauthi Voidwalker",
        "Bear Cub",
    ]);
    let effort = s.force_permanent_on_battlefield(0, "Concerted Effort");
    let a = s.force_permanent_on_battlefield(0, "Serra Angel");
    let b = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let c = s.force_permanent_on_battlefield(0, "Dauthi Voidwalker");
    let theirs = s.force_permanent_on_battlefield(1, "Bear Cub");
    let grant = |s: &mut Scenario, id, statics: Vec<StaticAbility>| {
        let object = card_of(s, id);
        s.game_mut().state[object].statics.extend(statics);
    };
    grant(
        &mut s,
        a,
        vec![StaticAbility::Protection(SourceQuality::Color(Color::Red))],
    );
    grant(
        &mut s,
        b,
        vec![
            StaticAbility::Landwalk(CardPredicate::subtype("Island")),
            StaticAbility::Protection(SourceQuality::Color(Color::Green)),
        ],
    );

    s.advance_to_active_step(1, StepKind::Upkeep);
    resolve_everything(&mut s);
    let view = |s: &Scenario, id| s.game().characteristics(id);
    for id in [a, b, c] {
        let view = view(&s, id);
        assert!(view.keywords.has(Keyword::Flying) && view.keywords.has(Keyword::Vigilance));
        assert!(view
            .static_abilities
            .contains(&StaticAbility::Protection(SourceQuality::Color(Color::Red))));
        assert!(view
            .static_abilities
            .contains(&StaticAbility::Protection(SourceQuality::Color(
                Color::Green
            ))));
        assert!(view
            .static_abilities
            .contains(&StaticAbility::Landwalk(CardPredicate::subtype("Island"))));
    }
    assert!(keywords(&s, c).has(Keyword::Shadow), "its own shadow stays");
    assert!(
        !keywords(&s, a).has(Keyword::Shadow),
        "shadow is not on the list"
    );
    assert!(
        !keywords(&s, theirs).has(Keyword::Flying),
        "only its controller's creatures"
    );

    // Ruling 2: the grants outlast the enchantment; CR 611.2c: later
    // arrivals do not receive them.
    let effort_card = card_of(&s, effort);
    move_card(&mut s, effort_card, ZoneType::Graveyard);
    let late = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(keywords(&s, a).has(Keyword::Flying));
    assert!(!keywords(&s, late).has(Keyword::Flying));
}

/// Concerted Effort's shared abilities, including fear, last "until end of
/// turn" (CR 514.2): they are gone once cleanup ends the turn.
#[test]
fn concerted_effort_shared_fear_expires_at_cleanup() {
    use crate::support::{
        game::five_color_setup,
        inspect::{card_of, keywords},
        play::resolve_everything,
    };
    use managym::{
        flow::turn::StepKind,
        state::card::{Keyword, Keywords},
    };

    let mut s = five_color_setup(&["Concerted Effort", "Gray Ogre", "Bear Cub"]);
    s.force_permanent_on_battlefield(0, "Concerted Effort");
    let fearful = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let plain = s.force_permanent_on_battlefield(0, "Bear Cub");
    let object = card_of(&s, fearful);
    s.game_mut().state[object].keywords = Keywords::of(&[Keyword::Fear]);

    s.advance_to_active_step(1, StepKind::Upkeep);
    resolve_everything(&mut s);
    assert!(keywords(&s, plain).has(Keyword::Fear), "fear is shared");

    s.advance_to_active_step(0, StepKind::Upkeep);
    assert!(
        !keywords(&s, plain).has(Keyword::Fear),
        "expired at cleanup"
    );
    assert!(
        keywords(&s, fearful).has(Keyword::Fear),
        "printed fear stays"
    );
}

/// Privileged Position: other permanents you control have hexproof; the
/// enchantment itself does not.
#[test]
fn privileged_position_grants_hexproof_to_other_permanents_only() {
    use crate::support::{game::five_color_setup, inspect::keywords};
    use managym::state::card::Keyword;

    let mut s = five_color_setup(&["Privileged Position", "Gray Ogre"]);
    let position = s.force_permanent_on_battlefield(0, "Privileged Position");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    assert!(keywords(&s, ogre).has(Keyword::Hexproof));
    assert!(!keywords(&s, position).has(Keyword::Hexproof));
    assert!(!keywords(&s, theirs).has(Keyword::Hexproof));
}
