//! Core Set 2021 card behavior.
use crate::support::game::{five_color_setup, move_card};
use crate::support::inspect::{card_of, offered_targets, permanent, permanent_of, zone_of};
use crate::support::play::{activate, cast, settle};
use managym::flow::turn::StepKind;
use managym::state::ability::{InlineTrigger, TriggerCarrier};
use managym::state::game_object::{PermanentId, PlayerId, Target};
use managym::state::player::ManaPayment;
use managym::state::zone::ZoneType;

#[test]
fn heartfire_immolator_deals_its_power_at_sacrifice_after_returning() {
    for expected in [2, 3] {
        let mut s = five_color_setup(&["Heartfire Immolator", "Craw Wurm", "Lightning Bolt"]);
        let source = s.force_permanent_on_battlefield(0, "Heartfire Immolator");
        let card = card_of(&s, source);
        let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
        if expected == 3 {
            cast(&mut s, "Lightning Bolt");
            assert!(s.choose_target(Target::Player(managym::state::game_object::PlayerId(1))));
            settle(&mut s);
        }
        assert_eq!(s.game().characteristics(source).power, expected);
        activate(&mut s, source, 0);
        assert!(crate::support::inspect::offered_targets(&s).contains(&Target::Permanent(source)));
        assert!(s.choose_target(Target::Permanent(wurm)));
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
        move_card(&mut s, card, ZoneType::Battlefield);
        let obs = managym::agent::observation::Observation::for_player(
            s.game(),
            managym::state::game_object::PlayerId(1),
        );
        let [ability] = obs.stack_objects.as_slice() else {
            panic!("expected pending Immolator activation")
        };
        assert_eq!(ability.source_power, Some(expected));
        assert!(ability
            .description
            .as_ref()
            .unwrap()
            .contains(&format!("source power {expected}")));
        settle(&mut s);
        assert_eq!(permanent(&s, wurm).damage, expected);
    }
}

/// The reduction reads the turn's total gain as the cost is determined
/// (CR 601.2f): several gains add up and a later loss does not undo them.
#[test]
fn sanguine_indulgence_costs_three_less_after_three_life_gained_this_turn() {
    use crate::support::{
        game::{force_new_card_in_hand, plant_in_graveyard},
        inspect::top_spell,
        play::{cast_card, select_card},
    };
    use managym::state::{
        ability::Condition, card::AlternativeCost, game_object::PlayerId, mana::ManaCost,
        player::ManaPayment,
    };
    // Each gain sacrifices a creature to Ayli for its toughness.
    for (gains, bolt_self, tax, alternate, spent, returned) in [
        (&[][..], false, false, false, 4, 2),
        (&["Gray Ogre"][..], false, false, false, 4, 1),
        (
            &["Gray Ogre", "Savannah Lions"][..],
            true,
            true,
            false,
            2,
            2,
        ),
        (&["Hill Giant"][..], false, false, false, 1, 0),
        (&["Hill Giant"][..], false, true, true, 1, 1),
    ] {
        let mut s = five_color_setup(&[
            "Sanguine Indulgence",
            "Ayli, Eternal Pilgrim",
            "Lightning Bolt",
            "Thalia, Guardian of Thraben",
            "Gray Ogre",
            "Hill Giant",
            "Savannah Lions",
        ]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let ayli = s.force_permanent_on_battlefield(0, "Ayli, Eternal Pilgrim");
        for name in gains {
            let creature = s.force_permanent_on_battlefield(0, name);
            let card = card_of(&s, creature);
            activate(&mut s, ayli, 0);
            select_card(&mut s, card);
            settle(&mut s);
        }
        if bolt_self {
            for _ in 0..2 {
                let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
                cast_card(&mut s, bolt);
                assert!(s.choose_target(Target::Player(PlayerId(0))));
                settle(&mut s);
            }
            s.assert_life(0, 17);
        }
        if tax {
            s.force_permanent_on_battlefield(1, "Thalia, Guardian of Thraben");
        }
        let creatures: Vec<_> = ["Gray Ogre", "Hill Giant"][..returned]
            .iter()
            .map(|name| plant_in_graveyard(&mut s, 0, name))
            .collect();
        let spell = force_new_card_in_hand(&mut s, 0, "Sanguine Indulgence");
        if alternate {
            // The reduction must see the tax even when the base cost has no generic mana.
            s.game_mut().state[spell]
                .alternative_costs
                .push(AlternativeCost::pay_mana(
                    ManaCost::parse("{B}"),
                    Condition::YourTurn,
                ));
            s.set_player_mana_pool(0, "B");
        }
        cast_card(&mut s, spell);
        for card in creatures {
            assert!(s.choose_target(Target::GraveyardCard(card)));
        }
        if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
            // Up to two: finish with fewer.
            crate::support::play::choose(&mut s, |a| {
                matches!(a, managym::agent::action::Action::Decline { .. })
            });
        }
        let casting = top_spell(&s);
        assert_eq!(casting.spent.total(), spent, "gains {gains:?}");
        assert_eq!(
            s.game().state[casting.object].mana_value_with_x(casting.x),
            4
        );
        let targets = casting.answers.chosen.clone();
        assert_eq!(targets.len(), returned);
        settle(&mut s);
        for target in targets {
            let Target::GraveyardCard(card) = target else {
                panic!("expected a graveyard target");
            };
            assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
        }
    }
}

#[test]
fn mazemind_tome_exiles_itself_once_its_fourth_page_counter_is_paid() {
    use crate::support::{game::set_counters, inspect::counters_of, play::counter_stacked_ability};
    use managym::state::{permanent::CounterKind::Page, stack_object::StackObject};

    let mut s = five_color_setup(&["Mazemind Tome", "Gray Ogre"]);
    let tome = s.force_permanent_on_battlefield(0, "Mazemind Tome");
    let card = card_of(&s, tome);
    set_counters(&mut s, tome, Page, 2);
    activate(&mut s, tome, 0);
    settle(&mut s);
    assert_eq!(counters_of(&s, tome, Page), 3);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
    permanent_untap(&mut s, tome);

    // The cost puts the fourth counter on before the Scry is on the stack, so
    // the state trigger goes above it (CR 603.8) and triggers only once.
    activate(&mut s, tome, 0);
    let stack = &s.game().state.stack_objects;
    assert!(matches!(
        stack.as_slice(),
        [
            StackObject::ActivatedAbility(_),
            StackObject::TriggeredAbility(_)
        ]
    ));
    assert_eq!(counters_of(&s, tome, Page), 4);
    let life = s.life(0);
    let pending = s.game().clone();
    crate::support::play::resolve_top(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert_eq!(s.life(0), life + 4);
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "the Scry still waits"
    );

    // Countered while four counters remain, it triggers again.
    *s.game_mut() = pending.clone();
    counter_stacked_ability(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert_eq!(s.life(0), life + 4);

    // Removed in response, "if you do" cannot exile it or gain life.
    for destination in [ZoneType::Hand, ZoneType::Exile, ZoneType::Graveyard] {
        *s.game_mut() = pending.clone();
        move_card(&mut s, card, destination);
        settle(&mut s);
        assert_eq!(s.life(0), life);
        assert_eq!(zone_of(&s, card), Some(destination));
    }
}

/// Only the printed state trigger waits for itself (CR 603.8): a granted or
/// delayed trigger from the same Tome at the same ability index is another
/// ability, so the Tome's four page counters still trigger beside it.
#[test]
fn mazemind_tome_state_trigger_is_not_held_by_another_trigger_of_the_tome() {
    use crate::support::game::set_counters;
    use managym::state::{permanent::CounterKind::Page, stack_object::StackObject};

    let mut s = five_color_setup(&["Mazemind Tome", "Gray Ogre"]);
    let tome = s.force_permanent_on_battlefield(0, "Mazemind Tome");
    set_counters(&mut s, tome, Page, 3);
    activate(&mut s, tome, 0);
    let triggered = |s: &crate::support::game::Scenario| {
        s.game()
            .state
            .stack_objects
            .iter()
            .filter(|item| matches!(item, StackObject::TriggeredAbility(_)))
            .count()
    };
    assert_eq!(triggered(&s), 1);

    // The waiting state trigger becomes one with its own effects, as a
    // granted trigger of the Tome would be.
    for item in &mut s.game_mut().state.stack_objects {
        if let StackObject::TriggeredAbility(trigger) = item {
            assert_eq!(trigger.ability_index, 0);
            trigger.inline = Some(Box::new(InlineTrigger::new(
                TriggerCarrier::Delayed,
                Vec::new(),
            )));
        }
    }
    s.game_mut().skip_trivial = false;
    s.pass_priority();
    assert_eq!(triggered(&s), 2);
}

fn permanent_untap(
    s: &mut crate::support::game::Scenario,
    id: managym::state::game_object::PermanentId,
) {
    s.game_mut().state.permanents[id].as_mut().unwrap().tapped = false;
}

#[test]
fn foundations_permanent_shipwreck_dowser() {
    use crate::support::game::{five_color_setup, plant_in_graveyard};
    use crate::support::inspect::{permanent_named, zone_of};
    use crate::support::play::{cast, pass_until, play_and_settle, settle, spend_colorless};
    use managym::agent::action::ActionSpaceKind;
    use managym::state::game_object::Target;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Shipwreck Dowser", "Gray Ogre", "Giant Growth", "Sol Ring"]);
    let wrong_type = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let theirs = plant_in_graveyard(&mut s, 1, "Giant Growth");
    let card = plant_in_graveyard(&mut s, 0, "Giant Growth");
    cast(&mut s, "Shipwreck Dowser");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(!s.choose_target(Target::GraveyardCard(wrong_type)));
    assert!(!s.choose_target(Target::GraveyardCard(theirs)));
    assert!(s.choose_target(Target::GraveyardCard(card)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
    play_and_settle(&mut s, "Sol Ring");
    assert_eq!(
        s.game()
            .characteristics(permanent_named(&s, "Shipwreck Dowser"))
            .pt(),
        (4, 4)
    );
}

/// Prowess pumps the Immolator to 3/3; sacrificing it deals 3 to a 3/3 Hill
/// Giant. Returning the card to the battlefield before the ability resolves
/// makes a new 2/2 appearance, and the damage still reads the sacrificed one.
#[test]
fn heartfire_immolator_deals_its_sacrificed_appearances_pumped_power() {
    let mut s = five_color_setup(&["Heartfire Immolator", "Lightning Strike", "Hill Giant"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let immolator = s.force_permanent_on_battlefield(0, "Heartfire Immolator");
    let immolator_card = card_of(&s, immolator);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let giant_card = card_of(&s, giant);

    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(s.life(1), 17);
    assert_eq!(s.game().characteristics(immolator).pt(), (3, 3), "prowess");

    activate(&mut s, immolator, 0);
    let targets = offered_targets(&s);
    assert!(targets.contains(&Target::Permanent(giant)));
    assert!(!targets.iter().any(|t| matches!(t, Target::Player(_))));
    assert!(s.choose_target(Target::Permanent(giant)));
    assert_eq!(zone_of(&s, immolator_card), Some(ZoneType::Graveyard));
    let stacked = s.snapshot();
    settle(&mut s);
    assert_eq!(zone_of(&s, giant_card), Some(ZoneType::Graveyard));

    s.restore(&stacked);
    let returned = move_card(&mut s, immolator_card, ZoneType::Battlefield);
    let returned = permanent_of(&s, returned).expect("a new appearance");
    assert_eq!(s.game().characteristics(returned).pt(), (2, 2));
    settle(&mut s);
    assert_eq!(
        zone_of(&s, giant_card),
        Some(ZoneType::Graveyard),
        "3 damage from the sacrificed 3/3, not the returned 2/2"
    );
    assert!(s.game().state.permanents[returned].is_some());
}

#[test]
fn primal_might_pumps_and_optionally_fights() {
    use crate::support::play::{choose, choose_mode};
    use managym::agent::action::Action;

    // With fight target: +X/+X applies before the fight.
    let mut s = five_color_setup(&["Primal Might", "Gray Ogre", "Hill Giant"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let giant_card = card_of(&s, giant);
    cast(&mut s, "Primal Might");
    choose_mode(&mut s, 3);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (5, 5));
    assert_eq!(permanent(&s, ogre).damage, 3);
    assert_eq!(zone_of(&s, giant_card), Some(ZoneType::Graveyard));

    // Declining the optional opposing creature still pumps +X/+X.
    let mut s = five_color_setup(&["Primal Might", "Gray Ogre", "Hill Giant"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    cast(&mut s, "Primal Might");
    choose_mode(&mut s, 2);
    assert!(s.choose_target(Target::Permanent(ogre)));
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 4));
    assert_eq!(permanent(&s, ogre).damage, 0);
    assert_eq!(permanent(&s, giant).damage, 0);
}

#[test]
fn primal_might_fights_for_zero_but_never_fights_if_either_target_leaves() {
    use crate::support::play::choose_mode;
    for removed in [None, Some(true), Some(false)] {
        let mut s = five_color_setup(&["Primal Might", "Hill Giant", "Gray Ogre"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let ogre_card = card_of(&s, ogre);
        cast(&mut s, "Primal Might");
        choose_mode(&mut s, if removed.is_some() { 2 } else { 0 });
        assert!(s.choose_target(Target::Permanent(giant)));
        assert!(s.choose_target(Target::Permanent(ogre)));
        if let Some(ours) = removed {
            let target = card_of(&s, if ours { giant } else { ogre });
            move_card(&mut s, target, ZoneType::Exile);
        }
        settle(&mut s);
        match removed {
            None => {
                assert_eq!(permanent(&s, giant).damage, 2);
                assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Graveyard));
            }
            Some(true) => assert_eq!(permanent(&s, ogre).damage, 0),
            Some(false) => {
                assert_eq!(s.game().characteristics(giant).pt(), (5, 5));
                assert_eq!(permanent(&s, giant).damage, 0);
            }
        }
    }
}

#[test]
fn garruks_uprising_checks_power_on_entry_and_on_resolution() {
    use crate::support::play::enter_and_settle;
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Garruk's Uprising", "Goblin Boarders", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    enter_and_settle(&mut s, "Garruk's Uprising");
    assert_eq!(s.zone_size(0, ZoneType::Hand), 0);
    assert!(s
        .game()
        .characteristics(giant)
        .keywords
        .has(Keyword::Trample));
    s.game_mut().state.turn.history[0].attacked = true;
    let boarders = enter_and_settle(&mut s, "Goblin Boarders");
    assert_eq!(s.zone_size(0, ZoneType::Hand), 1);
    enter_and_settle(&mut s, "Garruk's Uprising");
    assert_eq!(s.zone_size(0, ZoneType::Hand), 2);
    let third = crate::support::inspect::library_card(&s, 0, "Garruk's Uprising");
    move_card(&mut s, third, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    move_card(&mut s, boarders, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), 2);
}

#[test]
fn garruks_uprising_draws_once_using_any_qualifying_creature_at_resolution() {
    use crate::support::play::resolve_top;
    let mut s = five_color_setup(&["Garruk's Uprising", "Craw Wurm"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let mut absent = s.clone();
    cast(&mut absent, "Garruk's Uprising");
    resolve_top(&mut absent);
    assert!(absent.game().state.stack_objects.is_empty());
    absent.assert_zone_size(0, ZoneType::Hand, 0);

    let first = s.force_permanent_on_battlefield(0, "Craw Wurm");
    let second = s.force_permanent_on_battlefield(0, "Craw Wurm");
    cast(&mut s, "Garruk's Uprising");
    resolve_top(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    let first_card = card_of(&s, first);
    let second_card = card_of(&s, second);
    let mut replaced = s.clone();
    move_card(&mut replaced, first_card, ZoneType::Graveyard);
    move_card(&mut replaced, second_card, ZoneType::Graveyard);
    let mut no_longer_qualifies = replaced.clone();
    settle(&mut no_longer_qualifies);
    no_longer_qualifies.assert_zone_size(0, ZoneType::Hand, 0);

    crate::support::game::enters_battlefield_with_triggers(&mut replaced, 0, "Craw Wurm");
    crate::support::play::stack_departures(&mut replaced);
    // The newcomer produces its own draw trigger; the original still resolves.
    assert_eq!(replaced.game().state.stack_objects.len(), 2);
    settle(&mut replaced);
    replaced.assert_zone_size(0, ZoneType::Hand, 2);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, 1);
}

#[test]
fn garruks_uprising_sees_entry_power_after_statics_counters_and_copying() {
    use crate::support::play::resolve_top;
    for name in ["Twinblade Paladin", "Goblin Boarders", "Clone"] {
        let mut s =
            five_color_setup(&["Garruk's Uprising", "Honor of the Pure", "Craw Wurm", name]);
        s.game_mut().mana_payment = [ManaPayment::Auto; 2];
        s.force_permanent_on_battlefield(0, "Garruk's Uprising");
        s.force_permanent_on_battlefield(0, "Honor of the Pure");
        let wurm = s.force_permanent_on_battlefield(0, "Craw Wurm");
        s.game_mut().state.turn.history[0].attacked = true;
        let card = cast(&mut s, name);
        resolve_top(&mut s);
        if name == "Clone" {
            assert!(s.choose_target(Target::Permanent(wurm)));
        }
        let entered = permanent_of(&s, card).unwrap();
        assert_eq!(
            s.game().characteristics(entered).power,
            if name == "Clone" { 6 } else { 4 }
        );
        assert_eq!(s.game().state.stack_objects.len(), 1);
        move_card(&mut s, card, ZoneType::Graveyard);
        settle(&mut s);
        s.assert_zone_size(0, ZoneType::Hand, 1);
    }
}

#[test]
fn wildwood_scourge_enters_with_x_and_grows_only_for_other_non_hydras() {
    use crate::support::{
        inspect::{counters, permanent_named},
        play::{choose_mode, enter_and_settle},
    };
    let mut s = five_color_setup(&[
        "Wildwood Scourge",
        "Heroes' Bane",
        "Giada, Font of Hope",
        "Angel of Vitality",
        "Rise of the Dark Realms",
        "Apothecary Stomper",
    ]);
    cast(&mut s, "Wildwood Scourge");
    choose_mode(&mut s, 2);
    settle(&mut s);
    let hydra = permanent_named(&s, "Wildwood Scourge");
    assert_eq!(counters(&s, hydra), 2);
    enter_and_settle(&mut s, "Heroes' Bane");
    assert_eq!(counters(&s, hydra), 2);
    s.force_permanent_on_battlefield(0, "Giada, Font of Hope");
    for player in 0..2 {
        crate::support::game::plant_in_graveyard(&mut s, player, "Angel of Vitality");
    }
    cast(&mut s, "Rise of the Dark Realms");
    settle(&mut s);
    let angels = s.battlefield_permanents_named(0, "Angel of Vitality");
    assert_eq!(angels.len(), 2);
    for angel in angels {
        assert_eq!(
            counters(&s, angel),
            1,
            "only Giada was already on the battlefield"
        );
    }
    assert_eq!(counters(&s, hydra), 4);

    let stomper =
        crate::support::game::enters_battlefield_with_triggers(&mut s, 0, "Apothecary Stomper");
    crate::support::play::stack_departures(&mut s);
    choose_mode(&mut s, 0);
    assert!(s.choose_target(Target::Permanent(stomper)));
    settle(&mut s);
    assert_eq!(counters(&s, stomper), 2);
    assert_eq!(
        counters(&s, hydra),
        5,
        "one trigger for a batch of two counters"
    );
}

/// Both friendly creatures qualify for either instruction. Reversing the two
/// choices must exchange the outcomes, including when a response removes one.
#[test]
fn sublime_epiphany_binds_each_target_to_its_chosen_mode() {
    use crate::support::{inspect::top_spell, play::choose_mode};
    for (bounce, copy, remove_copy) in [
        ("Gray Ogre", "Hill Giant", false),
        ("Hill Giant", "Gray Ogre", false),
        ("Gray Ogre", "Gray Ogre", false),
        ("Gray Ogre", "Hill Giant", true),
    ] {
        let mut s = five_color_setup(&["Sublime Epiphany", "Gray Ogre", "Hill Giant"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        let pick = |name| if name == "Gray Ogre" { ogre } else { giant };
        let bounced = card_of(&s, pick(bounce));
        let copied = card_of(&s, pick(copy));
        cast(&mut s, "Sublime Epiphany");
        choose_mode(&mut s, 2);
        choose_mode(&mut s, 3);
        crate::support::play::choose(&mut s, |a| {
            matches!(a, managym::agent::action::Action::Decline { .. })
        });
        let context = s.game().decision_context(PlayerId(0)).unwrap();
        assert!(context
            .pending
            .iter()
            .any(|text| text.contains("Chosen modes")));
        for target in [pick(bounce), pick(copy)] {
            assert!(s.choose_target(Target::Permanent(target)));
        }
        let spell = top_spell(&s);
        assert_eq!(spell.chosen_modes, [2, 3]);
        assert_eq!(spell.answers.clauses, [0, 1]);
        assert_eq!(
            serde_json::to_value(spell).unwrap()["chosen_modes"],
            serde_json::json!([2, 3])
        );
        if remove_copy {
            move_card(&mut s, copied, ZoneType::Exile);
        }
        settle(&mut s);
        assert_eq!(zone_of(&s, bounced), Some(ZoneType::Hand));
        let expected = if remove_copy {
            0
        } else if bounce == copy {
            1
        } else {
            2
        };
        assert_eq!(s.battlefield_permanents_named(0, copy).len(), expected);
    }
}

#[test]
fn sublime_epiphany_counters_a_spell_and_an_ability_then_draws_for_its_target() {
    use crate::support::play::choose_mode;

    let mut s = five_color_setup(&[
        "Sublime Epiphany",
        "Lightning Bolt",
        "Shivan Dragon",
        "Anthem of Champions",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "Anthem of Champions");
    let dragon = s.force_permanent_on_battlefield(0, "Shivan Dragon");
    assert_eq!(s.game().characteristics(dragon).power, 6);
    activate(&mut s, dragon, 0);
    let ability = s.game().state.stack_objects.last().unwrap().as_target();
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    let bolt = s.game().state.stack_objects.last().unwrap().as_target();
    cast(&mut s, "Sublime Epiphany");
    for mode in [0, 1, 4] {
        choose_mode(&mut s, mode);
    }
    for target in [bolt, ability, Target::Player(PlayerId(1))] {
        assert!(s.choose_target(target));
    }
    let before = s.zone_size(1, ZoneType::Hand);
    crate::support::play::resolve_top(&mut s);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(s.life(1), 20);
    assert_eq!(s.zone_size(1, ZoneType::Hand), before + 1);
    assert_eq!(s.game().characteristics(dragon).power, 6);
    activate(&mut s, dragon, 0);
    settle(&mut s);
    assert_eq!(s.game().characteristics(dragon).power, 7);
}

#[test]
fn sublime_epiphany_copies_only_copiable_values_and_runs_entry() {
    crate::support::cards::check_creature_token_copy("Sublime Epiphany", false);
}

#[test]
fn sublime_epiphany_modes_are_unique_and_resolve_in_printed_order() {
    use crate::support::{
        inspect::now,
        play::{choose_mode, resolve_top},
    };
    use managym::{agent::action::Action, flow::event::GameEvent};

    let mut s = five_color_setup(&["Sublime Epiphany", "Lightning Bolt", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "8UUR");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = card_of(&s, ogre);
    let bolt = cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    let bolt = now(&s, bolt);
    cast(&mut s, "Sublime Epiphany");
    for mode in [0, 2, 4] {
        choose_mode(&mut s, mode);
        if mode != 4 {
            assert!(!s.action_space().actions.iter().any(
                |action| matches!(action, Action::ChooseMode { mode: offered, .. } if *offered == mode)
            ));
        }
    }
    for target in [
        Target::StackSpell(bolt),
        Target::Permanent(ogre),
        Target::Player(PlayerId(0)),
    ] {
        assert!(s.choose_target(target));
    }
    s.drain_events();
    resolve_top(&mut s);
    let events: Vec<_> = s
        .drain_events()
        .into_iter()
        .filter_map(|event| match event {
            GameEvent::SpellCountered { .. } => Some("counter"),
            GameEvent::CardMoved {
                departed: Some(object),
                to: ZoneType::Hand,
                ..
            } if object == card => Some("return"),
            GameEvent::CardDrawn { .. } => Some("draw"),
            _ => None,
        })
        .collect();
    assert_eq!(events, ["counter", "return", "draw"]);
}

/// Light of Promise grants the enchanted creature a trigger of its own: the
/// creature's controller gaining life puts that many counters on it.
#[test]
fn light_of_promise_puts_counters_on_the_creature_when_its_controller_gains_life() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::counters,
        play::{attack_with, spend_colorless},
    };
    use managym::flow::turn::StepKind;

    let mut s = five_color_setup(&["Light of Promise", "Healer's Hawk"]);
    let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk");
    clear_summoning_sickness(&mut s, hawk);
    cast(&mut s, "Light of Promise");
    assert!(s.choose_target(Target::Permanent(hawk)));
    spend_colorless(&mut s);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, hawk);
    s.advance_to_active_step(0, StepKind::CombatDamage);
    settle(&mut s);
    // Lifelink gains 1; the Aura's grant adds one +1/+1 counter to the Hawk.
    assert_eq!(counters(&s, hawk), 1);
}

/// Fiery Emancipation triples damage from each source its controller
/// controls (CR 614.1a), to players and permanents alike, and two copies
/// compound to nine times.
#[test]
fn fiery_emancipation_triples_damage_from_sources_you_control() {
    for (copies, expected) in [(0, 3), (1, 9), (2, 27)] {
        let mut s = five_color_setup(&["Fiery Emancipation", "Lightning Strike"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        for _ in 0..copies {
            s.force_permanent_on_battlefield(0, "Fiery Emancipation");
        }
        cast(&mut s, "Lightning Strike");
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        settle(&mut s);
        assert_eq!(s.life(1), 20 - expected, "{copies} copies");
    }
}

/// Damage from an opponent's sources is not tripled.
#[test]
fn fiery_emancipation_leaves_opposing_damage_alone() {
    let mut s = five_color_setup(&["Fiery Emancipation", "Lightning Strike"]);
    s.force_permanent_on_battlefield(1, "Fiery Emancipation");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(s.life(1), 17);
}

/// A tripling replacement applies to the damage a trampler assigns, not to the
/// lethal amount it must assign first (CR 702.19b): a 6/5 trampler blocked by
/// a 2/2 assigns 2 and 4, dealing 6 and 12.
#[test]
fn fiery_emancipation_triples_after_trample_damage_is_assigned() {
    use crate::support::game::clear_summoning_sickness;
    use crate::support::play::attack_with;
    let mut s = five_color_setup(&["Fiery Emancipation", "Siege Wurm", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Fiery Emancipation");
    let wurm = s.force_permanent_on_battlefield(0, "Siege Wurm");
    clear_summoning_sickness(&mut s, wurm);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.advance_to_step(managym::flow::turn::StepKind::DeclareAttackers);
    attack_with(&mut s, wurm);
    s.advance_until(
        |s| s.action_space().kind == managym::agent::action::ActionSpaceKind::DeclareBlocker,
        "failed to reach blocks".into(),
    );
    s.declare_block();
    s.advance_to_phase(managym::flow::turn::PhaseKind::PostcombatMain);
    assert_eq!(s.life(1), 20 - 9);
}

/// Damage divided among targets is divided first and each part tripled
/// (CR 601.2d, 614): Twin Bolt's 1 and 1 become 3 and 3.
#[test]
fn fiery_emancipation_divides_damage_before_tripling() {
    use crate::support::play::{choose, spend_colorless, target_opponent};
    use managym::agent::action::Action;
    let mut s = five_color_setup(&["Fiery Emancipation", "Twin Bolt", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Fiery Emancipation");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    cast(&mut s, "Twin Bolt");
    target_opponent(&mut s);
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == giant),
    );
    spend_colorless(&mut s);
    settle(&mut s);
    s.assert_life(1, 17);
    // Three damage on a 3/3 would not kill it; tripled it does.
    assert!(s.game().state.permanents[giant].is_none());
}

/// The damaged permanent's controller orders tripling against a prevention
/// shield (CR 616.1): 3 damage is prevented to nothing or tripled to 9 then
/// shielded down to 6.
#[test]
fn fiery_emancipation_and_prevention_apply_in_the_chosen_order() {
    use crate::support::game::force_new_card_in_hand;
    use crate::support::play::{cast_card, choose_mode};
    use managym::agent::action::Action;
    use managym::state::{
        ability::DamageKind,
        card::{DamageRecipient, DamageSource, DamageTransform, ReplacementEffect},
    };
    let mut outcomes = Vec::new();
    for order in 0..2 {
        let mut s = five_color_setup(&["Fiery Emancipation", "Lightning Bolt", "Siege Wurm"]);
        s.force_permanent_on_battlefield(0, "Fiery Emancipation");
        let theirs = s.force_permanent_on_battlefield(1, "Siege Wurm");
        let object = s.game().state.permanents[theirs].as_ref().unwrap().object;
        s.game_mut().state[object].replacement_effects = vec![ReplacementEffect::ModifyDamage {
            source: DamageSource::any(),
            recipient: DamageRecipient::This,
            kind: DamageKind::Any,
            transform: DamageTransform::Prevent(3),
        }];
        let card = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
        s.set_player_mana_pool(0, "R");
        cast_card(&mut s, card);
        assert!(s.choose_target(Target::Permanent(theirs)));
        for _ in 0..10 {
            if s.action_space()
                .actions
                .iter()
                .any(|action| matches!(action, Action::ChooseMode { .. }))
            {
                break;
            }
            s.pass_priority();
        }
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        choose_mode(&mut s, order);
        settle(&mut s);
        outcomes.push(s.game().state.permanents[theirs].is_some());
    }
    outcomes.sort_unstable();
    // Shielding first leaves nothing to triple; tripling first leaves 6 on a 5/5.
    assert_eq!(outcomes, [false, true]);
}

/// The opponent attacks with one Gray Ogre per entry of `at_planeswalker`:
/// `true` aims it at the planeswalker `Ajani` that player 0 controls, `false`
/// at player 0. Returns the ogres and player 0's hand size before the attack.
fn mangara_attack(
    at_planeswalker: &[bool],
) -> (crate::support::game::Scenario, Vec<PermanentId>, usize) {
    let (mut s, ogres, hand) = mangara_declared(at_planeswalker);
    settle(&mut s);
    (s, ogres, hand)
}

/// As [`mangara_attack`], stopping with Mangara's trigger still on the stack.
fn mangara_declared(
    at_planeswalker: &[bool],
) -> (crate::support::game::Scenario, Vec<PermanentId>, usize) {
    use managym::agent::action::{Action, ActionSpaceKind};
    use managym::flow::turn::StepKind;
    use managym::state::game_object::AttackTarget;
    let mut s = five_color_setup(&[
        "Mangara, the Diplomat",
        "Gray Ogre",
        "Ajani, Caller of the Pride",
    ]);
    s.force_permanent_on_battlefield(0, "Mangara, the Diplomat");
    let ajani = s.force_permanent_on_battlefield(0, "Ajani, Caller of the Pride");
    crate::support::game::set_counters(
        &mut s,
        ajani,
        managym::state::permanent::CounterKind::Loyalty,
        4,
    );
    let ajani_object = s.game().permanent_object(ajani).unwrap();
    let ogres: Vec<_> = at_planeswalker
        .iter()
        .map(|_| {
            let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
            crate::support::game::clear_summoning_sickness(&mut s, ogre);
            ogre
        })
        .collect();
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    let hand = s.zone_size(0, ZoneType::Hand);
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        let index = s.action_space().actions.iter().position(|action| {
            matches!(action, Action::DeclareAttacker { permanent, attack: Some(attack), .. }
            if ogres.iter().position(|o| o == permanent).is_some_and(|i| {
                *attack == if at_planeswalker[i] {
                    AttackTarget::Permanent(ajani_object)
                } else {
                    AttackTarget::Player(PlayerId(0))
                }
            }))
        });
        match index {
            Some(index) => s.step_action(index),
            None => s.decline_attack(),
        }
    }
    (s, ogres, hand)
}

#[test]
fn mangara_draws_once_for_two_attackers_at_you_and_your_planeswalkers() {
    for (at_planeswalker, drawn) in [
        (vec![false, true], 1),
        (vec![true, true], 1),
        (vec![false, false], 1),
        (vec![false, false, true], 1),
        (vec![false], 0),
        (vec![true], 0),
    ] {
        let (s, _, hand) = mangara_attack(&at_planeswalker);
        assert_eq!(
            s.zone_size(0, ZoneType::Hand),
            hand + drawn,
            "{at_planeswalker:?}"
        );
    }
}

#[test]
fn mangara_draws_for_each_opponents_second_spell_only() {
    let mut s = five_color_setup(&["Mangara, the Diplomat", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Mangara, the Diplomat");
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    s.advance_to_active_step(1, StepKind::Main);
    let hand = s.zone_size(0, ZoneType::Hand);
    for expected in [0, 1] {
        let ogre = crate::support::game::force_new_card_in_hand(&mut s, 1, "Gray Ogre");
        s.set_player_mana_pool(1, "2R");
        s.game_mut().scenario_refresh_priority().unwrap();
        crate::support::play::cast_card(&mut s, ogre);
        settle(&mut s);
        assert_eq!(s.zone_size(0, ZoneType::Hand), hand + expected);
    }
}

/// CR 603.4 / 608.2b: attackers that leave while Mangara's trigger is on the
/// stack are still judged by who they were attacking, so you still draw.
#[test]
fn mangara_still_draws_when_the_attackers_leave_with_the_trigger_on_the_stack() {
    for (at_planeswalker, drawn) in [(vec![false, true], 1), (vec![false, false], 1)] {
        let (mut s, ogres, hand) = mangara_declared(&at_planeswalker);
        assert!(
            !s.game().state.stack_objects.is_empty(),
            "trigger is on the stack"
        );
        for ogre in ogres {
            let card = card_of(&s, ogre);
            move_card(&mut s, card, ZoneType::Graveyard);
        }
        settle(&mut s);
        assert_eq!(
            s.zone_size(0, ZoneType::Hand),
            hand + drawn,
            "{at_planeswalker:?}"
        );
    }
}

/// CR 603.4 / 506.4 (ruling 2020-06-23): an attacker removed from combat but
/// still on the battlefield no longer counts, so one removed leaves one
/// attacker at you and the recheck fails; a departed one still counts.
#[test]
fn mangara_draws_nothing_when_an_attacker_is_removed_from_combat() {
    for (removed, left, drawn) in [(1, 0, 0), (0, 1, 1), (1, 1, 0)] {
        let (mut s, ogres, hand) = mangara_declared(&[false, false]);
        let (first, second) = (ogres[0], ogres[1]);
        if removed == 1 {
            s.game_mut()
                .state
                .combat
                .as_mut()
                .unwrap()
                .remove_from_combat(first);
        }
        if left == 1 {
            let card = card_of(&s, second);
            move_card(&mut s, card, ZoneType::Graveyard);
        }
        settle(&mut s);
        assert_eq!(
            s.zone_size(0, ZoneType::Hand),
            hand + drawn,
            "removed {removed}, left {left}"
        );
    }
}

/// Mangara's second-spell trigger resolves before the spell that caused it,
/// and players get priority in between (CR 603.3b, 117.3b).
#[test]
fn mangara_resolves_and_passes_priority_before_the_triggering_spell() {
    let mut s = five_color_setup(&["Mangara, the Diplomat", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Mangara, the Diplomat");
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    s.advance_to_active_step(1, StepKind::Main);
    let hand = s.zone_size(0, ZoneType::Hand);
    for second in [false, true] {
        let ogre = crate::support::game::force_new_card_in_hand(&mut s, 1, "Gray Ogre");
        s.set_player_mana_pool(1, "2R");
        s.game_mut().scenario_refresh_priority().unwrap();
        crate::support::play::cast_card(&mut s, ogre);
        if !second {
            settle(&mut s);
        }
    }
    assert_eq!(
        s.game().state.stack_objects.len(),
        2,
        "the spell and the trigger above it"
    );
    // Pass until the trigger resolves; the second Ogre spell is still on the stack.
    for _ in 0..4 {
        if s.zone_size(0, ZoneType::Hand) == hand + 1 {
            break;
        }
        s.pass_priority();
    }
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        hand + 1,
        "drew from the trigger"
    );
    assert_eq!(s.game().state.stack_objects.len(), 1, "the spell remains");
    assert_eq!(
        s.action_space().kind,
        managym::agent::action::ActionSpaceKind::Priority,
        "a player may act before the triggering spell resolves"
    );
}
