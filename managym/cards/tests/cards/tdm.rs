//! Tests for cards filed in `src/tdm.rs`, in card order.

use managym::state::permission::PlayCost;

use managym::state::permission::{PlayDuration, PlayTerms};

use crate::support::{
    cards::{
        assert_targeted_pump, blocks_against, bounces_an_opposing_creature, cant_block_sources,
        resolve_genesis_wave_into,
    },
    game::{
        clear_summoning_sickness, enter_battlefield, five_color_setup, five_color_unfunded_setup,
        force_new_card_in_hand, move_card, move_to_hand, pin_library_top, plant_in_graveyard,
        player_effect, response_priority_setup, set_counters, shorten_library, until_end_of_turn,
        Scenario,
    },
    inspect::{
        can_activate, can_cast, can_play_land, card_of, counters, counters_of, hand, keywords,
        library, library_card, library_top, now, observed, offer_labels, offered_cards,
        offered_targets, permanent_of, stack_spell_card, tapped, top_spell, zone_of,
    },
    play::{
        activate, activate_card, animate_land, attack_with, attack_with_group, bolt, cast_card,
        choose, choose_mode, counter_stacked_ability, enter_and_settle, fork_stepping,
        offers_ability, pass_until, pay_rest, play_land, resolve_top, select_card, settle,
        spend_colorless, tapped_dual_land_pays_either_color, target_opponent,
    },
};
use managym::agent::action::{Action, ActionSpaceKind, ActionType};
use managym::agent::observation::Observation;
use managym::flow::combat::AttackTarget;
use managym::flow::event::GameEvent;
use managym::flow::turn::StepKind;
use managym::flow::{cast_permission::PlayRoute, game::PendingChoice};
use managym::state::ability::{Ability, DamageKind, Effect, Per, TriggerCondition, TriggerSubject};
use managym::state::card::{
    ActivatedAbilityDefinition, CardType, DamageRecipient, DamageSource, DamageTransform, Keyword,
    ReplacementEffect, Restriction, StaticAbility, StaticScope,
};
use managym::state::effect::{Affected, EffectDuration, Modification};
use managym::state::game_object::{AttachmentTarget, ObjectId, PermanentId, Target};
use managym::state::permanent::{CounterKind, ValueChoice};
use managym::state::{
    game_object::PlayerId,
    mana::Color,
    payment::{How, Toward},
    player::ManaPayment,
    zone::ZoneType,
};

/// Teval gives every spell its controller casts delve. Each graveyard card
/// exiled pays {1} and never a colored pip; the receipt names the exiled
/// cards; Teval's life loss is the spell's mana value, not the mana paid.
#[test]
fn teval_grants_delve_and_takes_life_equal_to_mana_value() {
    for auto in [false, true] {
        let mut s = five_color_unfunded_setup(&[
            "Teval, Arbiter of Virtue",
            "Gray Ogre",
            "Hill Giant",
            "Savannah Lions",
            "Llanowar Elves",
        ]);
        s.force_permanent_on_battlefield(0, "Teval, Arbiter of Virtue");
        let mountain = s.force_permanent_on_battlefield(0, "Mountain");
        if auto {
            s.game_mut().mana_payment[0] = ManaPayment::Auto;
        }
        let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        // {2}{R} with one Mountain: not castable until the graveyard can
        // pay the generic part.
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(!can_cast(&s, ogre), "auto={auto}");
        let graveyard: Vec<_> = ["Hill Giant", "Savannah Lions", "Llanowar Elves"]
            .into_iter()
            .map(|name| {
                let card = plant_in_graveyard(&mut s, 0, name);
                now(&s, card)
            })
            .collect();
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(can_cast(&s, ogre), "auto={auto}");

        cast_card(&mut s, ogre);
        // Every graveyard card is offered, and paying is not: the
        // Mountain alone cannot cover the cost. Which cards to exile is
        // the player's pick under the automatic payer too.
        let mut offered = offered_cards(&s);
        offered.sort();
        let mut expected = graveyard.clone();
        expected.sort();
        assert_eq!(offered, expected);
        let frame = s.game().semantic_decision_frame().unwrap();
        assert!(
            frame
                .offers
                .iter()
                .any(|offer| offer.label.ends_with("to pay {1} (delve)")),
            "{:?}",
            frame.offers
        );
        select_card(&mut s, graveyard[0]);
        // A fork at the second delve choice: the card not chosen stays.
        for (chosen, kept) in [(1, 2), (2, 1)] {
            let fork = crate::support::play::fork_selecting(&s, graveyard[chosen]);
            assert_eq!(
                top_spell(&fork)
                    .spent
                    .contributed(How::Exiled, Toward::Delve)
                    .count(),
                2
            );
            let in_graveyard = |object| {
                fork.game()
                    .state
                    .zones
                    .contains(object, ZoneType::Graveyard, PlayerId(0))
            };
            assert!(in_graveyard(graveyard[kept]) && !in_graveyard(graveyard[chosen]));
        }
        select_card(&mut s, graveyard[2]);
        // With {R} left and one Mountain, the payment finishes itself.
        let spell = top_spell(&s);
        assert_eq!(spell.spent.total(), 1, "auto={auto}");
        assert_eq!(spell.spent.amounts()[Color::Red as usize], 1);
        assert_eq!(
            spell.spent.mana()[0].source.unwrap().object,
            card_of(&s, mountain)
        );
        let exiled: Vec<_> = spell
            .spent
            .contributed(How::Exiled, Toward::Delve)
            .collect();
        assert_eq!(exiled.len(), 2, "auto={auto}");
        assert_eq!(spell.spent.contributions().len(), 2);
        for object in &exiled {
            assert!(s
                .game()
                .state
                .zones
                .contains(*object, ZoneType::Exile, PlayerId(0)));
        }
        s.assert_zone_size(0, ZoneType::Graveyard, 1);
        let context = s.game().decision_context(PlayerId(0)).unwrap();
        assert!(
            context
                .pending
                .iter()
                .any(|line| line.starts_with("Paid with: exiled ") && line.ends_with(" to delve.")),
            "{:?}",
            context.pending
        );
        settle(&mut s);
        // Mana value three, although one mana was paid.
        s.assert_life(0, 17);

        if auto {
            // With lands for the whole cost the automatic payer pays with
            // mana: nothing is asked and the last graveyard card stays.
            for _ in 0..3 {
                s.force_permanent_on_battlefield(0, "Mountain");
            }
            let second = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
            s.game_mut().scenario_refresh_priority().unwrap();
            cast_card(&mut s, second);
            let spell = top_spell(&s);
            assert_eq!(spell.spent.total(), 3);
            assert!(spell.spent.contributions().is_empty());
            s.assert_zone_size(0, ZoneType::Graveyard, 1);
        }
    }
}

/// Delve pays generic mana only: no number of graveyard cards casts a spell
/// whose colored mana the caster cannot produce.
#[test]
fn teval_delve_never_pays_a_colored_pip() {
    let mut s = five_color_unfunded_setup(&["Teval, Arbiter of Virtue", "Gray Ogre", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Teval, Arbiter of Virtue");
    for _ in 0..4 {
        plant_in_graveyard(&mut s, 0, "Hill Giant");
    }
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, ogre));
}

#[test]
fn teval_counts_the_announced_x_even_when_delve_pays_for_it() {
    use crate::support::play::choose_mode;

    let mut s =
        five_color_unfunded_setup(&["Teval, Arbiter of Virtue", "Exsanguinate", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Teval, Arbiter of Virtue");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.game_mut().skip_trivial = false;
    s.set_player_mana_pool(0, "BB");
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let spell = force_new_card_in_hand(&mut s, 0, "Exsanguinate");
    cast_card(&mut s, spell);
    choose_mode(&mut s, 1);
    let ogre = now(&s, ogre);
    select_card(&mut s, ogre);
    assert_eq!(top_spell(&s).spent.total(), 2);
    crate::support::play::resolve_top(&mut s);
    s.assert_life(0, 17);
    settle(&mut s);
    s.assert_life(1, 19);
}

/// A spell cast from the graveyard is not a card its own delve can exile
/// (CR 601.2a: it is already on the stack as costs are paid).
#[test]
fn teval_delve_never_exiles_the_spell_being_cast_from_the_graveyard() {
    let mut s = five_color_unfunded_setup(&[
        "Teval, Arbiter of Virtue",
        "Join the Dance",
        "Hill Giant",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Teval, Arbiter of Virtue");
    s.force_permanent_on_battlefield(0, "Forest");
    s.force_permanent_on_battlefield(0, "Plains");
    let dance = plant_in_graveyard(&mut s, 0, "Join the Dance");
    plant_in_graveyard(&mut s, 0, "Hill Giant");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    // Flashback {3}{G}{W} with two lands and two other graveyard cards: one
    // generic short.
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, dance));

    let third = plant_in_graveyard(&mut s, 0, "Hill Giant");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, dance));
    cast_card(&mut s, dance);
    let offered = crate::support::inspect::offered_cards_with_aliases(&s);
    assert_eq!(offered.len(), 3, "{offered:?}");
    assert!(!offered.contains(&now(&s, dance)));
    assert!(offered.contains(&now(&s, third)));
}

/// Thrill of Possibility ({1}{R}, discard a card) with Teval, one Mountain
/// and an empty graveyard: the card the cost discards can pay {1} by delve,
/// since costs are paid in any order once mana abilities are done (CR
/// 601.2g-h, 702.66a). The Mountain pays {R}.
#[test]
fn teval_thrill_discards_hill_giant_then_delves_it() {
    use crate::support::{inspect::zone_of, play::castable};
    use managym::state::{
        ability::Actor,
        card::{GraveyardMover, ReplacementEffect, ReplacementZone},
    };
    let mut s = five_color_unfunded_setup(&[
        "Teval, Arbiter of Virtue",
        "Thrill of Possibility",
        "Hill Giant",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Teval, Arbiter of Virtue");
    s.force_permanent_on_battlefield(0, "Mountain");
    let thrill = force_new_card_in_hand(&mut s, 0, "Thrill of Possibility");
    assert!(!castable(&mut s, thrill), "nothing to discard");
    let giant = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre = card_of(&s, ogre);
    s.game_mut().state[ogre]
        .replacement_effects
        .push(ReplacementEffect::GraveyardInstead {
            what: GraveyardMover::cards_or_tokens_owned_by(Actor::Opponent),
            to: ReplacementZone::Exile,
            counter: None,
        });
    assert!(
        !castable(&mut s, thrill),
        "a redirected discard cannot pay delve"
    );
    s.game_mut().state[ogre].replacement_effects.clear();
    assert!(castable(&mut s, thrill));
    cast_card(&mut s, thrill);
    select_card(&mut s, giant);
    assert_eq!(offered_cards(&s), [now(&s, giant)]);
    select_card(&mut s, giant);
    let spell = top_spell(&s);
    assert_eq!(spell.spent.total(), 1);
    assert_eq!(
        spell
            .spent
            .contributed(How::Exiled, Toward::Delve)
            .collect::<Vec<_>>(),
        [now(&s, giant)]
    );
    assert_eq!(zone_of(&s, giant), Some(ZoneType::Exile));
    let hand = s.zone_size(0, ZoneType::Hand);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, hand + 2);
}

#[test]
fn vizier_filters_twinmaw_profiles_and_mana() {
    use crate::support::{
        game::Scenario,
        game::{move_card, move_from_library},
        play::choose,
    };
    use managym::{agent::action::Action, state::card::SpellProfile};
    fn profiles(s: &Scenario, card: managym::state::game_object::ObjectId) -> Vec<SpellProfile> {
        s.action_space()
            .actions
            .iter()
            .filter_map(|action| match action {
                Action::CastSpell {
                    object, profile, ..
                } if *object == card => Some(*profile),
                _ => None,
            })
            .collect()
    }

    let creature = "Twinmaw Stormbrood";
    let mut s = five_color_unfunded_setup(&[creature, "Vizier of the Menagerie", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Vizier of the Menagerie");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let id = move_from_library(&mut s, 0, creature, ZoneType::Exile);
    let id = move_card(&mut s, id, ZoneType::Library);
    s.set_player_mana_pool(0, "RRRRRR");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(profiles(&s, id), [SpellProfile::Front]);
    let id = move_card(&mut s, id, ZoneType::Hand);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(profiles(&s, id), [SpellProfile::Front, SpellProfile::Omen]);
    s.set_player_mana_pool(0, "UUUUUU");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(profiles(&s, id), [SpellProfile::Front]);
    let life = s.game().state.players[0].life;
    choose(
        &mut s,
        |a| matches!(a, Action::CastSpell {object, profile: SpellProfile::Front,..} if *object == id),
    );
    settle(&mut s);
    assert_eq!(s.game().state.players[0].life, life + 5);
}

#[test]
fn omen_card_has_only_its_normal_characteristics_outside_the_stack() {
    use crate::support::{
        game::response_priority_setup,
        inspect::offered_targets,
        play::{cast, resolve_top},
    };
    use managym::state::game_object::Target;

    let mut s = response_priority_setup(&["Twinmaw Stormbrood", "Stingcaster Mage", "Think Twice"]);
    s.game_mut().skip_trivial = false;
    let dragon = plant_in_graveyard(&mut s, 0, "Twinmaw Stormbrood");
    let instant = plant_in_graveyard(&mut s, 0, "Think Twice");
    let card = &s.game().state[dragon];
    assert_eq!(card.name, "Twinmaw Stormbrood");
    assert!(card.types.is_creature());
    assert_eq!(card.colors(), [Color::White].into_iter().collect());
    assert_eq!(card.mana_value_with_x(0), 6);
    cast(&mut s, "Stingcaster Mage");
    resolve_top(&mut s);
    assert!(offered_targets(&s).contains(&Target::GraveyardCard(instant)));
    assert!(!offered_targets(&s).contains(&Target::GraveyardCard(dragon)));
}

#[test]
fn omen_names_use_their_own_characteristics() {
    use crate::support::{
        game::{move_from_library, response_priority_setup},
        play::{cast, choose_entry_value, enter_and_settle, resolve_top, target_opponent},
    };
    use managym::{agent::observation::Observation, flow::turn::StepKind};

    let mut s = response_priority_setup(&["The Rise of Sozin", "Bloomvine Regent", "Dispossess"]);
    s.game_mut().skip_trivial = false;
    let regent = move_from_library(&mut s, 1, "Bloomvine Regent", ZoneType::Hand);
    let mut artifact_only = s.clone();
    cast(&mut artifact_only, "Dispossess");
    target_opponent(&mut artifact_only);
    resolve_top(&mut artifact_only);
    let mut groups = vec![artifact_only];
    while let Some(group) = groups.pop() {
        let observation = Observation::for_player(group.game(), PlayerId(0));
        for (index, action) in observation.action_space.actions.iter().enumerate() {
            if action.name_group.is_some() {
                assert!(action.name_group_artifact_only);
                let mut branch = group.clone();
                branch.step_action(index);
                groups.push(branch);
            } else {
                assert!(action.name_index.is_some());
                assert_ne!(action.description.as_deref(), Some("Name Claim Territory"));
            }
        }
    }

    enter_and_settle(&mut s, "The Rise of Sozin");
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    target_opponent(&mut s);
    resolve_top(&mut s);
    let mut base = s.clone();
    choose_entry_value(&mut base, "Bloomvine Regent");
    assert!(offered_cards(&base).contains(&regent));
    choose_entry_value(&mut s, "Claim Territory");
    assert!(offered_cards(&s).is_empty());
}

#[test]
fn countered_omen_keeps_its_cast_profile_for_the_waiting_trigger() {
    use crate::support::{
        game::{five_color_setup, inject_ability},
        inspect::stack_spell_card,
        play::cast_profile,
    };
    use managym::state::{
        ability::{Ability, Actor, Condition, Effect, EffectValue, TriggerCondition},
        card::SpellProfile,
        game_object::Target,
        predicate::CardPredicate,
    };

    let mut s = five_color_setup(&["Twinmaw Stormbrood", "Counterspell", "Gray Ogre"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let watcher = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let source = card_of(&s, watcher);
    inject_ability(
        &mut s,
        source,
        Ability::Triggered {
            condition: TriggerCondition::casts(Actor::Opponent, CardPredicate::default()),
            intervening_if: None,
            program: vec![Effect::If {
                condition: Box::new(Condition::TriggeringSpellMatches(
                    CardPredicate::instant_or_sorcery(),
                )),
                then: vec![Effect::gain_life(EffectValue::Fixed(1))],
                otherwise: vec![],
            }]
            .into(),
        },
    );

    let card = force_new_card_in_hand(&mut s, 0, "Twinmaw Stormbrood");
    cast_profile(&mut s, card, SpellProfile::Omen);
    assert!(s.choose_target(Target::Permanent(watcher)));
    let omen = stack_spell_card(&s, "Charring Bite");
    assert_eq!(s.game().state.stack_objects.len(), 2);
    s.pass_priority();
    let counter = force_new_card_in_hand(&mut s, 1, "Counterspell");
    cast_card(&mut s, counter);
    assert!(s.choose_target(Target::StackSpell(omen)));
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.game().state.stack_objects.len(), 1);
    let spell = &s.game().state.spell_lki[&omen];
    assert_eq!(spell.profile, SpellProfile::Omen);
    assert_eq!(spell.colors, [Color::Red].into_iter().collect());
    let public_inputs = [PlayerId(0), PlayerId(1)].map(|viewer| {
        s.game()
            .continuation_frames(viewer)
            .into_iter()
            .find(|frame| frame.kind == 3)
            .expect("waiting cast trigger")
            .effect_execution
    });
    assert!(!public_inputs[0].is_empty());
    assert_eq!(public_inputs[0], public_inputs[1]);
    let actor = s.action_space().player.unwrap();
    let text = s.game().decision_context(actor).unwrap().pending.join(" ");
    assert!(
        text.contains("Last known spell Charring Bite: mana value 2, 1 color(s), 2 mana spent"),
        "{text}"
    );
    assert_eq!(
        crate::support::inspect::zone_of(&s, card),
        Some(ZoneType::Graveyard),
        "a countered Omen is not shuffled"
    );
    settle(&mut s);
    s.assert_life(1, 21);
}

/// Give only the Omen an exile alternative. Its front still requires six mana.
#[test]
fn charring_bite_uses_the_selected_profiles_alternative_cost() {
    use crate::support::{
        inspect::{offer_labels, zone_of},
        play::choose,
    };
    use managym::{
        agent::action::Action,
        state::{
            ability::PaymentCost,
            card::{AlternativeCost, InsetSpell, SpellProfile},
            game_object::Target,
            predicate::CardPredicate,
        },
    };
    let mut s = five_color_unfunded_setup(&["Twinmaw Stormbrood", "Gray Ogre", "Lightning Bolt"]);
    let dragon = force_new_card_in_hand(&mut s, 0, "Twinmaw Stormbrood");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let target = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let Some(InsetSpell::Omen(omen)) = &mut s.game_mut().state[dragon].inset else {
        unreachable!()
    };
    std::sync::Arc::make_mut(omen)
        .alternative_costs
        .push(AlternativeCost::Pay {
            cost: PaymentCost::ExileFromHand(Box::new(CardPredicate {
                colors_any: vec![Color::Red],
                ..Default::default()
            })),
            condition: None,
        });
    s.set_player_mana_pool(0, "RR");
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(
        &mut s,
        |a| matches!(a, Action::CastSpell { object, profile: SpellProfile::Omen, .. } if *object == dragon),
    );
    assert!(offer_labels(&s)
        .iter()
        .any(|label| label.starts_with("Exile a card")));
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert!(s.choose_target(Target::Permanent(target)));
    select_card(&mut s, bolt);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Exile));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 2);
    settle(&mut s);
    assert_eq!(zone_of(&s, dragon), Some(ZoneType::Library));
}

#[test]
fn charring_bite_shuffles_only_on_resolution() {
    use crate::support::{
        game::{force_lands, move_from_library},
        inspect::{top_spell, zone_of},
        play::{choose, fork_choosing},
    };
    use managym::{
        agent::action::Action,
        state::{card::SpellProfile, game_object::Target},
    };
    let mut s = five_color_unfunded_setup(&[
        "Twinmaw Stormbrood",
        "Gray Ogre",
        "Lightning Bolt",
        "Counterspell",
        "Divide by Zero",
    ]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let flyer = s.force_permanent_on_battlefield(1, "Twinmaw Stormbrood");
    let target = card_of(&s, ogre);
    let spell = move_from_library(&mut s, 0, "Twinmaw Stormbrood", ZoneType::Hand);
    let bolt = move_from_library(&mut s, 1, "Lightning Bolt", ZoneType::Hand);
    let counter = move_from_library(&mut s, 1, "Counterspell", ZoneType::Hand);
    let bounce = move_from_library(&mut s, 1, "Divide by Zero", ZoneType::Hand);
    force_lands(&mut s, 0, "Mountain", 2);
    force_lands(&mut s, 1, "Island", 3);
    force_lands(&mut s, 1, "Mountain", 1);
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(
        &mut s,
        |a| matches!(a,Action::CastSpell {object,profile:SpellProfile::Omen,..} if *object==spell),
    );
    assert!(!s.choose_target(Target::Permanent(flyer)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    let cast = &s.game().state[top_spell(&s).object];
    assert_eq!(cast.name, "Charring Bite");
    assert!(!cast.types.is_creature());
    assert_eq!(cast.colors(), [Color::Red].into_iter().collect());
    assert_eq!(cast.mana_value_with_x(0), 2);
    s.pass_priority();
    let rng = s.game().state.rng.get_word_pos();
    let mut lost = fork_choosing(
        &s,
        |a| matches!(a,Action::CastSpell{object,..} if *object==bolt),
    );
    assert!(lost.choose_target(Target::Permanent(ogre)));
    settle(&mut lost);
    assert_eq!(zone_of(&lost, spell), Some(ZoneType::Graveyard));
    assert_eq!(lost.game().state.rng.get_word_pos(), rng);
    let mut countered = fork_choosing(
        &s,
        |a| matches!(a,Action::CastSpell{object,..} if *object==counter),
    );
    let stack_id = now(&countered, spell);
    assert!(countered.choose_target(Target::StackSpell(stack_id)));
    settle(&mut countered);
    assert_eq!(zone_of(&countered, spell), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&countered, target), Some(ZoneType::Battlefield));
    assert_eq!(countered.game().state.rng.get_word_pos(), rng);

    let mut returned = fork_choosing(
        &s,
        |a| matches!(a,Action::CastSpell{object,..} if *object==bounce),
    );
    let stack_id = now(&returned, spell);
    assert!(returned.choose_target(Target::StackSpell(stack_id)));
    settle(&mut returned);
    assert_eq!(zone_of(&returned, spell), Some(ZoneType::Hand));
    let card = &returned.game().state[now(&returned, spell)];
    assert_eq!(card.name, "Twinmaw Stormbrood");
    assert!(card.types.is_creature());
    assert_eq!(card.colors(), [Color::White].into_iter().collect());
    assert_eq!(card.mana_value_with_x(0), 6);
    assert_eq!(returned.game().state.rng.get_word_pos(), rng);
    let mut replay = fork_choosing(&s, |a| matches!(a, Action::PassPriority { .. }));
    settle(&mut replay);
    settle(&mut s);
    assert_eq!(
        s.game().state.rng.get_word_pos(),
        replay.game().state.rng.get_word_pos()
    );
    assert_eq!(
        s.game()
            .state
            .zones
            .zone_objects(ZoneType::Library, PlayerId(0)),
        replay
            .game()
            .state
            .zones
            .zone_objects(ZoneType::Library, PlayerId(0))
    );
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Library));
    assert_eq!(zone_of(&s, target), Some(ZoneType::Graveyard));
    assert_ne!(s.game().state.rng.get_word_pos(), rng);
}

#[test]
fn copied_charring_bite_shuffles_before_the_original_loses_its_target() {
    use crate::support::{
        game::{force_lands, move_from_library},
        inspect::zone_of,
        play::choose,
    };
    use managym::{
        agent::action::Action,
        state::{card::SpellProfile, game_object::Target},
    };
    let mut s =
        five_color_unfunded_setup(&["Pyromancer's Goggles", "Twinmaw Stormbrood", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Pyromancer's Goggles");
    force_lands(&mut s, 0, "Mountain", 1);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let spell = move_from_library(&mut s, 0, "Twinmaw Stormbrood", ZoneType::Hand);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.game_mut().scenario_refresh_priority().unwrap();
    let size = s.zone_size(0, ZoneType::Library);
    let rng = s.game().state.rng.get_word_pos();
    choose(
        &mut s,
        |a| matches!(a, Action::CastSpell {object, profile: SpellProfile::Omen, ..} if *object == spell),
    );
    assert!(s.choose_target(Target::Permanent(ogre)));
    let ogre = card_of(&s, ogre);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
    s.assert_zone_size(0, ZoneType::Library, size);
    assert_ne!(s.game().state.rng.get_word_pos(), rng);
}

#[test]
fn petty_revenge_does_not_shuffle_when_its_only_target_grows() {
    use crate::support::{
        game::{move_from_library, response_priority_setup},
        inspect::zone_of,
        play::cast_profile,
    };
    use managym::state::{card::SpellProfile, game_object::Target};

    let mut s = response_priority_setup(&["Disruptive Stormbrood", "Gray Ogre", "Giant Growth"]);
    s.game_mut().skip_trivial = false;
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = move_from_library(&mut s, 0, "Disruptive Stormbrood", ZoneType::Hand);
    let pump = move_from_library(&mut s, 1, "Giant Growth", ZoneType::Hand);
    cast_profile(&mut s, card, SpellProfile::Omen);
    assert!(s.choose_target(Target::Permanent(ogre)));
    s.pass_priority();
    cast_card(&mut s, pump);
    assert!(s.choose_target(Target::Permanent(ogre)));
    let rng = s.game().state.rng.get_word_pos();
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (5, 5));
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    assert_eq!(s.game().state.rng.get_word_pos(), rng);
}

#[test]
fn free_exile_grant_casts_charring_bite_with_no_mana() {
    use crate::support::{game::move_from_library, inspect::zone_of, play::choose};
    use managym::{
        agent::action::Action,
        flow::cast_permission::PlayGrant,
        state::{card::SpellProfile, game_object::Target, mana::ManaCost},
    };
    let mut s = five_color_unfunded_setup(&["Twinmaw Stormbrood", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let spell = move_from_library(&mut s, 0, "Twinmaw Stormbrood", ZoneType::Exile);
    s.game_mut().state.cast_permissions.grant(PlayGrant::new(
        spell,
        PlayerId(0),
        PlayDuration::WhileInZone,
        PlayTerms {
            cost: PlayCost::Mana(ManaCost::default()),
            ..PlayTerms::default()
        },
    ));
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(
        &mut s,
        |a| matches!(a, Action::CastSpell {object, profile: SpellProfile::Omen, ..} if *object == spell),
    );
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert_eq!(top_spell(&s).spent.total(), 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Library));
}

#[test]
fn scavenger_regent_exude_toxin_paid_and_free() {
    use crate::support::{
        game::move_from_library,
        inspect::zone_of,
        play::{choose, choose_mode},
    };
    use managym::{
        agent::{action::Action, observation::Observation},
        flow::cast_permission::PlayGrant,
        state::{card::SpellProfile, mana::ManaCost},
    };
    for (free, x) in [(false, 0), (false, 2), (true, 0)] {
        let mut s = five_color_unfunded_setup(&["Scavenger Regent", "Gray Ogre"]);
        let dragon = s.force_permanent_on_battlefield(1, "Scavenger Regent");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let ogre = card_of(&s, ogre);
        let spell = move_from_library(
            &mut s,
            0,
            "Scavenger Regent",
            if free {
                ZoneType::Exile
            } else {
                ZoneType::Hand
            },
        );
        if free {
            s.game_mut().state.cast_permissions.grant(PlayGrant::new(
                spell,
                PlayerId(0),
                PlayDuration::WhileInZone,
                PlayTerms {
                    cost: PlayCost::Mana(ManaCost::default()),
                    ..PlayTerms::default()
                },
            ));
        }
        s.set_player_mana_pool(0, "2BB");
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.game_mut().scenario_refresh_priority().unwrap();
        choose(
            &mut s,
            |a| matches!(a, Action::CastSpell { object, profile: SpellProfile::Omen, .. } if *object == spell),
        );
        if !free {
            choose_mode(&mut s, x);
        }
        assert_eq!(
            top_spell(&s).spent.total() as usize,
            if free { 0 } else { 2 + x }
        );
        for viewer in [PlayerId(0), PlayerId(1)] {
            let observation = Observation::for_player(s.game(), viewer);
            let item = &observation.stack_objects[0];
            assert_eq!(item.spell.as_ref().unwrap().name, "Exude Toxin");
            assert_eq!(item.x, x as i32);
            assert_eq!(item.effective_mana_value(), Some(2 + x as u8));
        }
        let rng = s.game().state.rng.get_word_pos();
        settle(&mut s);
        assert_ne!(s.game().state.rng.get_word_pos(), rng);
        assert_eq!(zone_of(&s, spell), Some(ZoneType::Library));
        assert_eq!(
            zone_of(&s, ogre),
            Some(if x == 2 {
                ZoneType::Graveyard
            } else {
                ZoneType::Battlefield
            })
        );
        assert_eq!(s.game().characteristics(dragon).pt(), (4, 4));
    }
}

#[test]
fn scavenger_regent_cast_as_an_omen_during_resolution_shuffles_into_library() {
    use crate::support::{
        game::{move_from_library, response_priority_setup},
        inspect::zone_of,
        play::{activate, choose, resolve_top},
    };
    use managym::{
        agent::action::Action,
        state::{
            ability::{CastFrom, CastWindow, Effect, ObjectSelector, PaymentCost},
            card::{ActivatedAbilityDefinition, SpellProfile},
            mana::ManaCost,
        },
    };

    let mut s = response_priority_setup(&["Evolving Wilds", "Scavenger Regent"]);
    let land = s.force_permanent_on_battlefield(0, "Evolving Wilds");
    let land_card = card_of(&s, land);
    let regent = move_from_library(&mut s, 0, "Scavenger Regent", ZoneType::Exile);
    // Start at Mosswort Bridge's successful activation with its hidden card chosen.
    s.game_mut().state[land_card].activated_abilities = vec![ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("{G}"),
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: vec![Effect::MayCast(Box::new(
            CastWindow::new(CastFrom::Objects(ObjectSelector::Zone(ZoneType::Exile))).free(),
        ))],
        ..Default::default()
    }];
    activate(&mut s, land, 0);
    resolve_top(&mut s);
    choose(&mut s, |action| {
        matches!(
            action,
            Action::CastSpell { object, profile: SpellProfile::Omen, .. } if *object == regent
        )
    });
    assert_eq!(top_spell(&s).cast_from, Some(ZoneType::Exile));
    assert_eq!(top_spell(&s).spent.total(), 0);
    assert_eq!(top_spell(&s).x, 0);
    let rng = s.game().state.rng.get_word_pos();
    settle(&mut s);
    assert_ne!(s.game().state.rng.get_word_pos(), rng);
    assert_eq!(zone_of(&s, regent), Some(ZoneType::Library));
}

#[test]
fn scavenger_regent_ward_offers_each_discard_and_decline() {
    use crate::support::{
        game::move_from_library,
        inspect::{permanent, zone_of},
        play::{choose, fork_choosing},
    };
    use managym::{agent::action::Action, state::game_object::Target};
    let mut s = five_color_unfunded_setup(&["Scavenger Regent", "Lightning Bolt"]);
    let dragon = s.force_permanent_on_battlefield(1, "Scavenger Regent");
    let bolt = move_from_library(&mut s, 0, "Lightning Bolt", ZoneType::Hand);
    let cards =
        ["Mountain", "Forest"].map(|name| move_from_library(&mut s, 0, name, ZoneType::Hand));
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(dragon)));
    s.pass_priority();
    s.pass_priority();
    assert_eq!(offered_cards(&s).len(), 2);
    let mut declined = fork_choosing(&s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut declined);
    assert_eq!(permanent(&declined, dragon).damage, 0);
    for card in cards {
        assert!(offered_cards(&s).contains(&card));
    }
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard {object,..} if *object == cards[0]),
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, cards[0]), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, cards[1]), Some(ZoneType::Hand));
    assert_eq!(permanent(&s, dragon).damage, 3);
}

#[test]
fn skimming_strike_draws_without_a_target_or_after_tapping_one() {
    use crate::support::{
        game::{five_color_setup, move_from_library},
        inspect::{hand, permanent_of, tapped, zone_of},
        play::{cast_profile, choose},
    };
    use managym::{
        agent::action::Action,
        state::{card::SpellProfile, game_object::Target},
    };
    let mut s = five_color_setup(&["Dirgur Island Dragon", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = move_from_library(&mut s, 0, "Dirgur Island Dragon", ZoneType::Hand);
    let mut front = s.clone();
    cast_profile(&mut front, card, SpellProfile::Front);
    settle(&mut front);
    let object = card_of(&front, permanent_of(&front, card).unwrap());
    assert_eq!(
        front.game().state[object]
            .ward()
            .unwrap()
            .mana()
            .unwrap()
            .mana_value,
        2
    );
    cast_profile(&mut s, card, SpellProfile::Omen);
    for tap in [true, false] {
        let mut branch = s.clone();
        if tap {
            assert!(branch.choose_target(Target::Permanent(ogre)));
        } else {
            choose(&mut branch, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut branch);
        assert_eq!(tapped(&branch, ogre), tap);
        assert_eq!(hand(&branch, 0).len(), 1);
        assert_eq!(zone_of(&branch, card), Some(ZoneType::Library));
    }
}

#[test]
fn skimming_strike_shuffles_after_drawing_and_the_dragon_can_be_cast_next_turn() {
    use crate::support::{
        game::{move_card, response_priority_setup},
        inspect::{hand, library, library_top, permanent, permanent_of, stack_spell_card, zone_of},
        play::{attack_with, cast_profile},
    };
    use managym::{
        flow::turn::StepKind,
        state::{card::SpellProfile, game_object::Target},
    };

    let mut s = response_priority_setup(&["Dirgur Island Dragon", "Counterspell", "Bear Cub"]);
    let dragon = force_new_card_in_hand(&mut s, 0, "Dirgur Island Dragon");
    let bear = s.force_permanent_on_battlefield(1, "Bear Cub");
    let counter = force_new_card_in_hand(&mut s, 1, "Counterspell");
    s.advance_to_active_step(1, StepKind::BeginningOfCombat);
    s.set_player_mana_pool(0, "1U");
    s.set_player_mana_pool(1, "UU");
    s.pass_priority();
    let draw = crate::support::game::pin_top(&mut s, &["Mountain"])[0];
    for card in library(&s, 0) {
        if card != draw {
            move_card(&mut s, card, ZoneType::Exile);
        }
    }
    cast_profile(&mut s, dragon, SpellProfile::Omen);
    assert!(s.choose_target(Target::Permanent(bear)));

    let mut countered = s.clone();
    let omen = stack_spell_card(&countered, "Skimming Strike");
    if countered.action_space().player == Some(PlayerId(0)) {
        countered.pass_priority();
    }
    cast_card(&mut countered, counter);
    assert_eq!(
        top_spell(&countered).answers.chosen,
        [Target::StackSpell(omen)]
    );
    settle(&mut countered);
    assert_eq!(zone_of(&countered, dragon), Some(ZoneType::Graveyard));
    assert!(!permanent(&countered, bear).tapped);
    assert!(hand(&countered, 0).is_empty());
    countered.advance_to_active_step(1, StepKind::DeclareAttackers);
    attack_with(&mut countered, bear);
    countered.advance_to_active_step(1, StepKind::End);
    countered.assert_life(0, 18);

    settle(&mut s);
    assert!(permanent(&s, bear).tapped);
    assert_eq!(hand(&s, 0), [now(&s, draw)]);
    assert_eq!(library_top(&s, 0), now(&s, dragon));
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(zone_of(&s, dragon), Some(ZoneType::Hand));
    s.set_player_mana_pool(0, "5U");
    cast_profile(&mut s, dragon, SpellProfile::Front);
    settle(&mut s);
    assert!(permanent_of(&s, dragon).is_some());
}

#[test]
fn skimming_strike_can_use_a_graveyard_cast_permission_and_still_shuffle() {
    use crate::support::{
        game::response_priority_setup,
        inspect::{permanent, zone_of},
        play::{cast_profile, castable},
    };
    use managym::state::{
        ability::Actor,
        card::{SpellProfile, StaticAbility},
        game_object::Target,
        permission::{LeaveStack, PlayLimit, PlayScope, StaticPlay},
        predicate::CardPredicate,
    };

    let mut s = response_priority_setup(&["Dirgur Island Dragon", "Bear Cub"]);
    let dragon = plant_in_graveyard(&mut s, 0, "Dirgur Island Dragon");
    let bear = s.force_permanent_on_battlefield(1, "Bear Cub");
    assert!(!castable(&mut s, dragon));

    // Kess's permission evaluates the announced spell face and exiles only
    // a spell that would go to the graveyard.
    let source = s.force_permanent_on_battlefield(0, "Bear Cub");
    let source_card = card_of(&s, source);
    s.game_mut().state[source_card].statics = vec![StaticAbility::PlayPermission(
        StaticPlay {
            keyword: None,
            from: PlayScope::Zone {
                zone: ZoneType::Graveyard,
                owner: Actor::You,
            },
            who: Actor::You,
            limit: PlayLimit::OnceEachTurn,
            terms: PlayTerms {
                predicate: CardPredicate::instant_or_sorcery(),
                own_turn_only: true,
                leave_stack: LeaveStack::ExileInsteadOfGraveyard,
                ..PlayTerms::default()
            },
        }
        .into(),
    )];
    cast_profile(&mut s, dragon, SpellProfile::Omen);
    assert!(s.choose_target(Target::Permanent(bear)));
    settle(&mut s);
    assert!(permanent(&s, bear).tapped);
    assert_eq!(zone_of(&s, dragon), Some(ZoneType::Library));
}

#[test]
fn roost_seek_finds_a_basic_and_sagu_wildling_gains_three() {
    use crate::support::{
        game::{five_color_setup, move_from_library},
        inspect::{hand, zone_of},
        play::{cast_profile, resolve_top},
    };
    use managym::state::card::SpellProfile;
    let mut s = five_color_setup(&["Sagu Wildling"]);
    let card = move_from_library(&mut s, 0, "Sagu Wildling", ZoneType::Hand);
    let mut front = s.clone();
    cast_profile(&mut front, card, SpellProfile::Front);
    settle(&mut front);
    assert_eq!(front.life(0), 23);
    cast_profile(&mut s, card, SpellProfile::Omen);
    resolve_top(&mut s);
    let candidates = offered_cards(&s);
    assert!(!candidates.is_empty());
    assert!(candidates
        .iter()
        .all(|c| s.game().state[*c].types.is_land()));
    select_card(&mut s, candidates[0]);
    settle(&mut s);
    assert_eq!(hand(&s, 0), [now(&s, candidates[0])]);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Library));
}

#[test]
fn disruptive_stormbrood_and_petty_revenge_destroy_different_targets() {
    use crate::support::{
        game::{five_color_setup, move_from_library},
        inspect::zone_of,
        play::{cast_profile, pass_until},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{card::SpellProfile, game_object::Target},
    };
    let mut s = five_color_setup(&[
        "Disruptive Stormbrood",
        "Omniscience",
        "Gray Ogre",
        "Craw Wurm",
    ]);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let artifact_or_enchantment = s.force_permanent_on_battlefield(1, "Omniscience");
    let small = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let large = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let card = move_from_library(&mut s, 0, "Disruptive Stormbrood", ZoneType::Hand);
    for (profile, target) in [
        (SpellProfile::Omen, small),
        (SpellProfile::Front, artifact_or_enchantment),
    ] {
        let mut branch = s.clone();
        let object = card_of(&branch, target);
        cast_profile(&mut branch, card, profile);
        pass_until(&mut branch, ActionSpaceKind::ChooseTarget);
        assert!(!branch.choose_target(Target::Permanent(large)));
        assert!(branch.choose_target(Target::Permanent(target)));
        settle(&mut branch);
        assert_eq!(zone_of(&branch, object), Some(ZoneType::Graveyard));
    }
}

#[test]
fn dynamic_soar_receives_whirlwings_sorcery_timing_and_purging_removes_its_counters() {
    use crate::support::{
        game::{five_color_setup, move_from_library},
        inspect::{counters, keywords, permanent_of},
        play::{cast_profile, pass_until},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        flow::turn::StepKind,
        state::{
            card::{Keyword, SpellProfile},
            game_object::Target,
        },
    };
    let mut s = five_color_setup(&["Whirlwing Stormbrood", "Purging Stormbrood", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let whirl = move_from_library(&mut s, 0, "Whirlwing Stormbrood", ZoneType::Hand);
    let second = move_from_library(&mut s, 0, "Whirlwing Stormbrood", ZoneType::Hand);
    let purge = move_from_library(&mut s, 0, "Purging Stormbrood", ZoneType::Hand);
    s.advance_to_active_step(0, StepKind::Upkeep);
    s.set_player_mana_pool(0, "14UUGBWW");
    cast_profile(&mut s, whirl, SpellProfile::Front);
    settle(&mut s);
    cast_profile(&mut s, second, SpellProfile::Omen);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(counters(&s, ogre), 3);
    s.set_player_mana_pool(0, "4BW");
    let mut absorb = s.clone();
    cast_profile(&mut absorb, purge, SpellProfile::Omen);
    assert!(absorb.choose_target(Target::Permanent(ogre)));
    settle(&mut absorb);
    assert_eq!(absorb.game().characteristics(ogre).pt(), (7, 7));
    for keyword in [Keyword::Lifelink, Keyword::Hexproof] {
        assert!(keywords(&absorb, ogre).has(keyword));
    }
    cast_profile(&mut s, purge, SpellProfile::Front);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(counters(&s, ogre), 0);
    let object = card_of(&s, permanent_of(&s, purge).unwrap());
    assert_eq!(
        s.game().state[object].ward(),
        Some(&managym::state::ability::PaymentCost::Life(2))
    );
}

#[test]
fn riling_dawnbreaker_creates_a_white_soldier_or_pumps_another_creature() {
    use crate::support::{
        game::{five_color_setup, move_from_library},
        inspect::permanent_of,
        play::cast_profile,
    };
    use managym::{
        flow::turn::StepKind,
        state::{card::SpellProfile, game_object::Target},
    };
    let mut s = five_color_setup(&["Riling Dawnbreaker"]);
    let card = move_from_library(&mut s, 0, "Riling Dawnbreaker", ZoneType::Hand);
    let second = move_from_library(&mut s, 0, "Riling Dawnbreaker", ZoneType::Hand);
    cast_profile(&mut s, card, SpellProfile::Omen);
    settle(&mut s);
    let [soldier] = s.battlefield_permanents_named(0, "Soldier Token")[..] else {
        panic!("one Soldier")
    };
    assert_eq!(s.game().characteristics(soldier).pt(), (2, 2));
    assert!(s.game().state[card_of(&s, soldier)]
        .colors()
        .contains(&Color::White));
    cast_profile(&mut s, second, SpellProfile::Front);
    settle(&mut s);
    let dragon = permanent_of(&s, second).unwrap();
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(!s.choose_target(Target::Permanent(dragon)));
    assert!(s.choose_target(Target::Permanent(soldier)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(soldier).pt(), (3, 2));
}

#[test]
fn marang_bounces_two_other_nonlands_or_draws_then_discards() {
    use crate::support::{
        game::{five_color_setup, move_from_library},
        inspect::{hand, permanent_of, zone_of},
        play::{cast_profile, pass_until, resolve_top},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{card::SpellProfile, game_object::Target},
    };
    let mut s = five_color_setup(&["Marang River Regent", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let ogres = [0, 1].map(|p| s.force_permanent_on_battlefield(p, "Gray Ogre"));
    let land = s.force_permanent_on_battlefield(0, "Island");
    let card = move_from_library(&mut s, 0, "Marang River Regent", ZoneType::Hand);
    let mut front = s.clone();
    cast_profile(&mut front, card, SpellProfile::Front);
    pass_until(&mut front, ActionSpaceKind::ChooseTarget);
    let dragon = permanent_of(&front, card).unwrap();
    assert!(!front.choose_target(Target::Permanent(dragon)));
    assert!(!front.choose_target(Target::Permanent(land)));
    for ogre in ogres {
        assert!(front.choose_target(Target::Permanent(ogre)));
    }
    settle(&mut front);
    for ogre in ogres {
        assert_eq!(zone_of(&front, card_of(&s, ogre)), Some(ZoneType::Hand));
    }
    cast_profile(&mut s, card, SpellProfile::Omen);
    resolve_top(&mut s);
    assert_eq!(hand(&s, 0).len(), 3);
    let discard = offered_cards(&s)[0];
    select_card(&mut s, discard);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 2);
    assert_eq!(zone_of(&s, discard), Some(ZoneType::Graveyard));
}

#[test]
fn flush_out_draws_only_after_discard_and_stormshriek_pumps_itself() {
    use crate::support::{
        game::{five_color_setup, move_from_library},
        inspect::{hand, permanent_of},
        play::{activate, cast_profile},
    };
    use managym::state::card::SpellProfile;
    let mut s = five_color_setup(&["Stormshriek Feral"]);
    let card = move_from_library(&mut s, 0, "Stormshriek Feral", ZoneType::Hand);
    let mut front = s.clone();
    cast_profile(&mut front, card, SpellProfile::Front);
    settle(&mut front);
    let dragon = permanent_of(&front, card).unwrap();
    let (power, toughness) = front.game().characteristics(dragon).pt();
    activate(&mut front, dragon, 0);
    settle(&mut front);
    assert_eq!(
        front.game().characteristics(dragon).pt(),
        (power + 1, toughness)
    );
    for available in [false, true] {
        let mut branch = s.clone();
        if available {
            move_from_library(&mut branch, 0, "Mountain", ZoneType::Hand);
        }
        cast_profile(&mut branch, card, SpellProfile::Omen);
        settle(&mut branch);
        assert_eq!(hand(&branch, 0).len(), if available { 2 } else { 0 });
    }
}

#[test]
fn runescale_triggers_for_noncreatures_and_dragons_and_chilling_screech_caps_mana_value() {
    use crate::support::{
        game::{five_color_setup, move_from_library},
        inspect::{permanent_of, zone_of},
        play::cast_profile,
    };
    use managym::state::{card::SpellProfile, game_object::Target};
    let mut s = five_color_setup(&[
        "Runescale Stormbrood",
        "Gray Ogre",
        "Think Twice",
        "Sagu Wildling",
    ]);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let card = move_from_library(&mut s, 0, "Runescale Stormbrood", ZoneType::Hand);
    let answer = move_from_library(&mut s, 0, "Runescale Stormbrood", ZoneType::Hand);
    cast_profile(&mut s, card, SpellProfile::Front);
    settle(&mut s);
    let runescale = permanent_of(&s, card).unwrap();
    let (power, toughness) = s.game().characteristics(runescale).pt();
    for (target, bonus) in [("Gray Ogre", 0), ("Sagu Wildling", 2), ("Think Twice", 2)] {
        let mut branch = s.clone();
        let spell = move_from_library(&mut branch, 0, target, ZoneType::Hand);
        cast_profile(&mut branch, spell, SpellProfile::Front);
        // Triggered P/T changes resolve before the spell.
        if bonus != 0 {
            crate::support::play::resolve_top(&mut branch);
        }
        assert_eq!(
            branch.game().characteristics(runescale).pt(),
            (power + bonus, toughness)
        );
        let target_id = now(&branch, spell);
        let legal=branch.action_space().actions.iter().any(|a|matches!(a,managym::agent::action::Action::CastSpell{object,profile:SpellProfile::Omen,..} if *object==answer));
        assert_eq!(legal, target == "Think Twice");
        if legal {
            cast_profile(&mut branch, answer, SpellProfile::Omen);
            assert!(branch.choose_target(Target::StackSpell(target_id)));
            settle(&mut branch);
            assert_eq!(zone_of(&branch, spell), Some(ZoneType::Graveyard));
            assert_eq!(branch.zone_size(0, ZoneType::Hand), 0);
        }
    }
}

#[test]
fn feral_deathgorger_exiles_up_to_two_from_one_chosen_graveyard() {
    use crate::support::{
        game::{five_color_setup, move_from_library},
        inspect::{counters, hand, zone_of},
        play::{cast_profile, choose, pass_until},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{card::SpellProfile, game_object::Target},
    };
    let mut root = five_color_setup(&["Feral Deathgorger", "Gray Ogre"]);
    let ogre = root.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = move_from_library(&mut root, 0, "Feral Deathgorger", ZoneType::Hand);
    root.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let graves = [0, 1].map(|p| {
        ["Island", "Forest"].map(|land| move_from_library(&mut root, p, land, ZoneType::Graveyard))
    });
    let mut entry = root.clone();
    cast_profile(&mut entry, card, SpellProfile::Front);
    pass_until(&mut entry, ActionSpaceKind::ChooseTarget);
    let decline = |a: &Action| matches!(a, Action::Decline { .. });
    for seat in [0, 1] {
        for count in 0..=2 {
            let mut branch = entry.clone();
            if count > 0 {
                assert!(branch.choose_target(Target::GraveyardCard(graves[seat][0])));
                assert!(!branch.choose_target(Target::GraveyardCard(graves[1 - seat][0])));
            }
            if count == 2 {
                assert!(branch.choose_target(Target::GraveyardCard(graves[seat][1])));
            } else {
                choose(&mut branch, decline);
            }
            settle(&mut branch);
            for (i, id) in graves[seat].iter().enumerate() {
                assert_eq!(
                    zone_of(&branch, *id),
                    Some(if i < count {
                        ZoneType::Exile
                    } else {
                        ZoneType::Graveyard
                    })
                );
            }
        }
    }
    cast_profile(&mut root, card, SpellProfile::Omen);
    for targeted in [true, false] {
        let mut branch = root.clone();
        if targeted {
            assert!(branch.choose_target(Target::Permanent(ogre)));
        } else {
            choose(&mut branch, decline);
        }
        settle(&mut branch);
        assert_eq!(counters(&branch, ogre), i32::from(targeted));
        assert_eq!(hand(&branch, 0).len(), 1);
        assert_eq!(zone_of(&branch, card), Some(ZoneType::Library));
    }
}

/// Claim Territory finds up to two basic Forests, then its caster chooses
/// which one enters tapped; the other goes to hand, and the Omen shuffles
/// into the library. Bloomvine Regent gains 3 life as it or another Dragon
/// enters.
#[test]
fn bloomvine_regent_gains_life_for_dragons_and_claim_territory_splits_two_forests() {
    use crate::support::{
        game::{five_color_setup, move_from_library},
        inspect::hand,
        play::cast_profile,
    };
    use managym::state::card::SpellProfile;
    let mut s = five_color_setup(&["Bloomvine Regent", "Twinmaw Stormbrood"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let regent = move_from_library(&mut s, 0, "Bloomvine Regent", ZoneType::Hand);
    s.set_player_mana_pool(0, "2G");
    cast_profile(&mut s, regent, SpellProfile::Omen);
    resolve_search(&mut s);
    let forests = offered_cards(&s);
    assert!(forests.len() >= 2);
    assert!(forests
        .iter()
        .all(|id| s.game().state[*id].name == "Forest"));
    select_card(&mut s, forests[0]);
    select_card(&mut s, forests[1]);
    // Both found; now choose the one that enters tapped.
    let found = offered_cards(&s);
    assert_eq!(found.len(), 2, "{:?}", s.action_space());
    select_card(&mut s, found[1]);
    settle(&mut s);
    let battlefield = s.battlefield_permanents_named(0, "Forest");
    assert_eq!(battlefield.len(), 1);
    assert!(
        s.game().state.permanents[battlefield[0]]
            .as_ref()
            .unwrap()
            .tapped
    );
    assert_eq!(
        s.game().state.permanent_of(now(&s, found[1])),
        Some(battlefield[0])
    );
    assert_eq!(hand(&s, 0), [now(&s, found[0])]);
    assert_eq!(
        s.game().state.zones.zone_of(now(&s, regent)),
        Some(ZoneType::Library),
        "the Omen shuffles itself"
    );

    let mut s = five_color_setup(&["Bloomvine Regent", "Twinmaw Stormbrood"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let life = s.life(0);
    let regent = move_from_library(&mut s, 0, "Bloomvine Regent", ZoneType::Hand);
    cast_profile(&mut s, regent, SpellProfile::Front);
    settle(&mut s);
    assert_eq!(s.life(0), life + 3);
    let dragon = move_from_library(&mut s, 0, "Twinmaw Stormbrood", ZoneType::Hand);
    cast_profile(&mut s, dragon, SpellProfile::Front);
    settle(&mut s);
    // Twinmaw's own enter trigger gains 5 more.
    assert_eq!(s.life(0), life + 3 + 3 + 5);
}

#[test]
fn bloomvine_regent_triggers_for_each_dragon_entering_alongside_it() {
    use crate::support::{
        game::{plant_in_graveyard, response_priority_setup},
        play::cast,
    };

    let mut s = response_priority_setup(&[
        "Rise of the Dark Realms",
        "Bloomvine Regent",
        "Scavenger Regent",
        "Gray Ogre",
    ]);
    plant_in_graveyard(&mut s, 0, "Bloomvine Regent");
    plant_in_graveyard(&mut s, 1, "Scavenger Regent");
    plant_in_graveyard(&mut s, 1, "Gray Ogre");
    cast(&mut s, "Rise of the Dark Realms");
    settle(&mut s);
    s.assert_life(0, 26);
    for name in ["Bloomvine Regent", "Scavenger Regent", "Gray Ogre"] {
        assert_eq!(s.battlefield_permanents_named(0, name).len(), 1);
    }
}

fn resolve_search(s: &mut crate::support::game::Scenario) {
    s.pass_priority();
    s.pass_priority();
}

// --- Harmonize (CR 702.180) -------------------------------------------------

/// Cast `card` from the graveyard and tap `creature` for harmonize, or decline.
/// With one legal option the engine takes it without asking.
fn harmonize(s: &mut Scenario, card: ObjectId, creature: Option<ObjectId>) {
    cast_card(s, card);
    answer_harmonize(s, creature);
}

fn answer_harmonize(s: &mut Scenario, creature: Option<ObjectId>) {
    if !matches!(
        s.game().pending_choice,
        Some(PendingChoice::HarmonizeTap { .. })
    ) {
        return;
    }
    choose(s, |action| match action {
        Action::SelectCard { object, .. } => Some(*object) == creature,
        Action::Decline { .. } => creature.is_none(),
        _ => false,
    });
}

/// A graveyard `spell` for the first seat beside `creatures`, funded by `pool`.
fn harmonize_board(
    spell: &str,
    creatures: &[&str],
    pool: &str,
) -> (Scenario, ObjectId, Vec<(PermanentId, ObjectId)>) {
    // Gray Ogre is in every library, for tests that add one.
    let mut names = vec![spell, "Gray Ogre"];
    names.extend(creatures.iter().filter(|name| **name != "Gray Ogre"));
    let mut s = five_color_unfunded_setup(&names);
    let creatures = creatures
        .iter()
        .map(|name| {
            let permanent = s.force_permanent_on_battlefield(0, name);
            (permanent, card_of(&s, permanent))
        })
        .collect();
    let card = plant_in_graveyard(&mut s, 0, spell);
    let card = now(&s, card);
    s.set_player_mana_pool(0, pool);
    s.game_mut().scenario_refresh_priority().unwrap();
    (s, card, creatures)
}

/// CR 702.180a-b: Channeled Dragonfire's {5}{R}{R} falls by the tapped
/// creature's power, summoning sick or not, and the spell is exiled.
#[test]
fn channeled_dragonfire_harmonizes_with_and_without_a_tap() {
    // Gray Ogre (2/2): {3}{R}{R}, offered only through the tap.
    let (mut s, card, creatures) = harmonize_board("Channeled Dragonfire", &["Gray Ogre"], "RRCCC");
    let (ogre, ogre_card) = creatures[0];
    assert!(can_cast(&s, card));
    harmonize(&mut s, card, Some(ogre_card));
    target_opponent(&mut s);
    assert!(tapped(&s, ogre));
    assert_eq!(top_spell(&s).spent.total(), 5);
    assert_eq!(
        top_spell(&s)
            .spent
            .contributed(How::Tapped, Toward::Harmonize)
            .count(),
        1
    );
    settle(&mut s);
    s.assert_life(1, 18);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));

    // With the full cost in the pool the tap is a choice.
    let (mut s, card, creatures) =
        harmonize_board("Channeled Dragonfire", &["Gray Ogre"], "RRCCCCC");
    let (ogre, _) = creatures[0];
    cast_card(&mut s, card);
    let frame = s.game().semantic_decision_frame().unwrap();
    let labels: Vec<_> = frame.offers.iter().map(|o| o.label.as_str()).collect();
    assert!(
        labels.contains(&"Tap Gray Ogre for harmonize (reduce by {2})"),
        "{labels:?}"
    );
    assert!(labels.contains(&"Don't tap a creature for harmonize"));
    s.assert_exact_restore(|s| answer_harmonize(s, None));
    target_opponent(&mut s);
    assert!(!tapped(&s, ogre));
    assert_eq!(top_spell(&s).spent.total(), 7);
}

/// Choosing which mana to spend projects the whole cast, tapped creature
/// included, and every token of it stays inside the policy vocabulary.
#[test]
fn harmonize_tap_projects_while_mana_is_chosen() {
    let (mut s, card, creatures) =
        harmonize_board("Channeled Dragonfire", &["Gray Ogre"], "RRWUBGC");
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Manual;
    s.game_mut().scenario_refresh_priority().unwrap();
    harmonize(&mut s, card, Some(creatures[0].1));
    let mut chose_mana = false;
    for _ in 0..12 {
        s.game().capture_decision(PlayerId(0), 0).unwrap();
        if s.action_space().kind == ActionSpaceKind::Priority {
            break;
        }
        chose_mana |= s
            .game()
            .semantic_decision_frame()
            .is_ok_and(|f| f.offers.iter().any(|o| o.label.starts_with("Spend ")));
        choose(&mut s, |a| !matches!(a, Action::Decline { .. }));
    }
    assert!(chose_mana);
}

/// A harmonize reduction is generic only (CR 702.180a): {R}{R} remain.
#[test]
fn harmonize_never_reduces_colored_pips() {
    let (s, card, _) = harmonize_board("Channeled Dragonfire", &["Craw Wurm"], "RCCCCC");
    assert!(!can_cast(&s, card));
    let (mut s, card, creatures) = harmonize_board("Channeled Dragonfire", &["Craw Wurm"], "RR");
    harmonize(&mut s, card, Some(creatures[0].1));
    target_opponent(&mut s);
    assert_eq!(top_spell(&s).spent.total(), 2);
}

/// CR 601.2g-h, 702.180b: the creature tapped for harmonize makes no mana.
/// Llanowar Elves is worth {1} to this cost either way, never {2}.
#[test]
fn harmonize_tap_cannot_also_pay_with_mana() {
    let (s, card, _) = harmonize_board("Channeled Dragonfire", &["Llanowar Elves"], "RRCCC");
    assert!(!can_cast(&s, card));
}

/// Two 1/1s are worth different taps when one of them makes mana: the Elves pay
/// {1} and the Goblin's tap takes off the last one.
#[test]
fn harmonize_tells_a_mana_creature_from_another_of_equal_power() {
    for creatures in [
        ["Llanowar Elves", "Raging Goblin"],
        ["Raging Goblin", "Llanowar Elves"],
    ] {
        let (mut s, card, permanents) =
            harmonize_board("Channeled Dragonfire", &creatures, "RRCCC");
        assert!(!can_cast(&s, card), "the Elves are summoning sick");
        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::Main);
        s.set_player_mana_pool(0, "RRCCC");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(can_cast(&s, card));
        let goblin = creatures
            .iter()
            .position(|c| *c == "Raging Goblin")
            .unwrap();
        let (goblin, goblin_card) = permanents[goblin];
        harmonize(&mut s, card, Some(goblin_card));
        target_opponent(&mut s);
        assert!(tapped(&s, goblin));
    }
}

/// CR 601.2f: Thalia's increase applies before the reduction, so her own two
/// power takes {5}{U} plus {1} down to {4}{U}.
#[test]
fn harmonize_reduces_after_cost_increases() {
    let (mut s, card, creatures) =
        harmonize_board("Ureni's Rebuff", &["Thalia, Guardian of Thraben"], "UCCCC");
    let (thalia, thalia_card) = creatures[0];
    harmonize(&mut s, card, Some(thalia_card));
    choose(&mut s, |a| matches!(a, Action::ChooseTarget { .. }));
    assert_eq!(top_spell(&s).spent.total(), 5);
    assert!(tapped(&s, thalia));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
}

/// CR 702.180a: a countered harmonize spell is exiled, and sorcery timing
/// still holds.
#[test]
fn countered_harmonize_spell_is_exiled() {
    let mut s = five_color_unfunded_setup(&["Unending Whisper", "Counterspell"]);
    let card = plant_in_graveyard(&mut s, 0, "Unending Whisper");
    let card = now(&s, card);
    let counter = move_to_hand(&mut s, "Counterspell");
    s.set_player_mana_pool(0, "UCCCCC");
    s.game_mut().scenario_refresh_priority().unwrap();
    harmonize(&mut s, card, None);
    let spell = top_spell(&s).object;
    s.set_player_mana_pool(0, "UU");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, counter);
    choose(
        &mut s,
        |action| matches!(action, Action::ChooseTarget { target: Target::StackSpell(object), .. } if *object == spell),
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Exile));
}

#[test]
fn unending_whisper_is_a_sorcery_from_the_graveyard() {
    let (mut s, card, _) = harmonize_board("Unending Whisper", &[], "UCCCCC");
    let hand = hand(&s, 0).len();
    harmonize(&mut s, card, None);
    settle(&mut s);
    assert_eq!(self::hand(&s, 0).len(), hand + 1);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));

    let mut s = response_priority_setup(&["Unending Whisper"]);
    let card = plant_in_graveyard(&mut s, 1, "Unending Whisper");
    let card = now(&s, card);
    s.set_player_mana_pool(1, "UCCCCC");
    s.pass_priority();
    assert!(!can_cast(&s, card));
}

#[test]
fn winternight_stories_discards_a_creature_or_two_cards() {
    let (mut s, card, _) = harmonize_board("Winternight Stories", &[], "UCCCC");
    force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let before = hand(&s, 0).len();
    harmonize(&mut s, card, None);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert!(hand(&s, 0).len() >= before + 1);
}

#[test]
fn mammoth_bellow_harmonizes_an_elephant() {
    let (mut s, card, creatures) = harmonize_board("Mammoth Bellow", &["Craw Wurm"], "URG");
    harmonize(&mut s, card, Some(creatures[0].1));
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Elephant Token").len(), 1);
}

/// The announced X counts the reduction (CR 601.2f): {G}{G}{G}{G} and a
/// four-power creature reach X = 4.
#[test]
fn natures_rhythm_x_counts_the_harmonize_reduction() {
    let (mut s, card, creatures) = harmonize_board("Nature's Rhythm", &["Hill Giant"], "GGGGC");
    cast_card(&mut s, card);
    choose_mode(&mut s, 4);
    answer_harmonize(&mut s, Some(creatures[0].1));
    assert_eq!(top_spell(&s).x, 4);
    assert_eq!(top_spell(&s).spent.total(), 5);
}

#[test]
fn roamers_routine_harmonizes_a_tapped_basic_land() {
    let (mut s, card, creatures) = harmonize_board("Roamer's Routine", &["Craw Wurm"], "G");
    let lands = s.battlefield_permanents_named(0, "Forest").len();
    harmonize(&mut s, card, Some(creatures[0].1));
    resolve_top(&mut s);
    let forest = library_card(&s, 0, "Forest");
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == forest),
    );
    settle(&mut s);
    let forests = s.battlefield_permanents_named(0, "Forest");
    assert_eq!(forests.len(), lands + 1);
    assert!(forests.iter().any(|&id| tapped(&s, id)));
}

/// Ruling: with one of two targets gone, the other keeps its one counter.
#[test]
fn synchronized_charge_divides_and_grants_vigilance_and_trample() {
    for lose_one in [false, true] {
        let (mut s, card, creatures) = harmonize_board(
            "Synchronized Charge",
            &["Gray Ogre", "Hill Giant", "Craw Wurm"],
            "G",
        );
        let (ogre, giant) = (creatures[0].0, creatures[1].0);
        harmonize(&mut s, card, Some(creatures[2].1));
        for id in [ogre, giant] {
            choose(
                &mut s,
                |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == id),
            );
        }
        // Each of two targets takes one counter, so nothing else is asked.
        if lose_one {
            let object = card_of(&s, ogre);
            move_card(&mut s, object, ZoneType::Graveyard);
        }
        settle(&mut s);
        assert_eq!(counters_of(&s, giant, CounterKind::PlusOnePlusOne), 1);
        assert!(keywords(&s, giant).has(Keyword::Vigilance));
        assert!(keywords(&s, giant).has(Keyword::Trample));
    }
}

#[test]
fn ureni_s_rebuff_returns_a_creature() {
    let (mut s, card, creatures) = harmonize_board("Ureni's Rebuff", &["Craw Wurm"], "U");
    let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
    harmonize(&mut s, card, Some(creatures[0].1));
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == victim),
    );
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
}

#[test]
fn wild_ride_pumps_and_hastes() {
    let (mut s, card, creatures) = harmonize_board("Wild Ride", &["Gray Ogre", "Hill Giant"], "RC");
    let ogre = creatures[0].0;
    harmonize(&mut s, card, Some(creatures[1].1));
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == ogre),
    );
    settle(&mut s);
    assert_eq!(observed(&s, ogre).power, 5);
    assert!(keywords(&s, ogre).has(Keyword::Haste));
}

/// "When you discard a nonland card this way": the damage target is chosen
/// only then, and a discarded land deals nothing.
#[test]
fn glacial_dragonhunt_deals_damage_only_for_a_nonland_discard() {
    for (discard, dies) in [("Gray Ogre", true), ("Mountain", false)] {
        let (mut s, card, creatures) = harmonize_board("Glacial Dragonhunt", &["Craw Wurm"], "UR");
        let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let chosen = force_new_card_in_hand(&mut s, 0, discard);
        harmonize(&mut s, card, Some(creatures[0].1));
        resolve_top(&mut s);
        select_card(&mut s, chosen);
        if dies {
            choose(
                &mut s,
                |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == victim),
            );
        }
        settle(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(1, "Gray Ogre").is_empty(),
            dies,
            "{discard}"
        );
    }
}

/// Songcrafter Mage grants harmonize at the card's mana cost (CR 702.180a),
/// beside any printed harmonize, until end of turn.
#[test]
fn songcrafter_mage_grants_harmonize_beside_the_printed_one() {
    let mut s = five_color_unfunded_setup(&["Songcrafter Mage", "Unending Whisper"]);
    let whisper = plant_in_graveyard(&mut s, 0, "Unending Whisper");
    let whisper = now(&s, whisper);
    enter_and_settle(&mut s, "Songcrafter Mage");
    s.set_player_mana_pool(0, "UCCCCC");
    s.game_mut().scenario_refresh_priority().unwrap();
    let routes = s
        .action_space()
        .actions
        .iter()
        .filter(|a| matches!(a, Action::CastSpell { object, .. } if *object == whisper))
        .count();
    assert_eq!(routes, 2);
    let mage = s.battlefield_permanents_named(0, "Songcrafter Mage")[0];
    choose(
        &mut s,
        |a| matches!(a, Action::CastSpell { object, route: Some(PlayRoute::Grant(_)), .. } if *object == whisper),
    );
    let mage_card = card_of(&s, mage);
    answer_harmonize(&mut s, Some(mage_card));
    // {U} less nothing: the granted cost is the mana cost and has no generic.
    assert_eq!(top_spell(&s).spent.total(), 1);
    settle(&mut s);
    assert_eq!(zone_of(&s, whisper), Some(ZoneType::Exile));
}

fn spirits(s: &Scenario, player: usize) -> Vec<(i32, i32)> {
    s.battlefield_permanents_named(player, "Spirit Token")
        .into_iter()
        .map(|spirit| (observed(s, spirit).power, observed(s, spirit).toughness))
        .collect()
}

/// Put `name` onto the battlefield and its triggers onto the stack.
fn enter_with_triggers_stacked(s: &mut Scenario, name: &str) -> PermanentId {
    let permanent = enter_battlefield(s, name);
    stack_triggers(s);
    permanent
}

fn stack_triggers(s: &mut Scenario) {
    s.game_mut().scenario_refresh_priority().unwrap();
    if !s.game().state.pending_triggers.is_empty() {
        s.pass_priority();
    }
}

fn plus_one(s: &Scenario, permanent: PermanentId) -> i32 {
    counters_of(s, permanent, CounterKind::PlusOnePlusOne)
}

/// CR 701.63a: as the ability resolves its controller picks N counters or an
/// N/N Spirit, with no priority between the choice and the result.
#[test]
fn enters_endure_offers_counters_or_a_spirit() {
    for (name, amount) in [
        ("Fortress Kin-Guard", 1),
        ("Kin-Tree Nurturer", 1),
        ("Sandskitter Outrider", 2),
        ("Inspirited Vanguard", 2),
        ("Dusyut Earthcarver", 3),
    ] {
        for mode in [0, 1] {
            let mut s = five_color_unfunded_setup(&[name]);
            let creature = enter_with_triggers_stacked(&mut s, name);
            resolve_top(&mut s);
            let labels = offer_labels(&s);
            let noun = if amount == 1 { "counter" } else { "counters" };
            assert_eq!(labels[0], format!("Put {amount} +1/+1 {noun} on {name}"));
            assert_eq!(
                labels[1],
                format!("Create a {amount}/{amount} Spirit token")
            );
            choose_mode(&mut s, mode);
            assert!(s.game().state.suspended_decision.is_none(), "{name}");
            let (counters, tokens) = if mode == 0 {
                (amount, vec![])
            } else {
                (0, vec![(amount, amount)])
            };
            assert_eq!(plus_one(&s, creature), counters, "{name}");
            assert_eq!(spirits(&s, 0), tokens, "{name}");
        }
    }
}

/// A creature that left, even one that came back, can't get the counters, so
/// its controller just gets the Spirit (CR 400.7, 701.63a).
#[test]
fn a_departed_or_returned_creature_endures_as_a_spirit_without_a_choice() {
    let mut s = five_color_unfunded_setup(&["Fortress Kin-Guard"]);
    let first = enter_with_triggers_stacked(&mut s, "Fortress Kin-Guard");
    let card = card_of(&s, first);
    let card = move_card(&mut s, card, ZoneType::Graveyard);
    move_card(&mut s, card, ZoneType::Battlefield);
    stack_triggers(&mut s);
    // The returned creature's own trigger asks; the first one's does not.
    resolve_top(&mut s);
    choose_mode(&mut s, 0);
    resolve_top(&mut s);
    assert_eq!(spirits(&s, 0), [(1, 1)]);
    let second = s.battlefield_permanents_named(0, "Fortress Kin-Guard")[0];
    assert_eq!(plus_one(&s, second), 1);
}

/// "Can't have counters put on it" leaves only the Spirit.
#[test]
fn a_creature_that_cannot_get_counters_endures_as_a_spirit() {
    let mut s =
        five_color_unfunded_setup(&["Anafenza, Unyielding Lineage", "Blossombind", "Gray Ogre"]);
    let anafenza = s.force_permanent_on_battlefield(0, "Anafenza, Unyielding Lineage");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let bind = force_new_card_in_hand(&mut s, 0, "Blossombind");
    s.set_player_mana_pool(0, "UU");
    cast_card(&mut s, bind);
    assert!(s.choose_target(Target::Permanent(anafenza)));
    settle(&mut s);
    let ogre = card_of(&s, ogre);
    move_card(&mut s, ogre, ZoneType::Graveyard);
    stack_triggers(&mut s);
    resolve_top(&mut s);
    assert!(s.game().state.suspended_decision.is_none());
    assert_eq!(spirits(&s, 0), [(2, 2)]);
    assert_eq!(plus_one(&s, anafenza), 0);
}

/// Wizards ruling: Anafenza dying with other creatures still triggers for
/// each of them, and each makes a Spirit.
#[test]
fn anafenza_dying_with_others_makes_a_spirit_for_each() {
    let mut s = five_color_unfunded_setup(&[
        "Anafenza, Unyielding Lineage",
        "Gray Ogre",
        "Hill Giant",
        "Day of Judgment",
    ]);
    for name in ["Anafenza, Unyielding Lineage", "Gray Ogre", "Hill Giant"] {
        s.force_permanent_on_battlefield(0, name);
    }
    let wrath = force_new_card_in_hand(&mut s, 0, "Day of Judgment");
    s.set_player_mana_pool(0, "WWCC");
    cast_card(&mut s, wrath);
    settle(&mut s);
    assert_eq!(spirits(&s, 0), [(2, 2), (2, 2)]);
}

#[test]
fn descendant_of_storms_endures_only_when_paid() {
    for pay in [true, false] {
        let mut s = five_color_unfunded_setup(&["Descendant of Storms"]);
        let descendant = s.force_permanent_on_battlefield(0, "Descendant of Storms");
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        clear_summoning_sickness(&mut s, descendant);
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, descendant);
        s.set_player_mana_pool(0, "WWCC");
        resolve_top(&mut s);
        if pay {
            choose(&mut s, |a| !matches!(a, Action::Decline { .. }));
            choose_mode(&mut s, 0);
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        assert_eq!(plus_one(&s, descendant), i32::from(pay));
        assert!(spirits(&s, 0).is_empty());
        assert!(s.game().state.suspended_decision.is_none(), "offered once");
    }
}

#[test]
fn sinkhole_surveyor_and_inspirited_vanguard_endure_when_attacking() {
    for (name, amount, life) in [("Sinkhole Surveyor", 1, 19), ("Inspirited Vanguard", 2, 20)] {
        let mut s = five_color_unfunded_setup(&[name]);
        let attacker = s.force_permanent_on_battlefield(0, name);
        clear_summoning_sickness(&mut s, attacker);
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, attacker);
        resolve_top(&mut s);
        choose_mode(&mut s, 1);
        assert_eq!(spirits(&s, 0), [(amount, amount)], "{name}");
        assert_eq!(s.life(0), life, "{name}");
    }
}

/// "Pay X life" is announced with {X} and can't exceed the life total (CR
/// 119.4). Enduring 0 does nothing at all (CR 701.63b).
#[test]
fn krumar_initiate_pays_x_life_and_endures_x() {
    for (x, mode) in [(0, 0), (2, 0), (2, 1)] {
        let mut s = five_color_unfunded_setup(&["Krumar Initiate"]);
        let initiate = s.force_permanent_on_battlefield(0, "Krumar Initiate");
        clear_summoning_sickness(&mut s, initiate);
        s.game_mut().state.players[0].life = 3;
        s.set_player_mana_pool(0, "BCCCCCCCC");
        activate(&mut s, initiate, 0);
        let offered: Vec<_> = s
            .action_space()
            .actions
            .iter()
            .filter_map(|a| match a {
                Action::ChooseMode { mode, .. } => Some(*mode),
                _ => None,
            })
            .collect();
        assert_eq!(offered, [0, 1, 2, 3]);
        choose_mode(&mut s, x);
        pay_rest(&mut s);
        assert_eq!(s.life(0), 3 - x as i32);
        resolve_top(&mut s);
        if x == 0 {
            assert!(s.game().state.suspended_decision.is_none());
        } else {
            choose_mode(&mut s, mode);
        }
        let (counters, tokens) = match (x, mode) {
            (0, _) => (0, vec![]),
            (_, 0) => (2, vec![]),
            _ => (0, vec![(2, 2)]),
        };
        assert_eq!(plus_one(&s, initiate), counters);
        assert_eq!(spirits(&s, 0), tokens);
    }
}

/// Warden of the Grove counts every kind of counter on itself as the ability
/// resolves, using its last ones if it has left, and the entering creature
/// does the enduring.
#[test]
fn warden_of_the_grove_makes_the_entering_creature_endure_its_counters() {
    for departed in [false, true] {
        let mut s = five_color_unfunded_setup(&["Warden of the Grove", "Gray Ogre"]);
        let warden = s.force_permanent_on_battlefield(0, "Warden of the Grove");
        for kind in [CounterKind::PlusOnePlusOne, CounterKind::Stun] {
            s.game_mut().state.permanents[warden]
                .as_mut()
                .unwrap()
                .counters
                .change(kind, 1);
        }
        let ogre = enter_with_triggers_stacked(&mut s, "Gray Ogre");
        if departed {
            let warden = card_of(&s, warden);
            move_card(&mut s, warden, ZoneType::Graveyard);
            stack_triggers(&mut s);
        }
        resolve_top(&mut s);
        choose_mode(&mut s, 0);
        assert_eq!(plus_one(&s, ogre), 2, "departed={departed}");
    }
}

/// With no counters on the Warden the new creature endures 0: nothing.
#[test]
fn warden_of_the_grove_without_counters_does_nothing_until_its_end_step() {
    let mut s = five_color_unfunded_setup(&["Warden of the Grove", "Gray Ogre"]);
    let warden = s.force_permanent_on_battlefield(0, "Warden of the Grove");
    let ogre = enter_with_triggers_stacked(&mut s, "Gray Ogre");
    resolve_top(&mut s);
    assert!(s.game().state.suspended_decision.is_none());
    assert_eq!(plus_one(&s, ogre), 0);
    assert!(spirits(&s, 0).is_empty());
    s.advance_to_active_step(0, StepKind::End);
    resolve_top(&mut s);
    assert_eq!(plus_one(&s, warden), 1);
}

/// The enduring creature's controller chooses and gets the Spirit, even when
/// that isn't the player whose Warden told it to (CR 701.63a).
#[test]
fn endure_is_chosen_by_the_enduring_creature_s_controller() {
    for mode in [0, 1] {
        let mut s = five_color_unfunded_setup(&["Warden of the Grove", "Gray Ogre"]);
        let warden = s.force_permanent_on_battlefield(0, "Warden of the Grove");
        s.game_mut().state.permanents[warden]
            .as_mut()
            .unwrap()
            .counters
            .change(CounterKind::PlusOnePlusOne, 1);
        let ogre = enter_with_triggers_stacked(&mut s, "Gray Ogre");
        s.game_mut().state.permanents[ogre]
            .as_mut()
            .unwrap()
            .controller = PlayerId(1);
        resolve_top(&mut s);
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        choose_mode(&mut s, mode);
        assert_eq!(plus_one(&s, ogre), i32::from(mode == 0));
        assert_eq!(spirits(&s, 1).len(), mode);
        assert!(spirits(&s, 0).is_empty());
    }
}

fn warriors(s: &Scenario, player: usize) -> Vec<PermanentId> {
    s.battlefield_permanents_named(player, "Warrior Token")
}

/// Declare `permanent` as the only attacker, stopping with its trigger stacked.
fn declare(s: &mut Scenario, permanent: PermanentId) {
    clear_summoning_sickness(s, permanent);
    pass_until(s, ActionSpaceKind::DeclareAttacker);
    attack_with(s, permanent);
}

fn to_end_step_sacrifice(s: &mut Scenario) {
    s.advance_to_step(StepKind::End);
    resolve_top(s);
}

/// Mobilize N (CR 702.181a): N tapped and attacking 1/1 red Warriors, sacrificed
/// at the beginning of the next end step.
#[test]
fn mobilize_creates_attacking_warriors_and_sacrifices_them_at_the_end_step() {
    for (name, count) in [
        ("Dragonback Lancer", 1),
        ("Dalkovan Packbeasts", 3),
        ("Nightblade Brigade", 1),
        ("Shock Brigade", 1),
        ("Stadium Headliner", 1),
        ("Voice of Victory", 2),
        ("Bone-Cairn Butcher", 2),
        ("Zurgo's Vanguard", 1),
        ("Venerated Stormsinger", 1),
        ("Reigning Victor", 1),
    ] {
        let mut s = five_color_unfunded_setup(&[name]);
        let attacker = s.force_permanent_on_battlefield(0, name);
        declare(&mut s, attacker);
        resolve_top(&mut s);
        let tokens = warriors(&s, 0);
        assert_eq!(tokens.len(), count, "{name}");
        for &token in &tokens {
            assert!(tapped(&s, token), "{name}");
            let combat = s.game().state.combat.as_ref().unwrap();
            assert!(combat.defender(token).is_some(), "{name}");
        }
        to_end_step_sacrifice(&mut s);
        assert!(warriors(&s, 0).is_empty(), "{name}");
    }
}

/// Wizards ruling: X is counted once, as the Mobilize ability resolves.
#[test]
fn avenger_of_the_fallen_counts_creature_cards_as_mobilize_resolves() {
    let mut s = five_color_unfunded_setup(&["Avenger of the Fallen", "Gray Ogre", "Hill Giant"]);
    let avenger = s.force_permanent_on_battlefield(0, "Avenger of the Fallen");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    declare(&mut s, avenger);
    plant_in_graveyard(&mut s, 0, "Hill Giant");
    resolve_top(&mut s);
    assert_eq!(warriors(&s, 0).len(), 2);
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    assert_eq!(warriors(&s, 0).len(), 2);
}

#[test]
fn bone_cairn_butcher_gives_only_attacking_tokens_deathtouch() {
    let mut s = five_color_unfunded_setup(&["Bone-Cairn Butcher"]);
    let butcher = s.force_permanent_on_battlefield(0, "Bone-Cairn Butcher");
    declare(&mut s, butcher);
    resolve_top(&mut s);
    let token = warriors(&s, 0)[0];
    assert!(keywords(&s, token).has(Keyword::Deathtouch));
    assert!(!keywords(&s, butcher).has(Keyword::Deathtouch));
    s.advance_to_step(StepKind::PostcombatMain);
    assert!(!keywords(&s, token).has(Keyword::Deathtouch));
}

#[test]
fn voice_of_victory_stops_opposing_spells_only_during_your_turn() {
    let mut s = five_color_unfunded_setup(&["Voice of Victory", "Lightning Strike"]);
    s.force_permanent_on_battlefield(0, "Voice of Victory");
    let strike = force_new_card_in_hand(&mut s, 1, "Lightning Strike");
    s.set_player_mana_pool(1, "RC");
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert!(!can_cast(&s, strike));
}

#[test]
fn zurgos_vanguard_power_counts_creatures_you_control() {
    let mut s = five_color_unfunded_setup(&["Zurgo's Vanguard", "Gray Ogre"]);
    let vanguard = s.force_permanent_on_battlefield(0, "Zurgo's Vanguard");
    assert_eq!(observed(&s, vanguard).power, 1);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert_eq!(observed(&s, vanguard).power, 2);
    declare(&mut s, vanguard);
    resolve_top(&mut s);
    assert_eq!(observed(&s, vanguard).power, 3);
}

#[test]
fn venerated_stormsinger_drains_for_itself_and_each_other_creature() {
    let mut s =
        five_color_unfunded_setup(&["Venerated Stormsinger", "Gray Ogre", "Day of Judgment"]);
    for name in ["Venerated Stormsinger", "Gray Ogre"] {
        s.force_permanent_on_battlefield(0, name);
    }
    let wrath = force_new_card_in_hand(&mut s, 0, "Day of Judgment");
    s.set_player_mana_pool(0, "WWCC");
    cast_card(&mut s, wrath);
    settle(&mut s);
    assert_eq!((s.life(0), s.life(1)), (22, 18));
}

#[test]
fn nightblade_brigade_surveils_as_it_enters() {
    let mut s = five_color_unfunded_setup(&["Nightblade Brigade"]);
    enter_with_triggers_stacked(&mut s, "Nightblade Brigade");
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
}

/// Mana value 6, paid here with one mana of each color (CR 107.4e).
#[test]
fn reigning_victor_pumps_a_creature_and_makes_it_indestructible() {
    let mut s = five_color_unfunded_setup(&["Reigning Victor", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let victor = force_new_card_in_hand(&mut s, 0, "Reigning Victor");
    s.set_player_mana_pool(0, "WBR");
    cast_card(&mut s, victor);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    assert_eq!(observed(&s, ogre).power, 3);
    assert!(keywords(&s, ogre).has(Keyword::Indestructible));
}

/// Wizards ruling: the creature count is read as the ability resolves.
#[test]
fn stadium_headliner_counts_creatures_as_its_sacrifice_ability_resolves() {
    let mut s = five_color_unfunded_setup(&["Stadium Headliner", "Gray Ogre", "Hill Giant"]);
    let headliner = s.force_permanent_on_battlefield(0, "Stadium Headliner");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.set_player_mana_pool(0, "RC");
    activate(&mut s, headliner, 0);
    assert!(s.choose_target(Target::Permanent(giant)));
    pay_rest(&mut s);
    assert!(warriors(&s, 0).is_empty());
    let ogre = card_of(&s, ogre);
    move_card(&mut s, ogre, ZoneType::Graveyard);
    resolve_top(&mut s);
    assert_eq!(s.game().state.permanents[giant].as_ref().unwrap().damage, 0);
}

/// Wizards ruling: each Warrior picks its own player or planeswalker, and
/// entering attacking isn't attacking (CR 508.4), so it triggers nothing.
#[test]
fn mobilized_warriors_choose_defenders_separately() {
    let mut s = five_color_unfunded_setup(&["Voice of Victory", "Chandra, Torch of Defiance"]);
    let voice = s.force_permanent_on_battlefield(0, "Voice of Victory");
    let chandra = s.force_permanent_on_battlefield(1, "Chandra, Torch of Defiance");
    s.game_mut().state.permanents[chandra]
        .as_mut()
        .unwrap()
        .counters
        .change(CounterKind::Loyalty, 4);
    declare_at_player(&mut s, voice);
    resolve_top(&mut s);
    for first in [true, false] {
        let offers = &s.action_space().actions;
        assert_eq!(offers.len(), 2, "{offers:?}");
        s.step_action(usize::from(first));
    }
    let combat = s.game().state.combat.as_ref().unwrap();
    let tokens = warriors(&s, 0);
    assert_ne!(combat.defender(tokens[0]), combat.defender(tokens[1]));
    assert!(s.game().state.stack_objects.is_empty());
}

fn declare_at_player(s: &mut Scenario, permanent: PermanentId) {
    clear_summoning_sickness(s, permanent);
    pass_until(s, ActionSpaceKind::DeclareAttacker);
    choose(
        s,
        |a| matches!(a, Action::DeclareAttacker { permanent: p, attack: Some(AttackTarget::Player(_)), .. } if *p == permanent),
    );
}

/// Zurgo with two mobilized Warriors, their attack over.
fn zurgo_mobilized(extra: &[&str]) -> (Scenario, PermanentId) {
    let mut names = vec!["Zurgo, Thunder's Decree"];
    names.extend(extra);
    let mut s = five_color_unfunded_setup(&names);
    let zurgo = s.force_permanent_on_battlefield(0, "Zurgo, Thunder's Decree");
    declare(&mut s, zurgo);
    resolve_top(&mut s);
    (s, zurgo)
}

/// During your end step Warrior tokens can't be sacrificed (CR 101.2), so the
/// Mobilize trigger does nothing; the next turn they can be.
#[test]
fn zurgo_keeps_mobilized_warriors_through_the_end_step() {
    let (mut s, _) = zurgo_mobilized(&["Tribute to Hunger"]);
    to_end_step_sacrifice(&mut s);
    assert_eq!(warriors(&s, 0).len(), 2);
    s.advance_to_active_step(1, StepKind::Main);
    let edict = force_new_card_in_hand(&mut s, 1, "Tribute to Hunger");
    s.set_player_mana_pool(1, "BCC");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, edict);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    resolve_top(&mut s);
    // Beside Zurgo, the identical Warriors are offered as one choice again.
    assert_eq!(s.action_space().actions.len(), 2);
}

#[test]
fn zurgo_warriors_are_not_a_payable_sacrifice() {
    let (mut s, zurgo) = zurgo_mobilized(&["Altar's Reap"]);
    to_end_step_sacrifice(&mut s);
    let reap = force_new_card_in_hand(&mut s, 0, "Altar's Reap");
    s.set_player_mana_pool(0, "BC");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, reap);
    // Zurgo was the only payable creature: the Warriors aren't offered.
    assert_eq!(s.action_space().actions.len(), 1);
    s.step_action(0);
    let zurgo_object = s.game().state.permanents[zurgo].as_ref();
    assert!(zurgo_object.is_none());
    assert_eq!(warriors(&s, 0).len(), 2);
}

#[test]
fn zurgo_leaving_before_the_trigger_resolves_loses_the_warriors() {
    let (mut s, zurgo) = zurgo_mobilized(&[]);
    s.advance_to_step(StepKind::End);
    let zurgo = card_of(&s, zurgo);
    move_card(&mut s, zurgo, ZoneType::Graveyard);
    resolve_top(&mut s);
    assert!(warriors(&s, 0).is_empty());
}

/// A later layer-6 "loses all abilities" removes the Warrior's granted one.
#[test]
fn a_warrior_that_loses_all_abilities_after_zurgo_is_sacrificed() {
    let (mut s, _) = zurgo_mobilized(&["Retro-Mutation"]);
    s.advance_to_step(StepKind::End);
    let token = warriors(&s, 0)[0];
    let aura = force_new_card_in_hand(&mut s, 0, "Retro-Mutation");
    s.set_player_mana_pool(0, "UCC");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, aura);
    assert!(s.choose_target(Target::Permanent(token)));
    resolve_top(&mut s);
    resolve_top(&mut s);
    assert_eq!(warriors(&s, 0).len(), 1);
}

// Behold (CR 701.4).

/// Choose what to behold: the first offer that isn't a decline.
fn behold_first(s: &mut Scenario) {
    choose(s, |a| !matches!(a, Action::Decline { .. }));
}

/// A five-color board at player 1's upkeep with a spell in player 0's hand.
fn exhale_off_turn(spell: &str, extra: &[&str]) -> (Scenario, ObjectId) {
    let mut names = vec![spell, "Hill Giant", "Shivan Dragon"];
    names.extend(extra);
    let mut s = five_color_unfunded_setup(&names);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.advance_to_active_step(1, StepKind::Upkeep);
    let card = force_new_card_in_hand(&mut s, 0, spell);
    (s, card)
}

fn pass_to_player_zero(s: &mut Scenario) {
    s.game_mut().scenario_refresh_priority().unwrap();
    if s.action_space().player != Some(PlayerId(0)) {
        s.take_action_by_type(ActionType::PriorityPassPriority);
    }
}

#[test]
fn molten_exhale_has_flash_only_by_beholding_a_dragon() {
    let (mut s, exhale) = exhale_off_turn("Molten Exhale", &[]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.set_player_mana_pool(0, "RR");
    pass_to_player_zero(&mut s);
    assert!(!can_cast(&s, exhale), "no Dragon to behold");

    let dragon = force_new_card_in_hand(&mut s, 0, "Shivan Dragon");
    let definition = s.game().state[dragon].definition_id.0;
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, exhale));
    cast_card(&mut s, exhale);
    assert!(s.choose_target(Target::Permanent(giant)));
    select_card(&mut s, dragon);
    assert_eq!(
        Observation::for_player(s.game(), PlayerId(1))
            .opponent
            .known_hand
            .get(&definition),
        Some(&1),
        "the beheld Dragon is revealed"
    );
    resolve_top(&mut s);
    assert!(s.game().state.permanents[giant].is_none());
}

#[test]
fn molten_exhale_needs_no_dragon_at_sorcery_timing() {
    let mut s = five_color_unfunded_setup(&["Molten Exhale", "Hill Giant"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.advance_to_active_step(0, StepKind::Main);
    let exhale = force_new_card_in_hand(&mut s, 0, "Molten Exhale");
    s.set_player_mana_pool(0, "RR");
    cast_card(&mut s, exhale);
    assert!(s.choose_target(Target::Permanent(giant)));
    resolve_top(&mut s);
    assert!(s.game().state.permanents[giant].is_none());
}

/// Ruling: "a Dragon was beheld" stays true if the Dragon leaves.
#[test]
fn osseous_exhale_remembers_the_beheld_dragon() {
    let mut s = five_color_unfunded_setup(&["Osseous Exhale", "Hill Giant", "Shivan Dragon"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let dragon = s.force_permanent_on_battlefield(0, "Shivan Dragon");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    clear_summoning_sickness(&mut s, giant);
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    choose(&mut s, |a| {
        matches!(
            a,
            Action::DeclareAttacker {
                attack: Some(_),
                ..
            }
        )
    });
    let exhale = force_new_card_in_hand(&mut s, 0, "Osseous Exhale");
    s.set_player_mana_pool(0, "WW");
    pass_to_player_zero(&mut s);
    let life = s.game().state.players[0].life;
    cast_card(&mut s, exhale);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert!(s.choose_target(Target::Permanent(giant)));
    behold_first(&mut s);
    let dragon = card_of(&s, dragon);
    move_card(&mut s, dragon, ZoneType::Graveyard);
    resolve_top(&mut s);
    assert!(s.game().state.permanents[giant].is_none());
    assert_eq!(s.game().state.players[0].life, life + 2);
}

#[test]
fn dispelling_exhale_asks_four_when_a_dragon_was_beheld() {
    for (behold, price) in [(false, 2), (true, 4)] {
        let (mut s, exhale) = exhale_off_turn("Dispelling Exhale", &[]);
        s.force_permanent_on_battlefield(0, "Shivan Dragon");
        let giant = force_new_card_in_hand(&mut s, 1, "Hill Giant");
        s.advance_to_active_step(1, StepKind::Main);
        s.set_player_mana_pool(1, "RRRRRRRR");
        s.set_player_mana_pool(0, "UU");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, giant);
        s.take_action_by_type(ActionType::PriorityPassPriority);
        let spell = top_spell(&s).object;
        cast_card(&mut s, exhale);
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }) == behold);
        // The only spell is the only target.
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::StackSpell(spell)));
        }
        if behold {
            behold_first(&mut s);
        }
        let held = s.game().state.players[1].mana_pool.total();
        resolve_top(&mut s);
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        pay_rest(&mut s);
        assert_eq!(held - s.game().state.players[1].mana_pool.total(), price);
    }
}

/// Behold a Dragon or pay {1}.
#[test]
fn caustic_exhale_pays_one_without_a_dragon() {
    for dragon in [false, true] {
        let (mut s, exhale) = exhale_off_turn("Caustic Exhale", &[]);
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        if dragon {
            s.force_permanent_on_battlefield(0, "Shivan Dragon");
        }
        s.set_player_mana_pool(0, "BB");
        pass_to_player_zero(&mut s);
        cast_card(&mut s, exhale);
        if dragon {
            // Behold a Dragon (mode 0) or pay {1}.
            choose_mode(&mut s, 0);
        }
        assert!(s.choose_target(Target::Permanent(giant)));
        settle(&mut s);
        assert!(s.game().state.permanents[giant].is_none());
        let left = s.game().state.players[0].mana_pool.total();
        assert_eq!(left, u16::from(dragon), "dragon {dragon}");
    }
}

#[test]
fn piercing_exhale_bites_and_surveils_when_a_dragon_was_beheld() {
    let mut s = five_color_unfunded_setup(&["Piercing Exhale", "Hill Giant", "Shivan Dragon"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let dragon = s.force_permanent_on_battlefield(0, "Shivan Dragon");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.advance_to_active_step(0, StepKind::Main);
    let exhale = force_new_card_in_hand(&mut s, 0, "Piercing Exhale");
    s.set_player_mana_pool(0, "GG");
    cast_card(&mut s, exhale);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert!(s.choose_target(Target::Permanent(dragon)));
    assert!(s.choose_target(Target::Permanent(giant)));
    behold_first(&mut s);
    resolve_top(&mut s);
    assert_eq!(
        s.action_space().kind,
        ActionSpaceKind::LookAndSelect,
        "surveil"
    );
    settle(&mut s);
    assert!(s.game().state.permanents[giant].is_none());
}

#[test]
fn sarkhan_beholds_for_treasure_and_becomes_a_dragon() {
    let mut s = five_color_unfunded_setup(&["Sarkhan, Dragon Ascendant", "Shivan Dragon"]);
    let dragon = force_new_card_in_hand(&mut s, 0, "Shivan Dragon");
    s.advance_to_active_step(0, StepKind::Main);
    enter_with_triggers_stacked(&mut s, "Sarkhan, Dragon Ascendant");
    resolve_top(&mut s);
    select_card(&mut s, dragon);
    settle(&mut s);
    let sarkhan = s.battlefield_permanents_named(0, "Sarkhan, Dragon Ascendant")[0];
    assert_eq!(
        s.battlefield_permanents_named(0, "Treasure Token").len(),
        1,
        "{:?}",
        s.action_space()
    );
    enter_and_settle(&mut s, "Shivan Dragon");
    assert_eq!(counters_of(&s, sarkhan, CounterKind::PlusOnePlusOne), 1);
    assert!(keywords(&s, sarkhan).has(Keyword::Flying));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!keywords(&s, sarkhan).has(Keyword::Flying));
    assert_eq!(counters_of(&s, sarkhan, CounterKind::PlusOnePlusOne), 1);
}

// Renew, and decayed (CR 702.147).

/// Player 0's main phase with `renewed` in the graveyard and mana for it.
fn renew_setup(renewed: &str, extra: &[&str], mana: &str) -> (Scenario, ObjectId) {
    let mut names = vec![renewed];
    names.extend(extra);
    let mut s = five_color_unfunded_setup(&names);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.advance_to_active_step(0, StepKind::Main);
    let card = plant_in_graveyard(&mut s, 0, renewed);
    s.set_player_mana_pool(0, mana);
    s.game_mut().scenario_refresh_priority().unwrap();
    (s, card)
}

fn renew(s: &mut Scenario, card: ObjectId) {
    choose(
        s,
        |a| matches!(a, Action::ActivateCardAbility { object, .. } if *object == card),
    );
}

#[test]
fn renew_puts_each_cards_counters_on_the_target() {
    use CounterKind::{Deathtouch, Flying, Lifelink, PlusOnePlusOne, Reach, Trample};
    let cards: [(&str, &str, &[(CounterKind, i32)]); 6] = [
        ("Adorned Crocodile", "B", &[(PlusOnePlusOne, 1)]),
        ("Agent of Kotis", "UUUU", &[(PlusOnePlusOne, 2)]),
        ("Alchemist's Assistant", "BB", &[(Lifelink, 1)]),
        (
            "Champion of Dusan",
            "GG",
            &[(PlusOnePlusOne, 1), (Trample, 1)],
        ),
        (
            "Qarsi Revenant",
            "BBB",
            &[(Flying, 1), (Deathtouch, 1), (Lifelink, 1)],
        ),
        ("Sagu Pummeler", "GGGGG", &[(PlusOnePlusOne, 2), (Reach, 1)]),
    ];
    for (name, mana, expected) in cards {
        let (mut s, card) = renew_setup(name, &["Hill Giant"], mana);
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        s.game_mut().scenario_refresh_priority().unwrap();
        renew(&mut s, card);
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::Permanent(giant)));
        }
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile), "{name}: a cost");
        resolve_top(&mut s);
        for &(kind, count) in expected {
            assert_eq!(counters_of(&s, giant, kind), count, "{name} {kind:?}");
        }
    }
}

#[test]
fn renew_is_sorcery_speed_and_crocodile_leaves_a_zombie_druid() {
    let mut s = five_color_unfunded_setup(&["Adorned Crocodile"]);
    let crocodile = s.force_permanent_on_battlefield(0, "Adorned Crocodile");
    s.advance_to_active_step(0, StepKind::Upkeep);
    let card = card_of(&s, crocodile);
    move_card(&mut s, card, ZoneType::Graveyard);
    stack_triggers(&mut s);
    resolve_top(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Zombie Druid Token")
            .len(),
        1
    );
    s.set_player_mana_pool(0, "B");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::ActivateCardAbility { .. })));
}

#[test]
fn constrictor_sage_stuns_on_entry_and_on_renew() {
    let (mut s, card) = renew_setup("Constrictor Sage", &["Hill Giant"], "UUU");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.game_mut().scenario_refresh_priority().unwrap();
    renew(&mut s, card);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(giant)));
    }
    resolve_top(&mut s);
    assert!(tapped(&s, giant));
    assert_eq!(counters_of(&s, giant, CounterKind::Stun), 1);
}

#[test]
fn rot_curse_rakshasa_attacks_once_and_cannot_block() {
    let mut s = five_color_unfunded_setup(&["Rot-Curse Rakshasa", "Hill Giant"]);
    let rakshasa = s.force_permanent_on_battlefield(0, "Rot-Curse Rakshasa");
    declare(&mut s, rakshasa);
    resolve_top(&mut s);
    pass_until(&mut s, ActionSpaceKind::Priority);
    assert!(s.game().state.permanents[rakshasa].is_some());
    s.advance_to_step(StepKind::EndOfCombat);
    resolve_top(&mut s);
    assert!(s.game().state.permanents[rakshasa].is_none());

    // On the other side of the table it is never offered as a blocker.
    let mut s = five_color_unfunded_setup(&["Rot-Curse Rakshasa", "Hill Giant"]);
    s.force_permanent_on_battlefield(1, "Rot-Curse Rakshasa");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    declare(&mut s, giant);
    s.advance_to_step(StepKind::CombatDamage);
    assert_eq!(s.life(1), 17);
}

/// "Each of X target creatures"; the counter grants decayed (CR 122.1b).
#[test]
fn rot_curse_rakshasa_renews_decayed_counters_onto_x_creatures() {
    for x in [0, 2] {
        let (mut s, card) = renew_setup(
            "Rot-Curse Rakshasa",
            &["Hill Giant", "Savannah Lions"],
            "BBBB",
        );
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        let lions = s.force_permanent_on_battlefield(1, "Savannah Lions");
        s.game_mut().scenario_refresh_priority().unwrap();
        renew(&mut s, card);
        choose_mode(&mut s, x);
        if x > 0 {
            assert!(s.choose_target(Target::Permanent(giant)));
            if s.action_space().kind == ActionSpaceKind::ChooseTarget {
                assert!(s.choose_target(Target::Permanent(lions)));
            }
        }
        resolve_top(&mut s);
        for creature in [giant, lions] {
            assert_eq!(
                counters_of(&s, creature, CounterKind::Decayed),
                i32::from(x > 0)
            );
            assert_eq!(keywords(&s, creature).has(Keyword::Decayed), x > 0);
        }
    }
}

#[test]
fn kheru_goldkeeper_pays_for_cards_leaving_on_your_turn() {
    let (mut s, card) = renew_setup("Agent of Kotis", &["Kheru Goldkeeper"], "UUUU");
    let kheru = s.force_permanent_on_battlefield(0, "Kheru Goldkeeper");
    s.game_mut().scenario_refresh_priority().unwrap();
    renew(&mut s, card);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(kheru)));
    }
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);
}

#[test]
fn sage_of_the_fang_adds_a_counter_then_doubles() {
    let (mut s, card) = renew_setup("Sage of the Fang", &["Hill Giant"], "GGGG");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    set_counters(&mut s, giant, CounterKind::PlusOnePlusOne, 2);
    s.game_mut().scenario_refresh_priority().unwrap();
    renew(&mut s, card);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(giant)));
    }
    resolve_top(&mut s);
    assert_eq!(plus_one(&s, giant), 6);
}

/// CR 701.17b: the mill can't be chosen with fewer cards than lands. Renew
/// then counts the milled lands.
#[test]
fn lasyd_prowler_mills_by_lands_and_renews_by_lands_in_graveyard() {
    for library in [1, 5] {
        let mut s = five_color_unfunded_setup(&["Lasyd Prowler"]);
        s.advance_to_active_step(0, StepKind::Main);
        s.force_permanent_on_battlefield(0, "Forest");
        s.force_permanent_on_battlefield(0, "Forest");
        enter_with_triggers_stacked(&mut s, "Lasyd Prowler");
        while s.zone_size(0, ZoneType::Library) > library {
            let top = *s
                .game()
                .state
                .zones
                .zone_objects(ZoneType::Library, PlayerId(0))
                .last()
                .unwrap();
            move_card(&mut s, top, ZoneType::Exile);
        }
        resolve_top(&mut s);
        if library == 1 {
            assert_eq!(s.zone_size(0, ZoneType::Library), 1);
            assert!(s.game().state.suspended_decision.is_none());
            continue;
        }
        choose_mode(&mut s, 0);
        assert_eq!(s.zone_size(0, ZoneType::Library), 3);
    }

    let (mut s, card) = renew_setup("Lasyd Prowler", &["Hill Giant"], "GG");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    plant_in_graveyard(&mut s, 0, "Forest");
    plant_in_graveyard(&mut s, 0, "Island");
    plant_in_graveyard(&mut s, 0, "Swamp");
    s.game_mut().scenario_refresh_priority().unwrap();
    renew(&mut s, card);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(giant)));
    }
    resolve_top(&mut s);
    assert_eq!(plus_one(&s, giant), 3);
}

/// An entry copy runs the copied card's enters abilities (CR 707.5); Renew's
/// mass copy only changes what is already there.
#[test]
fn naga_fleshcrafter_copies_on_entry_and_renews_copies_until_end_of_turn() {
    // Declined, it enters as a 0/0 and dies; accepted, it is the Hill Giant.
    for copy in [false, true] {
        let mut s = five_color_unfunded_setup(&["Naga Fleshcrafter", "Hill Giant"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.advance_to_active_step(0, StepKind::Main);
        s.force_permanent_on_battlefield(0, "Hill Giant");
        let naga = force_new_card_in_hand(&mut s, 0, "Naga Fleshcrafter");
        s.set_player_mana_pool(0, "UUUU");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, naga);
        resolve_top(&mut s);
        let giant = s.battlefield_permanents_named(0, "Hill Giant")[0];
        if copy {
            assert!(s.choose_target(Target::Permanent(giant)));
        }
        settle(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(0, "Hill Giant").len(),
            1 + usize::from(copy)
        );
    }

    let (mut s, card) = renew_setup(
        "Naga Fleshcrafter",
        &["Hill Giant", "Savannah Lions"],
        "UUU",
    );
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let lions = s.force_permanent_on_battlefield(0, "Savannah Lions");
    s.game_mut().scenario_refresh_priority().unwrap();
    renew(&mut s, card);
    assert!(s.choose_target(Target::Permanent(giant)));
    resolve_top(&mut s);
    let power = |s: &Scenario, id| s.game().characteristics(id).power;
    assert_eq!(plus_one(&s, giant), 1);
    assert_eq!(power(&s, lions), 3, "a Hill Giant without its counter");
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(power(&s, lions), 2);
}

// Flurry: "Whenever you cast your second spell each turn".

/// A main-phase board for the first seat with `lions` Savannah Lions in hand,
/// each paid by one white mana in the pool.
fn flurry_board(creature: &str, extra: &[&str], lions: usize) -> (Scenario, Vec<ObjectId>) {
    let mut names = vec![creature, "Savannah Lions"];
    names.extend(extra);
    let mut s = five_color_unfunded_setup(&names);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.advance_to_active_step(0, StepKind::Main);
    let lions = (0..lions)
        .map(|_| force_new_card_in_hand(&mut s, 0, "Savannah Lions"))
        .collect::<Vec<_>>();
    s.set_player_mana_pool(0, &"W".repeat(lions.len()));
    s.game_mut().scenario_refresh_priority().unwrap();
    (s, lions)
}

/// Cast the next Lions and resolve it; the first spell never triggers Flurry.
fn first_spell(s: &mut Scenario, lions: ObjectId) {
    cast_card(s, lions);
    assert_eq!(s.game().state.stack_objects.len(), 1, "no trigger yet");
    resolve_top(s);
}

/// The spells cast before the Flurry creature entered still count, and the
/// third spell of the turn is not a second one.
#[test]
fn flurry_counts_spells_cast_before_the_creature_entered() {
    let (mut s, lions) = flurry_board("Devoted Duelist", &[], 3);
    first_spell(&mut s, lions[0]);
    let duelist = s.force_permanent_on_battlefield(0, "Devoted Duelist");
    assert!(keywords(&s, duelist).has(Keyword::Haste));
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, lions[1]);
    settle(&mut s);
    s.assert_life(1, 19);
    cast_card(&mut s, lions[2]);
    settle(&mut s);
    s.assert_life(1, 19);
}

#[test]
fn cori_mountain_stalwart_drains_on_the_second_spell() {
    let (mut s, lions) = flurry_board("Cori Mountain Stalwart", &[], 2);
    s.force_permanent_on_battlefield(0, "Cori Mountain Stalwart");
    first_spell(&mut s, lions[0]);
    cast_card(&mut s, lions[1]);
    settle(&mut s);
    s.assert_life(1, 18);
    s.assert_life(0, 22);
}

#[test]
fn wingblade_disciple_makes_a_flying_bird() {
    let (mut s, lions) = flurry_board("Wingblade Disciple", &[], 2);
    s.force_permanent_on_battlefield(0, "Wingblade Disciple");
    first_spell(&mut s, lions[0]);
    cast_card(&mut s, lions[1]);
    settle(&mut s);
    let birds = s.battlefield_permanents_named(0, "Bird Token");
    assert_eq!(birds.len(), 1);
    assert!(keywords(&s, birds[0]).has(Keyword::Flying));
}

#[test]
fn poised_practitioner_grows_and_scries() {
    let (mut s, lions) = flurry_board("Poised Practitioner", &[], 2);
    let practitioner = s.force_permanent_on_battlefield(0, "Poised Practitioner");
    first_spell(&mut s, lions[0]);
    cast_card(&mut s, lions[1]);
    resolve_top(&mut s);
    assert_eq!(plus_one(&s, practitioner), 1);
    assert!(
        s.game().state.suspended_decision.is_some(),
        "the scry is a choice"
    );
}

/// The {1} mana ability filters one mana into any of three colors, once a turn.
#[test]
fn jeskai_devotee_filters_once_a_turn_and_pumps_on_the_second_spell() {
    let (mut s, lions) = flurry_board("Jeskai Devotee", &["Wind Drake"], 2);
    let devotee = s.force_permanent_on_battlefield(0, "Jeskai Devotee");
    first_spell(&mut s, lions[0]);
    cast_card(&mut s, lions[1]);
    settle(&mut s);
    assert_eq!(observed(&s, devotee).power, 3);
    assert_eq!(observed(&s, devotee).toughness, 3);

    let drakes = [0, 1].map(|_| force_new_card_in_hand(&mut s, 0, "Wind Drake"));
    // Colorless only: the Drake's {U} has to come from the Devotee.
    s.set_player_mana_pool(0, "CCCCCC");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, drakes[0]));
    cast_card(&mut s, drakes[0]);
    settle(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 3);
    assert!(!can_cast(&s, drakes[1]), "activated already this turn");
}

#[test]
fn equilibrium_adept_gains_double_strike_until_end_of_turn() {
    let (mut s, lions) = flurry_board("Equilibrium Adept", &[], 2);
    let adept = s.force_permanent_on_battlefield(0, "Equilibrium Adept");
    first_spell(&mut s, lions[0]);
    cast_card(&mut s, lions[1]);
    settle(&mut s);
    assert!(keywords(&s, adept).has(Keyword::DoubleStrike));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!keywords(&s, adept).has(Keyword::DoubleStrike));
}

/// The exiled card is playable at its usual time, lands included, until the
/// end of your next turn.
#[test]
fn equilibrium_adept_exiles_a_card_playable_through_your_next_turn() {
    let mut s = five_color_unfunded_setup(&["Equilibrium Adept"]);
    s.advance_to_active_step(0, StepKind::Main);
    let top = pin_library_top(&mut s, 0, &["Mountain"])[0];
    enter_and_settle(&mut s, "Equilibrium Adept");
    assert_eq!(zone_of(&s, top), Some(ZoneType::Exile));
    let land = now(&s, top);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_play_land(&s, land));
    s.advance_to_active_step(1, StepKind::Main);
    pass_to_player_zero(&mut s);
    assert!(!can_play_land(&s, land), "not on the opponent's turn");
    s.advance_to_active_step(0, StepKind::Main);
    assert!(can_play_land(&s, land));
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(!can_play_land(&s, land), "the permission ended");
}

/// The enters trigger reads mana value in the graveyard, where {X} is 0, and
/// offers only nonland permanent cards.
#[test]
fn wayspeaker_bodyguard_returns_a_small_permanent_and_taps_on_flurry() {
    let mut s = five_color_unfunded_setup(&[
        "Wayspeaker Bodyguard",
        "Pterafractyl",
        "Hill Giant",
        "Savannah Lions",
        "Nature's Rhythm",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.advance_to_active_step(0, StepKind::Main);
    let [ptera, ..] = [
        "Pterafractyl",
        "Hill Giant",
        "Forest",
        "Nature's Rhythm",
        "Savannah Lions",
    ]
    .map(|name| plant_in_graveyard(&mut s, 0, name));
    let ptera = now(&s, ptera);
    enter_with_triggers_stacked(&mut s, "Wayspeaker Bodyguard");
    let offered = offered_targets(&s);
    assert_eq!(
        offered.len(),
        2,
        "the Pterafractyl and the Lions: {offered:?}"
    );
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::GraveyardCard(o), .. } if *o == ptera),
    );
    settle(&mut s);
    assert!(hand(&s, 0).contains(&now(&s, ptera)));

    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let lions = [0, 1].map(|_| force_new_card_in_hand(&mut s, 0, "Savannah Lions"));
    s.set_player_mana_pool(0, "WW");
    s.game_mut().scenario_refresh_priority().unwrap();
    first_spell(&mut s, lions[0]);
    cast_card(&mut s, lions[1]);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(giant)));
    }
    settle(&mut s);
    assert!(tapped(&s, giant));
}

// Rulings witnesses that the mechanics' own tests don't reach.

/// A permanent that stopped being a creature still endures.
#[test]
fn a_noncreature_permanent_still_endures() {
    let mut s = five_color_unfunded_setup(&["Warden of the Grove", "Gray Ogre"]);
    let warden = s.force_permanent_on_battlefield(0, "Warden of the Grove");
    set_counters(&mut s, warden, CounterKind::PlusOnePlusOne, 2);
    let ogre = enter_with_triggers_stacked(&mut s, "Gray Ogre");
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::SetTypes {
            types: vec![CardType::Artifact],
            subtypes: vec![],
        },
    );
    resolve_top(&mut s);
    choose_mode(&mut s, 0);
    assert_eq!(plus_one(&s, ogre), 2);
}

/// CR 508.4: Warriors put onto the battlefield attacking were never declared.
#[test]
fn mobilized_warriors_do_not_trigger_attack_abilities() {
    let mut s = five_color_unfunded_setup(&["Dalkovan Packbeasts", "Ingris Stingerquill"]);
    s.force_permanent_on_battlefield(0, "Ingris Stingerquill");
    let beasts = s.force_permanent_on_battlefield(0, "Dalkovan Packbeasts");
    declare(&mut s, beasts);
    settle(&mut s);
    assert_eq!(warriors(&s, 0).len(), 3);
    s.assert_life(1, 19);
}

/// A card that only mentions Dragons isn't a Dragon card.
#[test]
fn a_card_that_mentions_dragons_cannot_be_beheld() {
    let (mut s, exhale) = exhale_off_turn("Molten Exhale", &["Dragonlord's Servant"]);
    s.force_permanent_on_battlefield(1, "Hill Giant");
    force_new_card_in_hand(&mut s, 0, "Dragonlord's Servant");
    s.set_player_mana_pool(0, "RR");
    pass_to_player_zero(&mut s);
    assert!(!can_cast(&s, exhale));
}

/// A Dragon card revealed for a spell still on the stack can be revealed again.
#[test]
fn a_revealed_dragon_card_can_be_beheld_again() {
    let (mut s, first) = exhale_off_turn("Molten Exhale", &[]);
    let giants = [0, 1].map(|_| s.force_permanent_on_battlefield(1, "Hill Giant"));
    let second = force_new_card_in_hand(&mut s, 0, "Molten Exhale");
    let dragon = force_new_card_in_hand(&mut s, 0, "Shivan Dragon");
    s.set_player_mana_pool(0, "RRRR");
    pass_to_player_zero(&mut s);
    for (spell, giant) in [(first, giants[0]), (second, giants[1])] {
        cast_card(&mut s, spell);
        assert!(s.choose_target(Target::Permanent(giant)));
        select_card(&mut s, dragon);
    }
    assert_eq!(s.game().state.stack_objects.len(), 2);
}

/// On your turn you act on a card that just reached your graveyard before
/// anyone else gets priority.
#[test]
fn a_card_put_into_your_graveyard_on_your_turn_is_usable_at_once() {
    let mut s = five_color_unfunded_setup(&["Unending Whisper", "Agent of Kotis", "Hill Giant"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.advance_to_active_step(0, StepKind::Main);
    let whisper = force_new_card_in_hand(&mut s, 0, "Unending Whisper");
    s.set_player_mana_pool(0, "UUUUUUUUUU");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, whisper);
    resolve_top(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    let whisper = now(&s, whisper);
    assert!(can_cast(&s, whisper));

    s.force_permanent_on_battlefield(0, "Hill Giant");
    let agent = s.force_permanent_on_battlefield(0, "Agent of Kotis");
    let agent = card_of(&s, agent);
    move_card(&mut s, agent, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    let agent = now(&s, agent);
    assert!(s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::ActivateCardAbility { object, .. } if *object == agent)));
}

#[test]
fn kheru_goldkeeper_triggers_once_for_cards_leaving_together() {
    let mut s = five_color_unfunded_setup(&["Kheru Goldkeeper", "Splendid Reclamation"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.advance_to_active_step(0, StepKind::Main);
    s.force_permanent_on_battlefield(0, "Kheru Goldkeeper");
    plant_in_graveyard(&mut s, 0, "Forest");
    plant_in_graveyard(&mut s, 0, "Island");
    let reclamation = force_new_card_in_hand(&mut s, 0, "Splendid Reclamation");
    s.set_player_mana_pool(0, "GGGG");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, reclamation);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);
}

/// Cast Naga Fleshcrafter beside `other` and have it enter as a copy of it.
fn naga_entering_as(other: &str) -> (Scenario, PermanentId) {
    let mut s = five_color_unfunded_setup(&["Naga Fleshcrafter", other, "Savannah Lions"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.advance_to_active_step(0, StepKind::Main);
    let original = s.force_permanent_on_battlefield(0, other);
    let naga = force_new_card_in_hand(&mut s, 0, "Naga Fleshcrafter");
    s.set_player_mana_pool(0, "UUUU");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, naga);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(original)));
    (s, original)
}

/// Renew the Naga in the graveyard onto `target`.
fn renew_naga(s: &mut Scenario, target: PermanentId) {
    let card = plant_in_graveyard(s, 0, "Naga Fleshcrafter");
    let card = now(s, card);
    s.set_player_mana_pool(0, "UUU");
    s.game_mut().scenario_refresh_priority().unwrap();
    renew(s, card);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(target)));
    }
    resolve_top(s);
}

/// The copied card's enters ability triggers on entry; Renew enters nothing.
#[test]
fn naga_entry_copy_endures_but_a_renewed_copy_does_not() {
    let (mut s, carver) = naga_entering_as("Dusyut Earthcarver");
    stack_triggers(&mut s);
    resolve_top(&mut s);
    choose_mode(&mut s, 1);
    assert_eq!(spirits(&s, 0), [(3, 3)]);

    let lions = s.force_permanent_on_battlefield(0, "Savannah Lions");
    renew_naga(&mut s, carver);
    assert_eq!(s.game().characteristics(lions).power, 4);
    assert!(s.game().state.stack_objects.is_empty());
    assert!(s.game().state.pending_triggers.is_empty());
}

/// Copying a copy takes what that creature copied.
#[test]
fn naga_renew_copies_what_a_copy_is_copying() {
    let (mut s, _) = naga_entering_as("Hill Giant");
    settle(&mut s);
    let copy = s.battlefield_permanents_named(0, "Hill Giant")[1];
    let lions = s.force_permanent_on_battlefield(0, "Savannah Lions");
    renew_naga(&mut s, copy);
    assert_eq!(s.game().characteristics(lions).pt(), (3, 3));
}

/// X is 0 on a copy: Slumbering Trudge arrives with all three stun counters.
#[test]
fn naga_copy_reads_x_as_zero() {
    let (mut s, trudge) = naga_entering_as("Slumbering Trudge");
    settle(&mut s);
    let copy = s
        .battlefield_permanents_named(0, "Slumbering Trudge")
        .into_iter()
        .find(|p| *p != trudge)
        .unwrap();
    assert_eq!(counters_of(&s, copy, CounterKind::Stun), 3);
    assert!(tapped(&s, copy));
}

/// A copied token gives its original characteristics, not its counters.
#[test]
fn naga_renew_copies_a_token_s_original_characteristics() {
    let mut s = five_color_unfunded_setup(&["Naga Fleshcrafter", "Dragon Fodder", "Hill Giant"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.advance_to_active_step(0, StepKind::Main);
    let fodder = force_new_card_in_hand(&mut s, 0, "Dragon Fodder");
    s.set_player_mana_pool(0, "RR");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, fodder);
    resolve_top(&mut s);
    let goblin = s.battlefield_permanents_named(0, "Goblin Token")[0];
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    renew_naga(&mut s, goblin);
    assert_eq!(s.game().characteristics(giant).pt(), (1, 1));
    assert_eq!(s.game().characteristics(goblin).pt(), (2, 2));
}

/// CR 107.1b, 702.180a: a 0-power creature may be tapped and reduces nothing.
#[test]
fn harmonize_may_tap_a_zero_power_creature() {
    let (mut s, card, creatures) =
        harmonize_board("Channeled Dragonfire", &["Wall of Stone"], "RRCCCCC");
    let (wall, wall_card) = creatures[0];
    harmonize(&mut s, card, Some(wall_card));
    target_opponent(&mut s);
    assert!(tapped(&s, wall));
    assert_eq!(top_spell(&s).spent.total(), 7);
}

/// CR 601.2a, f: Enigma Drake's power counts instants and sorceries in the
/// graveyard, which the harmonized card has left when the cost is totaled.
#[test]
fn harmonize_reads_power_after_the_spell_leaves_the_graveyard() {
    let (mut s, card, _) = harmonize_board("Channeled Dragonfire", &["Enigma Drake"], "RRCCCC");
    assert!(!can_cast(&s, card));
    plant_in_graveyard(&mut s, 0, "Channeled Dragonfire");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, card));
}

/// Routes `player` is offered for the graveyard `card`.
fn cast_routes(s: &Scenario, card: ObjectId) -> usize {
    s.action_space()
        .actions
        .iter()
        .filter(|a| matches!(a, Action::CastSpell { object, .. } if *object == card))
        .count()
}

/// The granted harmonize ends at cleanup; the printed one stays.
#[test]
fn songcrafter_mage_grant_expires_at_cleanup() {
    let mut s = five_color_unfunded_setup(&["Songcrafter Mage", "Unending Whisper"]);
    let whisper = plant_in_graveyard(&mut s, 0, "Unending Whisper");
    let whisper = now(&s, whisper);
    enter_and_settle(&mut s, "Songcrafter Mage");
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "UCCCCC");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(cast_routes(&s, whisper), 1);
}

/// CR 721.4: an Omen card in a graveyard is only its creature card, so
/// Songcrafter Mage has nothing to target.
#[test]
fn songcrafter_mage_cannot_grant_harmonize_to_an_omen_creature_card() {
    let name = "Disruptive Stormbrood";
    let mut s = five_color_unfunded_setup(&["Songcrafter Mage", name]);
    let card = plant_in_graveyard(&mut s, 0, name);
    let card = now(&s, card);
    enter_and_settle(&mut s, "Songcrafter Mage");
    s.set_player_mana_pool(0, "GGGGGGGG");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, card));
}

/// CR 119.8: while life can't change, only X = 0 is payable.
#[test]
fn krumar_initiate_cannot_pay_life_that_cant_change() {
    let mut s = five_color_unfunded_setup(&["Krumar Initiate"]);
    let initiate = s.force_permanent_on_battlefield(0, "Krumar Initiate");
    clear_summoning_sickness(&mut s, initiate);
    player_effect(
        &mut s,
        0,
        Modification::LifeTotalCantChange,
        EffectDuration::Indefinite,
    );
    s.set_player_mana_pool(0, "BCCCC");
    activate(&mut s, initiate, 0);
    // The only announcement left is X = 0, which is taken without a choice.
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::ChooseMode { mode, .. } if *mode > 0)));
    pay_rest(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.life(0), 20);
    assert_eq!(plus_one(&s, initiate), 0);
    assert!(spirits(&s, 0).is_empty());
}

fn forbid_sacrifice(s: &mut Scenario, permanent: PermanentId) {
    let ability = StaticAbility::restriction(StaticScope::This, Restriction::CantBeSacrificed);
    until_end_of_turn(s, permanent, Modification::GrantStatic(Box::new(ability)));
    s.game_mut().scenario_refresh_priority().unwrap();
}

/// CR 118.3: a permanent that can't be sacrificed can't pay "sacrifice this",
/// for an ability or for a Treasure's mana.
#[test]
fn cant_be_sacrificed_stops_sacrifice_this_costs() {
    let (mut s, card) = renew_setup(
        "Agent of Kotis",
        &["Kheru Goldkeeper", "Evolving Wilds", "Hill Giant"],
        "UUUU",
    );
    let kheru = s.force_permanent_on_battlefield(0, "Kheru Goldkeeper");
    s.game_mut().scenario_refresh_priority().unwrap();
    renew(&mut s, card);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(kheru)));
    }
    settle(&mut s);
    let treasure = s.battlefield_permanents_named(0, "Treasure Token")[0];
    let wilds = s.force_permanent_on_battlefield(0, "Evolving Wilds");
    let giant = move_to_hand(&mut s, "Hill Giant");
    // {3}{R}: only the Treasure makes the red.
    s.set_player_mana_pool(0, "CCC");
    s.game_mut().scenario_refresh_priority().unwrap();
    let activates = |s: &Scenario| {
        s.action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == wilds))
    };
    assert!(activates(&s));
    assert!(can_cast(&s, giant));
    forbid_sacrifice(&mut s, wilds);
    forbid_sacrifice(&mut s, treasure);
    assert!(!activates(&s));
    assert!(!can_cast(&s, giant));
}

/// A Hill Giant with a decayed counter, about to attack.
fn decayed_giant() -> (Scenario, PermanentId) {
    let mut s = five_color_unfunded_setup(&["Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    set_counters(&mut s, giant, CounterKind::Decayed, 1);
    s.game_mut().scenario_refresh_priority().unwrap();
    (s, giant)
}

/// CR 702.147a: the attack trigger makes a delayed trigger, so losing decayed
/// after it resolves doesn't save the attacker; CR 101.2 does.
#[test]
fn decayed_sacrifices_even_after_it_is_lost() {
    for protected in [false, true] {
        let (mut s, giant) = decayed_giant();
        declare(&mut s, giant);
        resolve_top(&mut s);
        set_counters(&mut s, giant, CounterKind::Decayed, 0);
        assert!(!keywords(&s, giant).has(Keyword::Decayed));
        if protected {
            forbid_sacrifice(&mut s, giant);
        }
        s.advance_to_step(StepKind::Main);
        let survivors = s.battlefield_permanents_named(0, "Hill Giant").len();
        assert_eq!(survivors, usize::from(protected));
    }
}

/// CR 603.2d: a trigger doubler covers decayed like any other triggered ability.
#[test]
fn decayed_triggers_again_for_a_trigger_doubler() {
    let mut s = five_color_unfunded_setup(&["Katara, the Fearless"]);
    let katara = s.force_permanent_on_battlefield(0, "Katara, the Fearless");
    set_counters(&mut s, katara, CounterKind::Decayed, 1);
    s.game_mut().scenario_refresh_priority().unwrap();
    declare(&mut s, katara);
    while s.action_space().kind == ActionSpaceKind::OrderTriggers {
        choose(&mut s, |_| true);
    }
    assert_eq!(s.game().state.stack_objects.len(), 2);
}

/// Lost before attackers are declared, decayed neither triggers nor lingers.
#[test]
fn decayed_lost_before_attacking_does_not_sacrifice() {
    let (mut s, giant) = decayed_giant();
    set_counters(&mut s, giant, CounterKind::Decayed, 0);
    declare(&mut s, giant);
    assert!(s.game().state.stack_objects.is_empty());
    s.advance_to_step(StepKind::Main);
    assert_eq!(s.battlefield_permanents_named(0, "Hill Giant").len(), 1);
}

/// CR 508.4: a creature that entered attacking was never declared, so a
/// decayed counter on it triggers nothing.
#[test]
fn decayed_ignores_a_creature_that_entered_attacking() {
    let (mut s, _) = zurgo_mobilized(&[]);
    for token in warriors(&s, 0) {
        set_counters(&mut s, token, CounterKind::Decayed, 1);
    }
    s.game_mut().scenario_refresh_priority().unwrap();
    s.advance_to_step(StepKind::Main);
    assert_eq!(warriors(&s, 0).len(), 2);
}

/// Ending the turn during your end step (CR 725.1d) leaves it: with priority
/// in that cleanup step, the Warriors can be sacrificed again.
#[test]
fn ending_the_turn_in_the_end_step_turns_zurgos_protection_off() {
    let (mut s, _) = zurgo_mobilized(&[
        "Sundial of the Infinite",
        "Hobgoblin, Mantled Marauder",
        "Altar's Reap",
    ]);
    let sundial = s.force_permanent_on_battlefield(0, "Sundial of the Infinite");
    s.force_permanent_on_battlefield(0, "Hobgoblin, Mantled Marauder");
    let reap = force_new_card_in_hand(&mut s, 0, "Altar's Reap");
    // Over the hand limit, so cleanup discards and Hobgoblin triggers.
    while hand(&s, 0).len() < 8 {
        force_new_card_in_hand(&mut s, 0, "Forest");
    }
    s.advance_to_step(StepKind::End);
    s.set_player_mana_pool(0, "C");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, sundial, 0);
    pay_rest(&mut s);
    resolve_top(&mut s);
    while s.action_space().kind != ActionSpaceKind::Priority {
        choose(
            &mut s,
            |a| !matches!(a, Action::SelectCard { object, .. } if *object == reap),
        );
    }
    assert_eq!(s.game().state.turn.current_step_kind(), StepKind::Cleanup);
    s.set_player_mana_pool(0, "BC");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, reap);
    // Zurgo, Hobgoblin and the Warriors (offered as one) can all pay.
    assert_eq!(s.action_space().actions.len(), 3);
}

const SIEGES: [(&str, [&str; 2]); 5] = [
    ("Barrensteppe Siege", ["Abzan", "Mardu"]),
    ("Frostcliff Siege", ["Jeskai", "Temur"]),
    ("Glacierwood Siege", ["Temur", "Sultai"]),
    ("Hollowmurk Siege", ["Sultai", "Abzan"]),
    ("Windcrag Siege", ["Mardu", "Jeskai"]),
];

/// A Siege already on the battlefield as though `word` had been chosen.
fn siege(s: &mut Scenario, player: usize, name: &str, word: &str) -> PermanentId {
    let id = s.force_permanent_on_battlefield(player, name);
    s.game_mut().state.permanents[id].as_mut().unwrap().chosen =
        Some(std::sync::Arc::new(ValueChoice::AnchorWord(word.into())));
    s.game_mut().scenario_refresh_priority().unwrap();
    id
}

/// CR 614.12c: the word is chosen as the Siege enters, not on the stack.
#[test]
fn each_siege_offers_its_two_anchor_words_as_it_enters() {
    for (name, words) in SIEGES {
        for word in words {
            let mut s = five_color_unfunded_setup(&[name]);
            let card = force_new_card_in_hand(&mut s, 0, name);
            s.set_player_mana_pool(0, "WWUUBBRRGG");
            cast_card(&mut s, card);
            pay_rest(&mut s);
            assert!(s.game().state.stack_objects.len() == 1, "{name}");
            resolve_top(&mut s);
            let offered = offer_labels(&s);
            assert_eq!(
                offered,
                words.map(|word| format!("Choose {word}")),
                "{name}"
            );
            // A restored fork answers the same pending choice.
            s.assert_exact_restore(|s| {
                crate::support::play::choose_entry_value(s, word);
            });
            let siege = s.battlefield_permanents_named(0, name)[0];
            assert_eq!(
                observed(&s, siege).chosen,
                Some(ValueChoice::AnchorWord(word.into())),
                "{name}"
            );
        }
    }
}

/// Rulings: a copy that never entered made no choice, so neither ability
/// functions. Choosing happens again for a new object (CR 400.7).
#[test]
fn a_siege_with_no_choice_has_neither_ability() {
    let mut s = five_color_unfunded_setup(&[
        "Barrensteppe Siege",
        "Frostcliff Siege",
        "Glacierwood Siege",
        "Hollowmurk Siege",
        "Windcrag Siege",
        "Dalkovan Packbeasts",
    ]);
    for (name, _) in SIEGES {
        s.force_permanent_on_battlefield(0, name);
    }
    let beast = s.force_permanent_on_battlefield(0, "Dalkovan Packbeasts");
    let land = plant_in_graveyard(&mut s, 0, "Forest");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_play_land(&s, now(&s, land)));
    assert!(!keywords(&s, beast).has(Keyword::Haste));
    declare(&mut s, beast);
    resolve_top(&mut s);
    // Mobilize 3, undoubled.
    assert_eq!(warriors(&s, 0).len(), 3);
    s.advance_to_step(StepKind::End);
    settle(&mut s);
    assert_eq!(counters_of(&s, beast, CounterKind::PlusOnePlusOne), 0);
}

#[test]
fn barrensteppe_siege_runs_only_the_chosen_end_step_ability() {
    for (word, died, counters, survivors) in [
        ("Abzan", true, 1, 1),
        ("Mardu", true, 0, 0),
        ("Mardu", false, 0, 1),
    ] {
        let mut s = five_color_unfunded_setup(&["Barrensteppe Siege", "Gray Ogre", "Hill Giant"]);
        siege(&mut s, 0, "Barrensteppe Siege", word);
        let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let doomed = s.force_permanent_on_battlefield(0, "Hill Giant");
        s.force_permanent_on_battlefield(1, "Hill Giant");
        if died {
            let card = card_of(&s, doomed);
            move_card(&mut s, card, ZoneType::Graveyard);
            s.game_mut().scenario_refresh_priority().unwrap();
        }
        s.advance_to_step(StepKind::End);
        settle(&mut s);
        assert_eq!(
            counters_of(&s, mine, CounterKind::PlusOnePlusOne),
            counters,
            "{word}"
        );
        assert_eq!(
            s.battlefield_permanents_named(1, "Hill Giant").len(),
            survivors,
            "{word} {died}"
        );
    }
}

#[test]
fn frostcliff_siege_either_draws_for_combat_damage_or_pumps() {
    for word in ["Jeskai", "Temur"] {
        let mut s = five_color_unfunded_setup(&["Frostcliff Siege", "Gray Ogre", "Hill Giant"]);
        siege(&mut s, 0, "Frostcliff Siege", word);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        let temur = word == "Temur";
        assert_eq!(keywords(&s, ogre).has(Keyword::Trample), temur);
        assert_eq!(keywords(&s, ogre).has(Keyword::Haste), temur);
        clear_summoning_sickness(&mut s, ogre);
        clear_summoning_sickness(&mut s, giant);
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        crate::support::play::attack_with_group(&mut s, &[ogre, giant]);
        let cards = hand(&s, 0).len();
        s.advance_to_step(StepKind::EndOfCombat);
        settle(&mut s);
        // One draw for the whole batch of two attackers.
        assert_eq!(hand(&s, 0).len(), cards + usize::from(!temur), "{word}");
        assert_eq!(s.life(1), if temur { 13 } else { 15 }, "{word}");
        if temur {
            // CR 613.1f: a Siege that loses its abilities stops pumping.
            let id = s.battlefield_permanents_named(0, "Frostcliff Siege")[0];
            until_end_of_turn(&mut s, id, Modification::LoseAllAbilities);
            assert!(!keywords(&s, ogre).has(Keyword::Trample));
        }
    }
}

/// Rulings: the permission follows normal land timing and the land-play limit,
/// and playing is not the same as cycling from the graveyard.
#[test]
fn glacierwood_siege_sultai_plays_lands_from_the_graveyard() {
    for word in ["Sultai", "Temur"] {
        let mut s = five_color_unfunded_setup(&["Glacierwood Siege", "Capital City"]);
        siege(&mut s, 0, "Glacierwood Siege", word);
        let first = plant_in_graveyard(&mut s, 0, "Forest");
        let city = plant_in_graveyard(&mut s, 0, "Capital City");
        s.set_player_mana_pool(0, "WW");
        s.game_mut().scenario_refresh_priority().unwrap();
        let (first, city) = (now(&s, first), now(&s, city));
        assert_eq!(can_play_land(&s, first), word == "Sultai", "{word}");
        assert!(!crate::support::inspect::can_activate_card(&s, city));
        if word == "Sultai" {
            choose(
                &mut s,
                |a| matches!(a, Action::PlayLand { object, .. } if *object == first),
            );
            assert!(!can_play_land(&s, city));
        }
    }
}

#[test]
fn glacierwood_siege_temur_mills_four_on_an_instant() {
    for word in ["Temur", "Sultai"] {
        let mut s = five_color_unfunded_setup(&["Glacierwood Siege", "Lightning Bolt"]);
        siege(&mut s, 0, "Glacierwood Siege", word);
        let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
        s.set_player_mana_pool(0, "R");
        let library = s.zone_size(1, ZoneType::Library);
        cast_card(&mut s, bolt);
        target_opponent(&mut s);
        if word == "Temur" {
            target_opponent(&mut s);
        }
        settle(&mut s);
        let milled = if word == "Temur" { 4 } else { 0 };
        assert_eq!(
            s.zone_size(1, ZoneType::Library),
            library - milled,
            "{word}"
        );
    }
}

/// Ruling: counters a creature enters with count as being put on it.
#[test]
fn hollowmurk_siege_sultai_draws_once_for_entry_counters() {
    for (word, draws) in [("Sultai", 1), ("Abzan", 0)] {
        let mut s = five_color_unfunded_setup(&["Hollowmurk Siege", "Heroes' Bane"]);
        siege(&mut s, 0, "Hollowmurk Siege", word);
        let cards = hand(&s, 0).len();
        enter_and_settle(&mut s, "Heroes' Bane");
        enter_and_settle(&mut s, "Heroes' Bane");
        assert_eq!(hand(&s, 0).len(), cards + draws, "{word}");
    }
}

#[test]
fn hollowmurk_siege_abzan_grows_an_attacker_and_windcrag_doubles_it() {
    for (sieges, counters) in [(0, 1), (1, 2), (2, 3)] {
        let mut s = five_color_unfunded_setup(&["Hollowmurk Siege", "Windcrag Siege", "Gray Ogre"]);
        siege(&mut s, 0, "Hollowmurk Siege", "Abzan");
        for _ in 0..sieges {
            // Each call takes the next Windcrag Siege off the library.
            siege(&mut s, 0, "Windcrag Siege", "Mardu");
        }
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        declare(&mut s, ogre);
        settle(&mut s);
        assert_eq!(
            counters_of(&s, ogre, CounterKind::PlusOnePlusOne),
            counters,
            "{sieges}"
        );
        assert!(keywords(&s, ogre).has(Keyword::Menace));
    }
}

#[test]
fn windcrag_siege_jeskai_makes_a_hasty_lifelink_goblin() {
    for (word, goblins) in [("Jeskai", 1), ("Mardu", 0)] {
        let mut s = five_color_unfunded_setup(&["Windcrag Siege"]);
        siege(&mut s, 0, "Windcrag Siege", word);
        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::Upkeep);
        settle(&mut s);
        let made = s.battlefield_permanents_named(0, "Goblin Token");
        assert_eq!(made.len(), goblins, "{word}");
        for goblin in made {
            let keywords = keywords(&s, goblin);
            assert!(keywords.has(Keyword::Haste) && keywords.has(Keyword::Lifelink));
        }
    }
}

/// Put any waiting triggers on the stack and count it.
fn stacked_triggers(s: &mut Scenario) -> usize {
    while s.action_space().kind == ActionSpaceKind::OrderTriggers {
        s.step_action(0);
    }
    s.game().state.stack_objects.len()
}

/// CR 603.2d: the cause is an attack by any creature, including an opponent's,
/// and the mobilized Warriors, never declared (CR 508.4), cause nothing.
#[test]
fn windcrag_siege_mardu_doubles_triggers_that_attacking_causes() {
    let mut s = five_color_unfunded_setup(&["Windcrag Siege", "Dalkovan Packbeasts"]);
    siege(&mut s, 0, "Windcrag Siege", "Mardu");
    let beast = s.force_permanent_on_battlefield(0, "Dalkovan Packbeasts");
    declare(&mut s, beast);
    assert_eq!(stacked_triggers(&mut s), 2);
    settle(&mut s);
    assert_eq!(warriors(&s, 0).len(), 6);

    let mut s = five_color_unfunded_setup(&["Windcrag Siege", "Sabotage Strategist", "Hill Giant"]);
    siege(&mut s, 1, "Windcrag Siege", "Mardu");
    s.force_permanent_on_battlefield(1, "Sabotage Strategist");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    declare(&mut s, giant);
    settle(&mut s);
    assert_eq!(
        crate::support::inspect::pt_modifications(&s, giant),
        (-2, 0)
    );
}

#[test]
fn windcrag_siege_mardu_ignores_tapping_and_covers_decayed() {
    let mut s = five_color_unfunded_setup(&["Windcrag Siege", "Mechan Navigator"]);
    siege(&mut s, 0, "Windcrag Siege", "Mardu");
    let navigator = s.force_permanent_on_battlefield(0, "Mechan Navigator");
    declare(&mut s, navigator);
    assert_eq!(stacked_triggers(&mut s), 1);

    let mut s = five_color_unfunded_setup(&["Windcrag Siege", "Rot-Curse Rakshasa"]);
    siege(&mut s, 0, "Windcrag Siege", "Mardu");
    let rakshasa = s.force_permanent_on_battlefield(0, "Rot-Curse Rakshasa");
    declare(&mut s, rakshasa);
    assert_eq!(stacked_triggers(&mut s), 2);
}

/// CR 508.1f, 603.2d: attacking doesn't cause the tap, so a batch tap watcher
/// sharing the declaration's commit triggers once.
#[test]
fn windcrag_siege_mardu_does_not_double_a_batch_tap_trigger() {
    let mut s = five_color_unfunded_setup(&["Windcrag Siege", "Rewrite History", "Gray Ogre"]);
    siege(&mut s, 0, "Windcrag Siege", "Mardu");
    s.force_permanent_on_battlefield(0, "Rewrite History");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    declare(&mut s, ogre);
    assert_eq!(stacked_triggers(&mut s), 1);
}

/// CR 603.2d: an extra occurrence never exceeds "only once each turn". No
/// admitted card prints that limit on an attack trigger, so one is granted.
#[test]
fn windcrag_siege_mardu_respects_a_once_each_turn_attack_trigger() {
    let mut s = five_color_unfunded_setup(&["Windcrag Siege", "Gray Ogre"]);
    siege(&mut s, 0, "Windcrag Siege", "Mardu");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let object = s.game().state.permanents[ogre].as_ref().unwrap().object;
    s.game_mut().apply_continuous(
        None,
        PlayerId(0),
        [Affected::Object(object)],
        Modification::GrantTriggered(Box::new(Ability::Triggered {
            condition: TriggerCondition::OnceEachTurn {
                condition: Box::new(TriggerCondition::attacks(TriggerSubject::This, Per::Object)),
            },
            intervening_if: None,
            program: vec![Effect::gain_life(3)].into(),
        })),
        EffectDuration::EndOfTurn,
    );
    declare(&mut s, ogre);
    assert_eq!(stacked_triggers(&mut s), 1);
}

/// CR 603.2d, 603.7: a delayed trigger is not an ability of a permanent, so
/// the Siege leaves Roads Go Ever, Ever On's chapter IV watcher at one.
#[test]
fn windcrag_siege_mardu_does_not_double_a_delayed_attack_trigger() {
    let mut s =
        five_color_unfunded_setup(&["Windcrag Siege", "Roads Go Ever, Ever On", "Gray Ogre"]);
    siege(&mut s, 0, "Windcrag Siege", "Mardu");
    let saga = enter_saga(&mut s, "Roads Go Ever, Ever On");
    settle(&mut s);
    to_chapter(&mut s, saga, 4);
    settle(&mut s);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    declare(&mut s, ogre);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.game().state.pending_triggers.is_empty());
    assert_eq!(stacked_triggers(&mut s), 1);
}

/// Player 0's Saga entering through the zone-change authority, with chapter I
/// waiting at its first choice or resolved.
fn enter_saga(s: &mut Scenario, name: &str) -> PermanentId {
    let card = enter_and_settle(s, name);
    let card = now(s, card);
    s.game().state.permanent_of(card).unwrap()
}

/// Advance to the draw step that gives `saga` its `chapter`th lore counter,
/// leaving that chapter ability pending.
fn to_chapter(s: &mut Scenario, saga: PermanentId, chapter: i32) {
    set_counters(s, saga, CounterKind::Lore, chapter - 1);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
}

/// CR 701.10b: each creature gets its own power and toughness again, read
/// once as the chapter resolves; later arrivals are not doubled.
#[test]
fn roar_of_endless_song_doubles_each_creature_once() {
    let mut s = five_color_unfunded_setup(&[
        "Roar of Endless Song",
        "Gray Ogre",
        "Hill Giant",
        "Savannah Lions",
    ]);
    let saga = enter_saga(&mut s, "Roar of Endless Song");
    to_chapter(&mut s, saga, 3);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::ModifyPt {
            power: -3,
            toughness: 0,
        },
    );
    settle(&mut s);
    let pt = |s: &Scenario, id| {
        let data = observed(s, id);
        (data.power, data.toughness)
    };
    // A negative power doubles too (CR 107.1b).
    assert_eq!(pt(&s, ogre), (-2, 4));
    assert_eq!(pt(&s, giant), (6, 6));
    let elephants = s.battlefield_permanents_named(0, "Elephant Token");
    assert_eq!(pt(&s, elephants[0]), (10, 10));

    until_end_of_turn(
        &mut s,
        giant,
        Modification::ModifyPt {
            power: 1,
            toughness: 1,
        },
    );
    let lions = s.force_permanent_on_battlefield(0, "Savannah Lions");
    assert_eq!(pt(&s, giant), (7, 7));
    assert_eq!(pt(&s, lions), (2, 1));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(pt(&s, giant), (3, 3));
}

/// Ruling: the delayed ability keeps triggering after the Saga is gone.
#[test]
fn rediscover_the_way_grants_double_strike_for_each_later_noncreature_spell() {
    let mut s = five_color_unfunded_setup(&["Rediscover the Way", "Gray Ogre", "Lightning Bolt"]);
    let top = pin_library_top(&mut s, 0, &["Lightning Bolt", "Gray Ogre", "Forest"]);
    let cards = hand(&s, 0).len();
    let saga = enter_battlefield(&mut s, "Rediscover the Way");
    while offered_cards(&s).is_empty() {
        s.pass_priority();
    }
    assert_eq!(offered_cards(&s).len(), 3);
    select_card(&mut s, top[0]);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), cards + 1);

    to_chapter(&mut s, saga, 3);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Rediscover the Way")
        .is_empty());
    let ogres = [0, 1].map(|_| s.force_permanent_on_battlefield(0, "Gray Ogre"));
    for ogre in ogres {
        let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
        s.set_player_mana_pool(0, "R");
        cast_card(&mut s, bolt);
        target_opponent(&mut s);
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(ogre)));
        settle(&mut s);
        assert!(keywords(&s, ogre).has(Keyword::DoubleStrike));
    }
}

#[test]
fn revival_of_the_ancestors_makes_spirits_divides_counters_and_grants_keywords() {
    let mut s = five_color_unfunded_setup(&["Revival of the Ancestors", "Gray Ogre"]);
    let saga = enter_saga(&mut s, "Revival of the Ancestors");
    let spirits = s.battlefield_permanents_named(0, "Spirit Token");
    assert_eq!(spirits.len(), 3);

    to_chapter(&mut s, saga, 2);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    for &spirit in &spirits {
        assert!(s.choose_target(Target::Permanent(spirit)));
    }
    // A target that leaves takes its share with it.
    let gone = card_of(&s, spirits[0]);
    move_card(&mut s, gone, ZoneType::Graveyard);
    settle(&mut s);
    for &spirit in &spirits[1..] {
        assert_eq!(counters_of(&s, spirit, CounterKind::PlusOnePlusOne), 1);
    }

    to_chapter(&mut s, saga, 3);
    settle(&mut s);
    let keywords = keywords(&s, spirits[1]);
    assert!(keywords.has(Keyword::Trample) && keywords.has(Keyword::Lifelink));
}

/// Ruling: the reflexive ability picks its target after the discard, so the
/// discarded card is legal and players can respond before it returns.
#[test]
fn awaken_the_honored_dead_returns_the_card_it_just_discarded() {
    for discard in [true, false] {
        let mut s =
            five_color_unfunded_setup(&["Awaken the Honored Dead", "Gray Ogre", "Hill Giant"]);
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        let saga = enter_battlefield(&mut s, "Awaken the Honored Dead");
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(giant)));
        settle(&mut s);
        assert!(s.battlefield_permanents_named(1, "Hill Giant").is_empty());

        let library = s.zone_size(0, ZoneType::Library);
        to_chapter(&mut s, saga, 2);
        settle(&mut s);
        // The turn's draw, then three milled.
        assert_eq!(s.zone_size(0, ZoneType::Library), library - 4);

        s.game_mut().scenario_clear_hand(PlayerId(0));
        to_chapter(&mut s, saga, 3);
        let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        resolve_top(&mut s);
        if discard {
            select_card(&mut s, ogre);
            pass_until(&mut s, ActionSpaceKind::ChooseTarget);
            let graveyard = now(&s, ogre);
            assert!(s.choose_target(Target::GraveyardCard(graveyard)));
            assert_eq!(s.game().state.stack_objects.len(), 1);
            assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
        } else {
            assert!(s.take_action_by_type(ActionType::DeclineChoice));
        }
        settle(&mut s);
        assert_eq!(zone_of(&s, ogre), Some(ZoneType::Hand), "{discard}");
        assert!(s.game().state.stack_objects.is_empty());
    }
}

/// Chapters II and III each leave a watcher that outlives the Saga and ends
/// with the turn.
#[test]
fn thunder_of_unity_drains_for_each_creature_entering_that_turn() {
    let mut s = five_color_unfunded_setup(&["Thunder of Unity", "Gray Ogre"]);
    let cards = hand(&s, 0).len();
    let saga = enter_saga(&mut s, "Thunder of Unity");
    assert_eq!(hand(&s, 0).len(), cards + 2);
    s.assert_life(0, 18);

    to_chapter(&mut s, saga, 3);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Thunder of Unity")
        .is_empty());
    for _ in 0..2 {
        enter_and_settle(&mut s, "Gray Ogre");
    }
    s.assert_life(0, 20);
    s.assert_life(1, 18);
    s.advance_to_active_step(1, StepKind::Main);
    enter_and_settle(&mut s, "Gray Ogre");
    s.assert_life(1, 18);
}

// --- Dragonstorms and the first commons --------------------------------------

#[test]
fn dragonstorm_entry_abilities_resolve_and_a_dragon_returns_each() {
    let mut s = five_color_unfunded_setup(&[
        "Corroding Dragonstorm",
        "Encroaching Dragonstorm",
        "Roiling Dragonstorm",
        "Teeming Dragonstorm",
        "Boulderborn Dragon",
    ]);

    let corroding = enter_and_settle(&mut s, "Corroding Dragonstorm");
    s.assert_life(0, 22);
    s.assert_life(1, 18);

    let library = s.zone_size(0, ZoneType::Library);
    let forests = s.battlefield_permanents_named(0, "Forest").len();
    let encroaching = resolve_entry(&mut s, "Encroaching Dragonstorm");
    let encroaching = card_of(&s, encroaching);
    for _ in 0..2 {
        let land = offered_cards(&s)[0];
        select_card(&mut s, land);
    }
    settle(&mut s);
    let found = s.battlefield_permanents_named(0, "Forest").len() - forests;
    assert!(s.zone_size(0, ZoneType::Library) < library && found > 0);

    let cards = hand(&s, 0).len();
    let roiling = enter_and_settle(&mut s, "Roiling Dragonstorm");
    assert_eq!(hand(&s, 0).len(), cards + 1);

    let teeming = enter_and_settle(&mut s, "Teeming Dragonstorm");
    assert_eq!(s.battlefield_permanents_named(0, "Soldier Token").len(), 2);

    let storms = [corroding, encroaching, roiling, teeming];
    for storm in storms {
        assert_eq!(zone_of(&s, storm), Some(ZoneType::Battlefield));
    }
    enter_and_settle(&mut s, "Boulderborn Dragon");
    for storm in storms {
        assert_eq!(zone_of(&s, storm), Some(ZoneType::Hand));
    }
}

/// Put `name` onto the battlefield and resolve its entry trigger, stopping at
/// the first decision it asks.
fn resolve_entry(s: &mut Scenario, name: &str) -> PermanentId {
    let permanent = enter_battlefield(s, name);
    while s.game().state.stack_objects.is_empty() {
        s.pass_priority();
    }
    resolve_top(s);
    permanent
}

/// Enter Breaching Dragonstorm with `top` as the top of the library and stop at
/// the free-cast offer or once it has resolved.
fn breach(s: &mut Scenario, top: &str) -> (ObjectId, ObjectId) {
    let cards = pin_library_top(s, 0, &["Forest", top]);
    resolve_entry(s, "Breaching Dragonstorm");
    (cards[0], cards[1])
}

fn offers_cast(s: &Scenario, card: ObjectId) -> bool {
    offered_cards(s).contains(&now(s, card))
}

/// Rulings: the spell is cast during resolution ignoring timing, still pays its
/// additional costs, and has X = 0. A card not cast goes to hand.
#[test]
fn breaching_dragonstorm_casts_the_exiled_nonland_for_free_or_keeps_it() {
    let names = [
        "Breaching Dragonstorm",
        "Divination",
        "Thrill of Possibility",
        "Mind Twist",
        "Darksteel Colossus",
    ];

    // A sorcery, on the opponent's turn, with no mana.
    let mut s = five_color_unfunded_setup(&names);
    s.advance_to_active_step(1, StepKind::Main);
    let (land, spell) = breach(&mut s, "Divination");
    assert_eq!(zone_of(&s, land), Some(ZoneType::Exile));
    assert!(
        offers_cast(&s, spell),
        "{:?} {:?}",
        s.action_space(),
        zone_of(&s, spell)
    );
    let cards = hand(&s, 0).len();
    select_card(&mut s, spell);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), cards + 2);
    assert_eq!(zone_of(&s, land), Some(ZoneType::Exile));

    // Declining puts the card into hand.
    let mut s = five_color_unfunded_setup(&names);
    let (_, spell) = breach(&mut s, "Divination");
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    settle(&mut s);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Hand));

    // The mandatory discard is still paid.
    let mut s = five_color_unfunded_setup(&names);
    force_new_card_in_hand(&mut s, 0, "Divination");
    let (_, spell) = breach(&mut s, "Thrill of Possibility");
    let before = s.zone_size(0, ZoneType::Graveyard);
    select_card(&mut s, spell);
    if !offered_cards(&s).is_empty() {
        let discard = offered_cards(&s)[0];
        select_card(&mut s, discard);
    }
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), before + 2);

    // X is 0.
    let mut s = five_color_unfunded_setup(&names);
    force_new_card_in_hand(&mut s, 1, "Divination");
    let (_, spell) = breach(&mut s, "Mind Twist");
    let opposing = s.zone_size(1, ZoneType::Hand);
    select_card(&mut s, spell);
    target_opponent(&mut s);
    assert_eq!(top_spell(&s).x, 0);
    settle(&mut s);
    assert_eq!(s.zone_size(1, ZoneType::Hand), opposing);

    // Mana value 11 is over the limit.
    let mut s = five_color_unfunded_setup(&names);
    let (_, spell) = breach(&mut s, "Darksteel Colossus");
    settle(&mut s);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Hand));
}

#[test]
fn abzan_devotee_filters_mana_once_a_turn_and_returns_from_the_graveyard() {
    let mut s = five_color_unfunded_setup(&["Abzan Devotee", "Savannah Lions"]);
    let devotee = s.force_permanent_on_battlefield(0, "Abzan Devotee");
    let lions = [0, 1].map(|_| force_new_card_in_hand(&mut s, 0, "Savannah Lions"));
    // Colorless only: the Lions' {W} has to come from the Devotee.
    s.set_player_mana_pool(0, "CCCC");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, lions[0]));
    cast_card(&mut s, lions[0]);
    settle(&mut s);
    assert!(!can_cast(&s, lions[1]), "activated already this turn");

    let card = card_of(&s, devotee);
    move_card(&mut s, card, ZoneType::Graveyard);
    let card = now(&s, card);
    s.set_player_mana_pool(0, "BBB");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate_card(&mut s, card, 1);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
}

#[test]
fn aggressive_negotiations_exiles_a_nonland_card_and_counters_a_creature() {
    for with_creature in [true, false] {
        let mut s = five_color_unfunded_setup(&["Aggressive Negotiations", "Gray Ogre"]);
        let ogre = with_creature.then(|| s.force_permanent_on_battlefield(0, "Gray Ogre"));
        s.game_mut().scenario_clear_hand(PlayerId(1));
        let theirs = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
        let land = force_new_card_in_hand(&mut s, 1, "Forest");
        let spell = force_new_card_in_hand(&mut s, 0, "Aggressive Negotiations");
        s.set_player_mana_pool(0, "BBB");
        cast_card(&mut s, spell);
        target_opponent(&mut s);
        if let Some(ogre) = ogre {
            assert!(s.choose_target(Target::Permanent(ogre)));
        }
        resolve_top(&mut s);
        if !offered_cards(&s).is_empty() {
            assert!(!offered_cards(&s).contains(&now(&s, land)));
            let theirs = now(&s, theirs);
            select_card(&mut s, theirs);
        }
        settle(&mut s);
        assert_eq!(zone_of(&s, theirs), Some(ZoneType::Exile));
        assert_eq!(zone_of(&s, land), Some(ZoneType::Hand));
        if let Some(ogre) = ogre {
            assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
        }
    }
}

#[test]
fn ainok_wayfarer_takes_a_milled_land_or_grows() {
    for (top, grows) in [
        (["Forest", "Gray Ogre", "Gray Ogre"], false),
        (["Gray Ogre", "Gray Ogre", "Gray Ogre"], true),
    ] {
        let mut s = five_color_unfunded_setup(&["Ainok Wayfarer", "Gray Ogre"]);
        let top = pin_library_top(&mut s, 0, &top);
        resolve_entry(&mut s, "Ainok Wayfarer");
        if !grows {
            let land = now(&s, top[0]);
            select_card(&mut s, land);
        }
        settle(&mut s);
        let wayfarer = s.battlefield_permanents_named(0, "Ainok Wayfarer")[0];
        assert_eq!(
            counters_of(&s, wayfarer, CounterKind::PlusOnePlusOne),
            i32::from(grows)
        );
        if !grows {
            assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Hand));
        }
    }
}

#[test]
fn aleshas_legacy_saves_the_creature_from_destruction() {
    let mut s = five_color_unfunded_setup(&["Alesha's Legacy", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let spell = force_new_card_in_hand(&mut s, 0, "Alesha's Legacy");
    s.set_player_mana_pool(0, "BB");
    cast_card(&mut s, spell);
    assert!(!offered_targets(&s).contains(&Target::Permanent(theirs)));
    s.choose_target(Target::Permanent(ogre));
    settle(&mut s);
    let keywords = keywords(&s, ogre);
    assert!(keywords.has(Keyword::Deathtouch) && keywords.has(Keyword::Indestructible));
}

/// "From a single graveyard": the second target comes from the first's.
#[test]
fn arashin_sunshield_exiles_two_cards_from_one_graveyard_and_taps() {
    let mut s = five_color_unfunded_setup(&["Arashin Sunshield", "Gray Ogre"]);
    let mine = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let first = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    let second = plant_in_graveyard(&mut s, 1, "Forest");
    enter_battlefield(&mut s, "Arashin Sunshield");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let first_target = Target::GraveyardCard(now(&s, first));
    assert!(s.choose_target(first_target));
    let mine_target = Target::GraveyardCard(now(&s, mine));
    assert!(!offered_targets(&s).contains(&mine_target));
    let second_target = Target::GraveyardCard(now(&s, second));
    assert!(s.choose_target(second_target));
    settle(&mut s);
    assert_eq!(zone_of(&s, first), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, second), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, mine), Some(ZoneType::Graveyard));

    let sunshield = s.battlefield_permanents_named(0, "Arashin Sunshield")[0];
    clear_summoning_sickness(&mut s, sunshield);
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "W");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, sunshield, 0);
    s.choose_target(Target::Permanent(theirs));
    settle(&mut s);
    assert!(tapped(&s, theirs));
}

#[test]
fn bearer_of_glory_has_first_strike_on_your_turn_and_pumps_the_team() {
    let mut s = five_color_unfunded_setup(&["Bearer of Glory"]);
    let bearer = s.force_permanent_on_battlefield(0, "Bearer of Glory");
    assert!(keywords(&s, bearer).has(Keyword::FirstStrike));
    s.set_player_mana_pool(0, "WWWWW");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, bearer, 0);
    settle(&mut s);
    let data = observed(&s, bearer);
    assert_eq!((data.power, data.toughness), (3, 2));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!keywords(&s, bearer).has(Keyword::FirstStrike));
}

#[test]
fn boulderborn_dragon_surveils_when_it_attacks() {
    let mut s = five_color_unfunded_setup(&["Boulderborn Dragon"]);
    let dragon = s.force_permanent_on_battlefield(0, "Boulderborn Dragon");
    clear_summoning_sickness(&mut s, dragon);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, dragon);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert!(keywords(&s, dragon).has(Keyword::Vigilance) && !tapped(&s, dragon));
}

#[test]
fn coordinated_maneuver_counts_creatures_or_destroys_an_enchantment() {
    let mut s = five_color_unfunded_setup(&[
        "Coordinated Maneuver",
        "Gray Ogre",
        "Hill Giant",
        "Teeming Dragonstorm",
    ]);
    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Gray Ogre");
    }
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let spell = force_new_card_in_hand(&mut s, 0, "Coordinated Maneuver");
    s.set_player_mana_pool(0, "WW");
    cast_card(&mut s, spell);
    choose_mode(&mut s, 0);
    s.choose_target(Target::Permanent(giant));
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Hill Giant").is_empty());

    let storm = s.force_permanent_on_battlefield(1, "Teeming Dragonstorm");
    let spell = force_new_card_in_hand(&mut s, 0, "Coordinated Maneuver");
    s.set_player_mana_pool(0, "WW");
    cast_card(&mut s, spell);
    if s.action_space().kind == ActionSpaceKind::Modal {
        choose_mode(&mut s, 1);
    }
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        s.choose_target(Target::Permanent(storm));
    }
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(1, "Teeming Dragonstorm")
        .is_empty());
}

#[test]
fn cruel_truths_draws_two_and_costs_two_life() {
    let mut s = five_color_unfunded_setup(&["Cruel Truths"]);
    let spell = force_new_card_in_hand(&mut s, 0, "Cruel Truths");
    let cards = hand(&s, 0).len();
    s.set_player_mana_pool(0, "BBBB");
    cast_card(&mut s, spell);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), cards + 1);
    s.assert_life(0, 18);
}

/// Ruling: the condition is checked on attack and again on resolution.
#[test]
fn delta_bloodflies_drains_only_while_you_control_a_countered_creature() {
    for (starts, keep) in [(true, true), (true, false), (false, false)] {
        let mut s = five_color_unfunded_setup(&["Delta Bloodflies", "Gray Ogre"]);
        let flies = s.force_permanent_on_battlefield(0, "Delta Bloodflies");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, i32::from(starts));
        clear_summoning_sickness(&mut s, flies);
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, flies);
        assert_eq!(s.game().state.stack_objects.len(), usize::from(starts));
        if !keep {
            set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 0);
        }
        settle(&mut s);
        s.assert_life(1, if keep { 19 } else { 20 });
    }
}

/// "{2} more to cast if it targets a Dragon" (CR 601.2f).
#[test]
fn dragons_prey_costs_two_more_to_target_a_dragon() {
    for (pool, dragon_offered) in [("BBB", false), ("BBBBB", true)] {
        let mut s =
            five_color_unfunded_setup(&["Dragon's Prey", "Gray Ogre", "Boulderborn Dragon"]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let dragon = s.force_permanent_on_battlefield(1, "Boulderborn Dragon");
        let spell = force_new_card_in_hand(&mut s, 0, "Dragon's Prey");
        s.set_player_mana_pool(0, pool);
        cast_card(&mut s, spell);
        let offered = offered_targets(&s);
        assert!(offered.contains(&Target::Permanent(ogre)));
        assert_eq!(
            offered.contains(&Target::Permanent(dragon)),
            dragon_offered,
            "{pool}"
        );
        let target = if dragon_offered { dragon } else { ogre };
        s.choose_target(Target::Permanent(target));
        assert_eq!(
            top_spell(&s).spent.total(),
            if dragon_offered { 5 } else { 3 }
        );
    }

    // With only a Dragon to destroy, three mana cannot cast it.
    let mut s = five_color_unfunded_setup(&["Dragon's Prey", "Boulderborn Dragon"]);
    s.force_permanent_on_battlefield(1, "Boulderborn Dragon");
    let spell = force_new_card_in_hand(&mut s, 0, "Dragon's Prey");
    s.set_player_mana_pool(0, "BBB");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, spell));
}

/// Ruling: a Dragon entering with the Globe gets no counter.
#[test]
fn dragonstorm_globe_counters_later_dragons_only() {
    let mut s =
        five_color_unfunded_setup(&["Dragonstorm Globe", "Boulderborn Dragon", "Lightning Bolt"]);
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, bolt));
    s.force_permanent_on_battlefield(0, "Dragonstorm Globe");
    enter_and_settle(&mut s, "Boulderborn Dragon");
    let dragon = s.battlefield_permanents_named(0, "Boulderborn Dragon")[0];
    assert_eq!(counters_of(&s, dragon, CounterKind::PlusOnePlusOne), 1);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, bolt));

    let mut s =
        five_color_unfunded_setup(&["Genesis Wave", "Dragonstorm Globe", "Boulderborn Dragon"]);
    s.set_player_mana_pool(0, "5GGG");
    resolve_genesis_wave_into(&mut s, &["Dragonstorm Globe", "Boulderborn Dragon"], 5);
    let dragon = s.battlefield_permanents_named(0, "Boulderborn Dragon")[0];
    assert_eq!(counters_of(&s, dragon, CounterKind::PlusOnePlusOne), 0);
}

#[test]
fn embermouth_sentinel_tops_a_basic_or_puts_it_in_with_a_dragon() {
    for dragon in [false, true] {
        let mut s = five_color_unfunded_setup(&["Embermouth Sentinel", "Boulderborn Dragon"]);
        if dragon {
            s.force_permanent_on_battlefield(0, "Boulderborn Dragon");
        }
        let forests = s.battlefield_permanents_named(0, "Forest").len();
        let land = library_card(&s, 0, "Forest");
        resolve_entry(&mut s, "Embermouth Sentinel");
        // "You may search."
        choose_mode(&mut s, 0);
        let land = now(&s, land);
        select_card(&mut s, land);
        settle(&mut s);
        if dragon {
            let entered = s.battlefield_permanents_named(0, "Forest");
            assert_eq!(entered.len(), forests + 1);
            assert!(tapped(&s, entered[forests]));
        } else {
            assert_eq!(s.battlefield_permanents_named(0, "Forest").len(), forests);
            assert_eq!(library_top(&s, 0), now(&s, land));
        }
    }
}

#[test]
fn fire_rim_form_grants_first_strike_for_the_turn_and_two_power() {
    let mut s = five_color_unfunded_setup(&["Fire-Rim Form", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let spell = force_new_card_in_hand(&mut s, 0, "Fire-Rim Form");
    s.set_player_mana_pool(0, "RR");
    cast_card(&mut s, spell);
    s.choose_target(Target::Permanent(ogre));
    settle(&mut s);
    assert_eq!(observed(&s, ogre).power, 4);
    assert!(keywords(&s, ogre).has(Keyword::FirstStrike));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(observed(&s, ogre).power, 4);
    assert!(!keywords(&s, ogre).has(Keyword::FirstStrike));
}

#[test]
fn focus_the_mind_is_cheaper_after_another_spell() {
    let mut s = five_color_unfunded_setup(&["Focus the Mind", "Lightning Bolt"]);
    let focus = force_new_card_in_hand(&mut s, 0, "Focus the Mind");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "UUU");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, focus));
    s.set_player_mana_pool(0, "RUUU");
    cast_card(&mut s, bolt);
    target_opponent(&mut s);
    settle(&mut s);
    assert!(can_cast(&s, focus));
    let cards = hand(&s, 0).len();
    cast_card(&mut s, focus);
    resolve_top(&mut s);
    if !offered_cards(&s).is_empty() {
        let discard = offered_cards(&s)[0];
        select_card(&mut s, discard);
    }
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), cards - 1 + 3 - 1);
}

// --- Commons, Gurmag Nightwatch to Seize Opportunity -------------------------

/// A funded five-color board with `spell` freshly in hand and cast.
fn cast_funded(s: &mut Scenario, spell: &str, mana: &str) -> ObjectId {
    let card = force_new_card_in_hand(s, 0, spell);
    s.set_player_mana_pool(0, mana);
    cast_card(s, card);
    card
}

fn pool(s: &Scenario) -> u32 {
    s.game().state.players[0].mana_pool.total() as u32
}

#[test]
fn gurmag_nightwatch_keeps_one_card_on_top_or_none() {
    for keep in [true, false] {
        let mut s = five_color_unfunded_setup(&["Gurmag Nightwatch", "Gray Ogre"]);
        let top = pin_library_top(&mut s, 0, &["Gray Ogre", "Forest", "Gray Ogre"]);
        resolve_entry(&mut s, "Gurmag Nightwatch");
        if keep {
            let forest = now(&s, top[1]);
            select_card(&mut s, forest);
        } else {
            assert!(s.take_action_by_type(ActionType::DeclineChoice));
        }
        settle(&mut s);
        assert_eq!(
            s.zone_size(0, ZoneType::Graveyard),
            3 - usize::from(keep),
            "keep={keep}"
        );
        assert_eq!(library_top(&s, 0) == now(&s, top[1]), keep);
    }
}

/// Ruling: with a target that became illegal the whole spell does nothing;
/// with no target at all it still draws.
#[test]
fn heritage_reclamation_destroys_or_exiles_and_draws() {
    let names = [
        "Heritage Reclamation",
        "Jade-Cast Sentinel",
        "Teeming Dragonstorm",
        "Gray Ogre",
    ];
    for (mode, name) in [(0, "Jade-Cast Sentinel"), (1, "Teeming Dragonstorm")] {
        let mut s = five_color_unfunded_setup(&names);
        let target = s.force_permanent_on_battlefield(1, name);
        cast_funded(&mut s, "Heritage Reclamation", "GG");
        choose_mode(&mut s, mode);
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::Permanent(target)));
        }
        settle(&mut s);
        assert!(s.battlefield_permanents_named(1, name).is_empty());
    }

    // No target: draw.
    let mut s = five_color_unfunded_setup(&names);
    plant_in_graveyard(&mut s, 1, "Gray Ogre");
    let cards = hand(&s, 0).len();
    cast_funded(&mut s, "Heritage Reclamation", "GG");
    if s.action_space().kind == ActionSpaceKind::Modal {
        choose_mode(&mut s, 2);
    }
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), cards + 1);

    // The target leaves: nothing happens, no draw.
    let mut s = five_color_unfunded_setup(&names);
    let ogre = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    let cards = hand(&s, 0).len();
    cast_funded(&mut s, "Heritage Reclamation", "GG");
    if s.action_space().kind == ActionSpaceKind::Modal {
        choose_mode(&mut s, 2);
    }
    let target = Target::GraveyardCard(now(&s, ogre));
    assert!(s.choose_target(target));
    let ogre = now(&s, ogre);
    move_card(&mut s, ogre, ZoneType::Exile);
    resolve_top(&mut s);
    assert_eq!(hand(&s, 0).len(), cards);
}

/// Rulings: spells cast before it entered count, only generic mana is
/// reduced, mana value is unchanged, and it does not discount itself.
#[test]
fn highspire_bell_ringer_discounts_only_the_second_spell_each_turn() {
    let names = ["Highspire Bell-Ringer", "Divination", "Llanowar Elves"];
    let mut s = five_color_unfunded_setup(&names);
    let divination = force_new_card_in_hand(&mut s, 0, "Divination");
    cast_funded(&mut s, "Llanowar Elves", "G");
    settle(&mut s);
    s.force_permanent_on_battlefield(0, "Highspire Bell-Ringer");
    s.set_player_mana_pool(0, "UC");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, divination));
    cast_card(&mut s, divination);
    let spell = top_spell(&s);
    assert_eq!(spell.spent.total(), 2);
    let card = now(&s, divination);
    assert_eq!(
        s.game().state[card].mana_cost.as_ref().unwrap().mana_value,
        3
    );
    settle(&mut s);
    // The third spell pays full price.
    let third = force_new_card_in_hand(&mut s, 0, "Divination");
    s.set_player_mana_pool(0, "UC");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, third));

    // As the second spell itself, with no other discount source.
    let mut s = five_color_unfunded_setup(&names);
    cast_funded(&mut s, "Llanowar Elves", "G");
    settle(&mut s);
    let ringer = force_new_card_in_hand(&mut s, 0, "Highspire Bell-Ringer");
    s.set_player_mana_pool(0, "UC");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, ringer));

    // A colored pip is never reduced.
    let mut s = five_color_unfunded_setup(&names);
    s.force_permanent_on_battlefield(0, "Highspire Bell-Ringer");
    cast_funded(&mut s, "Llanowar Elves", "G");
    settle(&mut s);
    let elves = force_new_card_in_hand(&mut s, 0, "Llanowar Elves");
    s.set_player_mana_pool(0, "C");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, elves));
}

#[test]
fn humbling_elder_and_iceridge_serpent_affect_only_opposing_creatures() {
    let mut s = five_color_unfunded_setup(&["Humbling Elder", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_choosing(&mut s, "Humbling Elder", theirs);
    let data = observed(&s, theirs);
    assert_eq!((data.power, data.toughness), (0, 2));

    bounces_an_opposing_creature("Iceridge Serpent");
}

/// Enter `name` and aim its entry trigger at `target`.
fn enter_choosing(s: &mut Scenario, name: &str, target: PermanentId) -> PermanentId {
    let permanent = enter_battlefield(s, name);
    while s.game().state.stack_objects.is_empty()
        && s.action_space().kind != ActionSpaceKind::ChooseTarget
    {
        s.pass_priority();
    }
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(target)));
    }
    settle(s);
    permanent
}

#[test]
fn jade_cast_sentinel_puts_a_graveyard_card_on_the_bottom_of_its_owners_library() {
    let mut s = five_color_unfunded_setup(&["Jade-Cast Sentinel", "Gray Ogre"]);
    let sentinel = s.force_permanent_on_battlefield(0, "Jade-Cast Sentinel");
    clear_summoning_sickness(&mut s, sentinel);
    let card = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    let library = s.zone_size(1, ZoneType::Library);
    s.set_player_mana_pool(0, "CC");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, sentinel, 0);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        let target = Target::GraveyardCard(now(&s, card));
        assert!(s.choose_target(target));
    }
    settle(&mut s);
    assert_eq!(s.zone_size(1, ZoneType::Library), library + 1);
    assert_eq!(s.zone_size(1, ZoneType::Graveyard), 0);
    assert_ne!(library_top(&s, 1), now(&s, card));
    assert!(tapped(&s, sentinel));
}

/// Whether the active player is asked to declare an attacker this turn.
fn offered_an_attack(s: &mut Scenario) -> bool {
    s.advance_until(
        |s| {
            s.action_space().kind == ActionSpaceKind::DeclareAttacker
                || s.current_step() == StepKind::End
        },
        "reach attackers or the end step".into(),
    );
    s.action_space().kind == ActionSpaceKind::DeclareAttacker
}

#[test]
fn krotiq_nestguard_attacks_only_on_the_turn_it_is_activated() {
    let mut s = five_color_unfunded_setup(&["Krotiq Nestguard"]);
    let guard = s.force_permanent_on_battlefield(0, "Krotiq Nestguard");
    clear_summoning_sickness(&mut s, guard);
    s.set_player_mana_pool(0, "GGG");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, guard, 0);
    settle(&mut s);
    assert!(offered_an_attack(&mut s));
    attack_with(&mut s, guard);
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Upkeep);
    assert!(!offered_an_attack(&mut s));
}

#[test]
fn lightfoot_technique_counters_and_protects_and_rebellious_strike_draws() {
    let mut s = five_color_unfunded_setup(&["Lightfoot Technique", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast_funded(&mut s, "Lightfoot Technique", "WW");
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(ogre)));
    }
    settle(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
    let granted = keywords(&s, ogre);
    assert!(granted.has(Keyword::Flying) && granted.has(Keyword::Indestructible));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!keywords(&s, ogre).has(Keyword::Flying));

    assert_targeted_pump("Rebellious Strike", "Gray Ogre", 0, (5, 2), &[], 0, 1);
}

#[test]
fn mardu_devotee_scries_two_and_filters_mana_once_a_turn() {
    let mut s = five_color_unfunded_setup(&["Mardu Devotee", "Savannah Lions"]);
    resolve_entry(&mut s, "Mardu Devotee");
    assert_eq!(s.action_space().kind, ActionSpaceKind::Scry);
    settle(&mut s);
    let lions = [0, 1].map(|_| force_new_card_in_hand(&mut s, 0, "Savannah Lions"));
    s.set_player_mana_pool(0, "CCCC");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, lions[0]);
    settle(&mut s);
    assert!(!can_cast(&s, lions[1]), "activated already this turn");
}

#[test]
fn meticulous_artisan_makes_a_treasure_and_has_prowess() {
    let mut s = five_color_unfunded_setup(&["Meticulous Artisan", "Divination"]);
    let artisan = enter_and_settle(&mut s, "Meticulous Artisan");
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);
    let artisan = s.game().state.permanent_of(now(&s, artisan)).unwrap();
    cast_funded(&mut s, "Divination", "UUU");
    settle(&mut s);
    let data = observed(&s, artisan);
    assert_eq!((data.power, data.toughness), (4, 4));
}

#[test]
fn monastery_messenger_puts_a_noncreature_nonland_card_on_top() {
    let mut s =
        five_color_unfunded_setup(&["Monastery Messenger", "Divination", "Gray Ogre", "Forest"]);
    let spell = plant_in_graveyard(&mut s, 0, "Divination");
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let land = plant_in_graveyard(&mut s, 0, "Forest");
    enter_battlefield(&mut s, "Monastery Messenger");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let offered = offered_targets(&s);
    for card in [ogre, land] {
        assert!(!offered.contains(&Target::GraveyardCard(now(&s, card))));
    }
    let target = Target::GraveyardCard(now(&s, spell));
    assert!(s.choose_target(target));
    settle(&mut s);
    assert_eq!(library_top(&s, 0), now(&s, spell));
}

/// "If that creature would die this turn, exile it instead" outlives the
/// damage; an illegal target means no mana either.
#[test]
fn narsets_rebuke_exiles_the_creature_it_damaged_and_adds_three_mana() {
    // Lethal damage.
    let mut s = five_color_unfunded_setup(&["Narset's Rebuke", "Hill Giant", "Lightning Bolt"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let card = card_of(&s, giant);
    cast_funded(&mut s, "Narset's Rebuke", "RRRRR");
    s.choose_target(Target::Permanent(giant));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert_eq!(pool(&s), 3);

    // Survives the five damage, dies later this turn.
    let mut s = five_color_unfunded_setup(&["Narset's Rebuke", "Hill Giant", "Lightning Bolt"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    set_counters(&mut s, giant, CounterKind::PlusOnePlusOne, 4);
    let card = card_of(&s, giant);
    cast_funded(&mut s, "Narset's Rebuke", "RRRRR");
    s.choose_target(Target::Permanent(giant));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
    bolt(&mut s, giant);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));

    // Target gone: no mana.
    let mut s = five_color_unfunded_setup(&["Narset's Rebuke", "Hill Giant", "Lightning Bolt"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    cast_funded(&mut s, "Narset's Rebuke", "RRRRR");
    s.choose_target(Target::Permanent(giant));
    let giant = card_of(&s, giant);
    move_card(&mut s, giant, ZoneType::Graveyard);
    resolve_top(&mut s);
    assert_eq!(pool(&s), 0);
}

#[test]
fn reputable_merchant_adds_a_counter_when_it_enters_and_when_it_dies() {
    let mut s = five_color_unfunded_setup(&["Reputable Merchant", "Gray Ogre", "Lightning Bolt"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let merchant = enter_choosing(&mut s, "Reputable Merchant", ogre);
    let on_ogre = |s: &Scenario| counters_of(s, ogre, CounterKind::PlusOnePlusOne);
    assert_eq!(on_ogre(&s), 1);
    bolt(&mut s, merchant);
    settle(&mut s);
    assert_eq!(on_ogre(&s), 2);
}

#[test]
fn rescue_leopard_loots_when_it_becomes_tapped() {
    for discard in [true, false] {
        let mut s = five_color_unfunded_setup(&["Rescue Leopard", "Gray Ogre"]);
        let leopard = s.force_permanent_on_battlefield(0, "Rescue Leopard");
        clear_summoning_sickness(&mut s, leopard);
        let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        let cards = hand(&s, 0).len();
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, leopard);
        resolve_top(&mut s);
        if discard {
            let ogre = now(&s, ogre);
            select_card(&mut s, ogre);
        } else {
            assert!(s.take_action_by_type(ActionType::DeclineChoice));
        }
        assert_eq!(hand(&s, 0).len(), cards);
        assert_eq!(zone_of(&s, ogre) == Some(ZoneType::Graveyard), discard);
        // CR 701.9a: the move is a discard, not just a trip to the graveyard.
        assert_eq!(
            s.game().state.turn.history[0].cards_discarded,
            u16::from(discard)
        );
    }
}

#[test]
fn ringing_strike_mastery_locks_a_creature_its_controller_can_pay_to_untap() {
    let mut s = five_color_unfunded_setup(&["Ringing Strike Mastery", "Gray Ogre"]);
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast_funded(&mut s, "Ringing Strike Mastery", "U");
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(theirs)));
    }
    settle(&mut s);
    assert!(tapped(&s, theirs));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(tapped(&s, theirs), "skips the untap step");
    s.set_player_mana_pool(1, "CCCCC");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, theirs, 0);
    settle(&mut s);
    assert!(!tapped(&s, theirs));
}

/// The owner, not the caster, picks the end of the library.
#[test]
fn riverwalk_technique_tucks_a_nonland_permanent_or_counters_a_noncreature_spell() {
    let names = ["Riverwalk Technique", "Hill Giant", "Divination", "Forest"];
    for (end, on_top) in [(0, true), (1, false)] {
        let mut s = five_color_unfunded_setup(&names);
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        let forest = s.force_permanent_on_battlefield(1, "Forest");
        let card = card_of(&s, giant);
        cast_funded(&mut s, "Riverwalk Technique", "UUUU");
        if s.action_space().kind == ActionSpaceKind::Modal {
            choose_mode(&mut s, 0);
        }
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(!offered_targets(&s).contains(&Target::Permanent(forest)));
            assert!(s.choose_target(Target::Permanent(giant)));
        }
        s.pass_priority();
        s.pass_priority();
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        choose_mode(&mut s, end);
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Library));
        assert_eq!(library_top(&s, 1) == now(&s, card), on_top);
    }

    let mut s = five_color_unfunded_setup(&names);
    let divination = cast_funded(&mut s, "Divination", "UUU");
    let cards = hand(&s, 0).len();
    let counter = force_new_card_in_hand(&mut s, 0, "Riverwalk Technique");
    s.set_player_mana_pool(0, "UUUU");
    cast_card(&mut s, counter);
    if s.action_space().kind == ActionSpaceKind::Modal {
        choose_mode(&mut s, 1);
    }
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        let target = Target::StackSpell(now(&s, divination));
        assert!(s.choose_target(target));
    }
    settle(&mut s);
    assert_eq!(zone_of(&s, divination), Some(ZoneType::Graveyard));
    assert_eq!(hand(&s, 0).len(), cards);
}

#[test]
fn salt_road_packbeast_costs_less_per_creature_and_draws() {
    let mut s = five_color_unfunded_setup(&["Salt Road Packbeast", "Gray Ogre", "Hill Giant"]);
    let beast = force_new_card_in_hand(&mut s, 0, "Salt Road Packbeast");
    s.set_player_mana_pool(0, "WCCC");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, beast));
    for name in ["Gray Ogre", "Hill Giant"] {
        for _ in 0..3 {
            s.force_permanent_on_battlefield(0, name);
        }
    }
    // The white pip survives any number of creatures.
    s.set_player_mana_pool(0, "C");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, beast));
    s.set_player_mana_pool(0, "W");
    s.game_mut().scenario_refresh_priority().unwrap();
    let cards = hand(&s, 0).len();
    cast_card(&mut s, beast);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), cards);
}

#[test]
fn sarkhans_resolve_pumps_or_destroys_a_flier() {
    let names = ["Sarkhan's Resolve", "Gray Ogre", "Boulderborn Dragon"];
    for mode in [0, 1] {
        let mut s = five_color_unfunded_setup(&names);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let dragon = s.force_permanent_on_battlefield(1, "Boulderborn Dragon");
        cast_funded(&mut s, "Sarkhan's Resolve", "GG");
        choose_mode(&mut s, mode);
        if mode == 0 {
            assert!(s.choose_target(Target::Permanent(ogre)));
        } else if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(!offered_targets(&s).contains(&Target::Permanent(ogre)));
            assert!(s.choose_target(Target::Permanent(dragon)));
        }
        settle(&mut s);
        assert_eq!(observed(&s, ogre).power, if mode == 0 { 5 } else { 2 });
        assert_eq!(
            s.battlefield_permanents_named(1, "Boulderborn Dragon")
                .len(),
            1 - mode
        );
    }
}

/// Ruling: the exiled cards follow normal timing and the land limit.
#[test]
fn seize_opportunity_lends_two_cards_or_pumps_two_creatures() {
    let names = ["Seize Opportunity", "Gray Ogre", "Forest"];
    let mut s = five_color_unfunded_setup(&names);
    let top = pin_library_top(&mut s, 0, &["Forest", "Forest"]);
    cast_funded(&mut s, "Seize Opportunity", "RRR");
    if s.action_space().kind == ActionSpaceKind::Modal {
        choose_mode(&mut s, 0);
    }
    settle(&mut s);
    let lands: Vec<_> = top.iter().map(|&card| now(&s, card)).collect();
    assert!(can_play_land(&s, lands[0]));
    assert!(s.take_action_by_type(ActionType::PriorityPlayLand));
    settle(&mut s);
    let unplayed = lands
        .iter()
        .copied()
        .find(|&card| zone_of(&s, card) == Some(ZoneType::Exile))
        .unwrap();
    assert!(!can_play_land(&s, unplayed), "one land a turn");
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(
        can_play_land(&s, unplayed),
        "until the end of your next turn"
    );

    let mut s = five_color_unfunded_setup(&names);
    let ogres = [0, 1].map(|_| s.force_permanent_on_battlefield(0, "Gray Ogre"));
    cast_funded(&mut s, "Seize Opportunity", "RRR");
    choose_mode(&mut s, 1);
    for ogre in ogres {
        assert!(s.choose_target(Target::Permanent(ogre)));
    }
    settle(&mut s);
    for ogre in ogres {
        let data = observed(&s, ogre);
        assert_eq!((data.power, data.toughness), (4, 3));
    }
}

#[test]
fn sibsig_appraiser_keeps_one_of_two_and_bins_the_other() {
    let mut s = five_color_unfunded_setup(&["Sibsig Appraiser", "Gray Ogre", "Forest"]);
    let top = pin_library_top(&mut s, 0, &["Forest", "Gray Ogre"]);
    resolve_entry(&mut s, "Sibsig Appraiser");
    assert_eq!(offered_cards(&s).len(), 2);
    let kept = now(&s, top[1]);
    select_card(&mut s, kept);
    settle(&mut s);
    assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Graveyard));
}

#[test]
fn snowmelt_stag_is_five_two_on_your_turn_and_can_slip_past_blockers() {
    let mut s = five_color_unfunded_setup(&["Snowmelt Stag", "Gray Ogre"]);
    let stag = s.force_permanent_on_battlefield(0, "Snowmelt Stag");
    let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, stag);
    set_counters(&mut s, stag, CounterKind::PlusOnePlusOne, 1);
    // Base power and toughness; the counter still applies (CR 613.4).
    assert_eq!(s.game().characteristics(stag).pt(), (6, 3));
    s.set_player_mana_pool(0, "UUUUUUU");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, stag, 0);
    settle(&mut s);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, stag);
    s.advance_to_active_step(0, StepKind::CombatDamage);
    settle(&mut s);
    s.assert_life(1, 14);
    assert!(s.game().state.permanents[blocker].is_some());
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(stag).pt(), (3, 6));
}

#[test]
fn stormplain_detainment_exiles_until_it_leaves() {
    crate::support::cards::assert_linked_exile_departure("Stormplain Detainment", false, 0);
    crate::support::cards::assert_linked_exiled_aura_return("Stormplain Detainment");
}

/// Rulings: counters cease to exist, Equipment is left behind, the card comes
/// back as a new object, and a token never comes back.
#[test]
fn stormplain_detainment_forgets_counters_and_equipment_and_ends_tokens() {
    let names = [
        "Stormplain Detainment",
        "Gray Ogre",
        "Colossus Hammer",
        "Underfoot Underdogs",
        "Disenchant",
        "Pacifism",
    ];
    for target_token in [false, true] {
        let mut s = five_color_unfunded_setup(&names);
        let target = if target_token {
            resolve_entry(&mut s, "Underfoot Underdogs");
            s.battlefield_permanents_named(0, "Goblin Token")[0]
        } else {
            s.force_permanent_on_battlefield(0, "Gray Ogre")
        };
        let hammer = s.force_permanent_on_battlefield(0, "Colossus Hammer");
        let card = card_of(&s, target);
        let aura = s.force_permanent_on_battlefield(0, "Pacifism");
        let aura_card = card_of(&s, aura);
        s.game_mut().state.permanents[aura]
            .as_mut()
            .unwrap()
            .attached_to = Some(AttachmentTarget::Permanent(card));
        set_counters(&mut s, target, CounterKind::PlusOnePlusOne, 2);
        s.game_mut().state.permanents[hammer]
            .as_mut()
            .unwrap()
            .attached_to = Some(AttachmentTarget::Permanent(card));
        // Player 1 controls the enchantment, so the target is an opponent's.
        s.advance_to_active_step(1, StepKind::Main);
        let light = force_new_card_in_hand(&mut s, 1, "Stormplain Detainment");
        s.set_player_mana_pool(1, "WWW");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, light);
        s.pass_priority();
        s.pass_priority();
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::Permanent(target)));
        }
        settle(&mut s);
        assert!(s.game().state.permanents[target].is_none());
        assert_eq!(zone_of(&s, aura_card), Some(ZoneType::Graveyard));
        assert_eq!(
            s.game().state.permanents[hammer]
                .as_ref()
                .unwrap()
                .attached_to,
            None
        );
        let light = s.battlefield_permanents_named(1, "Stormplain Detainment")[0];
        s.set_player_mana_pool(0, "WW");
        let disenchant = force_new_card_in_hand(&mut s, 0, "Disenchant");
        s.game_mut().scenario_refresh_priority().unwrap();
        if s.action_space().player != Some(PlayerId(0)) {
            s.pass_priority();
        }
        cast_card(&mut s, disenchant);
        assert!(s.choose_target(Target::Permanent(light)));
        settle(&mut s);
        if target_token {
            assert!(s.battlefield_permanents_named(0, "Goblin Token").is_empty());
        } else {
            let back = s.game().state.permanent_of(now(&s, card)).unwrap();
            assert_ne!(back, target);
            assert_eq!(counters_of(&s, back, CounterKind::PlusOnePlusOne), 0);
        }
    }
}

#[test]
fn sultai_and_temur_devotees_filter_mana_once_a_turn() {
    for name in ["Sultai Devotee", "Temur Devotee"] {
        let mut s = five_color_unfunded_setup(&[name, "Llanowar Elves"]);
        s.force_permanent_on_battlefield(0, name);
        let elves = [0, 1].map(|_| force_new_card_in_hand(&mut s, 0, "Llanowar Elves"));
        s.set_player_mana_pool(0, "CC");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, elves[0]);
        settle(&mut s);
        assert_eq!(zone_of(&s, elves[0]), Some(ZoneType::Battlefield), "{name}");
        assert!(!can_cast(&s, elves[1]), "{name} filtered already");
    }
}

#[test]
fn summit_intimidator_stops_a_blocker_this_turn() {
    let mut s = five_color_unfunded_setup(&["Summit Intimidator", "Gray Ogre"]);
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_battlefield(&mut s, "Summit Intimidator");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(theirs)));
    settle(&mut s);
    assert!(!cant_block_sources(&s, theirs).is_empty());
}

#[test]
fn tempest_hawk_may_fetch_another_after_combat_damage() {
    for search in [true, false] {
        let mut s = five_color_unfunded_setup(&["Tempest Hawk", "Gray Ogre"]);
        let hawk = s.force_permanent_on_battlefield(0, "Tempest Hawk");
        clear_summoning_sickness(&mut s, hawk);
        let hawks = hand(&s, 0).len();
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, hawk);
        pass_until(&mut s, ActionSpaceKind::Modal);
        choose_mode(&mut s, usize::from(!search));
        if search {
            let found = offered_cards(&s);
            assert!(found
                .iter()
                .all(|&id| s.game().state[id].name == "Tempest Hawk"));
            select_card(&mut s, found[0]);
        }
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), hawks + usize::from(search));
    }
}

#[test]
fn temur_tawnyback_loots_and_its_hybrid_pips_take_two_generic() {
    let mut s = five_color_unfunded_setup(&["Temur Tawnyback", "Gray Ogre"]);
    let beast = force_new_card_in_hand(&mut s, 0, "Temur Tawnyback");
    // {R} is missing, so that pip costs two.
    s.set_player_mana_pool(0, "GUCC");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, beast));
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    cast_card(&mut s, beast);
    pay_rest(&mut s);
    pass_until(&mut s, ActionSpaceKind::Discard);
    let ogre = now(&s, ogre);
    select_card(&mut s, ogre);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
}

/// Draws with a counter in play; otherwise, or if the draw cannot happen, grows.
#[test]
fn trade_route_envoy_grows_exactly_when_it_does_not_draw() {
    for (counter, cant_draw) in [(true, false), (false, false), (true, true)] {
        let mut s = five_color_unfunded_setup(&["Trade Route Envoy", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        if counter {
            set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
        }
        if cant_draw {
            player_effect(&mut s, 0, Modification::CantDraw, EffectDuration::EndOfTurn);
        }
        let cards = hand(&s, 0).len();
        let envoy = resolve_entry(&mut s, "Trade Route Envoy");
        settle(&mut s);
        let drew = counter && !cant_draw;
        assert_eq!(hand(&s, 0).len(), cards + usize::from(drew));
        assert_eq!(
            counters_of(&s, envoy, CounterKind::PlusOnePlusOne),
            i32::from(!drew)
        );
    }
}

#[test]
fn unburied_earthcarver_eats_another_creature_for_a_counter() {
    let mut s = five_color_unfunded_setup(&["Unburied Earthcarver", "Gray Ogre"]);
    let carver = s.force_permanent_on_battlefield(0, "Unburied Earthcarver");
    s.set_player_mana_pool(0, "CC");
    assert!(!offers_ability(&mut s, carver, 0), "not itself");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = card_of(&s, ogre);
    activate(&mut s, carver, 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    assert_eq!(counters_of(&s, carver, CounterKind::PlusOnePlusOne), 1);
}

/// Ruling: power is checked as the ability resolves, not afterwards.
#[test]
fn underfoot_underdogs_checks_power_only_until_resolution() {
    for pump_first in [true, false] {
        let mut s = five_color_unfunded_setup(&["Underfoot Underdogs", "Gray Ogre"]);
        let dogs = resolve_entry(&mut s, "Underfoot Underdogs");
        assert_eq!(s.battlefield_permanents_named(0, "Goblin Token").len(), 1);
        clear_summoning_sickness(&mut s, dogs);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.set_player_mana_pool(0, "C");
        s.game_mut().scenario_refresh_priority().unwrap();
        activate(&mut s, dogs, 0);
        assert!(s.choose_target(Target::Permanent(ogre)));
        pay_rest(&mut s);
        assert_eq!(s.game().state.stack_objects.len(), 1);
        if !pump_first {
            resolve_top(&mut s);
            assert!(s.game().state.stack_objects.is_empty());
        }
        set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 3);
        settle(&mut s);
        let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let blocks = blocks_against(&mut s, ogre);
        // Each asked blocker comes with the attackers it may block.
        assert_eq!(
            blocks
                .iter()
                .any(|(id, attackers)| *id == blocker && !attackers.is_empty()),
            pump_first
        );
    }
}

#[test]
fn undergrowth_leopard_trades_itself_for_an_artifact() {
    crate::support::play::sacrifices_itself_to_destroy_an_artifact("Undergrowth Leopard", "Forest");
}

#[test]
fn watcher_of_the_wayside_mills_the_chosen_player_and_gains_two() {
    let mut s = five_color_unfunded_setup(&["Watcher of the Wayside"]);
    let library = s.zone_size(1, ZoneType::Library);
    enter_battlefield(&mut s, "Watcher of the Wayside");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(s.zone_size(1, ZoneType::Library), library - 2);
    s.assert_life(0, 22);
}

/// Ruling: if the creature dies first, the Aura stays in the graveyard.
#[test]
fn wingspan_stride_returns_only_while_it_is_still_attached() {
    for die in [false, true] {
        let mut s = five_color_unfunded_setup(&["Wingspan Stride", "Gray Ogre", "Lightning Bolt"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let stride = cast_funded(&mut s, "Wingspan Stride", "U");
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::Permanent(ogre)));
        }
        settle(&mut s);
        assert_eq!(s.game().characteristics(ogre).pt(), (3, 3));
        assert!(keywords(&s, ogre).has(Keyword::Flying));
        let aura = s.game().state.permanent_of(now(&s, stride)).unwrap();
        s.set_player_mana_pool(0, "UUU");
        s.game_mut().scenario_refresh_priority().unwrap();
        activate(&mut s, aura, 0);
        if die {
            bolt(&mut s, ogre);
        }
        settle(&mut s);
        let zone = if die {
            ZoneType::Graveyard
        } else {
            ZoneType::Hand
        };
        assert_eq!(zone_of(&s, stride), Some(zone));
    }
}

#[test]
fn worthy_cost_needs_a_creature_to_sacrifice_and_exiles() {
    let mut s = five_color_unfunded_setup(&["Worthy Cost", "Gray Ogre", "Hill Giant"]);
    let theirs = s.force_permanent_on_battlefield(1, "Hill Giant");
    let spell = force_new_card_in_hand(&mut s, 0, "Worthy Cost");
    s.set_player_mana_pool(0, "B");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, spell));
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let (mine, card) = (card_of(&s, ogre), card_of(&s, theirs));
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(theirs)));
    }
    settle(&mut s);
    assert_eq!(zone_of(&s, mine), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
}

fn into_hand_and_cast(s: &mut Scenario, name: &str, target: PermanentId) {
    if s.game().state.players[0].mana_pool.total() == 0 {
        s.set_player_mana_pool(0, "20");
    }
    let card = force_new_card_in_hand(s, 0, name);
    cast_card(s, card);
    assert!(s.choose_target(Target::Permanent(target)));
}

#[test]
fn stalwart_successor_adds_a_counter_only_to_a_creatures_first_counters_of_the_turn() {
    let mut s = five_color_setup(&[
        "Stalwart Successor",
        "Gray Ogre",
        "Hill Giant",
        "Snakeskin Veil",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    // Counters put before Stalwart Successor arrives still used up the turn's
    // first time.
    let earlier = s.force_permanent_on_battlefield(0, "Hill Giant");
    s.set_player_mana_pool(0, "GGGG");
    into_hand_and_cast(&mut s, "Snakeskin Veil", earlier);
    settle(&mut s);
    assert_eq!(counters_of(&s, earlier, CounterKind::PlusOnePlusOne), 1);

    s.force_permanent_on_battlefield(0, "Stalwart Successor");
    for (target, expected) in [(ogre, 2), (ogre, 3), (earlier, 2)] {
        s.set_player_mana_pool(0, "G");
        into_hand_and_cast(&mut s, "Snakeskin Veil", target);
        settle(&mut s);
        assert_eq!(
            counters_of(&s, target, CounterKind::PlusOnePlusOne),
            expected
        );
    }
}

#[test]
fn karakyk_guardian_loses_hexproof_once_it_has_dealt_damage() {
    let mut s = five_color_setup(&["Karakyk Guardian", "Gray Ogre", "Bite Down"]);
    let guardian = s.force_permanent_on_battlefield(0, "Karakyk Guardian");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, guardian);
    assert!(keywords(&s, guardian).has(Keyword::Hexproof));

    // CR 120.8: a source with no power deals no damage.
    let mut harmless = s.clone();
    until_end_of_turn(
        &mut harmless,
        guardian,
        Modification::ModifyPt {
            power: -6,
            toughness: 0,
        },
    );
    harmless.set_player_mana_pool(0, "GG");
    into_hand_and_cast(&mut harmless, "Bite Down", guardian);
    assert!(harmless.choose_target(Target::Permanent(ogre)));
    settle(&mut harmless);
    assert!(keywords(&harmless, guardian).has(Keyword::Hexproof));

    s.set_player_mana_pool(0, "GG");
    into_hand_and_cast(&mut s, "Bite Down", guardian);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(!keywords(&s, guardian).has(Keyword::Hexproof));
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(!keywords(&s, guardian).has(Keyword::Hexproof));
}

#[test]
fn desperate_measures_draws_only_for_a_death_under_your_control() {
    let mut s = five_color_setup(&[
        "Desperate Measures",
        "Gray Ogre",
        "Savannah Lions",
        "Unsummon",
        "Lightning Bolt",
    ]);
    let lions = s.force_permanent_on_battlefield(0, "Savannah Lions");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");

    // 0 toughness: it dies as the spell finishes, and the watcher sees it.
    let mut shrunk = s.clone();
    let before = hand(&shrunk, 0).len();
    shrunk.set_player_mana_pool(0, "B");
    into_hand_and_cast(&mut shrunk, "Desperate Measures", lions);
    settle(&mut shrunk);
    assert_eq!(hand(&shrunk, 0).len(), before + 2);

    for (target, drawn) in [(ogre, 2), (theirs, 0)] {
        let mut branch = s.clone();
        let before = hand(&branch, 0).len();
        branch.set_player_mana_pool(0, "B");
        into_hand_and_cast(&mut branch, "Desperate Measures", target);
        settle(&mut branch);
        assert_eq!(hand(&branch, 0).len(), before);
        bolt(&mut branch, target);
        settle(&mut branch);
        assert_eq!(hand(&branch, 0).len(), before + drawn);
    }

    // Leaving without dying retires the watcher.
    let mut bounced = s.clone();
    bounced.set_player_mana_pool(0, "B");
    into_hand_and_cast(&mut bounced, "Desperate Measures", ogre);
    settle(&mut bounced);
    bounced.set_player_mana_pool(0, "U");
    into_hand_and_cast(&mut bounced, "Unsummon", ogre);
    settle(&mut bounced);
    assert!(bounced.game().state.delayed_triggers.is_empty());
}

/// Ruling 2025-04-04: a Guardian that returns is a new object (CR 400.7), and
/// a trigger that fires as it first deals damage can already target it.
#[test]
fn karakyk_guardian_returns_hexproof_and_a_simultaneous_trigger_can_target_it() {
    let mut s = five_color_setup(&["Karakyk Guardian", "Pyre Spawn", "Bite Down"]);
    let guardian = s.force_permanent_on_battlefield(0, "Karakyk Guardian");
    let spawn = s.force_permanent_on_battlefield(1, "Pyre Spawn");
    s.set_player_mana_pool(0, "GG");
    into_hand_and_cast(&mut s, "Bite Down", guardian);
    assert!(s.choose_target(Target::Permanent(spawn)));
    resolve_top(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(offered_targets(&s).contains(&Target::Permanent(guardian)));

    let object = card_of(&s, guardian);
    choose(&mut s, |a| matches!(a, Action::ChooseTarget { .. }));
    settle(&mut s);
    let returned = move_card(&mut s, object, ZoneType::Hand);
    move_card(&mut s, returned, ZoneType::Battlefield);
    let object = now(&s, returned);
    let returned = permanent_of(&s, object).expect("returned");
    assert!(keywords(&s, returned).has(Keyword::Hexproof));
}

/// Ruling 2025-04-04: the delayed trigger asks only who controlled the object
/// as it died, creature or not.
#[test]
fn desperate_measures_follows_the_object_not_its_type_or_first_controller() {
    let mut s = five_color_setup(&["Desperate Measures", "Gray Ogre", "Act of Treason"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");

    let mut animated = s.clone();
    let before = hand(&animated, 0).len();
    animated.set_player_mana_pool(0, "B");
    into_hand_and_cast(&mut animated, "Desperate Measures", ogre);
    settle(&mut animated);
    until_end_of_turn(
        &mut animated,
        ogre,
        Modification::SetTypes {
            types: [CardType::Artifact].into_iter().collect(),
            subtypes: Vec::new(),
        },
    );
    let object = card_of(&animated, ogre);
    move_card(&mut animated, object, ZoneType::Graveyard);
    animated.game_mut().scenario_refresh_priority().unwrap();
    animated.pass_priority();
    settle(&mut animated);
    assert_eq!(hand(&animated, 0).len(), before + 2);

    // Taken after the spell resolved, their creature dies under your control.
    let before = hand(&s, 0).len();
    s.set_player_mana_pool(0, "B");
    into_hand_and_cast(&mut s, "Desperate Measures", theirs);
    settle(&mut s);
    s.set_player_mana_pool(0, "RRR");
    into_hand_and_cast(&mut s, "Act of Treason", theirs);
    settle(&mut s);
    let object = card_of(&s, theirs);
    move_card(&mut s, object, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 2);
}

#[test]
fn reverberating_summons_wakes_after_two_spells_and_trades_the_hand_for_two_cards() {
    let mut s = five_color_setup(&["Reverberating Summons", "Gray Ogre", "Hill Giant"]);
    let summons = s.force_permanent_on_battlefield(0, "Reverberating Summons");
    let is_creature = |s: &Scenario| s.game().characteristics(summons).types.is_creature();

    let mut quiet = s.clone();
    quiet.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert!(!is_creature(&quiet));

    for _ in 0..2 {
        s.set_player_mana_pool(0, "RRRR");
        let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        cast_card(&mut s, ogre);
        settle(&mut s);
    }
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    settle(&mut s);
    assert!(is_creature(&s));
    assert_eq!(s.game().characteristics(summons).pt(), (3, 3));
    assert!(keywords(&s, summons).has(Keyword::Haste));

    // CR 118.3: the whole hand is the cost, and an empty hand pays it.
    for held in [2, 0] {
        let mut branch = quiet.clone();
        for object in hand(&branch, 0) {
            move_card(&mut branch, object, ZoneType::Library);
        }
        let held: Vec<_> = ["Gray Ogre", "Hill Giant"][..held]
            .iter()
            .map(|name| force_new_card_in_hand(&mut branch, 0, name))
            .collect();
        branch.set_player_mana_pool(0, "RR");
        activate(&mut branch, summons, 0);
        settle(&mut branch);
        for card in held {
            let card = now(&branch, card);
            assert_eq!(zone_of(&branch, card), Some(ZoneType::Graveyard));
        }
        assert_eq!(hand(&branch, 0).len(), 2);
        assert!(branch.game().state.permanents[summons].is_none());
    }
}

#[test]
fn sonic_shrieker_makes_only_a_player_it_damaged_discard() {
    let mut s = five_color_setup(&["Sonic Shrieker", "Gray Ogre", "Hill Giant"]);
    let theirs = s.force_permanent_on_battlefield(1, "Hill Giant");
    for player in [0, 1] {
        force_new_card_in_hand(&mut s, player, "Gray Ogre");
    }
    let before = [hand(&s, 0).len(), hand(&s, 1).len()];

    // (target, prevented, who discards)
    for (target, prevented, discards) in [
        (Target::Player(PlayerId(1)), false, Some(1)),
        (Target::Player(PlayerId(0)), false, Some(0)),
        (Target::Permanent(theirs), false, None),
        (Target::Player(PlayerId(1)), true, None),
    ] {
        let mut branch = s.clone();
        if prevented {
            player_effect(
                &mut branch,
                1,
                Modification::replacement(ReplacementEffect::ModifyDamage {
                    source: DamageSource::any(),
                    recipient: DamageRecipient::any(),
                    kind: DamageKind::Any,
                    transform: DamageTransform::PreventAll,
                }),
                EffectDuration::EndOfTurn,
            );
        }
        let life = [branch.life(0), branch.life(1)];
        enter_battlefield(&mut branch, "Sonic Shrieker");
        branch.advance_until(
            |s| s.action_space().kind == ActionSpaceKind::ChooseTarget,
            "enters target".into(),
        );
        assert!(branch.choose_target(target));
        settle(&mut branch);
        let damaged = |seat: usize| match target {
            Target::Player(player) if player.0 == seat && !prevented => 2,
            _ => 0,
        };
        assert_eq!(branch.life(0), life[0] + 2 - damaged(0));
        assert_eq!(branch.life(1), life[1] - damaged(1));
        for seat in [0, 1] {
            let lost = usize::from(discards == Some(seat));
            assert_eq!(hand(&branch, seat).len(), before[seat] - lost);
        }
    }
}

#[test]
fn formation_breaker_cannot_be_blocked_by_smaller_creatures() {
    let mut s = five_color_setup(&["Formation Breaker", "Llanowar Elves", "Gray Ogre"]);
    let breaker = s.force_permanent_on_battlefield(0, "Formation Breaker");
    s.force_permanent_on_battlefield(1, "Llanowar Elves");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let may_block = |s: &mut Scenario| -> Vec<PermanentId> {
        blocks_against(s, breaker)
            .into_iter()
            .filter(|(_, attackers)| attackers.contains(&breaker))
            .map(|(blocker, _)| blocker)
            .collect()
    };

    let mut printed = s.clone();
    // Printed 2/1: the 1/1 is smaller; the 2/2 is not.
    assert_eq!(may_block(&mut printed), [ogre]);
    // With a counter it is 4/4, larger than both.
    set_counters(&mut s, breaker, CounterKind::PlusOnePlusOne, 1);
    assert_eq!(s.game().characteristics(breaker).pt(), (4, 4));
    assert!(may_block(&mut s).is_empty());
}

/// Ruling 2025-04-04: power is compared only as blockers are declared.
#[test]
fn formation_breaker_stays_blocked_once_it_has_been_blocked() {
    let mut s = five_color_setup(&["Formation Breaker", "Gray Ogre"]);
    let breaker = s.force_permanent_on_battlefield(0, "Formation Breaker");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, breaker);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, breaker);
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::DeclareBlocker,
        "blockers".into(),
    );
    s.declare_block();
    set_counters(&mut s, breaker, CounterKind::PlusOnePlusOne, 3);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    // Blocked: the defending player took nothing and the blocker died.
    assert_eq!(s.life(1), 20);
    assert!(s.game().state.permanents[ogre].is_none());
}

#[test]
fn hundred_battle_veteran_counts_counter_kinds_among_your_creatures() {
    let mut s = five_color_setup(&["Hundred-Battle Veteran", "Gray Ogre", "Hill Giant"]);
    let veteran = s.force_permanent_on_battlefield(0, "Hundred-Battle Veteran");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Hill Giant");

    // Three finality counters and any number of +1/+1 are two kinds.
    set_counters(&mut s, veteran, CounterKind::Finality, 3);
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 3);
    set_counters(&mut s, theirs, CounterKind::Stun, 1);
    let land = s.force_permanent_on_battlefield(0, "Mountain");
    set_counters(&mut s, land, CounterKind::Loyalty, 1);
    assert_eq!(s.game().characteristics(veteran).pt(), (4, 2));
    set_counters(&mut s, ogre, CounterKind::Stun, 1);
    assert_eq!(s.game().characteristics(veteran).pt(), (6, 6));
    set_counters(&mut s, ogre, CounterKind::Stun, 0);
    assert_eq!(s.game().characteristics(veteran).pt(), (4, 2));
}

/// Rulings 2025-04-04: the graveyard cast pays the normal cost at the normal
/// time and goes straight to the stack; a countered one may be cast again.
#[test]
fn hundred_battle_veteran_is_cast_from_the_graveyard_like_any_creature() {
    let mut s = five_color_unfunded_setup(&["Hundred-Battle Veteran", "Counterspell"]);
    let card = plant_in_graveyard(&mut s, 0, "Hundred-Battle Veteran");

    let mut early = s.clone();
    early.set_player_mana_pool(0, "BBBB");
    early.advance_to_active_step(1, StepKind::Upkeep);
    assert!(!can_cast(&early, card));

    s.set_player_mana_pool(0, "BBB");
    assert!(!can_cast(&s, card));
    s.set_player_mana_pool(0, "BBBB");
    cast_card(&mut s, card);
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Stack));

    let spell = now(&s, card);
    let counter = force_new_card_in_hand(&mut s, 1, "Counterspell");
    s.set_player_mana_pool(1, "UU");
    s.pass_priority();
    cast_card(&mut s, counter);
    assert!(s.choose_target(Target::StackSpell(spell)));
    settle(&mut s);
    let card = now(&s, card);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    s.set_player_mana_pool(0, "BBBB");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, card));
}

/// Rulings 2025-04-04: finality counters exile it only on the way from the
/// battlefield to a graveyard, are not an ability it can lose, and more than
/// one changes nothing.
#[test]
fn hundred_battle_veteran_enters_with_finality_that_only_replaces_death() {
    let mut s = five_color_setup(&["Hundred-Battle Veteran", "Unsummon"]);
    let card = plant_in_graveyard(&mut s, 0, "Hundred-Battle Veteran");
    cast_card(&mut s, card);
    settle(&mut s);
    let veteran = permanent_of(&s, now(&s, card)).expect("entered");
    assert_eq!(counters_of(&s, veteran, CounterKind::Finality), 1);

    let mut bounced = s.clone();
    bounced.set_player_mana_pool(0, "U");
    into_hand_and_cast(&mut bounced, "Unsummon", veteran);
    settle(&mut bounced);
    assert_eq!(zone_of(&bounced, now(&bounced, card)), Some(ZoneType::Hand));

    set_counters(&mut s, veteran, CounterKind::Finality, 2);
    until_end_of_turn(&mut s, veteran, Modification::LoseAllAbilities);
    let object = card_of(&s, veteran);
    move_card(&mut s, object, ZoneType::Graveyard);
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Exile));
}

/// Cast `name` as seat 0 from a freshly placed card.
fn cast_new(s: &mut Scenario, name: &str) -> ObjectId {
    let card = force_new_card_in_hand(s, 0, name);
    cast_card(s, card);
    announce_colored(s);
    card
}

/// Announce the colored side of every `{2/C}` pip (CR 601.2b).
fn announce_colored(s: &mut Scenario) {
    while offer_labels(s)
        .first()
        .is_some_and(|label| label.starts_with("Choose {"))
    {
        s.step_action(0);
    }
}

fn take_target(s: &mut Scenario, target: PermanentId) {
    assert!(s.choose_target(Target::Permanent(target)));
}

fn finish_targets(s: &mut Scenario) {
    choose(s, |a| matches!(a, Action::Decline { .. }));
}

#[test]
fn monument_searches_for_one_of_its_three_basics() {
    for (monument, basics) in [
        ("Abzan Monument", ["Plains", "Swamp", "Forest"]),
        ("Jeskai Monument", ["Island", "Mountain", "Plains"]),
        ("Mardu Monument", ["Mountain", "Plains", "Swamp"]),
        ("Sultai Monument", ["Swamp", "Forest", "Island"]),
        ("Temur Monument", ["Forest", "Island", "Mountain"]),
    ] {
        let mut s = five_color_setup(&[monument]);
        enter_battlefield(&mut s, monument);
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        let mut offered: Vec<String> = offered_cards(&s)
            .into_iter()
            .map(|card| s.game().state[card].name.to_string())
            .collect();
        offered.sort();
        offered.dedup();
        let mut expected = basics.map(str::to_string);
        expected.sort();
        assert_eq!(offered, expected, "{monument}");
    }
}

#[test]
fn monument_activations_make_their_tokens() {
    for (monument, token, count) in [
        ("Jeskai Monument", "Bird Token", 2),
        ("Mardu Monument", "Warrior Token", 3),
        ("Sultai Monument", "Zombie Druid Token", 2),
        ("Temur Monument", "Elephant Token", 1),
    ] {
        let mut s = five_color_setup(&[monument]);
        let source = s.force_permanent_on_battlefield(0, monument);
        s.set_player_mana_pool(0, "WWUUBBRRGG");
        activate(&mut s, source, 0);
        settle(&mut s);
        assert!(s.game().state.permanents[source].is_none());
        let tokens = s.battlefield_permanents_named(0, token);
        assert_eq!(tokens.len(), count, "{monument}");
        if monument == "Mardu Monument" {
            for token in tokens {
                assert!(keywords(&s, token).has(Keyword::Menace));
                assert!(keywords(&s, token).has(Keyword::Haste));
            }
        }
    }
}

/// Ruling 2025-04-04: with no creatures the Spirit is 0/0 and dies.
#[test]
fn abzan_monument_spirit_takes_your_greatest_toughness() {
    for creature in [Some("Hill Giant"), None] {
        let mut s = five_color_setup(&["Abzan Monument", "Hill Giant"]);
        let source = s.force_permanent_on_battlefield(0, "Abzan Monument");
        s.force_permanent_on_battlefield(1, "Hill Giant");
        if let Some(name) = creature {
            s.force_permanent_on_battlefield(0, name);
        }
        s.set_player_mana_pool(0, "WBGG");
        activate(&mut s, source, 0);
        settle(&mut s);
        let spirits = s.battlefield_permanents_named(0, "Spirit Token");
        match creature {
            Some(_) => assert_eq!(s.game().characteristics(spirits[0]).pt(), (3, 3)),
            None => assert!(spirits.is_empty()),
        }
    }
}

#[test]
fn defibrillating_current_takes_color_or_two_generic_per_pip() {
    let mut s = five_color_unfunded_setup(&["Defibrillating Current", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let spell = force_new_card_in_hand(&mut s, 0, "Defibrillating Current");
    for (pool, castable) in [
        ("WBR", true),
        ("GGGGGG", true),
        ("WGGGG", true),
        ("GGGGG", false),
    ] {
        let mut branch = s.clone();
        branch.set_player_mana_pool(0, pool);
        branch.game_mut().scenario_refresh_priority().unwrap();
        assert_eq!(can_cast(&branch, spell), castable, "{pool}");
    }
    s.set_player_mana_pool(0, "WBR");
    cast_card(&mut s, spell);
    announce_colored(&mut s);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        take_target(&mut s, giant);
    }

    // CR 608.2b: with its only target gone, no life is gained either.
    let mut fizzled = s.clone();
    let object = card_of(&fizzled, giant);
    move_card(&mut fizzled, object, ZoneType::Hand);
    settle(&mut fizzled);
    assert_eq!(fizzled.life(0), 20);

    settle(&mut s);
    assert_eq!(s.life(0), 22);
    assert!(s.game().state.permanents[giant].is_none());
}

/// Ruling 2025-04-04: doubling adds the current power and toughness once.
#[test]
fn dragonclaw_strike_doubles_then_fights_up_to_one() {
    let mut s = five_color_setup(&[
        "Dragonclaw Strike",
        "Gray Ogre",
        "Hill Giant",
        "Savannah Lions",
    ]);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Savannah Lions");
    let theirs = s.force_permanent_on_battlefield(1, "Hill Giant");
    cast_new(&mut s, "Dragonclaw Strike");
    take_target(&mut s, mine);

    let mut alone = s.clone();
    finish_targets(&mut alone);
    settle(&mut alone);
    assert_eq!(alone.game().characteristics(mine).pt(), (4, 4));
    assert!(alone.game().state.permanents[theirs].is_some());

    take_target(&mut s, theirs);
    settle(&mut s);
    assert_eq!(s.game().characteristics(mine).pt(), (4, 4));
    assert_eq!(s.game().state.permanents[mine].as_ref().unwrap().damage, 3);
    assert!(s.game().state.permanents[theirs].is_none());
}

#[test]
fn kin_tree_severance_exiles_only_mana_value_three_or_more() {
    let mut s = five_color_setup(&[
        "Kin-Tree Severance",
        "Hill Giant",
        "Savannah Lions",
        "Craw Wurm",
    ]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let lions = s.force_permanent_on_battlefield(1, "Savannah Lions");
    s.force_permanent_on_battlefield(1, "Craw Wurm");
    cast_new(&mut s, "Kin-Tree Severance");
    let offered = offered_targets(&s);
    assert!(offered.contains(&Target::Permanent(giant)));
    assert!(!offered.contains(&Target::Permanent(lions)));
    let card = card_of(&s, giant);
    take_target(&mut s, giant);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Exile));
}

#[test]
fn rakshasas_bargain_keeps_two_of_four_and_bins_the_rest() {
    let mut s = five_color_setup(&["Rakshasa's Bargain", "Gray Ogre", "Hill Giant"]);
    let top = pin_library_top(&mut s, 0, &["Gray Ogre", "Hill Giant", "Forest", "Island"]);
    cast_new(&mut s, "Rakshasa's Bargain");
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, top[0]);
    select_card(&mut s, top[1]);
    settle(&mut s);
    for (index, card) in top.into_iter().enumerate() {
        let zone = if index < 2 {
            ZoneType::Hand
        } else {
            ZoneType::Graveyard
        };
        assert_eq!(zone_of(&s, now(&s, card)), Some(zone), "{index}");
    }
}

/// Rulings 2025-04-04: an illegal creature target stops the whole spell, and
/// the exiled card follows its normal timing.
#[test]
fn riverwheel_sweep_stuns_and_lets_you_play_one_exiled_card() {
    let mut s = five_color_setup(&["Riverwheel Sweep", "Hill Giant", "Forest", "Gray Ogre"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let top = pin_library_top(&mut s, 0, &["Forest", "Gray Ogre"]);
    cast_new(&mut s, "Riverwheel Sweep");
    take_target(&mut s, giant);

    let mut fizzled = s.clone();
    let object = card_of(&fizzled, giant);
    move_card(&mut fizzled, object, ZoneType::Hand);
    settle(&mut fizzled);
    for card in &top {
        assert_eq!(
            zone_of(&fizzled, now(&fizzled, *card)),
            Some(ZoneType::Library)
        );
    }

    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let land = now(&s, top[0]);
    select_card(&mut s, land);
    settle(&mut s);
    assert!(tapped(&s, giant));
    assert_eq!(counters_of(&s, giant, CounterKind::Stun), 3);
    assert!(can_play_land(&s, now(&s, top[0])));
    assert!(!can_cast(&s, now(&s, top[1])));
    // A land keeps its timing: not outside your main phase.
    let mut combat = s.clone();
    combat.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(!can_play_land(&combat, now(&combat, top[0])));
}

#[test]
fn aegis_sculptor_grows_only_by_exiling_two_cards() {
    for cards in [1, 2] {
        let mut s = five_color_setup(&["Aegis Sculptor", "Gray Ogre", "Hill Giant"]);
        let sculptor = s.force_permanent_on_battlefield(0, "Aegis Sculptor");
        let graveyard: Vec<_> = ["Gray Ogre", "Hill Giant"][..cards]
            .iter()
            .map(|name| plant_in_graveyard(&mut s, 0, name))
            .collect();
        s.advance_to_active_step(1, StepKind::Upkeep);
        s.advance_to_active_step(0, StepKind::Upkeep);
        if cards == 2 {
            pass_until(&mut s, ActionSpaceKind::LookAndSelect);
            for card in &graveyard {
                let card = now(&s, *card);
                select_card(&mut s, card);
            }
        }
        settle(&mut s);
        assert_eq!(
            counters_of(&s, sculptor, CounterKind::PlusOnePlusOne),
            i32::from(cards == 2)
        );
        let zone = if cards == 2 {
            ZoneType::Exile
        } else {
            ZoneType::Graveyard
        };
        for card in graveyard {
            assert_eq!(zone_of(&s, now(&s, card)), Some(zone), "{cards}");
        }
    }
}

/// Rulings 2025-04-04: the division is chosen with the targets, and an illegal
/// target's share is lost rather than moved.
#[test]
fn armament_dragon_divides_three_counters_as_it_targets() {
    let mut s = five_color_setup(&["Armament Dragon", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    enter_battlefield(&mut s, "Armament Dragon");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    take_target(&mut s, ogre);
    take_target(&mut s, giant);
    finish_targets(&mut s);
    choose(&mut s, |a| !matches!(a, Action::Decline { .. }));
    let object = card_of(&s, giant);
    move_card(&mut s, object, ZoneType::Hand);
    settle(&mut s);
    let kept = counters_of(&s, ogre, CounterKind::PlusOnePlusOne);
    assert!((1..=2).contains(&kept), "{kept}");
}

#[test]
fn dragonbroods_relic_taps_a_new_creature_for_mana_and_hatches_a_dragon() {
    let mut s = five_color_unfunded_setup(&["Dragonbroods' Relic", "Gray Ogre"]);
    let relic = s.force_permanent_on_battlefield(0, "Dragonbroods' Relic");
    // CR 302.6: "Tap an untapped creature you control" is not {T}.
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let mut mana = s.clone();
    let spell = force_new_card_in_hand(&mut mana, 0, "Gray Ogre");
    mana.set_player_mana_pool(0, "RR");
    mana.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&mana, spell));
    cast_card(&mut mana, spell);
    settle(&mut mana);
    assert!(tapped(&mana, relic) && tapped(&mana, ogre));

    // Without a creature the Relic cannot pay toward its own sacrifice.
    let object = card_of(&s, ogre);
    move_card(&mut s, object, ZoneType::Hand);
    s.set_player_mana_pool(0, "WUBRGCCC");
    activate(&mut s, relic, 1);
    while s.action_space().kind == ActionSpaceKind::Modal {
        spend_colorless(&mut s);
    }
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    target_opponent(&mut s);
    settle(&mut s);
    let dragon = s.battlefield_permanents_named(0, "Reliquary Dragon")[0];
    assert_eq!(s.game().characteristics(dragon).pt(), (4, 4));
    assert_eq!(s.game().characteristics(dragon).colors.len(), 5);
    assert!(keywords(&s, dragon).has(Keyword::Flying));
    assert!(keywords(&s, dragon).has(Keyword::Lifelink));
    assert_eq!((s.life(0), s.life(1)), (23, 17));
}

#[test]
fn duty_beyond_death_sacrifices_first_and_stalwart_successor_sees_each_creature() {
    let mut s = five_color_setup(&[
        "Duty Beyond Death",
        "Stalwart Successor",
        "Gray Ogre",
        "Hill Giant",
        "Savannah Lions",
    ]);
    let successor = s.force_permanent_on_battlefield(0, "Stalwart Successor");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let lions = s.force_permanent_on_battlefield(0, "Savannah Lions");
    cast_new(&mut s, "Duty Beyond Death");
    let sacrificed = card_of(&s, lions);
    select_card(&mut s, sacrificed);
    settle(&mut s);
    assert!(s.game().state.permanents[lions].is_none());
    for creature in [successor, ogre] {
        assert_eq!(counters_of(&s, creature, CounterKind::PlusOnePlusOne), 2);
        assert!(keywords(&s, creature).has(Keyword::Indestructible));
    }
}

/// CR 614.1c: a creature entering with counters has had them put on it.
#[test]
fn stalwart_successor_counts_counters_a_creature_enters_with() {
    let mut s = five_color_setup(&["Stalwart Successor", "Host of the Hereafter"]);
    s.force_permanent_on_battlefield(0, "Stalwart Successor");
    cast_new(&mut s, "Host of the Hereafter");
    settle(&mut s);
    let host = s.battlefield_permanents_named(0, "Host of the Hereafter")[0];
    assert_eq!(counters_of(&s, host, CounterKind::PlusOnePlusOne), 3);
}

#[test]
fn hardened_tactician_sacrifices_a_token_and_nothing_else() {
    let mut s = five_color_setup(&["Hardened Tactician", "Temur Monument"]);
    let tactician = s.force_permanent_on_battlefield(0, "Hardened Tactician");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!offers_ability(&mut s, tactician, 0));
    let monument = s.force_permanent_on_battlefield(0, "Temur Monument");
    s.set_player_mana_pool(0, "URGGGG");
    activate(&mut s, monument, 0);
    settle(&mut s);
    let before = hand(&s, 0).len();
    s.set_player_mana_pool(0, "G");
    activate(&mut s, tactician, 0);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 1);
    assert!(s
        .battlefield_permanents_named(0, "Elephant Token")
        .is_empty());
}

fn host_board() -> (Scenario, PermanentId, PermanentId, PermanentId) {
    let mut s = five_color_setup(&[
        "Host of the Hereafter",
        "Gray Ogre",
        "Hill Giant",
        "Day of Judgment",
        "Lightning Bolt",
        "The Earth Crystal",
    ]);
    let host = s.force_permanent_on_battlefield(0, "Host of the Hereafter");
    set_counters(&mut s, host, CounterKind::PlusOnePlusOne, 2);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    (s, host, ogre, giant)
}

/// Rulings 2025-04-04: every kind of counter is put on the target, and exile
/// is not death.
#[test]
fn host_of_the_hereafter_passes_on_every_counter_when_a_creature_dies() {
    let (mut s, host, ogre, giant) = host_board();
    set_counters(&mut s, ogre, CounterKind::Stun, 1);
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);

    let mut exiled = s.clone();
    let object = card_of(&exiled, ogre);
    move_card(&mut exiled, object, ZoneType::Exile);
    exiled.game_mut().scenario_refresh_priority().unwrap();
    exiled.pass_priority();
    settle(&mut exiled);
    assert_eq!(counters_of(&exiled, giant, CounterKind::Stun), 0);

    bolt(&mut s, ogre);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    take_target(&mut s, giant);
    settle(&mut s);
    assert_eq!(counters_of(&s, giant, CounterKind::Stun), 1);
    assert_eq!(counters_of(&s, giant, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(counters_of(&s, host, CounterKind::PlusOnePlusOne), 2);
}

/// Ruling 2025-04-04: it triggers for each creature that dies with it.
#[test]
fn host_of_the_hereafter_triggers_for_each_simultaneous_death() {
    let (mut s, _, ogre, _) = host_board();
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    cast_new(&mut s, "Day of Judgment");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::OrderTriggers);
    // Hill Giant had no counters, so only the Host and the Ogre trigger.
    assert_eq!(s.action_space().actions.len(), 2);
}

/// Rulings 2025-04-04: -1/-1 counters move too, and CR 704.5q removes nothing
/// from the creature as it last existed. The Crystal's extra +1/+1 counter
/// shows the +1/+1 counter was still there to put.
#[test]
fn host_of_the_hereafter_sees_both_counter_kinds_before_they_annihilate() {
    let (mut s, _, ogre, giant) = host_board();
    s.force_permanent_on_battlefield(0, "The Earth Crystal");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    set_counters(&mut s, ogre, CounterKind::MinusOneMinusOne, 3);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    take_target(&mut s, giant);
    settle(&mut s);
    // Two +1/+1 against three -1/-1 leaves one -1/-1 on the 3/3.
    assert_eq!(counters_of(&s, giant, CounterKind::MinusOneMinusOne), 1);
    assert_eq!(s.game().characteristics(giant).pt(), (2, 2));
}

/// Ruling 2025-04-04: the -1/-1 counters can kill their recipient.
#[test]
fn host_of_the_hereafter_can_kill_the_creature_it_gives_counters_to() {
    let (mut s, _, ogre, giant) = host_board();
    set_counters(&mut s, ogre, CounterKind::MinusOneMinusOne, 3);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    take_target(&mut s, giant);
    settle(&mut s);
    assert!(s.game().state.permanents[giant].is_none());
}

/// Ruling 2025-04-04: a second "put its counters on" ability also gets them
/// all, because neither one moves them off the dead creature.
#[test]
fn host_of_the_hereafter_and_another_watcher_each_put_the_counters() {
    let mut s = five_color_setup(&[
        "Host of the Hereafter",
        "Buzzard-Wasp Colony",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    let host = s.force_permanent_on_battlefield(0, "Host of the Hereafter");
    set_counters(&mut s, host, CounterKind::PlusOnePlusOne, 2);
    let colony = s.force_permanent_on_battlefield(0, "Buzzard-Wasp Colony");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::Stun, 1);
    bolt(&mut s, ogre);
    for _ in 0..12 {
        match s.action_space().kind {
            ActionSpaceKind::ChooseTarget => take_target(&mut s, host),
            ActionSpaceKind::OrderTriggers => s.step_action(0),
            _ if s.game().state.stack_objects.is_empty() => break,
            _ => resolve_top(&mut s),
        }
    }
    for watcher in [host, colony] {
        assert_eq!(counters_of(&s, watcher, CounterKind::Stun), 1);
    }
}

#[test]
fn rainveil_rejuvenator_may_mill_and_taps_for_its_power() {
    for mill in [true, false] {
        let mut s = five_color_setup(&["Rainveil Rejuvenator"]);
        let before = s.zone_size(0, ZoneType::Graveyard);
        enter_battlefield(&mut s, "Rainveil Rejuvenator");
        pass_until(&mut s, ActionSpaceKind::Modal);
        choose_mode(&mut s, usize::from(!mill));
        settle(&mut s);
        assert_eq!(
            s.zone_size(0, ZoneType::Graveyard),
            before + if mill { 3 } else { 0 }
        );
    }
    for (pump, mana) in [(0, 2), (1, 3), (-3, 0)] {
        let mut s = five_color_unfunded_setup(&[
            "Rainveil Rejuvenator",
            "Llanowar Elves",
            "Druid of the Cowl",
            "Viridian Joiner",
        ]);
        let elephant = s.force_permanent_on_battlefield(0, "Rainveil Rejuvenator");
        clear_summoning_sickness(&mut s, elephant);
        until_end_of_turn(
            &mut s,
            elephant,
            Modification::ModifyPt {
                power: pump,
                toughness: 0,
            },
        );
        for (cost, name) in ["Llanowar Elves", "Druid of the Cowl", "Viridian Joiner"]
            .into_iter()
            .enumerate()
        {
            let spell = force_new_card_in_hand(&mut s, 0, name);
            s.game_mut().scenario_refresh_priority().unwrap();
            assert_eq!(can_cast(&s, spell), cost < mana, "{pump} {name}");
        }
    }
}

#[test]
fn rally_the_monastery_is_cheaper_second_and_chooses_one_mode() {
    let mut s = five_color_unfunded_setup(&["Rally the Monastery", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let spell = force_new_card_in_hand(&mut s, 0, "Rally the Monastery");
    let mut second = s.clone();
    second.set_player_mana_pool(0, "RRR");
    cast_new(&mut second, "Gray Ogre");
    settle(&mut second);
    second.set_player_mana_pool(0, "WG");
    second.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&second, spell));

    s.set_player_mana_pool(0, "WG");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, spell));
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    set_counters(&mut s, giant, CounterKind::PlusOnePlusOne, 1);
    s.set_player_mana_pool(0, "WGGG");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);

    for mode in 0..3 {
        let mut branch = s.clone();
        choose_mode(&mut branch, mode);
        match mode {
            1 => {
                take_target(&mut branch, ogre);
                if branch.action_space().kind == ActionSpaceKind::ChooseTarget {
                    finish_targets(&mut branch);
                }
            }
            2 => take_target(&mut branch, giant),
            _ => {}
        }
        settle(&mut branch);
        let monks = branch.battlefield_permanents_named(0, "Monk Token");
        assert_eq!(monks.len(), if mode == 0 { 2 } else { 0 });
        let pt = branch.game().characteristics(ogre).pt();
        assert_eq!(pt, if mode == 1 { (4, 4) } else { (2, 2) });
        assert_eq!(branch.game().state.permanents[giant].is_none(), mode == 2);
    }
}

#[test]
fn spectral_denial_reduction_shrinks_x_for_the_caster_only() {
    let mut s = five_color_unfunded_setup(&["Spectral Denial", "Gray Ogre", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    set_counters(&mut s, giant, CounterKind::PlusOnePlusOne, 1);
    s.set_player_mana_pool(0, "RRR");
    cast_new(&mut s, "Gray Ogre");
    let ogre = stack_spell_card(&s, "Gray Ogre");
    // X = 2 costs {1}{U} beside one creature with power 4.
    s.set_player_mana_pool(0, "RU");
    cast_new(&mut s, "Spectral Denial");
    choose_mode(&mut s, 2);
    assert!(s.choose_target(Target::StackSpell(ogre)));
    spend_colorless(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    // The Ogre's controller still pays the full {2}.
    for (pool, payable) in [("1", false), ("2", true)] {
        let mut branch = s.clone();
        branch.set_player_mana_pool(0, pool);
        branch.pass_priority();
        branch.pass_priority();
        assert_eq!(branch.action_space().kind, ActionSpaceKind::PayOrNot);
        assert_eq!(
            branch.action_index_by_type(ActionType::PayCost).is_some(),
            payable
        );
    }
}

#[test]
fn static_snare_is_cheaper_per_attacker_and_returns_what_it_took() {
    let mut s =
        five_color_unfunded_setup(&["Static Snare", "Gray Ogre", "Savannah Lions", "Hill Giant"]);
    let attackers = [
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
        s.force_permanent_on_battlefield(0, "Savannah Lions"),
    ];
    let theirs = s.force_permanent_on_battlefield(1, "Hill Giant");
    for attacker in attackers {
        clear_summoning_sickness(&mut s, attacker);
    }
    let snare = force_new_card_in_hand(&mut s, 0, "Static Snare");
    s.set_player_mana_pool(0, "WGG");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, snare));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &attackers);
    s.set_player_mana_pool(0, "WGG");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, snare));
    let card = card_of(&s, theirs);
    cast_card(&mut s, snare);
    resolve_top(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    take_target(&mut s, theirs);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Exile));
    let snare = now(&s, snare);
    move_card(&mut s, snare, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Battlefield));
}

/// Cast `name` for player 0 from a funded pool.
fn cast_from_pool(s: &mut Scenario, name: &str) -> ObjectId {
    let card = force_new_card_in_hand(s, 0, name);
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(s, card);
    spend_colorless(s);
    card
}

fn graveyard_card(s: &mut Scenario, player: usize, name: &str) -> ObjectId {
    let card = plant_in_graveyard(s, player, name);
    now(s, card)
}

/// Move a card as an effect would and let the resulting triggers resolve.
fn move_and_resolve(s: &mut Scenario, card: ObjectId, zone: ZoneType) {
    let card = now(s, card);
    move_card(s, card, zone);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    settle(s);
}

fn marked_damage(s: &Scenario, id: PermanentId) -> i32 {
    s.game().state.permanents[id].as_ref().unwrap().damage
}

/// Resolve until the creature that entered has its targets and is waiting.
fn enter_to_target(s: &mut Scenario, name: &str) -> PermanentId {
    let id = enter_battlefield(s, name);
    pass_until(s, ActionSpaceKind::ChooseTarget);
    id
}

#[test]
fn attuned_hunter_grows_once_per_batch_on_your_turn_only() {
    let mut s = five_color_setup(&["Attuned Hunter", "Soul-Guide Lantern", "Gray Ogre"]);
    let hunter = s.force_permanent_on_battlefield(0, "Attuned Hunter");
    let lantern = s.force_permanent_on_battlefield(1, "Soul-Guide Lantern");
    graveyard_card(&mut s, 0, "Gray Ogre");
    graveyard_card(&mut s, 0, "Plains");
    s.game_mut().scenario_refresh_priority().unwrap();
    // The opponent exiles both cards at once during our turn.
    s.pass_priority();
    activate(&mut s, lantern, 0);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 0);
    assert_eq!(counters(&s, hunter), 1);

    let card = graveyard_card(&mut s, 0, "Gray Ogre");
    s.advance_to_active_step(1, StepKind::Main);
    move_and_resolve(&mut s, card, ZoneType::Exile);
    assert_eq!(counters(&s, hunter), 1);
}

#[test]
fn auroral_procession_returns_any_card_from_your_graveyard() {
    let mut s = five_color_setup(&["Auroral Procession"]);
    let forest = graveyard_card(&mut s, 0, "Forest");
    cast_from_pool(&mut s, "Auroral Procession");
    assert!(s.choose_target(Target::GraveyardCard(forest)) || s.zone_size(0, ZoneType::Hand) == 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, forest)), Some(ZoneType::Hand));
}

#[test]
fn bewildering_blizzard_shrinks_only_the_creatures_there_as_it_resolves() {
    let mut s = five_color_setup(&["Bewildering Blizzard", "Hill Giant", "Gray Ogre"]);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Hill Giant");
    cast_from_pool(&mut s, "Bewildering Blizzard");
    let held = s.zone_size(0, ZoneType::Hand);
    settle(&mut s);
    let late = s.force_permanent_on_battlefield(1, "Gray Ogre");
    assert_eq!(s.zone_size(0, ZoneType::Hand), held + 3);
    assert_eq!(s.game().characteristics(theirs).pt(), (0, 3));
    assert_eq!(s.game().characteristics(mine).pt(), (2, 2));
    assert_eq!(s.game().characteristics(late).pt(), (2, 2));
}

#[test]
fn dragon_sniper_and_jeskai_brushmaster_have_their_keywords() {
    let mut s = five_color_setup(&["Dragon Sniper", "Jeskai Brushmaster", "Auroral Procession"]);
    let sniper = s.force_permanent_on_battlefield(0, "Dragon Sniper");
    let brushmaster = s.force_permanent_on_battlefield(0, "Jeskai Brushmaster");
    let held = keywords(&s, sniper);
    for keyword in [Keyword::Reach, Keyword::Vigilance, Keyword::Deathtouch] {
        assert!(held.has(keyword), "{keyword:?}");
    }
    assert!(keywords(&s, brushmaster).has(Keyword::DoubleStrike));
    // Prowess: a noncreature spell gives +1/+1.
    graveyard_card(&mut s, 0, "Forest");
    cast_from_pool(&mut s, "Auroral Procession");
    settle(&mut s);
    assert_eq!(s.game().characteristics(brushmaster).pt(), (3, 5));
}

#[test]
fn dragonstorm_forecaster_searches_for_either_named_card() {
    let mut s = five_color_setup(&[
        "Dragonstorm Forecaster",
        "Dragonstorm Globe",
        "Boulderborn Dragon",
        "Gray Ogre",
    ]);
    let forecaster = s.force_permanent_on_battlefield(0, "Dragonstorm Forecaster");
    clear_summoning_sickness(&mut s, forecaster);
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, forecaster, 0);
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let mut offered: Vec<String> = offered_cards(&s)
        .into_iter()
        .map(|card| s.game().state[card].name.to_string())
        .collect();
    offered.sort();
    offered.dedup();
    assert_eq!(offered, ["Boulderborn Dragon", "Dragonstorm Globe"]);
    let found = offered_cards(&s)[0];
    select_card(&mut s, found);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, found)), Some(ZoneType::Hand));
}

#[test]
fn effortless_master_counts_itself_and_a_countered_spell() {
    for prior in [false, true] {
        let mut s = five_color_setup(&["Effortless Master", "Gray Ogre", "Counterspell"]);
        if prior {
            let ogre = cast_from_pool(&mut s, "Gray Ogre");
            let ogre = now(&s, ogre);
            crate::support::cards::counter_pending_spell(&mut s, ogre, 0);
            settle(&mut s);
            assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
        }
        cast_from_pool(&mut s, "Effortless Master");
        settle(&mut s);
        let master = s.battlefield_permanents_named(0, "Effortless Master")[0];
        assert_eq!(counters(&s, master), if prior { 2 } else { 0 });
    }
}

#[test]
fn essence_anchor_surveils_and_needs_a_departed_card_on_your_turn() {
    let mut s = five_color_setup(&["Essence Anchor", "Gray Ogre"]);
    let anchor = s.force_permanent_on_battlefield(0, "Essence Anchor");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!offers_ability(&mut s, anchor, 0));
    let card = graveyard_card(&mut s, 0, "Gray Ogre");
    let card = now(&s, card);
    move_card(&mut s, card, ZoneType::Exile);
    assert!(offers_ability(&mut s, anchor, 0));

    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();
    let card = graveyard_card(&mut s, 0, "Gray Ogre");
    let card = now(&s, card);
    move_card(&mut s, card, ZoneType::Exile);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!offers_ability(&mut s, anchor, 0));

    s.advance_to_active_step(0, StepKind::Upkeep);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
}

#[test]
fn fleeting_effigy_pumps_and_returns_at_your_end_step() {
    let mut s = five_color_setup(&["Fleeting Effigy"]);
    let effigy = s.force_permanent_on_battlefield(0, "Fleeting Effigy");
    let card = card_of(&s, effigy);
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, effigy, 0);
    settle(&mut s);
    assert_eq!(s.game().characteristics(effigy).pt(), (4, 2));
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Hand));
}

#[test]
fn fresh_start_strips_abilities_but_not_later_grants() {
    let mut s = five_color_setup(&["Fresh Start", "Serra Angel"]);
    let angel = s.force_permanent_on_battlefield(1, "Serra Angel");
    // Flash: castable with priority in the opponent's turn.
    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();
    s.set_player_mana_pool(0, "UU");
    cast_from_pool(&mut s, "Fresh Start");
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        take_target(&mut s, angel);
    }
    settle(&mut s);
    assert_eq!(s.game().characteristics(angel).pt(), (-1, 4));
    assert!(!keywords(&s, angel).has(Keyword::Flying));
    until_end_of_turn(
        &mut s,
        angel,
        Modification::AddKeywords(managym::state::card::Keywords::of(&[Keyword::Flying])),
    );
    assert!(keywords(&s, angel).has(Keyword::Flying));
}

#[test]
fn frontline_rush_makes_goblins_or_locks_x() {
    let mut s = five_color_setup(&["Frontline Rush", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast_from_pool(&mut s, "Frontline Rush");
    for mode in [0, 1] {
        let mut branch = s.clone();
        choose_mode(&mut branch, mode);
        if mode == 1 {
            take_target(&mut branch, ogre);
        }
        settle(&mut branch);
        let goblins = branch.battlefield_permanents_named(0, "Goblin Token").len();
        assert_eq!(goblins, if mode == 0 { 2 } else { 0 });
        branch.force_permanent_on_battlefield(0, "Gray Ogre");
        let pt = branch.game().characteristics(ogre).pt();
        assert_eq!(pt, if mode == 1 { (4, 4) } else { (2, 2) });
    }
}

#[test]
fn furious_forebear_pays_to_return_only_while_it_stays_in_the_graveyard() {
    for leaves_first in [false, true] {
        let mut s = five_color_setup(&["Furious Forebear", "Gray Ogre", "Lightning Bolt"]);
        let forebear = graveyard_card(&mut s, 0, "Furious Forebear");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        bolt(&mut s, ogre);
        assert!(!s.game().state.stack_objects.is_empty());
        if leaves_first {
            move_card(&mut s, forebear, ZoneType::Exile);
            s.game_mut().scenario_refresh_priority().unwrap();
        }
        resolve_top(&mut s);
        if s.action_space().kind == ActionSpaceKind::PayOrNot {
            assert!(s.take_action_by_type(ActionType::PayCost));
        }
        if s.action_space().kind != ActionSpaceKind::Priority {
            spend_colorless(&mut s);
        }
        settle(&mut s);
        let expected = if leaves_first {
            ZoneType::Exile
        } else {
            ZoneType::Hand
        };
        assert_eq!(zone_of(&s, now(&s, forebear)), Some(expected));
    }
}

#[test]
fn furious_forebear_does_not_see_creatures_that_die_with_it() {
    // Nor its own death: it was not in the graveyard just before.
    let mut alone = five_color_setup(&["Furious Forebear", "Lightning Bolt"]);
    let forebear = alone.force_permanent_on_battlefield(0, "Furious Forebear");
    bolt(&mut alone, forebear);
    assert!(alone.game().state.stack_objects.is_empty());
    let mut s = five_color_setup(&["Furious Forebear", "Gray Ogre", "Day of Judgment"]);
    let forebear = s.force_permanent_on_battlefield(0, "Furious Forebear");
    let card = card_of(&s, forebear);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast_from_pool(&mut s, "Day of Judgment");
    resolve_top(&mut s);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Graveyard));
}

#[test]
fn gurmag_rakshasa_needs_both_targets() {
    let mut s = five_color_setup(&["Gurmag Rakshasa", "Hill Giant", "Gray Ogre"]);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let mut alone = s.clone();
    enter_battlefield(&mut alone, "Gurmag Rakshasa");
    settle(&mut alone);
    assert_eq!(alone.game().characteristics(mine).pt(), (2, 2));

    let theirs = s.force_permanent_on_battlefield(1, "Hill Giant");
    enter_to_target(&mut s, "Gurmag Rakshasa");
    if offered_targets(&s).contains(&Target::Permanent(theirs)) {
        take_target(&mut s, theirs);
    }
    take_target(&mut s, mine);
    settle(&mut s);
    assert_eq!(s.game().characteristics(theirs).pt(), (1, 1));
    assert_eq!(s.game().characteristics(mine).pt(), (4, 4));
}

#[test]
fn iridescent_tiger_adds_five_colors_only_when_cast() {
    let mut s = five_color_unfunded_setup(&["Iridescent Tiger"]);
    let mut put = s.clone();
    enter_battlefield(&mut put, "Iridescent Tiger");
    settle(&mut put);
    assert_eq!(put.game().state.players[0].mana_pool.total(), 0);

    s.set_player_mana_pool(0, "4R");
    cast_from_pool(&mut s, "Iridescent Tiger");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    // The trigger uses the stack: nothing is added until it resolves.
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    assert!(!s.game().state.stack_objects.is_empty());
    resolve_top(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 5);
}

#[test]
fn jeskai_shrinekeeper_gains_and_draws_on_combat_damage() {
    let mut s = five_color_setup(&["Jeskai Shrinekeeper"]);
    let dragon = s.force_permanent_on_battlefield(0, "Jeskai Shrinekeeper");
    clear_summoning_sickness(&mut s, dragon);
    let (life, held) = (s.life(0), s.zone_size(0, ZoneType::Hand));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, dragon);
    pass_until(&mut s, ActionSpaceKind::Priority);
    s.advance_to_step(StepKind::EndOfCombat);
    settle(&mut s);
    assert_eq!(s.life(0), life + 1);
    assert_eq!(s.zone_size(0, ZoneType::Hand), held + 1);
}

#[test]
fn kishla_skimmer_draws_once_each_turn_of_yours() {
    let mut s = five_color_setup(&["Kishla Skimmer", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Kishla Skimmer");
    let first = graveyard_card(&mut s, 0, "Gray Ogre");
    let second = graveyard_card(&mut s, 0, "Plains");
    let held = s.zone_size(0, ZoneType::Hand);
    move_and_resolve(&mut s, first, ZoneType::Exile);
    move_and_resolve(&mut s, second, ZoneType::Exile);
    assert_eq!(s.zone_size(0, ZoneType::Hand), held + 1);

    s.advance_to_active_step(1, StepKind::Main);
    let third = graveyard_card(&mut s, 0, "Island");
    let held = s.zone_size(0, ZoneType::Hand);
    move_and_resolve(&mut s, third, ZoneType::Exile);
    assert_eq!(s.zone_size(0, ZoneType::Hand), held);
}

#[test]
fn kishla_trawlers_targets_only_after_exiling_a_creature() {
    for exile in [false, true] {
        let mut s = five_color_setup(&["Kishla Trawlers", "Gray Ogre", "Day of Judgment"]);
        let ogre = graveyard_card(&mut s, 0, "Gray Ogre");
        let sorcery = graveyard_card(&mut s, 0, "Day of Judgment");
        enter_battlefield(&mut s, "Kishla Trawlers");
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        if !exile {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
            settle(&mut s);
            assert_eq!(zone_of(&s, now(&s, ogre)), Some(ZoneType::Graveyard));
            assert_eq!(zone_of(&s, now(&s, sorcery)), Some(ZoneType::Graveyard));
            continue;
        }
        select_card(&mut s, ogre);
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::GraveyardCard(sorcery)));
        }
        // The reflexive ability waits on the stack with priority open.
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        assert!(!s.game().state.stack_objects.is_empty());
        assert_eq!(zone_of(&s, now(&s, sorcery)), Some(ZoneType::Graveyard));
        settle(&mut s);
        assert_eq!(zone_of(&s, now(&s, ogre)), Some(ZoneType::Exile));
        assert_eq!(zone_of(&s, now(&s, sorcery)), Some(ZoneType::Hand));
    }
}

/// Cast a two-target spell, choosing `first` then `second` where offered.
fn cast_at(s: &mut Scenario, name: &str, first: Target, second: Target) -> ObjectId {
    let card = cast_from_pool(s, name);
    for target in [first, second] {
        if s.action_space().kind == ActionSpaceKind::ChooseTarget
            && offered_targets(s).contains(&target)
        {
            assert!(s.choose_target(target));
        }
    }
    spend_colorless(s);
    card
}

#[test]
fn knockout_maneuver_deals_damage_only_while_both_targets_remain() {
    for gone in [None, Some(0), Some(1), Some(2)] {
        let mut s = five_color_setup(&["Knockout Maneuver", "Gray Ogre", "Hill Giant"]);
        let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let theirs = s.force_permanent_on_battlefield(1, "Hill Giant");
        cast_at(
            &mut s,
            "Knockout Maneuver",
            Target::Permanent(mine),
            Target::Permanent(theirs),
        );
        if gone == Some(2) {
            // Ours is an illegal target but stays on the battlefield.
            until_end_of_turn(
                &mut s,
                mine,
                Modification::AddKeywords(managym::state::card::Keywords::of(&[Keyword::Shroud])),
            );
        } else if let Some(index) = gone {
            let card = card_of(&s, [mine, theirs][index]);
            move_card(&mut s, card, ZoneType::Exile);
            s.game_mut().scenario_refresh_priority().unwrap();
        }
        settle(&mut s);
        match gone {
            None => {
                assert_eq!(counters(&s, mine), 1);
                assert!(s.game().state.permanents[theirs].is_none());
            }
            Some(0) => assert_eq!(marked_damage(&s, theirs), 0),
            Some(2) => assert_eq!((counters(&s, mine), marked_damage(&s, theirs)), (0, 0)),
            _ => assert_eq!(counters(&s, mine), 1),
        }
    }
}

#[test]
fn two_target_sorceries_cannot_be_cast_with_one_target() {
    let mut s = five_color_setup(&["Knockout Maneuver", "Lie in Wait", "Gray Ogre"]);
    let knockout = force_new_card_in_hand(&mut s, 0, "Knockout Maneuver");
    let lie = force_new_card_in_hand(&mut s, 0, "Lie in Wait");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, knockout) && !can_cast(&s, lie));
    // A creature of ours satisfies only one of Knockout Maneuver's targets,
    // and Lie in Wait still lacks a creature card to return.
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, knockout) && !can_cast(&s, lie));
}

#[test]
fn lie_in_wait_uses_the_cards_power_from_the_graveyard() {
    let mut s = five_color_setup(&["Lie in Wait", "Tarmogoyf", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    // Creature and land make Tarmogoyf 2/3 there; once it leaves, 1/2.
    let goyf = graveyard_card(&mut s, 0, "Tarmogoyf");
    graveyard_card(&mut s, 0, "Forest");
    cast_at(
        &mut s,
        "Lie in Wait",
        Target::GraveyardCard(goyf),
        Target::Permanent(giant),
    );
    let before = s.game().state.events.len();
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, goyf)), Some(ZoneType::Hand));
    // CR 608.2c: the card returns before the damage is dealt.
    let order: Vec<bool> = s
        .game()
        .state
        .events
        .iter()
        .skip(before)
        .filter_map(|event| match event {
            GameEvent::CardMoved {
                from: Some(ZoneType::Graveyard),
                to: ZoneType::Hand,
                ..
            } => Some(true),
            GameEvent::DamageDealt { .. } => Some(false),
            _ => None,
        })
        .collect();
    assert_eq!(order, [true, false]);
    // The resolved sorcery is not yet in the graveyard while it deals damage.
    assert_eq!(marked_damage(&s, giant), 2);
}

#[test]
fn lie_in_wait_with_one_illegal_target_still_does_what_it_can() {
    for gone in [0, 1] {
        let mut s = five_color_setup(&["Lie in Wait", "Gray Ogre", "Hill Giant"]);
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        let ogre = graveyard_card(&mut s, 0, "Gray Ogre");
        cast_at(
            &mut s,
            "Lie in Wait",
            Target::GraveyardCard(ogre),
            Target::Permanent(giant),
        );
        let giant_card = card_of(&s, giant);
        let card = if gone == 0 { ogre } else { giant_card };
        move_card(&mut s, card, ZoneType::Exile);
        s.game_mut().scenario_refresh_priority().unwrap();
        settle(&mut s);
        if gone == 0 {
            assert_eq!(marked_damage(&s, giant), 0);
        } else {
            assert_eq!(zone_of(&s, now(&s, ogre)), Some(ZoneType::Hand));
        }
    }
}

#[test]
fn loxodon_battle_priest_counters_another_creature_at_your_combat() {
    let mut s = five_color_setup(&["Loxodon Battle Priest", "Gray Ogre"]);
    let priest = s.force_permanent_on_battlefield(0, "Loxodon Battle Priest");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    settle(&mut s);
    assert_eq!((counters(&s, priest), counters(&s, ogre)), (0, 1));
}

fn ready_attackers(s: &mut Scenario, attackers: &[PermanentId]) {
    for &attacker in attackers {
        clear_summoning_sickness(s, attacker);
    }
    pass_until(s, ActionSpaceKind::DeclareAttacker);
    attack_with_group(s, attackers);
}

/// Ruling 2025-04-04: X is counted once, as the ability resolves.
#[test]
fn marshal_of_the_lost_counts_attackers_once_as_it_resolves() {
    let mut s = five_color_setup(&["Marshal of the Lost", "Gray Ogre", "Hill Giant"]);
    let marshal = s.force_permanent_on_battlefield(0, "Marshal of the Lost");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(keywords(&s, marshal).has(Keyword::Deathtouch));
    ready_attackers(&mut s, &[marshal, ogre]);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    take_target(&mut s, ogre);
    resolve_top(&mut s);
    assert_eq!(
        s.game().state.permanents[ogre]
            .as_ref()
            .map(|_| observed(&s, ogre).power),
        Some(4)
    );
    // Removing an attacker afterwards leaves X where it was.
    let card = card_of(&s, marshal);
    move_card(&mut s, card, ZoneType::Exile);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(observed(&s, ogre).power, 4);
}

#[test]
fn overwhelming_surge_chooses_one_or_both_and_spares_artifact_creatures() {
    let mut s = five_color_setup(&[
        "Overwhelming Surge",
        "Hill Giant",
        "Abzan Monument",
        "Fire Navy Trebuchet",
    ]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let monument = s.force_permanent_on_battlefield(1, "Abzan Monument");
    let thopter = s.force_permanent_on_battlefield(1, "Fire Navy Trebuchet");
    cast_from_pool(&mut s, "Overwhelming Surge");
    choose_mode(&mut s, 0);
    choose_mode(&mut s, 1);
    take_target(&mut s, giant);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(!offered_targets(&s).contains(&Target::Permanent(thopter)));
        take_target(&mut s, monument);
    }
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[giant].is_none());
    assert!(s.game().state.permanents[monument].is_none());
    assert!(s.game().state.permanents[thopter].is_some());
}

#[test]
fn rite_of_renewal_returns_shuffles_and_exiles_itself() {
    for cards_gone in [false, true] {
        let mut s = five_color_setup(&["Rite of Renewal", "Gray Ogre", "Hill Giant"]);
        let ogre = graveyard_card(&mut s, 0, "Gray Ogre");
        let theirs = graveyard_card(&mut s, 1, "Hill Giant");
        let rite = cast_from_pool(&mut s, "Rite of Renewal");
        assert!(s.choose_target(Target::GraveyardCard(ogre)));
        if offered_targets(&s).contains(&Target::Player(PlayerId(1))) {
            assert!(s.choose_target(Target::Player(PlayerId(1))));
        } else {
            finish_targets(&mut s);
            assert!(s.choose_target(Target::Player(PlayerId(1))));
        }
        assert!(s.choose_target(Target::GraveyardCard(theirs)));
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            finish_targets(&mut s);
        }
        spend_colorless(&mut s);
        if cards_gone {
            move_card(&mut s, ogre, ZoneType::Exile);
            s.game_mut().scenario_refresh_priority().unwrap();
        }
        settle(&mut s);
        let expected = if cards_gone {
            ZoneType::Exile
        } else {
            ZoneType::Hand
        };
        assert_eq!(zone_of(&s, now(&s, ogre)), Some(expected));
        assert_eq!(zone_of(&s, now(&s, theirs)), Some(ZoneType::Library));
        assert_eq!(zone_of(&s, now(&s, rite)), Some(ZoneType::Exile));
    }
}

/// Ruling 2025-04-04: an illegal target means no Warriors; an indestructible
/// one still gets them.
#[test]
fn salt_road_skirmish_needs_its_target_but_not_the_destruction() {
    for case in ["destroyed", "indestructible", "gone"] {
        let mut s = five_color_setup(&["Salt Road Skirmish", "Hill Giant"]);
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        cast_from_pool(&mut s, "Salt Road Skirmish");
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            take_target(&mut s, giant);
            spend_colorless(&mut s);
        }
        if case == "indestructible" {
            until_end_of_turn(
                &mut s,
                giant,
                Modification::AddKeywords(managym::state::card::Keywords::of(&[
                    Keyword::Indestructible,
                ])),
            );
        } else if case == "gone" {
            let card = card_of(&s, giant);
            move_card(&mut s, card, ZoneType::Exile);
            s.game_mut().scenario_refresh_priority().unwrap();
        }
        settle(&mut s);
        let warriors = s.battlefield_permanents_named(0, "Warrior Token");
        assert_eq!(warriors.len(), if case == "gone" { 0 } else { 2 }, "{case}");
        assert!(warriors
            .iter()
            .all(|&w| keywords(&s, w).has(Keyword::Haste)));
        s.advance_to_step(StepKind::End);
        settle(&mut s);
        assert!(s
            .battlefield_permanents_named(0, "Warrior Token")
            .is_empty());
    }
}

#[test]
fn shocking_sharpshooter_pings_when_another_creature_of_yours_enters() {
    let mut s = five_color_setup(&["Shocking Sharpshooter", "Gray Ogre"]);
    let sharpshooter = enter_battlefield(&mut s, "Shocking Sharpshooter");
    assert!(keywords(&s, sharpshooter).has(Keyword::Reach));
    settle(&mut s);
    s.assert_life(1, 20);
    enter_battlefield(&mut s, "Gray Ogre");
    s.pass_priority();
    settle(&mut s);
    s.assert_life(1, 19);
}

#[test]
fn skirmish_rhino_drains_two_when_it_enters() {
    let mut s = five_color_setup(&["Skirmish Rhino"]);
    let rhino = enter_battlefield(&mut s, "Skirmish Rhino");
    assert!(keywords(&s, rhino).has(Keyword::Trample));
    s.pass_priority();
    settle(&mut s);
    s.assert_life(0, 22);
    s.assert_life(1, 18);
}

/// Ruling 2025-04-04: attacking tokens fly only while the Skyrider is there.
#[test]
fn starry_eyed_skyrider_gives_flight_only_while_it_remains() {
    let mut s = five_color_setup(&["Starry-Eyed Skyrider", "Stadium Headliner"]);
    let rider = s.force_permanent_on_battlefield(0, "Starry-Eyed Skyrider");
    let headliner = s.force_permanent_on_battlefield(0, "Stadium Headliner");
    ready_attackers(&mut s, &[rider, headliner]);
    settle(&mut s);
    assert!(keywords(&s, headliner).has(Keyword::Flying));
    let [token] = s.battlefield_permanents_named(0, "Warrior Token")[..] else {
        panic!("one mobilize token");
    };
    assert!(keywords(&s, token).has(Keyword::Flying));
    let card = card_of(&s, rider);
    move_card(&mut s, card, ZoneType::Exile);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!keywords(&s, token).has(Keyword::Flying));
}

/// Ruling 2025-04-04: the three attackers are counted as it resolves, so a
/// mobilize trigger put above it can supply the third.
#[test]
fn stormbeacon_blade_draws_with_three_attackers_as_it_resolves() {
    for attackers in [2, 3] {
        let mut s = five_color_setup(&[
            "Stormbeacon Blade",
            "Gray Ogre",
            "Hill Giant",
            "Savannah Lions",
        ]);
        let blade = s.force_permanent_on_battlefield(0, "Stormbeacon Blade");
        let all = ["Gray Ogre", "Hill Giant", "Savannah Lions"]
            .map(|name| s.force_permanent_on_battlefield(0, name));
        s.game_mut().scenario_refresh_priority().unwrap();
        activate(&mut s, blade, 0);
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            take_target(&mut s, all[0]);
        }
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(observed(&s, all[0]).power, 5);
        let before = hand(&s, 0).len();
        ready_attackers(&mut s, &all[..attackers]);
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), before + usize::from(attackers == 3));
    }
}

/// Ruling 2025-04-04: the opponent chooses as it resolves, past hexproof and
/// indestructible, and loses the graveyard even with no creature.
#[test]
fn strategic_betrayal_exiles_a_creature_and_the_graveyard() {
    for has_creature in [false, true] {
        let mut s = five_color_setup(&["Strategic Betrayal", "Hill Giant", "Gray Ogre"]);
        let giant = has_creature.then(|| {
            let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
            until_end_of_turn(
                &mut s,
                giant,
                Modification::AddKeywords(managym::state::card::Keywords::of(&[
                    Keyword::Hexproof,
                    Keyword::Indestructible,
                ])),
            );
            card_of(&s, giant)
        });
        let ogre = graveyard_card(&mut s, 1, "Gray Ogre");
        cast_from_pool(&mut s, "Strategic Betrayal");
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            target_opponent(&mut s);
            spend_colorless(&mut s);
        }
        settle(&mut s);
        assert_eq!(zone_of(&s, now(&s, ogre)), Some(ZoneType::Exile));
        if let Some(giant) = giant {
            assert_eq!(zone_of(&s, now(&s, giant)), Some(ZoneType::Exile));
        }
    }
}

#[test]
fn sunpearl_kirin_draws_only_for_a_returned_token() {
    for (token, decline) in [(true, false), (false, false), (false, true)] {
        let mut s = five_color_setup(&["Sunpearl Kirin", "Stadium Headliner", "Gray Ogre"]);
        let target = if token {
            let headliner = s.force_permanent_on_battlefield(0, "Stadium Headliner");
            ready_attackers(&mut s, &[headliner]);
            settle(&mut s);
            s.battlefield_permanents_named(0, "Warrior Token")[0]
        } else {
            s.force_permanent_on_battlefield(0, "Gray Ogre")
        };
        let before = hand(&s, 0).len();
        let kirin = enter_to_target(&mut s, "Sunpearl Kirin");
        assert!(!offered_targets(&s).contains(&Target::Permanent(kirin)));
        if decline {
            finish_targets(&mut s);
        } else {
            take_target(&mut s, target);
        }
        settle(&mut s);
        // The Kirin left the library, so only the return and draw add cards.
        let added = if decline { 0 } else { 1 };
        assert_eq!(hand(&s, 0).len(), before + added, "{token} {decline}");
        assert_eq!(s.game().state.permanents[target].is_some(), decline);
    }
}

#[test]
fn sunset_strikemaster_taps_for_red_or_shoots_a_flier() {
    let mut s = five_color_setup(&["Sunset Strikemaster", "Dragon Sniper", "Boulderborn Dragon"]);
    let master = s.force_permanent_on_battlefield(0, "Sunset Strikemaster");
    let dragon = s.force_permanent_on_battlefield(1, "Boulderborn Dragon");
    let sniper = s.force_permanent_on_battlefield(1, "Dragon Sniper");
    clear_summoning_sickness(&mut s, master);
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, master, 1);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(!offered_targets(&s).contains(&Target::Permanent(sniper)));
        take_target(&mut s, dragon);
    }
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[master].is_none());
    assert!(s.game().state.permanents[dragon].is_none());
}

#[test]
fn traveling_botanist_takes_a_land_or_may_bin_the_card() {
    for (top, take) in [("Forest", true), ("Forest", false), ("Gray Ogre", false)] {
        let mut s = five_color_setup(&["Traveling Botanist", "Gray Ogre"]);
        let botanist = s.force_permanent_on_battlefield(0, "Traveling Botanist");
        let card = pin_library_top(&mut s, 0, &[top])[0];
        ready_attackers(&mut s, &[botanist]);
        resolve_top(&mut s);
        if s.action_space().kind == ActionSpaceKind::LookAndSelect {
            if take {
                select_card(&mut s, card);
            } else {
                finish_targets(&mut s);
            }
        }
        if !take {
            assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
            choose_mode(&mut s, 0);
        }
        settle(&mut s);
        let expected = if take {
            ZoneType::Hand
        } else {
            ZoneType::Graveyard
        };
        assert_eq!(zone_of(&s, now(&s, card)), Some(expected), "{top} {take}");
    }
}

/// Ruling 2025-04-04: it may be activated while already tapped.
#[test]
fn unrooted_ancestor_activates_even_when_tapped() {
    let mut s = five_color_setup(&["Unrooted Ancestor", "Gray Ogre"]);
    let ancestor = s.force_permanent_on_battlefield(0, "Unrooted Ancestor");
    assert!(keywords(&s, ancestor).has(Keyword::Flash));
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().state.permanents[ancestor]
        .as_mut()
        .unwrap()
        .tapped = true;
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, ancestor, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_none());
    assert!(keywords(&s, ancestor).has(Keyword::Indestructible) && tapped(&s, ancestor));
}

#[test]
fn unsparing_boltcaster_hits_only_a_damaged_opposing_creature() {
    let mut s = five_color_setup(&[
        "Unsparing Boltcaster",
        "Hill Giant",
        "Craw Wurm",
        "Lightning Bolt",
    ]);
    let wounded = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let whole = s.force_permanent_on_battlefield(1, "Hill Giant");
    bolt(&mut s, wounded);
    settle(&mut s);
    enter_battlefield(&mut s, "Unsparing Boltcaster");
    s.pass_priority();
    settle(&mut s);
    assert!(s.game().state.permanents[wounded].is_none());
    assert_eq!(marked_damage(&s, whole), 0);
}

#[test]
fn veteran_ice_climber_mills_its_power() {
    let mut s = five_color_setup(&["Veteran Ice Climber"]);
    let climber = s.force_permanent_on_battlefield(0, "Veteran Ice Climber");
    assert!(keywords(&s, climber).has(Keyword::Vigilance));
    let before = s.zone_size(1, ZoneType::Graveyard);
    ready_attackers(&mut s, &[climber]);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    target_opponent(&mut s);
    settle(&mut s);
    assert_eq!(s.zone_size(1, ZoneType::Graveyard), before + 1);
}

#[test]
fn wail_of_war_shrinks_one_side_or_returns_two_creature_cards() {
    for mode in [0, 1] {
        let mut s = five_color_setup(&["Wail of War", "Gray Ogre", "Hill Giant"]);
        let mine = s.force_permanent_on_battlefield(0, "Hill Giant");
        let theirs = s.force_permanent_on_battlefield(1, "Hill Giant");
        let ogre = graveyard_card(&mut s, 0, "Gray Ogre");
        cast_from_pool(&mut s, "Wail of War");
        choose_mode(&mut s, mode);
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            if mode == 0 {
                target_opponent(&mut s);
            } else {
                assert!(s.choose_target(Target::GraveyardCard(ogre)));
                if s.action_space().kind == ActionSpaceKind::ChooseTarget {
                    finish_targets(&mut s);
                }
            }
        }
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(observed(&s, mine).power, 3);
        assert_eq!(observed(&s, theirs).power, if mode == 0 { 2 } else { 3 });
        let expected = if mode == 1 {
            ZoneType::Hand
        } else {
            ZoneType::Graveyard
        };
        assert_eq!(zone_of(&s, now(&s, ogre)), Some(expected));
    }
}

#[test]
fn war_effort_adds_one_tapped_attacker_and_sacrifices_it() {
    let mut s = five_color_setup(&["War Effort", "Gray Ogre", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "War Effort");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    ready_attackers(&mut s, &[ogre, giant]);
    settle(&mut s);
    // Once for the attack, not once for each attacker.
    let [token] = s.battlefield_permanents_named(0, "Warrior Token")[..] else {
        panic!("one token");
    };
    assert!(tapped(&s, token));
    assert_eq!(observed(&s, token).power, 2);
    assert_eq!(observed(&s, ogre).power, 3);
    s.advance_to_step(StepKind::End);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Warrior Token")
        .is_empty());
}

#[test]
fn yathan_tombguard_draws_for_each_countered_creature_that_connects() {
    let mut s = five_color_setup(&["Yathan Tombguard", "Gray Ogre", "Hill Giant"]);
    let guard = s.force_permanent_on_battlefield(0, "Yathan Tombguard");
    assert!(keywords(&s, guard).has(Keyword::Menace));
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    set_counters(&mut s, guard, CounterKind::PlusOnePlusOne, 1);
    set_counters(&mut s, ogre, CounterKind::Stun, 1);
    let before = hand(&s, 0).len();
    ready_attackers(&mut s, &[guard, ogre, giant]);
    s.advance_to_step(StepKind::EndOfCombat);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 2);
    s.assert_life(0, 18);
}

/// Ruling 2025-04-04: with two attackers, resolving mobilize first supplies
/// the third.
#[test]
fn stormbeacon_blade_counts_a_mobilize_token_made_before_it_resolves() {
    let mut s = five_color_setup(&["Stormbeacon Blade", "Stadium Headliner", "Gray Ogre"]);
    let blade = s.force_permanent_on_battlefield(0, "Stormbeacon Blade");
    let headliner = s.force_permanent_on_battlefield(0, "Stadium Headliner");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, blade, 0);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        take_target(&mut s, headliner);
    }
    spend_colorless(&mut s);
    settle(&mut s);
    let before = hand(&s, 0).len();
    ready_attackers(&mut s, &[headliner, ogre]);
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    // Each choice is a different order; one of them draws.
    let drew = (0..s.action_space().actions.len()).any(|index| {
        let mut ordered = fork_stepping(&s, index);
        settle(&mut ordered);
        hand(&ordered, 0).len() == before + 1
    });
    assert!(drew);
}

#[test]
fn veteran_ice_climber_uses_its_last_power_and_cannot_be_blocked() {
    let mut s = five_color_setup(&["Veteran Ice Climber", "Hill Giant"]);
    let climber = s.force_permanent_on_battlefield(0, "Veteran Ice Climber");
    s.force_permanent_on_battlefield(1, "Hill Giant");
    set_counters(&mut s, climber, CounterKind::PlusOnePlusOne, 2);
    let before = s.zone_size(1, ZoneType::Graveyard);
    ready_attackers(&mut s, &[climber]);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    target_opponent(&mut s);
    let mut removed = s.clone();
    let card = card_of(&removed, climber);
    move_card(&mut removed, card, ZoneType::Exile);
    removed.game_mut().scenario_refresh_priority().unwrap();
    settle(&mut removed);
    assert_eq!(removed.zone_size(1, ZoneType::Graveyard), before + 3);
    let mut blocked = five_color_setup(&["Veteran Ice Climber", "Hill Giant"]);
    let climber = blocked.force_permanent_on_battlefield(0, "Veteran Ice Climber");
    blocked.force_permanent_on_battlefield(1, "Hill Giant");
    let blocks = blocks_against(&mut blocked, climber);
    assert!(blocks
        .iter()
        .all(|(_, attackers)| !attackers.contains(&climber)));
}

/// Entry layers read an arriving creature's counters from the arriving
/// permanent, which is not on the battlefield yet.
#[test]
fn hundred_battle_veteran_stands_by_as_a_creature_enters_attacking() {
    let mut s = five_color_setup(&["Hundred-Battle Veteran", "Nightblade Brigade"]);
    let veteran = s.force_permanent_on_battlefield(0, "Hundred-Battle Veteran");
    let brigade = s.force_permanent_on_battlefield(0, "Nightblade Brigade");
    set_counters(&mut s, veteran, CounterKind::Finality, 1);
    set_counters(&mut s, brigade, CounterKind::Stun, 1);
    set_counters(&mut s, brigade, CounterKind::PlusOnePlusOne, 1);
    ready_attackers(&mut s, &[brigade]);
    settle(&mut s);
    assert_eq!(s.game().characteristics(veteran).pt(), (6, 6));
}

fn veil(s: &mut Scenario, target: PermanentId) {
    s.set_player_mana_pool(0, "G");
    into_hand_and_cast(s, "Snakeskin Veil", target);
    settle(s);
}

/// CR 122.6: an opponent's counters use up the turn's first time; a new
/// object (CR 400.7) and a new turn start over.
#[test]
fn stalwart_successor_first_time_is_per_object_and_turn_whoever_puts_them() {
    let mut s = five_color_setup(&[
        "Stalwart Successor",
        "Gray Ogre",
        "Snakeskin Veil",
        "Riverwheel Sweep",
    ]);
    s.force_permanent_on_battlefield(0, "Stalwart Successor");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let plus_one = |s: &Scenario, id: PermanentId| counters_of(s, id, CounterKind::PlusOnePlusOne);

    s.advance_to_active_step(1, StepKind::Main);
    let sweep = force_new_card_in_hand(&mut s, 1, "Riverwheel Sweep");
    s.set_player_mana_pool(1, "WUR");
    s.game_mut().scenario_refresh_priority().unwrap();
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, sweep);
    announce_colored(&mut s);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        take_target(&mut s, ogre);
    }
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::Stun), 3);
    assert_eq!(plus_one(&s, ogre), 1);
    s.pass_priority();
    veil(&mut s, ogre);
    assert_eq!(plus_one(&s, ogre), 2);

    s.advance_to_active_step(0, StepKind::Main);
    veil(&mut s, ogre);
    assert_eq!(plus_one(&s, ogre), 4);

    let object = card_of(&s, ogre);
    let returned = move_card(&mut s, object, ZoneType::Hand);
    move_card(&mut s, returned, ZoneType::Battlefield);
    let object = now(&s, returned);
    let ogre = permanent_of(&s, object).expect("returned");
    veil(&mut s, ogre);
    assert_eq!(plus_one(&s, ogre), 2);
}

/// CR 122.6: counters that cannot be put were never put.
#[test]
fn stalwart_successor_ignores_prevented_counters() {
    let mut s = five_color_setup(&[
        "Stalwart Successor",
        "Gray Ogre",
        "Snakeskin Veil",
        "Blossombind",
    ]);
    s.force_permanent_on_battlefield(0, "Stalwart Successor");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let blossombind = s.force_permanent_on_battlefield(0, "Blossombind");
    let host = s.game().state.permanents[ogre].as_ref().unwrap().object;
    s.game_mut().state.permanents[blossombind]
        .as_mut()
        .unwrap()
        .attached_to = Some(AttachmentTarget::Permanent(host));
    s.game_mut().scenario_refresh_priority().unwrap();
    veil(&mut s, ogre);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 0);
    let object = card_of(&s, blossombind);
    move_card(&mut s, object, ZoneType::Graveyard);
    veil(&mut s, ogre);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 2);
}

/// CR 701.17b: a player can't choose to mill more cards than they have.
#[test]
fn rainveil_rejuvenator_offers_no_mill_from_a_short_library() {
    let mut s = five_color_setup(&["Rainveil Rejuvenator"]);
    let card = force_new_card_in_hand(&mut s, 0, "Rainveil Rejuvenator");
    shorten_library(&mut s, 0, 2);
    s.set_player_mana_pool(0, "GGGG");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, card);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    resolve_top(&mut s);
    assert_ne!(s.action_space().kind, ActionSpaceKind::Modal);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(s.zone_size(0, ZoneType::Library), 2);
}

#[test]
fn traveling_botanist_offers_nothing_from_an_empty_library() {
    let mut s = five_color_setup(&["Traveling Botanist"]);
    let botanist = s.force_permanent_on_battlefield(0, "Traveling Botanist");
    shorten_library(&mut s, 0, 0);
    ready_attackers(&mut s, &[botanist]);
    resolve_top(&mut s);
    assert_ne!(s.action_space().kind, ActionSpaceKind::Modal);
    assert!(s.game().state.stack_objects.is_empty());
}

/// CR 603.10a: a card discarded as the creature is sacrificed was not yet in
/// the graveyard.
#[test]
fn furious_forebear_discarded_as_a_creature_dies_does_not_trigger() {
    let mut s = five_color_setup(&["Furious Forebear", "Reverberating Summons"]);
    let summons = s.force_permanent_on_battlefield(0, "Reverberating Summons");
    until_end_of_turn(&mut s, summons, Modification::BecomeCreature);
    let forebear = force_new_card_in_hand(&mut s, 0, "Furious Forebear");
    s.set_player_mana_pool(0, "RR");
    activate(&mut s, summons, 0);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    let forebear = now(&s, forebear);
    assert_eq!(zone_of(&s, forebear), Some(ZoneType::Graveyard));
}

/// CR 614.6: a replacement applies to cards discarded to pay a cost.
#[test]
fn reverberating_summons_discards_through_a_replacement() {
    let mut s = five_color_setup(&["Reverberating Summons", "Necrodominance", "Gray Ogre"]);
    let summons = s.force_permanent_on_battlefield(0, "Reverberating Summons");
    s.force_permanent_on_battlefield(0, "Necrodominance");
    let card = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "RR");
    activate(&mut s, summons, 0);
    settle(&mut s);
    let card = now(&s, card);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
}

/// CR 614.9: damage redirected off a player was not dealt to that player.
#[test]
fn sonic_shrieker_redirected_damage_makes_nobody_discard() {
    let mut s = five_color_setup(&["Sonic Shrieker", "Ancient Adamantoise", "Gray Ogre"]);
    let tortoise = s.force_permanent_on_battlefield(1, "Ancient Adamantoise");
    force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    let held = hand(&s, 1).len();
    let life = s.life(1);
    enter_battlefield(&mut s, "Sonic Shrieker");
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::ChooseTarget,
        "enters target".into(),
    );
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(s.life(1), life);
    assert_eq!(marked_damage(&s, tortoise), 2);
    assert_eq!(hand(&s, 1).len(), held);
}

fn time_counters(s: &Scenario, card: ObjectId) -> i32 {
    s.game()
        .state
        .object_counters
        .get(&now(s, card))
        .map_or(0, |counters| counters.get(CounterKind::Time))
}

/// Taigam on the battlefield, one spell cast, then `second` cast and the
/// flurry trigger resolved, leaving the copy on the stack.
fn taigam_flurry(second: &str) -> (Scenario, ObjectId) {
    let mut s = five_color_setup(&[
        "Taigam, Master Opportunist",
        "Llanowar Elves",
        second,
        "Gray Ogre",
        "Soul-Guide Lantern",
    ]);
    s.force_permanent_on_battlefield(0, "Taigam, Master Opportunist");
    let first = force_new_card_in_hand(&mut s, 0, "Llanowar Elves");
    let card = force_new_card_in_hand(&mut s, 0, second);
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, first);
    settle(&mut s);
    cast_card(&mut s, card);
    (s, card)
}

/// Pass, taking the first other choice, until a resolution cast window is
/// offered or `card` has `counters` time counters.
fn advance_suspend(s: &mut Scenario, card: ObjectId, counters: i32) {
    for _ in 0..200 {
        let offered = s.game().state.suspended_decision.is_some()
            && offer_labels(s).iter().any(|label| label.contains("Cast"));
        if offered
            || (time_counters(s, card) == counters && s.game().state.stack_objects.is_empty())
        {
            return;
        }
        let pass = s
            .action_space()
            .actions
            .iter()
            .position(|action| matches!(action, Action::PassPriority { .. }));
        s.step_action(pass.unwrap_or(0));
    }
    panic!("suspend did not advance: {:?}", s.action_space());
}

fn set_time_counters(s: &mut Scenario, card: ObjectId, count: i32) {
    let card = now(s, card);
    let counters = s.game_mut().state.object_counters.get_mut(&card).unwrap();
    counters.change(CounterKind::Time, count - counters.get(CounterKind::Time));
}

/// Taigam rulings: the copy of a permanent spell becomes a token; the
/// original is exiled with four time counters and ticks down each upkeep;
/// the free cast gives a creature haste.
#[test]
fn taigam_master_opportunist_copies_suspends_and_recasts_with_haste() {
    let (mut s, card) = taigam_flurry("Gray Ogre");
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert_eq!(time_counters(&s, card), 4);
    encodes(&s);
    let ogres = |s: &Scenario| {
        s.game()
            .state
            .permanents
            .iter()
            .flatten()
            .filter(|permanent| s.game().state[permanent.object].name == "Gray Ogre")
            .map(|permanent| permanent.object)
            .collect::<Vec<_>>()
    };
    assert_eq!(ogres(&s).len(), 1, "the copy resolves as a token");

    advance_suspend(&mut s, card, 3);
    assert_eq!(time_counters(&s, card), 3);
    assert_eq!(s.game().state.turn.active_player, PlayerId(0));

    set_time_counters(&mut s, card, 1);
    advance_suspend(&mut s, card, -1);
    let spell = now(&s, card);
    choose(
        &mut s,
        |action| matches!(action, Action::SelectCard { object, .. } if *object == spell),
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
    let permanent = permanent_of(&s, card).unwrap();
    assert!(keywords(&s, permanent).has(Keyword::Haste));
    encodes(&s);
}

/// Phase #1502, CR 702.62a: each suspended card ticks down on the same upkeep.
#[test]
fn two_suspended_cards_each_lose_a_time_counter_on_one_upkeep() {
    let (mut s, first) = taigam_flurry("Gray Ogre");
    settle(&mut s);
    let second = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let second = move_card(&mut s, second, ZoneType::Exile);
    s.game_mut().apply_continuous(
        None,
        PlayerId(0),
        [Affected::Object(second)],
        Modification::AddKeywords(managym::state::card::Keywords::of(&[Keyword::Suspend])),
        EffectDuration::Indefinite,
    );
    let counters = s.game().state.object_counters[&now(&s, first)].clone();
    s.game_mut().state.object_counters.insert(second, counters);
    set_time_counters(&mut s, second, 2);
    advance_suspend(&mut s, first, 3);
    assert_eq!(time_counters(&s, first), 3);
    assert_eq!(time_counters(&s, second), 1);
}

/// XMage: the haste from a suspend cast ends when the permanent leaves, so a
/// bounced and recast creature is not hasty (CR 702.62a, 400.7).
#[test]
fn suspend_haste_is_lost_when_the_creature_is_bounced_and_recast() {
    let (mut s, card) = taigam_flurry("Gray Ogre");
    settle(&mut s);
    set_time_counters(&mut s, card, 1);
    advance_suspend(&mut s, card, -1);
    let spell = now(&s, card);
    choose(
        &mut s,
        |action| matches!(action, Action::SelectCard { object, .. } if *object == spell),
    );
    settle(&mut s);
    assert!(keywords(&s, permanent_of(&s, card).unwrap()).has(Keyword::Haste));
    let hand_card = move_card(&mut s, card, ZoneType::Hand);
    assert!(s.game().state.effects.on(hand_card).next().is_none());
    let back = move_card(&mut s, hand_card, ZoneType::Battlefield);
    assert!(s.game().state.effects.on(back).next().is_none());
    assert!(!keywords(&s, permanent_of(&s, back).unwrap()).has(Keyword::Haste));
}

/// CR 702.62a: the suspend haste lasts only while you control the creature,
/// so it ends when an opponent takes control.
#[test]
fn suspend_haste_is_lost_when_control_changes() {
    let (mut s, card) = taigam_flurry("Gray Ogre");
    settle(&mut s);
    set_time_counters(&mut s, card, 1);
    advance_suspend(&mut s, card, -1);
    let spell = now(&s, card);
    choose(
        &mut s,
        |action| matches!(action, Action::SelectCard { object, .. } if *object == spell),
    );
    settle(&mut s);
    let permanent = permanent_of(&s, card).unwrap();
    assert!(keywords(&s, permanent).has(Keyword::Haste));
    let affected = s.game().affected_permanent(permanent).unwrap();
    s.game_mut().apply_continuous(
        None,
        PlayerId(1),
        [affected],
        Modification::Control,
        EffectDuration::Indefinite,
    );
    s.game_mut().scenario_refresh_priority().unwrap();
    let permanent = permanent_of(&s, card).unwrap();
    assert_eq!(
        s.game().state.permanents[permanent]
            .as_ref()
            .unwrap()
            .controller,
        PlayerId(1)
    );
    assert!(!keywords(&s, permanent).has(Keyword::Haste));
}

/// A suspended Omen card is cast from exile with its last counter off: the
/// window offers each face, and the Omen face is shuffled into its library.
#[test]
fn suspended_omen_card_may_be_cast_as_its_omen_face() {
    let (mut s, dragon) = taigam_flurry("Twinmaw Stormbrood");
    settle(&mut s);
    assert_eq!(zone_of(&s, dragon), Some(ZoneType::Exile));
    set_time_counters(&mut s, dragon, 1);
    advance_suspend(&mut s, dragon, -1);
    let labels = offer_labels(&s);
    assert!(
        labels.iter().any(|label| label.starts_with("Cast Twinmaw")),
        "{labels:?}"
    );
    let omen = labels
        .iter()
        .position(|label| label == "Cast Charring Bite")
        .unwrap();
    s.step_action(omen);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    s.step_action(0);
    settle(&mut s);
    // CR 702.62a: the free cast resolves as the Omen, which shuffles into
    // its owner's library instead of staying in exile.
    assert_eq!(zone_of(&s, dragon), Some(ZoneType::Library));
    assert_eq!(time_counters(&s, dragon), 0);
}

/// Both viewers' policy rows encode: effects granted to an exiled card end
/// when it leaves exile (CR 400.7).
fn encodes(s: &Scenario) {
    for player in [PlayerId(0), PlayerId(1)] {
        let observation = Observation::for_player(s.game(), player);
        managym::agent::observation_rows::InputRows::read(&observation, &Default::default())
            .unwrap();
    }
}

/// CR 702.62a: only a creature spell cast from suspend gains haste.
#[test]
fn taigam_suspend_cast_gives_no_haste_to_a_noncreature_permanent() {
    let (mut s, card) = taigam_flurry("Soul-Guide Lantern");
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    set_time_counters(&mut s, card, 1);
    advance_suspend(&mut s, card, -1);
    let spell = now(&s, card);
    choose(
        &mut s,
        |action| matches!(action, Action::SelectCard { object, .. } if *object == spell),
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
    let permanent = permanent_of(&s, card).unwrap();
    assert!(!keywords(&s, permanent).has(Keyword::Haste));
    assert!(s
        .game()
        .state
        .effects
        .on(s.game().permanent_object(permanent).unwrap())
        .next()
        .is_none());
}

/// Taigam rulings: declining leaves the card in exile with no time counters,
/// no longer suspended, so no later upkeep offers it again.
#[test]
fn taigam_declined_suspend_cast_stays_exiled() {
    let (mut s, card) = taigam_flurry("Gray Ogre");
    settle(&mut s);
    set_time_counters(&mut s, card, 1);
    advance_suspend(&mut s, card, -1);
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert_eq!(time_counters(&s, card), 0);
}

const SHIELD_DECK: [&str; 7] = [
    "New Way Forward",
    "Lightning Bolt",
    "Gigantic Big Bear",
    "Fencing Ace",
    "Fanatical Firebrand",
    "Spider-Punk",
    "Twinflame Tyrant",
];

/// Cast New Way Forward from player 0's current priority and choose `source`.
fn new_way_forward_against(s: &mut Scenario, source: ObjectId) {
    s.set_player_mana_pool(0, "WUURR");
    let spell = force_new_card_in_hand(s, 0, "New Way Forward");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(s, spell);
    resolve_top(s);
    choose(
        s,
        |action| matches!(action, Action::SelectCard { object, .. } if *object == source),
    );
}

/// Player 1 gets priority and casts a Bolt at player 0, then passes.
fn opposing_bolt_at_you(s: &mut Scenario) -> ObjectId {
    s.pass_priority();
    s.set_player_mana_pool(1, "R");
    let bolt = force_new_card_in_hand(s, 1, "Lightning Bolt");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    let spell = now(s, bolt);
    s.pass_priority();
    spell
}

#[test]
fn new_way_forward_prevents_a_spell_and_pays_it_back() {
    let mut s = five_color_setup(&SHIELD_DECK);
    let bolt = opposing_bolt_at_you(&mut s);
    let hand_before = hand(&s, 0).len();
    new_way_forward_against(&mut s, bolt);
    let shield = Observation::new(s.game(), &[])
        .agent
        .effects
        .iter()
        .find_map(|effect| effect.description.clone())
        .expect("the shield is observed");
    assert!(shield.contains("Lightning Bolt"), "{shield}");
    settle(&mut s);
    assert_eq!(s.life(0), 20);
    assert_eq!(s.life(1), 17);
    assert_eq!(hand(&s, 0).len(), hand_before + 3);
}

/// A hexproof creature is a legal choice, because choosing a source does not
/// target it (CR 609.7a, 115.10).
#[test]
fn new_way_forward_choice_does_not_target() {
    let mut s = five_color_setup(&SHIELD_DECK);
    let bear = s.force_permanent_on_battlefield(1, "Gigantic Big Bear");
    let bear = s.game().state.permanents[bear].as_ref().unwrap().object;
    s.game_mut().scenario_refresh_priority().unwrap();
    new_way_forward_against(&mut s, bear);
}

/// A source sacrificed as the cost of its own ability is still referred to by
/// that ability (CR 609.7a): choosing its card prevents the ping.
#[test]
fn new_way_forward_prevents_a_departed_source() {
    let mut s = five_color_setup(&SHIELD_DECK);
    let firebrand = s.force_permanent_on_battlefield(1, "Fanatical Firebrand");
    clear_summoning_sickness(&mut s, firebrand);
    s.pass_priority();
    let appearance = card_of(&s, firebrand);
    activate(&mut s, firebrand, 0);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    s.pass_priority();
    let card = now(&s, appearance);
    new_way_forward_against(&mut s, card);
    settle(&mut s);
    assert_eq!(s.life(0), 20);
    assert_eq!(s.life(1), 19);
}

/// The shield is used up by the first damage: double strike's second hit
/// lands.
#[test]
fn new_way_forward_prevents_only_the_next_damage() {
    let mut s = five_color_setup(&SHIELD_DECK);
    let ace = s.force_permanent_on_battlefield(1, "Fencing Ace");
    clear_summoning_sickness(&mut s, ace);
    for _ in 0..40 {
        if s.action_space().kind == ActionSpaceKind::DeclareAttacker {
            if s.game().state.turn.active_player == PlayerId(1) {
                break;
            }
            s.decline_attack();
        } else {
            s.pass_priority();
        }
    }
    attack_with(&mut s, ace);
    if s.action_space().player == Some(PlayerId(1)) {
        s.pass_priority();
    }
    let source = s.game().state.permanents[ace].as_ref().unwrap().object;
    new_way_forward_against(&mut s, source);
    for _ in 0..12 {
        if s.life(0) < 20 {
            break;
        }
        s.pass_priority();
    }
    assert_eq!(s.life(1), 19, "first-strike damage was paid back");
    assert_eq!(s.life(0), 19, "regular damage is not prevented");
}

/// XMage `NewWayForwardTest`: damage the chosen source deals to a blocker is
/// not damage to you, so it neither prevents nor uses up the shield.
#[test]
fn new_way_forward_is_not_used_up_by_damage_to_a_blocker() {
    let mut s = five_color_setup(&SHIELD_DECK);
    let ace = s.force_permanent_on_battlefield(1, "Fencing Ace");
    clear_summoning_sickness(&mut s, ace);
    s.force_permanent_on_battlefield(0, "Gigantic Big Bear");
    for _ in 0..40 {
        if s.action_space().kind == ActionSpaceKind::DeclareAttacker {
            if s.game().state.turn.active_player == PlayerId(1) {
                break;
            }
            s.decline_attack();
        } else {
            s.pass_priority();
        }
    }
    attack_with(&mut s, ace);
    if s.action_space().player == Some(PlayerId(1)) {
        s.pass_priority();
    }
    let source = s.game().state.permanents[ace].as_ref().unwrap().object;
    new_way_forward_against(&mut s, source);
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::DeclareBlocker,
        "blockers".into(),
    );
    s.declare_block();
    s.advance_to_active_step(1, StepKind::EndOfCombat);
    assert_eq!(s.life(0), 20, "the blocker took the damage, not you");
    assert_eq!(
        s.life(1),
        20,
        "the shield was never used, so nothing was paid back"
    );
    assert_eq!(
        s.game().state.effects.iter().count(),
        1,
        "the shield remains"
    );
    // The shield is on player 0's list; the agent here is the active player 1.
    let observation = Observation::for_player(s.game(), PlayerId(0));
    assert_eq!(
        observation.agent.effects.len(),
        1,
        "still shown on the plate"
    );
}

/// CR 400.7a: a shield watching a permanent spell as its source keeps
/// watching the permanent the spell becomes.
#[test]
fn new_way_forward_follows_a_permanent_spell_onto_the_battlefield() {
    let mut s = five_color_setup(&SHIELD_DECK);
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "WW");
    let ace = force_new_card_in_hand(&mut s, 1, "Fencing Ace");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, ace);
    let spell = now(&s, ace);
    s.pass_priority();
    new_way_forward_against(&mut s, spell);
    settle(&mut s);
    let permanent = permanent_of(&s, ace).expect("the spell resolved");
    let object = s.game().permanent_object(permanent).unwrap();
    let watched: Vec<DamageSource> = s
        .game()
        .state
        .effects
        .iter()
        .filter_map(|record| match &record.modification {
            Modification::Replacement(effect) => match &**effect {
                ReplacementEffect::ModifyDamage { source, .. } => Some(source.clone()),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert_eq!(watched, vec![DamageSource::Exact(object)]);
}

/// CR 603.12, 702.15b: the reflexive damage comes from New Way Forward, not
/// the prevented source, so the lifelink creature's controller gains nothing.
#[test]
fn new_way_forward_reflexive_damage_has_no_lifelink() {
    let mut s = five_color_setup(&["New Way Forward", "Scarblade Scout"]);
    let scout = s.force_permanent_on_battlefield(1, "Scarblade Scout");
    clear_summoning_sickness(&mut s, scout);
    for _ in 0..40 {
        if s.action_space().kind == ActionSpaceKind::DeclareAttacker {
            if s.game().state.turn.active_player == PlayerId(1) {
                break;
            }
            s.decline_attack();
        } else {
            s.pass_priority();
        }
    }
    attack_with(&mut s, scout);
    if s.action_space().player == Some(PlayerId(1)) {
        s.pass_priority();
    }
    let source = s.game().state.permanents[scout].as_ref().unwrap().object;
    new_way_forward_against(&mut s, source);
    for _ in 0..12 {
        if s.life(1) < 20 {
            break;
        }
        s.pass_priority();
    }
    settle(&mut s);
    assert_eq!(s.life(0), 20);
    assert_eq!(s.life(1), 18, "no lifelink gain from prevented damage");
}

/// CR 615.12: while damage can't be prevented the shield does nothing.
#[test]
fn new_way_forward_does_nothing_to_unpreventable_damage() {
    let mut s = five_color_setup(&SHIELD_DECK);
    s.force_permanent_on_battlefield(1, "Spider-Punk");
    let bolt = opposing_bolt_at_you(&mut s);
    let hand_before = hand(&s, 0).len();
    new_way_forward_against(&mut s, bolt);
    settle(&mut s);
    assert_eq!(s.life(0), 17);
    assert_eq!(s.life(1), 20);
    assert_eq!(hand(&s, 0).len(), hand_before);
}

/// CR 616.1: the affected player orders a doubler against the shield.
#[test]
fn new_way_forward_orders_against_a_damage_doubler() {
    for double_first in [true, false] {
        let mut s = five_color_setup(&SHIELD_DECK);
        s.force_permanent_on_battlefield(1, "Twinflame Tyrant");
        let bolt = opposing_bolt_at_you(&mut s);
        new_way_forward_against(&mut s, bolt);
        s.pass_priority();
        s.pass_priority();
        let labels = offer_labels(&s);
        let wanted = labels
            .iter()
            .position(|label| label.contains("Double") == double_first)
            .unwrap_or_else(|| panic!("no ordering offer: {labels:?}"));
        s.step_action(wanted);
        settle(&mut s);
        let dealt = if double_first { 6 } else { 3 };
        assert_eq!(s.life(0), 20, "double_first={double_first}");
        assert_eq!(s.life(1), 20 - dealt, "double_first={double_first}");
    }
}

const BLADE_DECK: [&str; 7] = [
    "Dragonfire Blade",
    "Iron Giant",
    "Bear Cub",
    "Dryad Militant",
    "Karakyk Guardian",
    "Lightning Bolt",
    "Mortify",
];

/// Equip {4} costs {1} less per color of the creature it targets, so with one
/// mana only the three-color creature can be chosen.
#[test]
fn dragonfire_blade_equip_costs_less_per_color_of_the_target() {
    for (pool, affordable) in [("1", 1), ("2", 2), ("3", 3), ("4", 4)] {
        let mut s = five_color_unfunded_setup(&BLADE_DECK);
        let blade = s.force_permanent_on_battlefield(0, "Dragonfire Blade");
        let creatures = [
            "Karakyk Guardian",
            "Dryad Militant",
            "Bear Cub",
            "Iron Giant",
        ]
        .map(|name| s.force_permanent_on_battlefield(0, name));
        // A hybrid {G/W} creature is both colors (CR 202.2d).
        s.set_player_mana_pool(0, pool);
        s.game_mut().scenario_refresh_priority().unwrap();
        activate(&mut s, blade, 0);
        let offered = offered_targets(&s);
        let expected: Vec<_> = creatures[..affordable]
            .iter()
            .map(|&id| Target::Permanent(id))
            .collect();
        assert_eq!(offered.len(), affordable, "pool {pool}: {offered:?}");
        assert!(
            expected.iter().all(|target| offered.contains(target)),
            "pool {pool}"
        );
    }
}

#[test]
fn dragonfire_blade_grants_hexproof_from_monocolored_only() {
    for (spell, mana, targetable) in [("Lightning Bolt", "R", false), ("Mortify", "1WB", true)] {
        let mut s = five_color_setup(&BLADE_DECK);
        let blade = s.force_permanent_on_battlefield(0, "Dragonfire Blade");
        let bear = s.force_permanent_on_battlefield(0, "Bear Cub");
        let giant = s.force_permanent_on_battlefield(0, "Iron Giant");
        s.game_mut().scenario_refresh_priority().unwrap();
        activate(&mut s, blade, 0);
        assert!(s.choose_target(Target::Permanent(bear)));
        settle(&mut s);
        let view = s.game().characteristics(bear);
        assert_eq!((view.power, view.toughness), (4, 4));
        s.pass_priority();
        s.set_player_mana_pool(1, mana);
        let card = force_new_card_in_hand(&mut s, 1, spell);
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, card);
        let offered = offered_targets(&s);
        assert_eq!(
            offered.contains(&Target::Permanent(bear)),
            targetable,
            "{spell}"
        );
        assert!(offered.contains(&Target::Permanent(giant)), "{spell}");
    }
}

const SIDISI_DECK: [&str; 7] = [
    "Sidisi, Regent of the Mire",
    "Bear Cub",
    "Adventurous Eater",
    "Aegis Turtle",
    "Aardvark Sloth",
    "Mutagen Man, Living Ooze",
    "Iron Giant",
];

/// With only a two-drop to sacrifice, X = 2 is offered although X = 0 and 1
/// pay nothing, and the sacrifice returns a three-drop.
#[test]
fn sidisi_offers_only_the_mana_values_it_can_pay() {
    let mut s = five_color_unfunded_setup(&SIDISI_DECK);
    let sidisi = s.force_permanent_on_battlefield(0, "Sidisi, Regent of the Mire");
    clear_summoning_sickness(&mut s, sidisi);
    let bear = s.force_permanent_on_battlefield(0, "Bear Cub");
    let eater = plant_in_graveyard(&mut s, 0, "Adventurous Eater");
    plant_in_graveyard(&mut s, 0, "Aardvark Sloth");
    assert!(offers_ability(&mut s, sidisi, 0));
    activate(&mut s, sidisi, 0);
    let offered: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|action| match action {
            Action::ChooseMode { mode, .. } => Some(*mode),
            _ => None,
        })
        .collect();
    // X = 2 is the only payable value, so there may be nothing to ask.
    assert!(offered.is_empty() || offered == [2], "{offered:?}");
    if !offered.is_empty() {
        choose_mode(&mut s, 2);
    }
    let bear = card_of(&s, bear);
    settle(&mut s);
    assert_eq!(zone_of(&s, bear), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, eater), Some(ZoneType::Battlefield));
}

/// `{X}` counts as 0 on the battlefield, and Sidisi never pays for herself.
#[test]
fn sidisi_sacrifices_a_mana_value_zero_creature_but_not_herself() {
    let mut s = five_color_unfunded_setup(&SIDISI_DECK);
    let sidisi = s.force_permanent_on_battlefield(0, "Sidisi, Regent of the Mire");
    clear_summoning_sickness(&mut s, sidisi);
    plant_in_graveyard(&mut s, 0, "Aegis Turtle");
    // Sidisi's own mana value is 2; nothing else can be sacrificed.
    plant_in_graveyard(&mut s, 0, "Adventurous Eater");
    assert!(!offers_ability(&mut s, sidisi, 0));
    // A {X}{G}{G} creature has mana value 2 on the battlefield.
    s.force_permanent_on_battlefield(0, "Mutagen Man, Living Ooze");
    assert!(offers_ability(&mut s, sidisi, 0));
}

const SPIRIT_DRAGON_DECK: [&str; 6] = [
    "Call the Spirit Dragons",
    "Armament Dragon",
    "Savage Ventmaw",
    "Dirgur Island Dragon",
    "Twinflame Tyrant",
    "Scavenger Regent",
];

/// Resolve the upkeep trigger, answering each color's choice with the next
/// dragon of `picks` that is offered.
fn call_the_spirit_dragons_upkeep(s: &mut Scenario, picks: &[PermanentId]) {
    for _ in 0..80 {
        if !s.game().state.stack_objects.is_empty() {
            break;
        }
        if s.action_space().kind == ActionSpaceKind::DeclareAttacker {
            s.decline_attack();
        } else {
            s.pass_priority();
        }
    }
    resolve_top(s);
    let mut picks = picks.iter();
    while s.game().state.suspended_decision.is_some() {
        let pick = *picks.next().expect("a pick for each open choice");
        let object = s.game().state.permanents[pick].as_ref().unwrap().object;
        select_card(s, object);
    }
}

#[test]
fn call_the_spirit_dragons_wins_with_five_different_dragons() {
    for five_different in [true, false] {
        let mut s = five_color_unfunded_setup(&SPIRIT_DRAGON_DECK);
        s.force_permanent_on_battlefield(0, "Call the Spirit Dragons");
        let [armament, ventmaw, island, tyrant, regent] = [
            "Armament Dragon",
            "Savage Ventmaw",
            "Dirgur Island Dragon",
            "Twinflame Tyrant",
            "Scavenger Regent",
        ]
        .map(|name| s.force_permanent_on_battlefield(0, name));
        assert!(keywords(&s, tyrant).has(Keyword::Indestructible));
        // One choice per color in WUBRG order; Armament Dragon is W, B and G.
        let green = if five_different { ventmaw } else { armament };
        call_the_spirit_dragons_upkeep(&mut s, &[armament, island, regent, tyrant, green]);
        let counts = [armament, ventmaw, island, tyrant, regent].map(|id| counters(&s, id));
        assert_eq!(counts.iter().sum::<i32>(), 5, "{counts:?}");
        assert_eq!(s.game().is_game_over(), five_different, "{counts:?}");
    }
}

/// A color with no dragon puts no counter; the earlier color's pick is not
/// reused.
#[test]
fn call_the_spirit_dragons_skips_a_color_without_a_dragon() {
    let mut s = five_color_unfunded_setup(&SPIRIT_DRAGON_DECK);
    s.force_permanent_on_battlefield(0, "Call the Spirit Dragons");
    let island = s.force_permanent_on_battlefield(0, "Dirgur Island Dragon");
    let tyrant = s.force_permanent_on_battlefield(0, "Twinflame Tyrant");
    call_the_spirit_dragons_upkeep(&mut s, &[island, tyrant]);
    assert_eq!(counters(&s, island), 1);
    assert_eq!(counters(&s, tyrant), 1);
    assert!(!s.game().is_game_over());
}

fn library_size(s: &Scenario, player: usize) -> usize {
    s.game()
        .state
        .zones
        .zone_objects(ZoneType::Library, PlayerId(player))
        .len()
}

fn surrak_board() -> (Scenario, PermanentId) {
    let mut s = five_color_setup(&[
        "Surrak, Elusive Hunter",
        "Gray Ogre",
        "Counterspell",
        "Lightning Bolt",
    ]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let surrak = s.force_permanent_on_battlefield(0, "Surrak, Elusive Hunter");
    (s, surrak)
}

#[test]
fn surrak_draws_when_an_opponent_targets_your_creature_spell() {
    let (mut s, _) = surrak_board();
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    cast_card(&mut s, ogre);
    let ogre = top_spell(&s).object;
    s.pass_priority();
    let counter = force_new_card_in_hand(&mut s, 1, "Counterspell");
    cast_card(&mut s, counter);
    assert!(s.choose_target(Target::StackSpell(ogre)));
    let before = library_size(&s, 0);
    resolve_top(&mut s);
    assert_eq!(library_size(&s, 0), before - 1);
    settle(&mut s);
    assert_eq!(library_size(&s, 0), before - 1);
}

#[test]
fn surrak_draws_for_an_opponents_target_on_your_creature_only() {
    for opponent in [true, false] {
        let (mut s, surrak) = surrak_board();
        let caster = usize::from(opponent);
        if opponent {
            s.pass_priority();
        }
        let spell = force_new_card_in_hand(&mut s, caster, "Lightning Bolt");
        let before = library_size(&s, 0);
        cast_card(&mut s, spell);
        assert!(s.choose_target(Target::Permanent(surrak)));
        settle(&mut s);
        assert_eq!(
            library_size(&s, 0),
            before - usize::from(opponent),
            "opponent={opponent}"
        );
    }
}

#[test]
fn sibsig_ceremony_replaces_only_a_creature_you_cast() {
    let mut s =
        five_color_unfunded_setup(&["The Sibsig Ceremony", "Gray Ogre", "Kotis, the Fangkeeper"]);
    s.force_permanent_on_battlefield(0, "The Sibsig Ceremony");
    let zombies = |s: &Scenario| {
        s.battlefield_permanents_named(0, "Zombie Druid Token")
            .len()
    };

    // Put onto the battlefield without being cast.
    enter_and_settle(&mut s, "Gray Ogre");
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
    assert_eq!(zombies(&s), 0);

    // {2}{R} costs {R}.
    s.force_permanent_on_battlefield(0, "Mountain");
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    cast_card(&mut s, ogre);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
    assert_eq!(zombies(&s), 1);

    // An indestructible creature survives; the token is still created.
    s.set_player_mana_pool(0, "UUBBGG");
    let kotis = force_new_card_in_hand(&mut s, 0, "Kotis, the Fangkeeper");
    cast_card(&mut s, kotis);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Kotis, the Fangkeeper")
            .len(),
        1
    );
    assert_eq!(zombies(&s), 2);
}

#[test]
fn perennation_returns_a_permanent_with_both_counters() {
    let mut s = five_color_setup(&["Perennation", "Gray Ogre", "Lightning Bolt"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let instant = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    let ogre = now(&s, ogre);
    let instant = now(&s, instant);
    let spell = force_new_card_in_hand(&mut s, 0, "Perennation");
    cast_card(&mut s, spell);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(!offered_targets(&s).contains(&Target::GraveyardCard(instant)));
        assert!(s.choose_target(Target::GraveyardCard(ogre)));
    }
    settle(&mut s);
    let [returned] = s.battlefield_permanents_named(0, "Gray Ogre")[..] else {
        panic!("Gray Ogre did not return");
    };
    assert_eq!(counters_of(&s, returned, CounterKind::Hexproof), 1);
    assert_eq!(counters_of(&s, returned, CounterKind::Indestructible), 1);
    assert!(keywords(&s, returned).has(Keyword::Hexproof));
    assert!(keywords(&s, returned).has(Keyword::Indestructible));
}

#[test]
fn severance_priest_gives_the_exiled_cards_owner_a_spirit() {
    for take in [true, false] {
        let mut s = five_color_setup(&["Severance Priest", "Gray Ogre"]);
        s.game_mut().mana_payment = [ManaPayment::Auto; 2];
        let ogre = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
        let spell = force_new_card_in_hand(&mut s, 0, "Severance Priest");
        cast_card(&mut s, spell);
        resolve_top(&mut s);
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            target_opponent(&mut s);
        }
        resolve_top(&mut s);
        assert_eq!(offered_cards(&s), vec![ogre]);
        if take {
            select_card(&mut s, ogre);
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        assert_eq!(hand(&s, 1).contains(&ogre), !take);
        let [priest] = s.battlefield_permanents_named(0, "Severance Priest")[..] else {
            panic!("Severance Priest did not resolve");
        };
        let priest = card_of(&s, priest);
        move_card(&mut s, priest, ZoneType::Graveyard);
        stack_triggers(&mut s);
        settle(&mut s);
        assert_eq!(spirits(&s, 0), vec![]);
        assert_eq!(spirits(&s, 1), if take { vec![(3, 3)] } else { vec![] });
    }
}

#[test]
fn kotis_casts_cards_of_mana_value_up_to_the_damage_dealt() {
    let mut s = five_color_setup(&["Kotis, the Fangkeeper", "Runeclaw Bear", "Gray Ogre"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let kotis = s.force_permanent_on_battlefield(0, "Kotis, the Fangkeeper");
    clear_summoning_sickness(&mut s, kotis);
    let pinned = pin_library_top(&mut s, 1, &["Runeclaw Bear", "Gray Ogre"]);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, kotis);
    // Pass until the damage trigger resolves and offers its casts.
    for _ in 0..10 {
        if s.action_space().kind != ActionSpaceKind::Priority {
            break;
        }
        s.pass_priority();
    }
    // Mana value 2 is within X = 2; mana value 3 is not.
    let [bear, ogre] = [now(&s, pinned[0]), now(&s, pinned[1])];
    assert_eq!(offered_cards(&s), vec![bear]);
    select_card(&mut s, bear);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Runeclaw Bear").len(), 1);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Exile));
}

fn funded(names: &[&str]) -> Scenario {
    let mut s = five_color_setup(names);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    s
}

fn field(s: &mut Scenario, player: usize, name: &str) -> PermanentId {
    let id = s.force_permanent_on_battlefield(player, name);
    clear_summoning_sickness(s, id);
    s.game_mut().scenario_refresh_priority().unwrap();
    id
}

fn on_field(s: &Scenario, player: usize, name: &str) -> usize {
    s.battlefield_permanents_named(player, name).len()
}

/// Settle, answering target choices with `target`.
fn settle_at(s: &mut Scenario, target: Target) {
    for _ in 0..40 {
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(target));
        } else if s.action_space().kind == ActionSpaceKind::Priority
            && s.game().state.stack_objects.is_empty()
            && s.game().state.suspended_decision.is_none()
        {
            return;
        } else if s.action_space().kind == ActionSpaceKind::Priority {
            s.pass_priority();
        } else {
            s.step_action(0);
        }
    }
    panic!("resolution did not settle")
}

#[test]
fn cori_mountain_monastery_is_a_checkland_that_exiles_a_playable_card() {
    tapped_dual_land_pays_either_color("Cori Mountain Monastery", "R", |_, _| {});
    let mut s = funded(&["Cori Mountain Monastery", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Plains");
    let land = play_land(&mut s, "Cori Mountain Monastery");
    assert!(!tapped(&s, land));
    let [top] = pin_library_top(&mut s, 0, &["Gray Ogre"])[..] else {
        unreachable!()
    };
    activate(&mut s, land, 0);
    settle(&mut s);
    let top = now(&s, top);
    assert_eq!(zone_of(&s, top), Some(ZoneType::Exile));
    assert!(can_cast(&s, top));
}

#[test]
fn dalkovan_encampment_adds_warriors_to_each_later_attack() {
    tapped_dual_land_pays_either_color("Dalkovan Encampment", "W", |_, _| {});
    let mut s = funded(&["Dalkovan Encampment", "Gray Ogre"]);
    let land = field(&mut s, 0, "Dalkovan Encampment");
    let ogre = field(&mut s, 0, "Gray Ogre");
    activate(&mut s, land, 0);
    settle(&mut s);
    move_card_of(&mut s, land, ZoneType::Graveyard);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, ogre);
    settle(&mut s);
    assert_eq!(on_field(&s, 0, "Warrior Token"), 2);
    pass_until_end_step_settled(&mut s);
    assert_eq!(on_field(&s, 0, "Warrior Token"), 0);
}

fn move_card_of(s: &mut Scenario, permanent: PermanentId, zone: ZoneType) {
    let card = card_of(s, permanent);
    move_card(s, card, zone);
}

fn pass_until_end_step_settled(s: &mut Scenario) {
    for _ in 0..40 {
        if s.game().state.turn.current_step_kind() == StepKind::End
            && s.game().state.stack_objects.is_empty()
            && on_field(s, 0, "Warrior Token") == 0
        {
            return;
        }
        let index = s
            .action_space()
            .actions
            .iter()
            .position(|a| matches!(a, Action::PassPriority { .. } | Action::Decline { .. }))
            .unwrap_or(0);
        s.step_action(index);
    }
}

#[test]
fn great_arashin_city_turns_a_dead_creature_into_a_spirit() {
    tapped_dual_land_pays_either_color("Great Arashin City", "B", |_, _| {});
    let mut s = funded(&["Great Arashin City", "Gray Ogre"]);
    let land = field(&mut s, 0, "Great Arashin City");
    assert!(!offers_ability(&mut s, land, 0), "needs a creature card");
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    activate(&mut s, land, 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, ogre)), Some(ZoneType::Exile));
    assert_eq!(on_field(&s, 0, "Spirit Token"), 1);
}

#[test]
fn kishla_village_surveils_two() {
    tapped_dual_land_pays_either_color("Kishla Village", "G", |_, _| {});
    let mut s = funded(&["Kishla Village", "Gray Ogre"]);
    let land = field(&mut s, 0, "Kishla Village");
    let [top] = pin_library_top(&mut s, 0, &["Gray Ogre"])[..] else {
        unreachable!()
    };
    activate(&mut s, land, 0);
    resolve_top(&mut s);
    assert!(offered_cards(&s).contains(&top));
    select_card(&mut s, top);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, top)), Some(ZoneType::Graveyard));
}

/// Two activations are both spent on the next spell, not on two spells.
#[test]
fn mistrise_village_protects_only_the_next_spell() {
    tapped_dual_land_pays_either_color("Mistrise Village", "U", |_, _| {});
    let mut s = funded(&["Mistrise Village", "Gray Ogre", "Counterspell"]);
    let land = field(&mut s, 0, "Mistrise Village");
    activate(&mut s, land, 0);
    settle(&mut s);
    for (index, survives) in [true, false].into_iter().enumerate() {
        cast_new(&mut s, "Gray Ogre");
        let ogre = stack_spell_card(&s, "Gray Ogre");
        s.pass_priority();
        let counter = force_new_card_in_hand(&mut s, 1, "Counterspell");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, counter);
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::StackSpell(ogre)));
        }
        settle(&mut s);
        // The second spell is countered, so only the first Ogre remains.
        assert!(index == 0 || !survives);
        assert_eq!(on_field(&s, 0, "Gray Ogre"), 1, "spell {index}");
    }
}

#[test]
fn maelstrom_mana_casts_dragons_and_omens_only_and_finds_a_dragon() {
    for (spell, castable_with_it) in [("Shivan Dragon", true), ("Gray Ogre", false)] {
        let mut s = five_color_unfunded_setup(&["Maelstrom of the Spirit Dragon", spell]);
        field(&mut s, 0, "Maelstrom of the Spirit Dragon");
        s.set_player_mana_pool(0, if castable_with_it { "5R" } else { "2" });
        let card = force_new_card_in_hand(&mut s, 0, spell);
        s.game_mut().scenario_refresh_priority().unwrap();
        assert_eq!(can_cast(&s, card), castable_with_it, "{spell}");
    }
    let mut s = funded(&["Maelstrom of the Spirit Dragon", "Shivan Dragon"]);
    let land = field(&mut s, 0, "Maelstrom of the Spirit Dragon");
    let dragon = library_card(&s, 0, "Shivan Dragon");
    activate(&mut s, land, 1);
    resolve_top(&mut s);
    select_card(&mut s, dragon);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, dragon)), Some(ZoneType::Hand));
    let definition = s.game().state[now(&s, dragon)].definition_id;
    assert_eq!(
        s.game().state.players[0].known_hand.get(&definition),
        Some(&1),
        "the revealed Dragon is public to the opponent"
    );
}

#[test]
fn mox_jasper_needs_a_dragon() {
    let mut s = five_color_unfunded_setup(&["Mox Jasper", "Shivan Dragon", "Raging Goblin"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    field(&mut s, 0, "Mox Jasper");
    s.set_player_mana_pool(0, "0");
    let goblin = force_new_card_in_hand(&mut s, 0, "Raging Goblin");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, goblin));
    field(&mut s, 0, "Shivan Dragon");
    assert!(can_cast(&s, goblin));
}

#[test]
fn herd_heirloom_gives_a_big_creature_trample_and_card_draw() {
    let mut s = funded(&["Herd Heirloom", "Shivan Dragon", "Gray Ogre"]);
    let heirloom = field(&mut s, 0, "Herd Heirloom");
    let dragon = field(&mut s, 0, "Shivan Dragon");
    let ogre = field(&mut s, 0, "Gray Ogre");
    let hand_before = hand(&s, 0).len();
    activate(&mut s, heirloom, 1);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(!offered_targets(&s).contains(&Target::Permanent(ogre)));
        assert!(s.choose_target(Target::Permanent(dragon)));
    }
    settle(&mut s);
    assert!(keywords(&s, dragon).has(Keyword::Trample));
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, dragon);
    for _ in 0..8 {
        if hand(&s, 0).len() > hand_before {
            break;
        }
        s.pass_priority();
    }
    assert_eq!(hand(&s, 0).len(), hand_before + 1);
}

#[test]
fn temur_battlecrier_discounts_for_each_big_creature() {
    let mut s = five_color_unfunded_setup(&["Temur Battlecrier", "Gray Ogre"]);
    field(&mut s, 0, "Temur Battlecrier");
    s.set_player_mana_pool(0, "RR");
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        can_cast(&s, ogre),
        "{{2}}{{R}} costs {{1}}{{R}} with one big creature"
    );
}

#[test]
fn dracogenesis_casts_dragons_for_free() {
    let mut s = five_color_unfunded_setup(&["Dracogenesis", "Shivan Dragon", "Gray Ogre"]);
    field(&mut s, 0, "Dracogenesis");
    s.set_player_mana_pool(0, "0");
    let dragon = force_new_card_in_hand(&mut s, 0, "Shivan Dragon");
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, ogre));
    cast_card(&mut s, dragon);
    settle(&mut s);
    assert_eq!(on_field(&s, 0, "Shivan Dragon"), 1);
}

#[test]
fn elspeth_doubles_tokens_and_lifts_her_creatures_into_the_air() {
    let mut s = funded(&["Elspeth, Storm Slayer", "Gray Ogre"]);
    cast_new(&mut s, "Elspeth, Storm Slayer");
    settle(&mut s);
    let [elspeth] = s.battlefield_permanents_named(0, "Elspeth, Storm Slayer")[..] else {
        panic!("Elspeth did not resolve");
    };
    activate(&mut s, elspeth, 0);
    settle(&mut s);
    assert_eq!(on_field(&s, 0, "Soldier Token"), 2);

    let mut s = funded(&["Elspeth, Storm Slayer", "Gray Ogre"]);
    let ogre = field(&mut s, 0, "Gray Ogre");
    cast_new(&mut s, "Elspeth, Storm Slayer");
    settle(&mut s);
    let [elspeth] = s.battlefield_permanents_named(0, "Elspeth, Storm Slayer")[..] else {
        panic!("Elspeth did not resolve");
    };
    activate(&mut s, elspeth, 1);
    settle(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
    assert!(keywords(&s, ogre).has(Keyword::Flying));
}

#[test]
fn ugin_exiles_colored_permanents_on_cast_and_colorless_casts() {
    let mut s = funded(&["Ugin, Eye of the Storms", "Gray Ogre", "Mox Jasper"]);
    let first = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let first_card = card_of(&s, first);
    cast_new(&mut s, "Ugin, Eye of the Storms");
    settle_at(&mut s, Target::Permanent(first));
    assert_eq!(zone_of(&s, now(&s, first_card)), Some(ZoneType::Exile));
    let second = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let second_card = card_of(&s, second);
    cast_new(&mut s, "Mox Jasper");
    settle_at(&mut s, Target::Permanent(second));
    assert_eq!(zone_of(&s, now(&s, second_card)), Some(ZoneType::Exile));
}

#[test]
fn flamehold_grappler_copies_the_next_spell() {
    let mut s = funded(&["Flamehold Grappler", "Gray Ogre"]);
    cast_new(&mut s, "Flamehold Grappler");
    settle(&mut s);
    cast_new(&mut s, "Gray Ogre");
    settle(&mut s);
    assert_eq!(on_field(&s, 0, "Gray Ogre"), 2);
    cast_new(&mut s, "Gray Ogre");
    settle(&mut s);
    assert_eq!(
        on_field(&s, 0, "Gray Ogre"),
        3,
        "only the next spell is copied"
    );
}

#[test]
fn sage_of_the_skies_copies_itself_only_as_a_second_spell() {
    for (first, expected) in [(false, 1), (true, 2)] {
        let mut s = funded(&["Sage of the Skies", "Gray Ogre"]);
        if first {
            cast_new(&mut s, "Gray Ogre");
            settle(&mut s);
        }
        cast_new(&mut s, "Sage of the Skies");
        settle(&mut s);
        assert_eq!(on_field(&s, 0, "Sage of the Skies"), expected);
    }
}

#[test]
fn shiko_casts_a_free_copy_of_a_small_card_in_the_graveyard() {
    let mut s = funded(&["Shiko, Paragon of the Way", "Gray Ogre"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    cast_new(&mut s, "Shiko, Paragon of the Way");
    resolve_top(&mut s);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::GraveyardCard(now(&s, ogre))));
    }
    resolve_top(&mut s);
    let copy = offered_cards(&s)[0];
    select_card(&mut s, copy);
    settle(&mut s);
    assert_eq!(on_field(&s, 0, "Gray Ogre"), 1);
    assert_eq!(zone_of(&s, now(&s, ogre)), Some(ZoneType::Exile));
}

#[test]
fn stormscale_scion_storms_once_per_earlier_spell_and_its_copies_pump_each_other() {
    let mut s = funded(&["Stormscale Scion", "Raging Goblin"]);
    for _ in 0..2 {
        cast_new(&mut s, "Raging Goblin");
        settle(&mut s);
    }
    cast_new(&mut s, "Stormscale Scion");
    settle(&mut s);
    let scions = s.battlefield_permanents_named(0, "Stormscale Scion");
    assert_eq!(scions.len(), 3);
    assert_eq!(observed(&s, scions[0]).power, 6);
}

/// CR 702.40a: storm counts every spell cast before it this turn, whoever
/// cast it.
#[test]
fn stormscale_scion_counts_an_opponents_earlier_spell() {
    let mut s = funded(&["Stormscale Scion", "Raging Goblin", "Lightning Bolt"]);
    cast_new(&mut s, "Raging Goblin");
    s.pass_priority();
    s.set_player_mana_pool(1, "R");
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    settle(&mut s);
    cast_new(&mut s, "Stormscale Scion");
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Stormscale Scion").len(),
        3
    );
}

#[test]
fn all_out_assault_adds_a_combat_and_pumps() {
    let mut s = funded(&["All-Out Assault", "Gray Ogre"]);
    let ogre = field(&mut s, 0, "Gray Ogre");
    cast_new(&mut s, "All-Out Assault");
    settle(&mut s);
    assert_eq!(observed(&s, ogre).power, 3);
    assert!(keywords(&s, ogre).has(Keyword::Deathtouch));
    for combat in 0..2 {
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, ogre);
        settle(&mut s);
        assert_eq!(tapped(&s, ogre), combat == 1, "only the next attack untaps");
        pass_until(&mut s, ActionSpaceKind::Priority);
        for _ in 0..4 {
            if s.game().state.turn.current_step_kind() == StepKind::PostcombatMain {
                break;
            }
            s.pass_priority();
        }
    }
}

#[test]
fn ambling_stormshell_stuns_itself_and_a_turtle_spell_removes_a_counter() {
    let mut s = funded(&["Ambling Stormshell"]);
    let shell = field(&mut s, 0, "Ambling Stormshell");
    let hand_before = hand(&s, 0).len();
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, shell);
    settle(&mut s);
    assert_eq!(counters_of(&s, shell, CounterKind::Stun), 3);
    assert_eq!(hand(&s, 0).len(), hand_before + 3);
    s.advance_to_step(StepKind::PostcombatMain);
    s.set_player_mana_pool(0, "3UU");
    cast_new(&mut s, "Ambling Stormshell");
    settle(&mut s);
    assert_eq!(counters_of(&s, shell, CounterKind::Stun), 2);
    assert!(tapped(&s, shell));
}

#[test]
fn betor_draws_only_at_ten_total_toughness() {
    for (wurm, drawn) in [(false, 0), (true, 1)] {
        let mut s = funded(&["Betor, Kin to All", "Craw Wurm"]);
        field(&mut s, 0, "Betor, Kin to All");
        if wurm {
            field(&mut s, 0, "Craw Wurm");
        }
        let hand_before = hand(&s, 0).len();
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        s.decline_attack();
        if wurm {
            s.decline_attack();
        }
        s.advance_to_step(StepKind::End);
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), hand_before + drawn);
    }
}

#[test]
fn cori_steel_cutter_arms_the_monk_it_creates_on_the_second_spell() {
    let mut s = funded(&["Cori-Steel Cutter", "Raging Goblin"]);
    let cutter = field(&mut s, 0, "Cori-Steel Cutter");
    cast_new(&mut s, "Raging Goblin");
    settle(&mut s);
    assert_eq!(on_field(&s, 0, "Monk Token"), 0);
    cast_new(&mut s, "Raging Goblin");
    resolve_top(&mut s);
    let [monk] = s.battlefield_permanents_named(0, "Monk Token")[..] else {
        panic!("no Monk");
    };
    let monk_card = card_of(&s, monk);
    select_card(&mut s, monk_card);
    settle(&mut s);
    assert!(keywords(&s, monk).has(Keyword::Haste));
    assert_eq!(
        s.game().state.permanents[cutter]
            .as_ref()
            .unwrap()
            .attached_to
            .and_then(AttachmentTarget::object),
        Some(card_of(&s, monk))
    );
}

#[test]
fn eshki_dragonclaw_rewards_both_kinds_of_spell() {
    let mut s = funded(&["Eshki Dragonclaw", "Gray Ogre", "Giant Growth"]);
    let eshki = field(&mut s, 0, "Eshki Dragonclaw");
    cast_new(&mut s, "Gray Ogre");
    settle(&mut s);
    cast_new(&mut s, "Giant Growth");
    settle_at(&mut s, Target::Permanent(eshki));
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    assert_eq!(counters_of(&s, eshki, CounterKind::PlusOnePlusOne), 2);
}

#[test]
fn mardu_siegebreaker_attacks_with_a_copy_of_the_exiled_creature() {
    let mut s = funded(&["Mardu Siegebreaker", "Gray Ogre"]);
    let ogre = field(&mut s, 0, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    cast_new(&mut s, "Mardu Siegebreaker");
    settle_at(&mut s, Target::Permanent(ogre));
    assert_eq!(zone_of(&s, now(&s, ogre_card)), Some(ZoneType::Exile));
    let [breaker] = s.battlefield_permanents_named(0, "Mardu Siegebreaker")[..] else {
        panic!("Siegebreaker did not resolve");
    };
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, breaker);
    settle(&mut s);
    assert_eq!(on_field(&s, 0, "Gray Ogre"), 1);
    let breaker = card_of(&s, breaker);
    move_card(&mut s, breaker, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, ogre_card)), Some(ZoneType::Battlefield));
}

#[test]
fn neriv_doubles_damage_from_creatures_that_entered_this_turn() {
    for entered in [true, false] {
        let mut s = funded(&["Neriv, Heart of the Storm", "Gray Ogre"]);
        field(&mut s, 0, "Neriv, Heart of the Storm");
        let ogre = enter_battlefield(&mut s, "Gray Ogre");
        clear_summoning_sickness(&mut s, ogre);
        if !entered {
            s.game_mut().state.permanents[ogre]
                .as_mut()
                .unwrap()
                .entry_turn = 0;
        }
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, ogre);
        for _ in 0..8 {
            if s.life(1) != 20 {
                break;
            }
            s.pass_priority();
        }
        assert_eq!(s.life(1), if entered { 16 } else { 18 });
    }
}

#[test]
fn narset_trades_the_hand_for_one_card_per_spell_cast() {
    let mut s = funded(&["Narset, Jeskai Waymaster", "Raging Goblin"]);
    field(&mut s, 0, "Narset, Jeskai Waymaster");
    cast_new(&mut s, "Raging Goblin");
    settle(&mut s);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    // Narset and the hasty Goblin each decline.
    s.decline_attack();
    s.decline_attack();
    s.advance_to_step(StepKind::End);
    for _ in 0..4 {
        if s.action_space().kind != ActionSpaceKind::Priority {
            break;
        }
        s.pass_priority();
    }
    choose(&mut s, |a| !matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 1);
}

#[test]
fn tersa_loots_up_to_two_as_it_enters() {
    let mut s = funded(&["Tersa Lightshatter", "Gray Ogre", "Craw Wurm"]);
    s.force_card_in_hand(0, "Gray Ogre");
    s.force_card_in_hand(0, "Craw Wurm");
    cast_new(&mut s, "Tersa Lightshatter");
    resolve_top(&mut s);
    let size = hand(&s, 0).len();
    resolve_top(&mut s);
    let first = offered_cards(&s)[0];
    select_card(&mut s, first);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), size);
    assert_eq!(zone_of(&s, now(&s, first)), Some(ZoneType::Graveyard));
}

/// Choose each of `cards` in turn, then stop if the selection is still open.
fn take(s: &mut Scenario, cards: &[ObjectId]) {
    for &card in cards {
        select_card(s, card);
    }
    if offer_labels(s)
        .iter()
        .any(|label| label.starts_with("Decline"))
    {
        choose(s, |a| matches!(a, Action::Decline { .. }));
    }
}

#[test]
fn clarion_conqueror_stops_creature_mana_and_nonmana_abilities_but_not_lands() {
    let mut s = five_color_unfunded_setup(&["Clarion Conqueror", "Llanowar Elves", "Giant Growth"]);
    let elves = field(&mut s, 0, "Llanowar Elves");
    let growth = force_new_card_in_hand(&mut s, 0, "Giant Growth");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, growth));
    field(&mut s, 0, "Clarion Conqueror");
    assert!(!can_cast(&s, growth));
    let _ = elves;
    let forest = field(&mut s, 0, "Forest");
    assert!(s.game().state.permanents[forest].is_some());
    assert!(can_cast(&s, growth));
}

#[test]
fn clarion_conqueror_stops_an_artifacts_nonmana_ability() {
    let mut s = funded(&["Clarion Conqueror", "Soul-Guide Lantern"]);
    let lantern = field(&mut s, 0, "Soul-Guide Lantern");
    assert!(can_activate(&s, lantern));
    field(&mut s, 1, "Clarion Conqueror");
    assert!(!can_activate(&s, lantern));
}

#[test]
fn death_begets_life_draws_for_each_permanent_destroyed_not_each_survivor() {
    let mut s = funded(&[
        "Death Begets Life",
        "Gray Ogre",
        "Kotis, the Fangkeeper",
        "Smile at Death",
        "Craw Wurm",
    ]);
    field(&mut s, 0, "Gray Ogre");
    let kotis = field(&mut s, 0, "Kotis, the Fangkeeper");
    field(&mut s, 1, "Smile at Death");
    let wurm = field(&mut s, 1, "Craw Wurm");
    set_counters(&mut s, wurm, CounterKind::Finality, 1);
    let wurm = card_of(&s, wurm);
    let before = hand(&s, 0).len();
    cast_new(&mut s, "Death Begets Life");
    settle(&mut s);
    assert!(s.game().state.permanents[kotis].is_some());
    assert_eq!(zone_of(&s, now(&s, wurm)), Some(ZoneType::Exile));
    // The Ogre, the enchantment and the finality-counter Wurm were destroyed.
    assert_eq!(hand(&s, 0).len(), before + 3);
}

#[test]
fn dragonback_assault_sweeps_then_makes_a_dragon_per_land() {
    let mut s = funded(&["Dragonback Assault", "Gray Ogre", "Craw Wurm"]);
    field(&mut s, 0, "Gray Ogre");
    field(&mut s, 1, "Craw Wurm");
    cast_new(&mut s, "Dragonback Assault");
    settle(&mut s);
    assert_eq!(on_field(&s, 0, "Gray Ogre"), 0);
    assert_eq!(on_field(&s, 1, "Craw Wurm"), 1);
    play_land(&mut s, "Forest");
    settle(&mut s);
    assert_eq!(on_field(&s, 0, "Dragon Token"), 1);
}

#[test]
fn dragonologist_finds_a_spell_and_shields_only_untapped_dragons() {
    let mut s = funded(&["Dragonologist", "Opt", "Shivan Dragon"]);
    let dragon = field(&mut s, 0, "Shivan Dragon");
    let opt = pin_library_top(&mut s, 0, &["Opt"])[0];
    cast_new(&mut s, "Dragonologist");
    resolve_top(&mut s);
    resolve_top(&mut s);
    take(&mut s, &[opt]);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, opt)), Some(ZoneType::Hand));
    assert!(keywords(&s, dragon).has(Keyword::Hexproof));
    s.game_mut().state.permanents[dragon]
        .as_mut()
        .unwrap()
        .tapped = true;
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!keywords(&s, dragon).has(Keyword::Hexproof));
}

#[test]
fn fangkeepers_familiar_gains_life_or_destroys_an_enchantment() {
    // Life and surveil.
    let mut s = funded(&["Fangkeeper's Familiar"]);
    cast_new(&mut s, "Fangkeeper's Familiar");
    resolve_top(&mut s);
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(s.life(0), 23);

    // Destroy an enchantment.
    let mut s = funded(&["Fangkeeper's Familiar", "Smile at Death"]);
    let smile = field(&mut s, 1, "Smile at Death");
    cast_new(&mut s, "Fangkeeper's Familiar");
    resolve_top(&mut s);
    choose_mode(&mut s, 1);
    settle_at(&mut s, Target::Permanent(smile));
    assert_eq!(on_field(&s, 1, "Smile at Death"), 0);
}

#[test]
fn felothar_trades_a_nonland_permanent_for_counters() {
    let mut s = funded(&["Felothar, Dawn of the Abzan", "Sol Ring"]);
    field(&mut s, 0, "Sol Ring");
    cast_new(&mut s, "Felothar, Dawn of the Abzan");
    resolve_top(&mut s);
    resolve_top(&mut s);
    choose(&mut s, |a| !matches!(a, Action::Decline { .. }));
    settle(&mut s);
    let [felothar] = s.battlefield_permanents_named(0, "Felothar, Dawn of the Abzan")[..] else {
        panic!("Felothar left");
    };
    assert_eq!(on_field(&s, 0, "Sol Ring"), 0);
    assert_eq!(counters_of(&s, felothar, CounterKind::PlusOnePlusOne), 1);
}

#[test]
fn inevitable_defeat_exiles_and_swings_life() {
    let mut s = funded(&["Inevitable Defeat", "Gray Ogre"]);
    let ogre = field(&mut s, 1, "Gray Ogre");
    let card = card_of(&s, ogre);
    cast_new(&mut s, "Inevitable Defeat");
    settle_at(&mut s, Target::Permanent(ogre));
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Exile));
    assert_eq!((s.life(0), s.life(1)), (23, 17));
}

#[test]
fn jeskai_revelation_resolves_all_five_instructions() {
    let mut s = funded(&["Jeskai Revelation", "Gray Ogre"]);
    let ogre = field(&mut s, 1, "Gray Ogre");
    let card = card_of(&s, ogre);
    let before = hand(&s, 0).len();
    cast_new(&mut s, "Jeskai Revelation");
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Hand));
    assert_eq!((s.life(0), s.life(1)), (24, 16));
    assert_eq!(on_field(&s, 0, "Monk Token"), 2);
    assert_eq!(hand(&s, 0).len(), before + 2);
}

#[test]
fn lotuslight_dancers_bins_one_card_of_each_color() {
    let mut s = funded(&[
        "Lotuslight Dancers",
        "Vampire Nighthawk",
        "Llanowar Elves",
        "Opt",
    ]);
    let found = pin_library_top(&mut s, 0, &["Vampire Nighthawk", "Llanowar Elves", "Opt"]);
    cast_new(&mut s, "Lotuslight Dancers");
    resolve_top(&mut s);
    resolve_top(&mut s);
    take(&mut s, &found);
    settle(&mut s);
    for card in found {
        assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Graveyard));
    }
}

#[test]
fn magmatic_hellkite_trades_a_nonbasic_land_for_a_stunned_basic() {
    let mut s = funded(&["Magmatic Hellkite", "Mutavault"]);
    let vault = field(&mut s, 1, "Mutavault");
    cast_new(&mut s, "Magmatic Hellkite");
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(vault)));
    resolve_top(&mut s);
    let basic = offered_cards(&s)[0];
    take(&mut s, &[basic]);
    settle(&mut s);
    assert_eq!(on_field(&s, 1, "Mutavault"), 0);
    let found = permanent_of(&s, now(&s, basic)).expect("basic land entered");
    assert!(tapped(&s, found));
    assert_eq!(counters_of(&s, found, CounterKind::Stun), 1);
}

#[test]
fn smile_at_death_returns_two_small_creatures_with_counters() {
    let mut s = funded(&["Smile at Death", "Savannah Lions", "Gray Ogre", "Craw Wurm"]);
    field(&mut s, 0, "Smile at Death");
    let lions = plant_in_graveyard(&mut s, 0, "Savannah Lions");
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let wurm = plant_in_graveyard(&mut s, 0, "Craw Wurm");
    next_own_upkeep(&mut s);
    assert!(!offered_targets(&s).contains(&Target::GraveyardCard(wurm)));
    assert!(s.choose_target(Target::GraveyardCard(lions)));
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    settle(&mut s);
    for card in [lions, ogre] {
        let creature = permanent_of(&s, now(&s, card)).expect("returned");
        assert_eq!(counters_of(&s, creature, CounterKind::PlusOnePlusOne), 1);
    }
}

#[test]
fn stillness_in_motion_mills_three_each_upkeep() {
    let mut s = funded(&["Stillness in Motion"]);
    field(&mut s, 0, "Stillness in Motion");
    next_own_upkeep(&mut s);
    let before = library(&s, 0).len();
    settle(&mut s);
    assert_eq!(library(&s, 0).len(), before - 3);
    assert_eq!(on_field(&s, 0, "Stillness in Motion"), 1);
}

#[test]
fn united_battlefront_puts_two_cheap_noncreature_permanents_onto_the_battlefield() {
    let mut s = funded(&[
        "United Battlefront",
        "Sol Ring",
        "Stillness in Motion",
        "Gray Ogre",
    ]);
    let found = pin_library_top(&mut s, 0, &["Sol Ring", "Stillness in Motion", "Gray Ogre"]);
    cast_new(&mut s, "United Battlefront");
    resolve_top(&mut s);
    assert!(!offered_cards(&s).contains(&found[2]));
    take(&mut s, &found[..2]);
    settle(&mut s);
    assert_eq!(on_field(&s, 0, "Sol Ring"), 1);
    assert_eq!(on_field(&s, 0, "Stillness in Motion"), 1);
}

#[test]
fn ureni_divides_damage_equal_to_lands_and_is_protected_from_white_and_black() {
    let mut s = funded(&["Ureni, the Song Unending", "Craw Wurm"]);
    let wurm = field(&mut s, 1, "Craw Wurm");
    for _ in 0..4 {
        field(&mut s, 0, "Forest");
    }
    cast_new(&mut s, "Ureni, the Song Unending");
    resolve_top(&mut s);
    settle_at(&mut s, Target::Permanent(wurm));
    assert_eq!(on_field(&s, 1, "Craw Wurm"), 0);
}

#[test]
fn yathan_roadwatcher_mills_four_then_returns_a_small_creature_only_if_cast() {
    let mut s = funded(&["Yathan Roadwatcher", "Gray Ogre"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    cast_new(&mut s, "Yathan Roadwatcher");
    resolve_top(&mut s);
    let before = library(&s, 0).len();
    resolve_top(&mut s);
    assert_eq!(library(&s, 0).len(), before - 4);
    settle_at(&mut s, Target::GraveyardCard(ogre));
    assert_eq!(on_field(&s, 0, "Gray Ogre"), 1);

    let mut s = funded(&["Yathan Roadwatcher"]);
    let before = library(&s, 0).len();
    enter_and_settle(&mut s, "Yathan Roadwatcher");
    // Only the Roadwatcher itself left the library: nothing was milled.
    assert_eq!(library(&s, 0).len(), before - 1);
}

fn next_own_upkeep(s: &mut Scenario) {
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Upkeep);
}

/// With the last cards milled, Stillness exiles itself and stacks five from
/// the graveyard; with fewer than five there, it takes what it can.
#[test]
fn stillness_in_motion_rebuilds_an_emptied_library() {
    for graveyard in [3, 0] {
        let mut s = funded(&["Stillness in Motion"]);
        field(&mut s, 0, "Stillness in Motion");
        next_own_upkeep(&mut s);
        for _ in 0..graveyard {
            plant_in_graveyard(&mut s, 0, "Forest");
        }
        for card in library(&s, 0).into_iter().skip(3) {
            move_card(&mut s, card, ZoneType::Exile);
        }
        resolve_top(&mut s);
        for _ in 0..12 {
            if s.action_space().kind == ActionSpaceKind::Priority {
                break;
            }
            s.step_action(0);
        }
        assert_eq!(on_field(&s, 0, "Stillness in Motion"), 0);
        // Three milled cards are always there; five at most return.
        assert_eq!(library(&s, 0).len(), (graveyard + 3).min(5));
    }
}

/// "A black card, a green card, and a blue card": a card of several of those
/// colors fills only one of the three.
#[test]
fn lotuslight_dancers_gives_a_multicolored_card_one_slot() {
    let mut s = funded(&["Lotuslight Dancers", "Kotis, the Fangkeeper", "Opt"]);
    let found = pin_library_top(&mut s, 0, &["Kotis, the Fangkeeper", "Opt"]);
    cast_new(&mut s, "Lotuslight Dancers");
    resolve_top(&mut s);
    resolve_top(&mut s);
    select_card(&mut s, found[0]);
    assert!(offered_cards(&s).contains(&found[1]));
    select_card(&mut s, found[1]);
    settle(&mut s);
    for card in found {
        assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Graveyard));
    }
}

#[test]
fn magmatic_hellkite_still_offers_the_search_when_the_land_survives() {
    let mut s = funded(&["Magmatic Hellkite", "Cascading Cataracts"]);
    let cataracts = field(&mut s, 1, "Cascading Cataracts");
    cast_new(&mut s, "Magmatic Hellkite");
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(cataracts)));
    resolve_top(&mut s);
    assert!(!offered_cards(&s).is_empty());
    assert_eq!(on_field(&s, 1, "Cascading Cataracts"), 1);
}

#[test]
fn fangkeepers_familiar_counters_a_creature_spell_at_flash_speed() {
    let mut s = funded(&["Fangkeeper's Familiar", "Gray Ogre"]);
    let ogre = cast_new(&mut s, "Gray Ogre");
    cast_new(&mut s, "Fangkeeper's Familiar");
    resolve_top(&mut s);
    choose_mode(&mut s, 2);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, ogre)), Some(ZoneType::Graveyard));
}

/// CR 614.13: a checkland looks at the board before it enters, so one that
/// enters together with the land it needs still enters tapped.
#[test]
fn checklands_entering_with_their_land_enter_tapped() {
    use crate::support::game::pin_top;
    for (checkland, partner) in [
        ("Cori Mountain Monastery", "Plains"),
        ("Dalkovan Encampment", "Swamp"),
        ("Great Arashin City", "Forest"),
        ("Kishla Village", "Island"),
        ("Mistrise Village", "Mountain"),
    ] {
        let mut s = five_color_setup(&["Genesis Ultimatum", checkland]);
        let top = pin_top(&mut s, &[checkland, partner]);
        cast_new(&mut s, "Genesis Ultimatum");
        resolve_top(&mut s);
        take(&mut s, &top);
        settle(&mut s);
        let land = permanent_of(&s, now(&s, top[0])).unwrap();
        assert!(permanent_of(&s, now(&s, top[1])).is_some(), "{partner}");
        assert!(tapped(&s, land), "{checkland}");
    }
}

/// Craterhoof rulings: X is fixed as the trigger resolves, and creatures
/// that arrive afterwards get nothing.
#[test]
fn craterhoof_fixes_x_and_its_creatures_as_it_resolves() {
    let mut s = funded(&["Craterhoof Behemoth", "Gray Ogre"]);
    let ogre = field(&mut s, 0, "Gray Ogre");
    cast_new(&mut s, "Craterhoof Behemoth");
    settle(&mut s);
    assert_eq!(observed(&s, ogre).power, 4);
    let late = field(&mut s, 0, "Gray Ogre");
    assert_eq!(observed(&s, late).power, 2);
    assert!(!keywords(&s, late).has(Keyword::Trample));
    assert_eq!(observed(&s, ogre).power, 4, "X does not grow");
}

/// Betor: the intervening "if" is checked again on resolution (CR 603.4),
/// and the 20 and 40 thresholds only then.
#[test]
fn betor_rechecks_its_toughness_thresholds_as_it_resolves() {
    for shrink in [false, true] {
        let mut s = funded(&["Betor, Kin to All", "Craw Wurm"]);
        field(&mut s, 0, "Betor, Kin to All");
        let wurm = field(&mut s, 0, "Craw Wurm");
        let hand_before = hand(&s, 0).len();
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        s.decline_attack();
        s.decline_attack();
        s.advance_to_step(StepKind::End);
        stack_triggers(&mut s);
        assert_eq!(s.game().state.stack_objects.len(), 1);
        if shrink {
            move_card_of(&mut s, wurm, ZoneType::Graveyard);
        }
        settle(&mut s);
        let drawn = usize::from(!shrink);
        assert_eq!(hand(&s, 0).len(), hand_before + drawn);
    }
}

/// Call the Spirit Dragons: a Dragon of several colors takes a counter for
/// each, but five counters on fewer than five Dragons wins nothing.
#[test]
fn call_the_spirit_dragons_needs_five_different_dragons_not_five_counters() {
    let mut s = funded(&["Call the Spirit Dragons", "Betor, Kin to All"]);
    field(&mut s, 0, "Call the Spirit Dragons");
    let betor = field(&mut s, 0, "Betor, Kin to All");
    call_the_spirit_dragons_upkeep(&mut s, &[betor; 3]);
    assert_eq!(plus_one(&s, betor), 3, "white, black and green");
    assert!(!s.game().is_game_over());
}

/// Marked damage stays (CR 120.6), so a Dragon that lived through damage
/// while indestructible dies once Call the Spirit Dragons is gone.
#[test]
fn marked_damage_kills_a_dragon_when_call_the_spirit_dragons_leaves() {
    let mut s = funded(&["Call the Spirit Dragons", "Shivan Dragon", "Lightning Bolt"]);
    let call = field(&mut s, 0, "Call the Spirit Dragons");
    let dragon = field(&mut s, 0, "Shivan Dragon");
    for _ in 0..2 {
        bolt(&mut s, dragon);
    }
    assert!(s.game().state.permanents[dragon].is_some());
    move_card_of(&mut s, call, ZoneType::Graveyard);
    s.pass_priority();
    assert_eq!(on_field(&s, 0, "Shivan Dragon"), 0);
}

/// Cori-Steel Cutter: the Monk arrives as a 1/1, and nobody gets priority
/// before the attach choice. With doubled Monks one of them is chosen.
#[test]
fn cori_steel_cutter_offers_one_of_two_monks_before_anyone_acts() {
    for doubled in [false, true] {
        let mut s = funded(&[
            "Cori-Steel Cutter",
            "Raging Goblin",
            "Elspeth, Storm Slayer",
        ]);
        field(&mut s, 0, "Cori-Steel Cutter");
        if doubled {
            enter_and_settle(&mut s, "Elspeth, Storm Slayer");
        }
        cast_new(&mut s, "Raging Goblin");
        settle(&mut s);
        cast_new(&mut s, "Raging Goblin");
        resolve_top(&mut s);
        let monks = s.battlefield_permanents_named(0, "Monk Token");
        assert_eq!(monks.len(), if doubled { 2 } else { 1 });
        assert_eq!(offered_cards(&s).len(), monks.len());
        assert_eq!(observed(&s, monks[0]).power, 1);
        let monk = card_of(&s, monks[0]);
        select_card(&mut s, monk);
        settle(&mut s);
        assert_eq!(observed(&s, monks[0]).power, 2);
    }
}

/// CR 603.7: the delayed trigger outlives the Encampment, and a turn with no
/// attackers creates nothing.
#[test]
fn dalkovan_encampment_trigger_outlives_it_and_needs_an_attacker() {
    for attack in [false, true] {
        let mut s = funded(&["Dalkovan Encampment", "Gray Ogre"]);
        field(&mut s, 0, "Mountain");
        let camp = field(&mut s, 0, "Dalkovan Encampment");
        let ogre = field(&mut s, 0, "Gray Ogre");
        activate(&mut s, camp, 0);
        settle(&mut s);
        move_card_of(&mut s, camp, ZoneType::Graveyard);
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        if attack {
            attack_with(&mut s, ogre);
        } else {
            s.decline_attack();
        }
        settle(&mut s);
        assert_eq!(on_field(&s, 0, "Warrior Token"), if attack { 2 } else { 0 });
    }
}

/// Elspeth's extra tokens copy everything about the originals, tapped and
/// attacking included.
#[test]
fn elspeth_doubled_tokens_arrive_tapped_and_attacking_too() {
    let mut s = funded(&["Dalkovan Encampment", "Gray Ogre", "Elspeth, Storm Slayer"]);
    field(&mut s, 0, "Mountain");
    enter_and_settle(&mut s, "Elspeth, Storm Slayer");
    let camp = field(&mut s, 0, "Dalkovan Encampment");
    let ogre = field(&mut s, 0, "Gray Ogre");
    activate(&mut s, camp, 0);
    settle(&mut s);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, ogre);
    resolve_top(&mut s);
    let warriors = s.battlefield_permanents_named(0, "Warrior Token");
    assert_eq!(warriors.len(), 4);
    for warrior in warriors {
        assert!(tapped(&s, warrior));
        assert!(observed(&s, warrior).attacking);
    }
}

/// Primal Vigor's extra tokens also arrive tapped and attacking when the
/// original token creation says so (CR 614.1a, 111.1).
#[test]
fn primal_vigor_extra_tokens_are_tapped_and_attacking_too() {
    let mut s = funded(&[
        "Dalkovan Encampment",
        "Gray Ogre",
        "Elspeth, Storm Slayer",
        "Primal Vigor",
    ]);
    field(&mut s, 0, "Mountain");
    field(&mut s, 0, "Primal Vigor");
    enter_and_settle(&mut s, "Elspeth, Storm Slayer");
    let camp = field(&mut s, 0, "Dalkovan Encampment");
    let ogre = field(&mut s, 0, "Gray Ogre");
    activate(&mut s, camp, 0);
    settle(&mut s);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, ogre);
    resolve_top(&mut s);
    // Elspeth's four Warriors (see the test above) double again.
    let warriors = s.battlefield_permanents_named(0, "Warrior Token");
    assert_eq!(warriors.len(), 8);
    for warrior in warriors {
        assert!(tapped(&s, warrior));
        assert!(observed(&s, warrior).attacking);
    }
}

/// Neriv: damage is divided before it is doubled.
#[test]
fn neriv_doubles_each_share_after_damage_is_divided() {
    let mut s = funded(&[
        "Neriv, Heart of the Storm",
        "Ureni, the Song Unending",
        "Craw Wurm",
    ]);
    field(&mut s, 0, "Neriv, Heart of the Storm");
    let wurms = [field(&mut s, 1, "Craw Wurm"), field(&mut s, 1, "Craw Wurm")];
    for _ in 0..4 {
        field(&mut s, 0, "Forest");
    }
    enter_battlefield(&mut s, "Ureni, the Song Unending");
    stack_triggers(&mut s);
    let mut targets = wurms.into_iter();
    for _ in 0..40 {
        match s.action_space().kind {
            ActionSpaceKind::ChooseTarget => match targets.next() {
                Some(wurm) => assert!(s.choose_target(Target::Permanent(wurm))),
                None => s.step_action(0),
            },
            ActionSpaceKind::Priority if s.game().state.stack_objects.is_empty() => break,
            ActionSpaceKind::Priority => s.pass_priority(),
            _ => {
                let share = offer_labels(&s)
                    .iter()
                    .position(|label| label.starts_with("Assign 2"));
                s.step_action(share.unwrap_or(0));
            }
        }
    }
    // Two damage each, doubled to four: lethal on both.
    assert_eq!(on_field(&s, 1, "Craw Wurm"), 0);
}

/// Neriv rulings: the affected player orders prevention against the doubling,
/// the source stays the creature, and fully prevented damage is not doubled.
#[test]
fn neriv_damage_is_ordered_against_prevention_by_the_damaged_player() {
    for double_first in [true, false] {
        let mut s = funded(&[
            "Neriv, Heart of the Storm",
            "Fanatical Firebrand",
            "New Way Forward",
        ]);
        field(&mut s, 0, "Neriv, Heart of the Storm");
        let firebrand = enter_battlefield(&mut s, "Fanatical Firebrand");
        let source = card_of(&s, firebrand);
        s.game_mut().scenario_refresh_priority().unwrap();
        activate(&mut s, firebrand, 0);
        assert!(s.choose_target(Target::Player(PlayerId(0))));
        let spell = force_new_card_in_hand(&mut s, 0, "New Way Forward");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, spell);
        resolve_top(&mut s);
        let source = now(&s, source);
        select_card(&mut s, source);
        s.pass_priority();
        s.pass_priority();
        let labels = offer_labels(&s);
        let wanted = labels
            .iter()
            .position(|label| label.contains("Neriv") == double_first)
            .unwrap_or_else(|| panic!("no ordering offer: {labels:?}"));
        s.step_action(wanted);
        settle(&mut s);
        // New Way Forward deals what was prevented to the Firebrand's
        // controller; Firebrand itself deals nothing.
        let dealt = if double_first { 2 } else { 1 };
        assert_eq!(s.life(0), 20 - dealt, "double_first={double_first}");
    }
}

/// Herd Heirloom checks power only as the ability resolves.
#[test]
fn herd_heirloom_grant_outlives_the_power_that_allowed_it() {
    let mut s = funded(&["Herd Heirloom", "Shivan Dragon"]);
    let heirloom = field(&mut s, 0, "Herd Heirloom");
    let dragon = field(&mut s, 0, "Shivan Dragon");
    activate(&mut s, heirloom, 1);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(dragon)));
    }
    settle(&mut s);
    set_counters(&mut s, dragon, CounterKind::MinusOneMinusOne, 3);
    assert_eq!(observed(&s, dragon).power, 2);
    assert!(keywords(&s, dragon).has(Keyword::Trample));
}

/// CR 608.2b: with its only target gone, Inevitable Defeat does not resolve.
#[test]
fn inevitable_defeat_changes_no_life_when_its_target_is_gone() {
    let mut s = funded(&["Inevitable Defeat", "Gray Ogre"]);
    let ogre = field(&mut s, 1, "Gray Ogre");
    cast_new(&mut s, "Inevitable Defeat");
    assert!(s.choose_target(Target::Permanent(ogre)));
    move_card_of(&mut s, ogre, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!((s.life(0), s.life(1)), (20, 20));
}

/// Jeskai Revelation returns a spell that can't be countered, and a returned
/// copy ceases to exist (CR 704.5e).
#[test]
fn jeskai_revelation_removes_uncounterable_spells_and_copies_from_the_stack() {
    for copy in [false, true] {
        let mut s = funded(&[
            "Jeskai Revelation",
            "Inevitable Defeat",
            "Flamehold Grappler",
            "Gray Ogre",
        ]);
        let ogre = field(&mut s, 1, "Gray Ogre");
        if copy {
            cast_new(&mut s, "Flamehold Grappler");
            settle(&mut s);
        }
        let defeat = cast_new(&mut s, "Inevitable Defeat");
        assert!(s.choose_target(Target::Permanent(ogre)));
        if copy {
            // The copy trigger resolves; keep the original's target.
            resolve_top(&mut s);
            while s.action_space().kind != ActionSpaceKind::Priority {
                s.step_action(0);
            }
            assert_eq!(s.game().state.stack_objects.len(), 2);
        }
        let top = Target::StackSpell(top_spell(&s).object);
        let hand_before = hand(&s, 0).len();
        cast_new(&mut s, "Jeskai Revelation");
        assert!(s.choose_target(top));
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        resolve_top(&mut s);
        let returned = usize::from(!copy);
        assert_eq!(hand(&s, 0).len(), hand_before + 2 + returned, "copy={copy}");
        assert_eq!(hand(&s, 0).contains(&now(&s, defeat)), !copy);
        assert_eq!(s.game().state.stack_objects.len(), usize::from(copy));
    }
}

/// Kotis rulings: a free cast fixes X at zero and takes no other alternative
/// cost, while additional costs may still be paid.
#[test]
fn kotis_free_casts_fix_x_at_zero_and_allow_kicker() {
    for name in ["Mutagen Man, Living Ooze", "Burst Lightning"] {
        let mut s = funded(&["Kotis, the Fangkeeper", name, "Forest"]);
        let kotis = field(&mut s, 0, "Kotis, the Fangkeeper");
        let pinned = pin_library_top(&mut s, 1, &[name, "Forest"]);
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, kotis);
        for _ in 0..10 {
            if s.action_space().kind != ActionSpaceKind::Priority {
                break;
            }
            s.pass_priority();
        }
        s.set_player_mana_pool(0, "RRRRRRRR");
        let card = now(&s, pinned[0]);
        select_card(&mut s, card);
        if name == "Burst Lightning" {
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
            assert!(s.choose_target(Target::Player(PlayerId(1))));
            settle(&mut s);
            // 4 kicked damage plus Kotis's combat damage.
            assert_eq!(s.life(1), 20 - 2 - 4);
        } else {
            settle(&mut s);
            assert_eq!(on_field(&s, 0, name), 1);
            assert_eq!(s.game().state.players[0].mana_pool.total(), 8);
        }
    }
}

#[test]
fn lotuslight_dancers_may_find_none() {
    let mut s = funded(&["Lotuslight Dancers", "Opt"]);
    cast_new(&mut s, "Lotuslight Dancers");
    let library_before = library(&s, 0).len();
    resolve_top(&mut s);
    resolve_top(&mut s);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(on_field(&s, 0, "Lotuslight Dancers"), 1);
    assert_eq!(library(&s, 0).len(), library_before);
}

#[test]
fn magmatic_hellkite_offers_no_search_when_its_target_is_gone() {
    let mut s = funded(&["Magmatic Hellkite", "Mutavault"]);
    let vault = field(&mut s, 1, "Mutavault");
    cast_new(&mut s, "Magmatic Hellkite");
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(vault)));
    let before = library(&s, 1).len();
    move_card_of(&mut s, vault, ZoneType::Graveyard);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(s.game().state.suspended_decision.is_none());
    assert_eq!(library(&s, 1).len(), before);
}

/// Mardu Siegebreaker rulings: a Siegebreaker that has left exiles nothing.
#[test]
fn mardu_siegebreaker_that_left_exiles_nothing() {
    let mut s = funded(&["Mardu Siegebreaker", "Gray Ogre"]);
    let ogre = field(&mut s, 0, "Gray Ogre");
    cast_new(&mut s, "Mardu Siegebreaker");
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(ogre)));
    let breaker = s.battlefield_permanents_named(0, "Mardu Siegebreaker")[0];
    move_card_of(&mut s, breaker, ZoneType::Graveyard);
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_some());
}

/// Cast Siegebreaker exiling `exiled`, then attack with it and let the copy
/// trigger resolve.
fn siegebreaker_attack_copying(s: &mut Scenario, exiled: PermanentId) -> PermanentId {
    cast_new(s, "Mardu Siegebreaker");
    settle_at(s, Target::Permanent(exiled));
    let breaker = s.battlefield_permanents_named(0, "Mardu Siegebreaker")[0];
    pass_until(s, ActionSpaceKind::DeclareAttacker);
    attack_with(s, breaker);
    for _ in 0..4 {
        if s.action_space().kind == ActionSpaceKind::DeclareAttacker {
            s.decline_attack();
        }
    }
    resolve_top(s);
    breaker
}

/// The token copies the printed card (CR 707.2), enters tapped and attacking
/// without having attacked, and its own enters abilities work.
#[test]
fn mardu_siegebreaker_token_copies_only_what_is_printed() {
    let mut s = funded(&["Mardu Siegebreaker", "Gray Ogre"]);
    let ogre = field(&mut s, 0, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 3);
    siegebreaker_attack_copying(&mut s, ogre);
    let [token] = s.battlefield_permanents_named(0, "Gray Ogre")[..] else {
        panic!("no token copy");
    };
    assert_eq!(observed(&s, token).power, 2);
    assert!(observed(&s, token).attacking && tapped(&s, token));

    let mut s = funded(&["Mardu Siegebreaker", "Wall of Omens"]);
    let wall = field(&mut s, 0, "Wall of Omens");
    let before = hand(&s, 0).len();
    siegebreaker_attack_copying(&mut s, wall);
    let drawn_by_step = hand(&s, 0).len();
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), drawn_by_step + 1, "from {before}");
}

#[test]
fn mardu_siegebreaker_token_does_not_trigger_attack_abilities() {
    let mut s = funded(&["Mardu Siegebreaker", "Ambling Stormshell"]);
    let shell = field(&mut s, 0, "Ambling Stormshell");
    siegebreaker_attack_copying(&mut s, shell);
    assert_eq!(on_field(&s, 0, "Ambling Stormshell"), 1);
    let before = hand(&s, 0).len();
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before);
}

/// A land creature's token enters tapped but not attacking (CR 508.4a); an
/// exiled token ceases to exist, so there is nothing to copy or return.
#[test]
fn mardu_siegebreaker_noncreature_cards_stay_back_and_tokens_are_not_copied() {
    let mut s = funded(&["Mardu Siegebreaker", "Mutavault"]);
    let vault = field(&mut s, 0, "Mutavault");
    animate_land(&mut s, vault, 0, "1");
    s.set_player_mana_pool(0, "20WWWWBBBBRRRR");
    siegebreaker_attack_copying(&mut s, vault);
    let [token] = s.battlefield_permanents_named(0, "Mutavault")[..] else {
        panic!("no token copy");
    };
    assert!(tapped(&s, token) && !observed(&s, token).attacking);

    let mut s = funded(&["Mardu Siegebreaker", "Resolute Reinforcements"]);
    enter_and_settle(&mut s, "Resolute Reinforcements");
    let soldier = s.battlefield_permanents_named(0, "Soldier Token")[0];
    let breaker = siegebreaker_attack_copying(&mut s, soldier);
    settle(&mut s);
    assert_eq!(on_field(&s, 0, "Soldier Token"), 0);
    move_card_of(&mut s, breaker, ZoneType::Graveyard);
    stack_triggers(&mut s);
    settle(&mut s);
    assert_eq!(on_field(&s, 0, "Soldier Token"), 0);
}

#[test]
fn stormscale_scion_copies_are_not_counted_by_a_later_storm() {
    let mut s = funded(&["Stormscale Scion", "Raging Goblin"]);
    cast_new(&mut s, "Raging Goblin");
    settle(&mut s);
    cast_new(&mut s, "Stormscale Scion");
    settle(&mut s);
    assert_eq!(on_field(&s, 0, "Stormscale Scion"), 2);
    s.set_player_mana_pool(0, "20RRRRRRRR");
    cast_new(&mut s, "Stormscale Scion");
    settle(&mut s);
    // Two spells were cast before it, so two copies: five Scions, not six.
    assert_eq!(on_field(&s, 0, "Stormscale Scion"), 5);
}

#[test]
fn stormscale_scion_storm_trigger_can_be_countered() {
    let mut s = funded(&["Stormscale Scion", "Raging Goblin", "Gray Ogre"]);
    cast_new(&mut s, "Raging Goblin");
    settle(&mut s);
    cast_new(&mut s, "Stormscale Scion");
    counter_stacked_ability(&mut s);
    settle(&mut s);
    assert_eq!(on_field(&s, 0, "Stormscale Scion"), 1);
}

/// CR 603.4: Tersa's attack trigger needs seven cards in the graveyard both
/// when it would trigger and as it resolves.
#[test]
fn tersa_attack_trigger_checks_the_graveyard_twice() {
    for (cards, shrink) in [(6, false), (7, false), (7, true)] {
        let mut s = funded(&["Tersa Lightshatter", "Opt"]);
        let tersa = field(&mut s, 0, "Tersa Lightshatter");
        let graveyard: Vec<_> = (0..cards)
            .map(|_| {
                let card = plant_in_graveyard(&mut s, 0, "Forest");
                now(&s, card)
            })
            .collect();
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, tersa);
        assert_eq!(s.game().state.stack_objects.len(), usize::from(cards == 7));
        if shrink {
            move_card(&mut s, graveyard[0], ZoneType::Library);
        }
        let before = s.zone_size(0, ZoneType::Exile);
        settle(&mut s);
        let after = s.zone_size(0, ZoneType::Exile);
        assert_eq!(after - before, usize::from(cards == 7 && !shrink));
    }
}

/// Ureni: at most X targets, and the targets and division are fixed as the
/// trigger is put on the stack.
#[test]
fn ureni_targets_and_division_are_fixed_when_the_trigger_is_stacked() {
    let mut s = funded(&["Ureni, the Song Unending", "Craw Wurm"]);
    let wurms = [0, 1, 2].map(|_| field(&mut s, 1, "Craw Wurm"));
    let lands = [0, 1].map(|_| field(&mut s, 0, "Forest"));
    enter_battlefield(&mut s, "Ureni, the Song Unending");
    stack_triggers(&mut s);
    let mut chosen = 0;
    for _ in 0..10 {
        match s.action_space().kind {
            ActionSpaceKind::ChooseTarget if chosen < 2 => {
                assert!(s.choose_target(Target::Permanent(wurms[chosen])));
                chosen += 1;
            }
            ActionSpaceKind::Priority => break,
            _ => {
                // No third target is offered for two lands.
                assert!(!offered_targets(&s).contains(&Target::Permanent(wurms[2])));
                s.step_action(0);
            }
        }
    }
    move_card_of(&mut s, wurms[0], ZoneType::Graveyard);
    move_card_of(&mut s, lands[0], ZoneType::Graveyard);
    set_counters(&mut s, wurms[1], CounterKind::MinusOneMinusOne, 2);
    settle(&mut s);
    // The survivor still takes its own share of one, not two.
    assert_eq!(on_field(&s, 1, "Craw Wurm"), 2);
}

/// CR 603.12: the creature is targeted by a second ability, after the mill,
/// which opponents may respond to.
#[test]
fn yathan_roadwatcher_targets_with_a_second_ability_after_milling() {
    let mut s = funded(&["Yathan Roadwatcher", "Gray Ogre"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    cast_new(&mut s, "Yathan Roadwatcher");
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    let before = library(&s, 0).len();
    resolve_top(&mut s);
    assert_eq!(library(&s, 0).len(), before - 4);
    assert!(s.choose_target(Target::GraveyardCard(now(&s, ogre))));
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert_eq!(on_field(&s, 0, "Gray Ogre"), 0);
}

/// CR 603.4: a noncreature spell cast during combat is too late for Eshki.
#[test]
fn eshki_does_not_trigger_without_both_spells_before_combat() {
    let mut s = funded(&["Eshki Dragonclaw", "Gray Ogre", "Giant Growth"]);
    let eshki = field(&mut s, 0, "Eshki Dragonclaw");
    cast_new(&mut s, "Gray Ogre");
    settle(&mut s);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    s.decline_attack();
    s.set_player_mana_pool(0, "G");
    cast_new(&mut s, "Giant Growth");
    settle_at(&mut s, Target::Permanent(eshki));
    assert_eq!(counters_of(&s, eshki, CounterKind::PlusOnePlusOne), 0);
}

/// Dracogenesis changes only the cost: Dragons keep their normal timing, and
/// one may be cast as soon as Dracogenesis resolves.
#[test]
fn dracogenesis_gives_priority_at_once_and_keeps_dragon_timing() {
    let mut s = five_color_unfunded_setup(&["Dracogenesis", "Shivan Dragon"]);
    s.set_player_mana_pool(0, "6RR");
    let dragon = force_new_card_in_hand(&mut s, 0, "Shivan Dragon");
    cast_new(&mut s, "Dracogenesis");
    resolve_top(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert!(can_cast(&s, dragon));
    s.advance_to_step(StepKind::End);
    s.set_player_mana_pool(0, "6RR");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, dragon));
}

/// Ugin's -11 lets the cards be cast free, still at their normal timing.
#[test]
fn ugin_ultimate_keeps_normal_casting_timing() {
    let mut s = funded(&["Ugin, Eye of the Storms", "Mox Jasper"]);
    let ugin = enter_battlefield(&mut s, "Ugin, Eye of the Storms");
    set_counters(&mut s, ugin, CounterKind::Loyalty, 11);
    s.game_mut().scenario_refresh_priority().unwrap();
    let mox = library_card(&s, 0, "Mox Jasper");
    activate(&mut s, ugin, 2);
    resolve_top(&mut s);
    take(&mut s, &[mox]);
    settle(&mut s);
    let mox = now(&s, mox);
    assert_eq!(zone_of(&s, mox), Some(ZoneType::Exile));
    s.advance_to_step(StepKind::End);
    assert!(!can_cast(&s, mox));
}

/// Taigam rulings: countering the upkeep trigger leaves the counter for the
/// next upkeep, and any removal of the last counter offers the cast.
#[test]
fn taigam_suspend_triggers_can_be_countered_and_see_any_removal() {
    let (mut s, card) = taigam_flurry("Hill Giant");
    settle(&mut s);
    // An activated ability keeps the upkeep priority window open.
    s.force_permanent_on_battlefield(0, "Soul-Guide Lantern");
    for _ in 0..80 {
        if !s.game().state.stack_objects.is_empty() {
            break;
        }
        let pass = s
            .action_space()
            .actions
            .iter()
            .position(|action| matches!(action, Action::PassPriority { .. }));
        s.step_action(pass.unwrap_or(0));
    }
    counter_stacked_ability(&mut s);
    settle(&mut s);
    assert_eq!(time_counters(&s, card), 4);
    advance_suspend(&mut s, card, 3);
    assert_eq!(time_counters(&s, card), 3);
}

/// Countering the last-counter trigger strands the card: no counters, no
/// longer suspended, never offered again.
#[test]
fn taigam_countered_cast_trigger_strands_the_card() {
    let (mut s, card) = taigam_flurry("Hill Giant");
    settle(&mut s);
    // An activated ability keeps the upkeep priority window open.
    s.force_permanent_on_battlefield(0, "Soul-Guide Lantern");
    set_time_counters(&mut s, card, 1);
    for _ in 0..80 {
        if time_counters(&s, card) == 0 && !s.game().state.stack_objects.is_empty() {
            break;
        }
        let pass = s
            .action_space()
            .actions
            .iter()
            .position(|action| matches!(action, Action::PassPriority { .. }));
        s.step_action(pass.unwrap_or(0));
    }
    counter_stacked_ability(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert_eq!(time_counters(&s, card), 0);
}

/// Taigam's copy keeps the original's targets and still resolves when the
/// original has been countered.
#[test]
fn taigam_copy_keeps_targets_and_survives_a_countered_original() {
    for countered in [false, true] {
        let mut s = five_color_setup(&[
            "Taigam, Master Opportunist",
            "Llanowar Elves",
            "Lightning Bolt",
            "Counterspell",
        ]);
        s.force_permanent_on_battlefield(0, "Taigam, Master Opportunist");
        cast_new(&mut s, "Llanowar Elves");
        settle(&mut s);
        let bolt = cast_new(&mut s, "Lightning Bolt");
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        if countered {
            let original = Target::StackSpell(now(&s, bolt));
            cast_new(&mut s, "Counterspell");
            assert!(s.choose_target(original));
            // Flurry triggers again for no later spell: only Bolt was second.
            resolve_top(&mut s);
        }
        settle(&mut s);
        let dealt = 3;
        assert_eq!(s.life(1), 20 - dealt, "countered={countered}");
    }
}

/// Any removal of the last time counter triggers the cast, not only upkeep's.
#[test]
fn taigam_external_removal_of_the_last_time_counter_offers_the_cast() {
    use managym::state::ability::{ObjectSelector, TargetSpec};
    let (mut s, card) = taigam_flurry("Hill Giant");
    settle(&mut s);
    set_time_counters(&mut s, card, 1);
    let source = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    clear_summoning_sickness(&mut s, source);
    let object = card_of(&s, source);
    let mut spec = TargetSpec::default();
    spec.objects.zones = managym::state::zone::ZoneSet::single(ZoneType::Exile);
    s.game_mut().state[object]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            effects: vec![Effect::remove_counter(
                ObjectSelector::target(spec),
                CounterKind::Time,
            )],
            ..Default::default()
        });
    s.game_mut().scenario_refresh_priority().unwrap();
    let index = s.game().state[object].activated_abilities.len() - 1;
    activate(&mut s, source, index);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::ExiledCard(now(&s, card))));
    }
    for _ in 0..6 {
        if offer_labels(&s).iter().any(|label| label.contains("Cast")) {
            break;
        }
        s.pass_priority();
    }
    let spell = now(&s, card);
    select_card(&mut s, spell);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
}

/// CR 122.6, 101.2: a Dragon that can't have counters put on it takes none,
/// so Call the Spirit Dragons' five counters fall on four Dragons and nobody
/// wins.
#[test]
fn call_the_spirit_dragons_skips_a_dragon_that_cant_have_counters() {
    let mut s = five_color_unfunded_setup(&[
        "Call the Spirit Dragons",
        "Armament Dragon",
        "Savage Ventmaw",
        "Dirgur Island Dragon",
        "Twinflame Tyrant",
        "Scavenger Regent",
        "Blossombind",
    ]);
    s.force_permanent_on_battlefield(0, "Call the Spirit Dragons");
    let [armament, ventmaw, island, tyrant, regent] = [
        "Armament Dragon",
        "Savage Ventmaw",
        "Dirgur Island Dragon",
        "Twinflame Tyrant",
        "Scavenger Regent",
    ]
    .map(|name| s.force_permanent_on_battlefield(0, name));
    let bind = force_new_card_in_hand(&mut s, 0, "Blossombind");
    s.set_player_mana_pool(0, "1U");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bind);
    assert!(s.choose_target(Target::Permanent(ventmaw)));
    settle(&mut s);
    call_the_spirit_dragons_upkeep(&mut s, &[armament, island, regent, tyrant, ventmaw]);
    assert_eq!(counters(&s, ventmaw), 0);
    let total: i32 = [armament, island, tyrant, regent]
        .map(|id| counters(&s, id))
        .iter()
        .sum();
    assert_eq!(total, 4);
    assert!(!s.game().is_game_over());
}
