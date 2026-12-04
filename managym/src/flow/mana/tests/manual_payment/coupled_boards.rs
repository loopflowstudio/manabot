//! Constructed boards where one payment step changes the next step's rules.

use super::{counter_replacement_mana_setup, only_card_in_main, payment_game, step_action};
use crate::state::{ability::PaymentCost, payment::How};
use crate::{
    agent::action::Action,
    flow::{
        decision::{Decision, EffectFrame},
        game::Game,
        payment::{CostComponent, CostPermissionContext, Help, PaymentProgress, TapPayment},
    },
    state::{
        ability::{Actor, Condition, Effect, EffectValue, PlayerSelector, TurnCount},
        card::{
            ActivatedAbilityDefinition, ActivationRestrictions, AdditionalCost, CardType,
            DamageRecipient, DamageSource, DamageTransform, Keyword, Keywords, ManaAbility,
            ReplacementEffect, StaticAbility, StaticKeywordGrant, StaticScope,
        },
        effect::{EffectDuration, Modification},
        game_object::{ObjectId, PermanentId, PlayerId},
        mana::{Color, Mana, ManaCost},
        payment::Toward,
        permanent::CounterKind,
        player::ManaFloats,
        predicate::CardPredicate,
        zone::ZoneType,
    },
};

const PAYER: PlayerId = PlayerId(0);

fn put(game: &mut Game, name: &str) -> PermanentId {
    game.scenario_force_battlefield(PAYER, name, true).unwrap()
}

fn put_forest_in_graveyard(game: &mut Game) -> ObjectId {
    let forest = game
        .state
        .zones
        .zone_objects(ZoneType::Library, PAYER)
        .iter()
        .copied()
        .find(|&card| game.state[card].name == "Forest")
        .unwrap();
    game.move_object(forest, ZoneType::Graveyard)
}

fn activate(permanent: PermanentId, ability_index: usize) -> Action {
    Action::ActivateAbility {
        player: PAYER,
        permanent,
        ability_index,
    }
}

fn tap(permanent: PermanentId) -> Action {
    Action::TapForMana {
        player: PAYER,
        permanent,
    }
}

fn offer(game: &Game, action: &Action) -> bool {
    game.action_space().unwrap().actions.contains(action)
}

fn pay_during_resolution(game: &mut Game, mana: &str, life: u32) {
    game.mana_floats[PAYER.0] = ManaFloats::All;
    let mut owed = vec![CostComponent::mana(ManaCost::parse(mana))];
    if life != 0 {
        owed.push(CostComponent::Life(life));
    }
    let mut payment = PaymentProgress::new(PAYER, owed, Vec::new(), Vec::new());
    payment.committed = true;
    game.continue_resolution(
        EffectFrame::new(PAYER, Vec::new()),
        Some(Decision::Payment(payment)),
    );
    game.tick().unwrap();
}

fn choose_mana(game: &mut Game, output: &str) {
    let Decision::ManaChoice { choices, .. } =
        &game.state.suspended_decision.as_ref().unwrap().decision
    else {
        panic!("expected a mana choice");
    };
    let output = Mana::parse(output);
    let mode = choices.iter().position(|choice| *choice == output).unwrap();
    step_action(
        game,
        Action::ChooseMode {
            player: PAYER,
            mode,
        },
    )
    .unwrap();
}

fn finish_payment(game: &mut Game) {
    if game.state.suspended_decision.is_some() || game.pending_choice.is_some() {
        step_action(game, Action::PayCost { player: PAYER }).unwrap();
    }
    assert!(game.state.suspended_decision.is_none());
    assert!(game.pending_choice.is_none());
}

fn cast_offer(game: &Game, spell: ObjectId) -> Option<usize> {
    game.action_space()
        .unwrap()
        .actions
        .iter()
        .position(|action| matches!(action, Action::CastSpell { object, .. } if *object == spell))
}

#[test]
fn coupled_payer_replacement_requires_the_completing_order() {
    let output = Effect::If {
        condition: Condition::ControlsAtLeast {
            count: 1,
            distinct_names: false,
            predicate: CardPredicate {
                min_power: Some(6),
                ..CardPredicate::creature()
            },
        },
        then: vec![Effect::add_mana(Mana::parse("GG"))],
        otherwise: vec![Effect::add_mana(Mana::parse("G"))],
    };
    for skip_trivial in [false, true] {
        let (mut env, ogre) = counter_replacement_mana_setup(output.clone());
        let game = env.fixture_game_mut();
        let source = game.permanent_object(ogre).unwrap();
        // Retain a priority choice after payment so the spell stays on the
        // stack for inspection with trivial-decision skipping enabled.
        game.state[source]
            .activated_abilities
            .push(ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Sacrificed)],
                effects: vec![Effect::gain_life(1)],
                ..Default::default()
            });
        let spell = only_card_in_main(game, PAYER, "Gray Ogre");
        game.state[spell].mana_cost = Some(ManaCost::parse("GG"));
        game.scenario_refresh_priority().unwrap();
        game.step(cast_offer(game, spell).unwrap()).unwrap();
        game.skip_trivial = skip_trivial;
        step_action(game, activate(ogre, 0)).unwrap();

        if !skip_trivial {
            let Decision::OrderReplacement { candidates, .. } =
                &game.state.suspended_decision.as_ref().unwrap().decision
            else {
                panic!("expected counter replacement order");
            };
            let caradora = candidates
                .iter()
                .position(|candidate| {
                    matches!(
                        candidate.effect,
                        ReplacementEffect::ModifyCounters { additional: 1, .. }
                    )
                })
                .unwrap();
            assert_eq!(candidates.len(), 2);
            assert_eq!(
                game.action_space().unwrap().actions,
                [Action::ChooseMode {
                    player: PAYER,
                    mode: caradora
                }]
            );
            let pending = game.state.deterministic_hash();
            let err = game
                .execute_decision_action(&Action::ChooseMode {
                    player: PAYER,
                    mode: 1 - caradora,
                })
                .unwrap_err();
            assert!(err.0.contains("cannot complete the payment"));
            assert_eq!(game.state.deterministic_hash(), pending);
            step_action(
                game,
                Action::ChooseMode {
                    player: PAYER,
                    mode: caradora,
                },
            )
            .unwrap();
            choose_mana(game, "GG");
            finish_payment(game);
        }
        assert_eq!(
            game.state.permanents[ogre]
                .as_ref()
                .unwrap()
                .counter_count(CounterKind::PlusOnePlusOne),
            4
        );
        assert_eq!(game.state.stack_objects.len(), 1);
    }
}

#[test]
fn coupled_opponent_replacement_requires_every_order_to_complete() {
    let mut game = payment_game(352, [("Forest", 37), ("Gray Ogre", 3)]);
    game.keep_opening_hands();
    game.mana_floats[PAYER.0] = ManaFloats::All;
    let damage = put(&mut game, "Gray Ogre");
    let reader = put(&mut game, "Gray Ogre");
    let damage_object = game.permanent_object(damage).unwrap();
    game.state[damage_object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: vec![
            Effect::add_mana(Mana::parse("R")),
            Effect::DealDamageToPlayer {
                by: None,
                player: PlayerSelector::EachOpponent,
                amount: EffectValue::Fixed(1),
            },
        ],
        ..Default::default()
    }];
    game.state[damage_object].replacement_effects = [
        DamageTransform::Double,
        DamageTransform::add(EffectValue::Fixed(1)),
    ]
    .into_iter()
    .map(|transform| ReplacementEffect::ModifyDamage {
        source: DamageSource::this(),
        recipient: DamageRecipient::any(Actor::Opponent),
        combat: Some(false),
        transform,
    })
    .collect();
    let reader_object = game.permanent_object(reader).unwrap();
    let green_for_damage = |amount| Effect::If {
        condition: Condition::this_turn_at_least(
            PlayerSelector::EachOpponent,
            TurnCount::LifeLost,
            amount,
        ),
        then: vec![Effect::add_mana(Mana::parse("GG"))],
        otherwise: vec![Effect::add_mana(Mana::parse("G"))],
    };
    game.state[reader_object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: vec![green_for_damage(4)],
        ..Default::default()
    }];

    let spell = only_card_in_main(&mut game, PAYER, "Gray Ogre");
    game.state[spell].mana_cost = Some(ManaCost::parse("RGG"));
    game.scenario_refresh_priority().unwrap();
    assert!(cast_offer(&game, spell).is_none());

    // Once either damage total suffices, the cast can begin. The opponent
    // retains both choices even though the payer is still paying.
    game.state[reader_object].activated_abilities[0].effects[0] = green_for_damage(3);
    game.scenario_refresh_priority().unwrap();
    game.step(cast_offer(&game, spell).unwrap()).unwrap();
    step_action(&mut game, activate(damage, 0)).unwrap();
    let opponent = PlayerId(1);
    assert_eq!(
        game.action_space().unwrap().actions,
        [
            Action::ChooseMode {
                player: opponent,
                mode: 0
            },
            Action::ChooseMode {
                player: opponent,
                mode: 1
            },
        ]
    );
    step_action(
        &mut game,
        Action::ChooseMode {
            player: opponent,
            mode: 0,
        },
    )
    .unwrap();
    choose_mana(&mut game, "R");
    step_action(&mut game, activate(reader, 0)).unwrap();
    choose_mana(&mut game, "GG");
    finish_payment(&mut game);
    assert_eq!(game.state.stack_objects.len(), 1);
}

#[test]
fn coupled_delve_counts_only_sacrifices_that_reach_the_graveyard() {
    for exile in [false, true] {
        let mut game = payment_game(353, [("Forest", 38), ("Gray Ogre", 2)]);
        game.keep_opening_hands();
        let source = put(&mut game, "Gray Ogre");
        let object = game.permanent_object(source).unwrap();
        game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
            costs: vec![
                PaymentCost::source(How::Tapped),
                PaymentCost::source(How::Sacrificed),
            ],
            effects: vec![Effect::add_mana(Mana::parse("G"))],
            ..Default::default()
        }];
        if exile {
            game.apply_continuous(
                None,
                PAYER,
                [game.affected_permanent(source).unwrap()],
                Modification::ExileIfWouldDie,
                EffectDuration::Indefinite,
            );
        }
        let spell = only_card_in_main(&mut game, PAYER, "Gray Ogre");
        game.state[spell].mana_cost = Some(ManaCost::parse("1G"));
        game.state[spell]
            .additional_costs
            .push(AdditionalCost::Delve);
        game.scenario_refresh_priority().unwrap();
        let cast = cast_offer(&game, spell);
        if exile {
            assert!(cast.is_none());
            continue;
        }
        game.step(cast.unwrap()).unwrap();
        step_action(&mut game, activate(source, 0)).unwrap();
        choose_mana(&mut game, "G");
        let sacrificed = game.state.zones.zone_objects(ZoneType::Graveyard, PAYER)[0];
        step_action(
            &mut game,
            Action::SelectCard {
                player: PAYER,
                object: sacrificed,
            },
        )
        .unwrap();
        finish_payment(&mut game);
        assert_eq!(game.state.stack_objects.len(), 1);
    }
}

#[test]
fn coupled_mana_uses_haste_before_removing_its_counter() {
    let mut game = payment_game(354, [("Forest", 39), ("Gray Ogre", 1)]);
    game.keep_opening_hands();
    let source = game
        .scenario_force_battlefield(PAYER, "Gray Ogre", false)
        .unwrap();
    let object = game.permanent_object(source).unwrap();
    let kind = CounterKind::PlusOnePlusOne;
    game.state.change_counters(source, kind, 1);
    game.state[object]
        .statics
        .push(StaticAbility::KeywordGrant(StaticKeywordGrant {
            scope: StaticScope::This,
            condition: Some(Condition::SourceCountersAtLeast { kind, count: 1 }),
            keywords: Keywords::of(&[Keyword::Haste]),
        }));
    game.state[object].activated_abilities = vec![
        ActivatedAbilityDefinition {
            costs: vec![PaymentCost::source(How::Tapped)],
            effects: vec![Effect::add_mana(Mana::parse("G"))],
            ..Default::default()
        },
        ActivatedAbilityDefinition {
            costs: vec![PaymentCost::remove_counters(kind, 1)],
            effects: vec![Effect::add_mana(Mana::parse("R"))],
            ..Default::default()
        },
    ];
    pay_during_resolution(&mut game, "GR", 0);

    assert!(offer(&game, &activate(source, 0)));
    assert!(!offer(&game, &activate(source, 1)));
    step_action(&mut game, activate(source, 0)).unwrap();
    choose_mana(&mut game, "G");
    step_action(&mut game, activate(source, 1)).unwrap();
    choose_mana(&mut game, "R");
    finish_payment(&mut game);
}

#[test]
fn coupled_counted_tap_reads_counters_removed_by_mana() {
    let mut game = payment_game(355, [("Forest", 38), ("Gray Ogre", 2)]);
    game.keep_opening_hands();
    let counted = put(&mut game, "Gray Ogre");
    let payer = put(&mut game, "Gray Ogre");
    let counted_object = game.permanent_object(counted).unwrap();
    let payer_object = game.permanent_object(payer).unwrap();
    let kind = CounterKind::PlusOnePlusOne;
    game.state.change_counters(payer, kind, 1);
    game.state[counted_object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::tap(
            CardPredicate {
                with_counter: true,
                ..CardPredicate::creature()
            },
            1,
        )],
        effects: vec![Effect::add_mana(Mana::parse("G"))],
        ..Default::default()
    }];
    game.state[payer_object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::remove_counters(kind, 1)],
        effects: vec![Effect::add_mana(Mana::parse("R"))],
        ..Default::default()
    }];
    pay_during_resolution(&mut game, "GR", 0);

    assert!(offer(&game, &activate(counted, 0)));
    assert!(!offer(&game, &activate(payer, 0)));
    step_action(&mut game, activate(counted, 0)).unwrap();
    step_action(
        &mut game,
        Action::SelectCard {
            player: PAYER,
            object: payer_object,
        },
    )
    .unwrap();
    choose_mana(&mut game, "G");
    step_action(&mut game, activate(payer, 0)).unwrap();
    choose_mana(&mut game, "R");
    finish_payment(&mut game);
}

#[test]
fn coupled_fee_discount_reads_counters_removed_by_another_activation() {
    for (tap_source, life_cost) in [(true, 0), (false, 0), (false, 1)] {
        check_counter_discount(tap_source, life_cost);
    }
}

fn check_counter_discount(tap_source: bool, life_cost: u32) {
    let mut game = payment_game(
        356,
        [
            ("Forest", 37),
            ("Gray Ogre", 1),
            ("Mountain", 1),
            ("White Lotus Tile", 1),
        ],
    );
    game.keep_opening_hands();
    let discount = put(&mut game, "White Lotus Tile");
    let source = put(&mut game, "Gray Ogre");
    let mountain = put(&mut game, "Mountain");
    let discount_object = game.permanent_object(discount).unwrap();
    let source_object = game.permanent_object(source).unwrap();
    let kind = CounterKind::PlusOnePlusOne;
    game.state.change_counters(source, kind, 1);
    game.state[discount_object].activated_abilities.clear();
    game.state[discount_object]
        .statics
        .push(StaticAbility::ActivatedAbilitiesCostLess {
            predicate: CardPredicate {
                with_counter: true,
                ..CardPredicate::creature()
            },
            generic: 1,
        });
    game.state[source_object].activated_abilities = vec![
        ActivatedAbilityDefinition {
            mana_cost: ManaCost::parse("1R"),
            restrictions: ActivationRestrictions {
                once_only: !tap_source,
                ..Default::default()
            },
            costs: [
                tap_source.then_some(PaymentCost::source(How::Tapped)),
                (life_cost > 0).then_some(PaymentCost::Life(life_cost)),
            ]
            .into_iter()
            .flatten()
            .collect(),
            effects: vec![Effect::add_mana(Mana::parse("GG"))],
            ..Default::default()
        },
        ActivatedAbilityDefinition {
            costs: vec![PaymentCost::remove_counters(kind, 1)],
            effects: vec![Effect::add_mana(Mana::parse("B"))],
            ..Default::default()
        },
    ];
    pay_during_resolution(&mut game, "GGB", 0);
    assert!(offer(&game, &activate(source, 0)));
    assert!(!offer(&game, &activate(source, 1)));

    step_action(&mut game, activate(source, 0)).unwrap();
    step_action(&mut game, Action::PayCost { player: PAYER }).unwrap();
    assert!(game.state.permanents[mountain].as_ref().unwrap().tapped);
    choose_mana(&mut game, "GG");
    step_action(&mut game, activate(source, 1)).unwrap();
    choose_mana(&mut game, "B");
    finish_payment(&mut game);
    assert_eq!(game.state.players[PAYER.0].life, 20 - life_cost as i32);
}

#[test]
fn per_permanent_fee_discount_uses_each_asking_source() {
    let mut game = payment_game(361, [("Forest", 38), ("Gray Ogre", 2)]);
    game.keep_opening_hands();
    let forest = put(&mut game, "Forest");
    let ogre = put(&mut game, "Gray Ogre");
    put(&mut game, "Gray Ogre");
    for id in [forest, ogre] {
        let object = game.live_permanent(id).object;
        game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
            mana_cost: ManaCost::parse("3"),
            cost_reduction_per: Some(CardPredicate::excluding(CardPredicate::namesake())),
            effects: vec![Effect::add_mana(Mana::parse("G"))],
            ..Default::default()
        }];
    }
    // Two permanents have a different name from the Forest, one from the Ogre.
    let prices = [forest, ogre].map(|id| {
        game.characteristics(id).activated_abilities[0]
            .mana_cost
            .mana_value
    });
    assert_eq!(prices, [1, 2]);
}

#[test]
fn coupled_per_permanent_fee_discount_reads_tapped_lands() {
    let mut game = payment_game(361, [("Forest", 38), ("Gray Ogre", 2)]);
    game.keep_opening_hands();
    let forest = put(&mut game, "Forest");
    let source = put(&mut game, "Gray Ogre");
    let object = game.permanent_object(source).unwrap();
    game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("2"),
        restrictions: ActivationRestrictions {
            once_only: true,
            ..Default::default()
        },
        cost_reduction_per: Some(CardPredicate {
            named: Some("Forest".into()),
            tapped: true,
            ..Default::default()
        }),
        effects: vec![Effect::add_mana(Mana::parse("GG"))],
        ..Default::default()
    }];
    let spell = only_card_in_main(&mut game, PAYER, "Gray Ogre");
    game.state[spell].mana_cost = Some(ManaCost::parse("GG"));
    game.scenario_refresh_priority().unwrap();
    game.step(cast_offer(&game, spell).unwrap()).unwrap();

    assert!(!offer(&game, &activate(source, 0)));
    step_action(&mut game, tap(forest)).unwrap();
    step_action(&mut game, activate(source, 0)).unwrap();
    choose_mana(&mut game, "GG");
    finish_payment(&mut game);
    assert_eq!(game.state.stack_objects.len(), 1);
}

#[test]
fn independent_druid_tap_reserves_its_other_mana_ability() {
    let mut game = payment_game(
        546,
        [("Paradise Druid", 2), ("Gray Ogre", 1), ("Forest", 37)],
    );
    game.keep_opening_hands();
    let first = put(&mut game, "Paradise Druid");
    let second = put(&mut game, "Paradise Druid");
    let object = game.live_permanent(first).object;
    game.state[object]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            costs: vec![PaymentCost::source(How::Tapped)],
            effects: vec![Effect::add_mana(Mana::parse("U"))],
            ..Default::default()
        });
    let spell = only_card_in_main(&mut game, PAYER, "Gray Ogre");
    game.state[spell].mana_cost = Some(ManaCost::parse("BB"));
    game.scenario_refresh_priority().unwrap();
    game.step(cast_offer(&game, spell).unwrap()).unwrap();

    assert!(!offer(&game, &activate(first, 1)));
    for druid in [first, second] {
        step_action(&mut game, activate(druid, 0)).unwrap();
        choose_mana(&mut game, "B");
    }
    finish_payment(&mut game);
    assert_eq!(game.state.stack_objects.len(), 1);
}

#[test]
fn wolfrider_witness_keeps_the_first_output_until_the_last_sacrifice_needs_red() {
    use crate::flow::mana::{PaymentStep, SourcePolicy};

    let mut game = payment_game(
        545,
        [("Kessig Wolfrider", 1), ("Gray Ogre", 2), ("Forest", 37)],
    );
    game.keep_opening_hands();
    let rider = put(&mut game, "Kessig Wolfrider");
    let sources = std::array::from_fn(|_| put(&mut game, "Gray Ogre"));
    for source in sources {
        let object = game.permanent_object(source).unwrap();
        game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
            costs: vec![PaymentCost::source(How::Sacrificed)],
            effects: vec![Effect::any_color_mana()],
            ..Default::default()
        }];
    }
    put_forest_in_graveyard(&mut game);
    game.scenario_refresh_priority().unwrap();
    assert!(
        !offer(&game, &activate(rider, 0)),
        "both sacrifices can supply the missing cards, but only two mana"
    );
    game.state.mana_pool_mut(PAYER).add(&Mana::parse("B"), None);
    game.scenario_refresh_priority().unwrap();
    step_action(&mut game, activate(rider, 0)).unwrap();

    let model = game.payment_model(PAYER, None);
    let obligations = game.payment_obligations_for(PAYER, &model);
    let [first, last] = sources;
    assert_eq!(
        model.plan(game.pooled_mana(PAYER), obligations, SourcePolicy::All),
        Some(vec![
            PaymentStep::Activate(first, 0),
            PaymentStep::Spend,
            PaymentStep::Output(0),
            PaymentStep::Activate(last, 0),
            PaymentStep::Spend,
            PaymentStep::Output(3),
            PaymentStep::Spend,
        ])
    );
}

#[test]
fn graveyard_shortfall_offers_only_sources_whose_sacrifice_can_finish_payment() {
    let mut game = payment_game(
        545,
        [("Kessig Wolfrider", 1), ("Gray Ogre", 3), ("Forest", 36)],
    );
    game.keep_opening_hands();
    let rider = put(&mut game, "Kessig Wolfrider");
    let [redirected, first, second] = std::array::from_fn(|_| put(&mut game, "Gray Ogre"));
    for permanent in [redirected, first, second] {
        let object = game.permanent_object(permanent).unwrap();
        game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
            mana_cost: ManaCost::parse("U"),
            costs: vec![PaymentCost::source(How::Sacrificed)],
            effects: vec![Effect::add_mana(Mana::parse("R"))],
            ..Default::default()
        }];
    }
    game.apply_continuous(
        None,
        PAYER,
        [game.affected_permanent(redirected).unwrap()],
        Modification::ExileIfWouldDie,
        EffectDuration::Indefinite,
    );
    put_forest_in_graveyard(&mut game);
    put_forest_in_graveyard(&mut game);
    // Only one Ogre can spend the blue mana. Its card must reach the graveyard.
    game.state
        .mana_pool_mut(PAYER)
        .add(&Mana::parse("UBB"), None);
    game.scenario_refresh_priority().unwrap();
    step_action(&mut game, activate(rider, 0)).unwrap();
    assert_eq!(
        game.mana_ability_actions(PAYER, true),
        [activate(first, 0), activate(second, 0)]
    );
    let space = game.action_space().unwrap();
    let index = game
        .resolve_action_index(space, &activate(first, 0))
        .unwrap();
    assert_eq!(
        game.resolve_action_index(space, &activate(second, 0)),
        Some(index)
    );
    assert_eq!(
        game.resolve_action_index(space, &activate(redirected, 0)),
        None
    );
}

#[test]
fn coupled_activation_offers_distinguish_a_hexproof_mana_source() {
    for needs_hexproof in [false, true] {
        let mut game = payment_game(
            545,
            [("Paradise Druid", 1), ("Gray Ogre", 3), ("Forest", 36)],
        );
        game.keep_opening_hands();
        let druid = put(&mut game, "Paradise Druid");
        let other = put(&mut game, "Gray Ogre");
        let reader = put(&mut game, "Gray Ogre");
        let other_object = game.live_permanent(other).object;
        let druid_object = game.live_permanent(druid).object;
        game.state[other_object].activated_abilities =
            game.state[druid_object].activated_abilities.clone();
        let object = game.live_permanent(reader).object;
        game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
            costs: vec![PaymentCost::source(How::Tapped)],
            restrictions: ActivationRestrictions {
                condition: needs_hexproof.then_some(Condition::ControlsAtLeast {
                    count: 1,
                    distinct_names: false,
                    predicate: CardPredicate {
                        keyword: Some(Keyword::Hexproof),
                        ..Default::default()
                    },
                }),
                ..Default::default()
            },
            effects: vec![Effect::add_mana(Mana::parse("CC"))],
            ..Default::default()
        }];
        let spell = only_card_in_main(&mut game, PAYER, "Gray Ogre");
        game.state[spell].mana_cost = Some(ManaCost::parse("2BB"));
        game.scenario_refresh_priority().unwrap();
        game.step(cast_offer(&game, spell).unwrap()).unwrap();

        // Both any-color sources can go first unless tapping the Druid
        // switches off the two mana needed from the third creature.
        assert_eq!(offer(&game, &activate(druid, 0)), !needs_hexproof);
        step_action(&mut game, activate(other, 0)).unwrap();
        choose_mana(&mut game, "B");
        step_action(&mut game, activate(reader, 0)).unwrap();
        choose_mana(&mut game, "CC");
        step_action(&mut game, activate(druid, 0)).unwrap();
        choose_mana(&mut game, "B");
        finish_payment(&mut game);
        assert_eq!(game.state.stack_objects.len(), 1);
    }
}

#[test]
fn coupled_counted_tap_checks_the_post_tap_board() {
    let mut game = payment_game(
        362,
        [
            ("Forest", 37),
            ("Island", 1),
            ("Gray Ogre", 1),
            ("Mountain", 1),
        ],
    );
    game.keep_opening_hands();
    let forest = put(&mut game, "Forest");
    let source = put(&mut game, "Gray Ogre");
    put(&mut game, "Mountain");
    let forest_object = game.permanent_object(forest).unwrap();
    let source_object = game.permanent_object(source).unwrap();
    let named = |name: &str| CardPredicate {
        named: Some(name.into()),
        ..Default::default()
    };
    game.state[forest_object].statics = vec![StaticAbility::continuous(
        StaticScope::All(named("Mountain")),
        Some(Condition::SourceTapped),
        vec![Modification::LoseAllAbilities],
    )];
    game.state[source_object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::tap(
            CardPredicate {
                any_of: vec![named("Forest"), named("Island")],
                ..Default::default()
            },
            1,
        )],
        mana_cost: ManaCost::parse("R"),
        effects: vec![Effect::gain_life(1)],
        ..Default::default()
    }];
    only_card_in_main(&mut game, PAYER, "Forest");
    game.scenario_refresh_priority().unwrap();
    assert!(!offer(&game, &activate(source, 0)));

    let island = put(&mut game, "Island");
    let island_object = game.permanent_object(island).unwrap();
    game.scenario_refresh_priority().unwrap();
    step_action(&mut game, activate(source, 0)).unwrap();
    assert!(offer(
        &game,
        &Action::SelectCard {
            player: PAYER,
            object: island_object
        }
    ));
    assert!(!offer(
        &game,
        &Action::SelectCard {
            player: PAYER,
            object: forest_object
        }
    ));
    step_action(
        &mut game,
        Action::SelectCard {
            player: PAYER,
            object: island_object,
        },
    )
    .unwrap();
    finish_payment(&mut game);
    assert_eq!(game.state.stack_objects.len(), 1);
}

#[test]
fn coupled_resolution_payment_keeps_choice_taps_beside_pay() {
    let mut game = payment_game(363, [("Forest", 38), ("Mountain", 1), ("Gray Ogre", 1)]);
    game.keep_opening_hands();
    put(&mut game, "Forest");
    let choice = put(&mut game, "Mountain");
    let choice_object = game.permanent_object(choice).unwrap();
    game.state[choice_object].mana_abilities.clear();
    game.state[choice_object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: vec![Effect::Modal {
            modes: ["G", "R"]
                .map(|mana| vec![Effect::add_mana(Mana::parse(mana))])
                .into(),
        }],
        ..Default::default()
    }];
    // A source with no native writes needs no coupled payment or reservations.
    assert!(game.payment_model(PAYER, Some(choice)).coupled.is_none());
    let mutator = put(&mut game, "Gray Ogre");
    let mutator_object = game.permanent_object(mutator).unwrap();
    game.state[mutator_object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![
            PaymentCost::source(How::Tapped),
            PaymentCost::AddCounters {
                kind: CounterKind::PlusOnePlusOne,
                count: 1,
            },
        ],
        effects: vec![Effect::add_mana(Mana::parse("R"))],
        ..Default::default()
    }];
    pay_during_resolution(&mut game, "G", 0);
    game.mana_floats[PAYER.0] = ManaFloats::Off;
    assert!(offer(&game, &Action::PayCost { player: PAYER }));
    step_action(&mut game, activate(choice, 0)).unwrap();
    choose_mana(&mut game, "G");
    finish_payment(&mut game);
    assert!(game.state.permanents[choice].as_ref().unwrap().tapped);
}

#[test]
fn coupled_upfront_fee_can_need_another_source_even_when_the_pool_covers_it() {
    let mut game = payment_game(365, [("Forest", 39), ("Gray Ogre", 1)]);
    game.keep_opening_hands();
    let forest = put(&mut game, "Forest");
    let source = put(&mut game, "Gray Ogre");
    let object = game.permanent_object(source).unwrap();
    game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("1"),
        costs: vec![
            PaymentCost::source(How::Tapped),
            PaymentCost::AddCounters {
                kind: CounterKind::PlusOnePlusOne,
                count: 1,
            },
        ],
        effects: vec![Effect::add_mana(Mana::parse("BB"))],
        ..Default::default()
    }];
    game.state.mana_pool_mut(PAYER).add(&Mana::parse("R"), None);
    pay_during_resolution(&mut game, "RBB", 0);

    // The floating red could pay the generic fee, but only the Forest
    // can pay it and leave the red for the enclosing payment.
    step_action(&mut game, activate(source, 0)).unwrap();
    step_action(&mut game, Action::PayCost { player: PAYER }).unwrap();
    assert!(game.live_permanent(forest).tapped);
    assert_eq!(game.pooled_mana(PAYER), Mana::parse("R"));
    choose_mana(&mut game, "BB");
    finish_payment(&mut game);
}

#[test]
fn coupled_upfront_spending_checks_life_and_source_presence() {
    let mut game = payment_game(364, [("Forest", 39), ("Gray Ogre", 1)]);
    game.keep_opening_hands();
    let source = put(&mut game, "Gray Ogre");
    let object = game.permanent_object(source).unwrap();
    game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![
            PaymentCost::source(How::Tapped),
            PaymentCost::Life(2),
            PaymentCost::AddCounters {
                kind: CounterKind::PlusOnePlusOne,
                count: 1,
            },
        ],
        mana_cost: ManaCost::parse("1"),
        effects: vec![Effect::add_mana(Mana::parse("B"))],
        ..Default::default()
    }];
    game.scenario_set_life(PAYER, 2);
    game.state
        .mana_pool_mut(PAYER)
        .add(&Mana::parse("RG"), None);
    game.activate_mana_ability(PAYER, source, 0).unwrap();
    game.tick().unwrap();
    let Decision::ManaSpend { cost, .. } =
        &game.state.suspended_decision.as_ref().unwrap().decision
    else {
        panic!("expected a mana spending decision");
    };
    let cost = cost.clone();
    assert_eq!(game.mana_spend_choices(PAYER, &cost).len(), 2);

    let mut missing = game.clone();
    missing.move_object(object, ZoneType::Graveyard);
    assert!(missing.mana_spend_choices(PAYER, &cost).is_empty());

    let mut short = game.clone();
    short.scenario_set_life(PAYER, 1);
    assert!(short.mana_spend_choices(PAYER, &cost).is_empty());

    step_action(
        &mut game,
        Action::ChooseMode {
            player: PAYER,
            mode: 0,
        },
    )
    .unwrap();
    choose_mana(&mut game, "B");
    assert_eq!(game.state.players[PAYER.0].life, 0);
}

#[test]
fn coupled_delve_waits_for_graveyard_reading_mana() {
    for needs_exile in [false, true] {
        let mut game = payment_game(365, [("Forest", 37), ("Mountain", 1), ("Gray Ogre", 2)]);
        game.keep_opening_hands();
        game.mana_floats[PAYER.0] = ManaFloats::All;
        let forest = put(&mut game, "Forest");
        let mountain = (!needs_exile).then(|| put(&mut game, "Mountain"));
        let source = put(&mut game, "Gray Ogre");
        let object = game.permanent_object(source).unwrap();
        game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
            costs: vec![PaymentCost::source(How::Tapped)],
            effects: vec![Effect::If {
                condition: Condition::GraveyardAtLeast {
                    count: 1,
                    predicate: CardPredicate::default(),
                },
                then: vec![Effect::add_mana(Mana::parse("GG"))],
                otherwise: vec![Effect::add_mana(Mana::parse("G"))],
            }],
            ..Default::default()
        }];
        let spell = only_card_in_main(&mut game, PAYER, "Gray Ogre");
        let graveyard = put_forest_in_graveyard(&mut game);
        game.state[spell].mana_cost = Some(ManaCost::parse("1GGG"));
        game.state[spell]
            .additional_costs
            .push(AdditionalCost::Delve);
        game.scenario_refresh_priority().unwrap();
        game.step(cast_offer(&game, spell).unwrap()).unwrap();
        let exile = Action::SelectCard {
            player: PAYER,
            object: graveyard,
        };
        assert!(!offer(&game, &exile));
        let before = game.state.deterministic_hash();
        assert!(game.pay_with_object(PAYER, graveyard).is_err());
        assert_eq!(game.state.deterministic_hash(), before);

        step_action(&mut game, activate(source, 0)).unwrap();
        choose_mana(&mut game, "GG");
        assert!(offer(&game, &exile));
        step_action(&mut game, tap(forest)).unwrap();
        if let Some(mountain) = mountain {
            step_action(&mut game, tap(mountain)).unwrap();
        } else {
            step_action(&mut game, exile).unwrap();
        }
        finish_payment(&mut game);
        assert_eq!(game.state.stack_objects.len(), 1);
        assert_eq!(
            game.state.zones.size(ZoneType::Exile, PAYER),
            usize::from(needs_exile)
        );
    }
}

fn can_waterbend(game: &Game, generic: u8, pool: &str) -> bool {
    let permissions = CostPermissionContext::from_help(Help {
        waterbend: generic,
        ..Default::default()
    });
    game.payable_with_help(
        PAYER,
        &Mana::parse(pool),
        &ManaCost::default().with_generic(generic),
        permissions,
    )
}

fn grant_double_green_tap<V>() -> Modification<V> {
    Modification::GrantActivated(Box::new(ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: vec![Effect::add_mana(Mana::parse("GG"))],
        ..Default::default()
    }))
}

#[test]
fn coupled_waterbend_shortfall_counts_a_dual_use_source_once() {
    let mut game = payment_game(
        368,
        [
            ("Forest", 38),
            ("Gran-Gran", 1),
            ("Ozai, the Phoenix King", 1),
        ],
    );
    game.keep_opening_hands();
    let forest = put(&mut game, "Forest");
    let gran = put(&mut game, "Gran-Gran");
    let ozai = put(&mut game, "Ozai, the Phoenix King");
    let object = game.permanent_object(ozai).unwrap();
    game.state[object].mana_abilities.push(ManaAbility {
        mana: Mana::parse("GG"),
    });
    let affected = game.affected_permanent(gran).unwrap();
    game.record_continuous(
        Some(object),
        Some(object),
        PAYER,
        [affected],
        Modification::DoesntUntap,
        EffectDuration::WhileYouControlSource,
    );
    let states = game.payment_cache.borrow().coupled.states;
    assert!(!can_waterbend(&game, 5, ""));
    assert_eq!(game.payment_cache.borrow().coupled.states, states);
    assert!(can_waterbend(&game, 5, "G"));
    assert!(game.payment_cache.borrow().coupled.states > states);

    // The untap restriction may coexist with a record that opens new supply.
    game.apply_continuous(
        None,
        PAYER,
        [game.affected_permanent(forest).unwrap()],
        grant_double_green_tap(),
        EffectDuration::Indefinite,
    );
    assert!(can_waterbend(&game, 5, ""));
}

#[test]
fn coupled_waterbend_can_enable_an_initially_absent_mana_grant() {
    let mut game = payment_game(369, [("Forest", 39), ("Gray Ogre", 1)]);
    game.keep_opening_hands();
    put(&mut game, "Forest");
    let ogre = put(&mut game, "Gray Ogre");
    let object = game.permanent_object(ogre).unwrap();
    game.state[object].statics.push(StaticAbility::continuous(
        StaticScope::This,
        Some(Condition::UnspentManaAtLeast { count: 1 }),
        vec![grant_double_green_tap()],
    ));
    assert!(game.characteristics(ogre).activated_abilities.is_empty());
    assert!(can_waterbend(&game, 3, ""));
}

/// A convoke, improvise or waterbend tap pays the cost (CR 601.2h), after
/// the mana abilities (CR 601.2g): a mana ability can't read the helper's
/// tap, so the colored pip it would pay stays unpaid.
#[test]
fn help_tap_cannot_enable_the_mana_for_a_colored_pip() {
    for (help, helper_name, printed) in [
        (AdditionalCost::Improvise, "White Lotus Tile", "1G"),
        (
            AdditionalCost::Pay(PaymentCost::waterbend(1)),
            "White Lotus Tile",
            "G",
        ),
        (AdditionalCost::Convoke, "Gray Ogre", "1G"),
    ] {
        let mut game = payment_game(
            366,
            [
                ("Forest", 36),
                ("Mountain", 1),
                ("Gray Ogre", 2),
                ("White Lotus Tile", 1),
            ],
        );
        game.keep_opening_hands();
        game.mana_floats[PAYER.0] = ManaFloats::All;
        let helper = put(&mut game, helper_name);
        let source = put(&mut game, "Mountain");
        let helper_object = game.permanent_object(helper).unwrap();
        game.state[helper_object].activated_abilities.clear();
        let source_object = game.permanent_object(source).unwrap();
        game.state[source_object].mana_abilities.clear();
        game.state[source_object].activated_abilities = vec![ActivatedAbilityDefinition {
            costs: vec![PaymentCost::source(How::Tapped)],
            effects: vec![Effect::If {
                condition: Condition::ControlsAtLeast {
                    count: 1,
                    distinct_names: false,
                    predicate: CardPredicate {
                        named: Some(helper_name.into()),
                        tapped: true,
                        ..Default::default()
                    },
                },
                then: vec![Effect::add_mana(Mana::parse("G"))],
                otherwise: vec![Effect::add_mana(Mana::parse("C"))],
            }],
            ..Default::default()
        }];
        let spell = only_card_in_main(&mut game, PAYER, "Gray Ogre");
        game.state[spell].mana_cost = Some(ManaCost::parse(printed));
        game.state[spell].additional_costs = vec![help];
        game.scenario_refresh_priority().unwrap();
        assert!(
            cast_offer(&game, spell).is_none(),
            "{helper_name} {printed}"
        );
    }
}

/// A creature tapped for convoke (CR 601.2h) can't then be sacrificed for
/// mana: mana abilities come first (CR 601.2g). Sacrificed first, it pays
/// {R} and delve {1}, one short of {2}{R}{R}.
#[test]
fn convoke_cannot_precede_a_mana_sacrifice() {
    let mut game = payment_game(367, [("Forest", 37), ("Mountain", 1), ("Gray Ogre", 2)]);
    game.keep_opening_hands();
    game.mana_floats[PAYER.0] = ManaFloats::All;
    let creature = put(&mut game, "Gray Ogre");
    put(&mut game, "Mountain");
    let object = game.permanent_object(creature).unwrap();
    game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Sacrificed)],
        effects: vec![Effect::add_mana(Mana::parse("R"))],
        ..Default::default()
    }];
    let spell = only_card_in_main(&mut game, PAYER, "Gray Ogre");
    game.state[spell].additional_costs = vec![AdditionalCost::Convoke, AdditionalCost::Delve];
    game.state[spell].mana_cost = Some(ManaCost::parse("1RR"));
    game.scenario_refresh_priority().unwrap();
    // {1}{R}{R}: sacrifice for {R}, Mountain {R}, delve the creature {1}.
    assert!(cast_offer(&game, spell).is_some());
    game.state[spell].mana_cost = Some(ManaCost::parse("2RR"));
    game.scenario_refresh_priority().unwrap();
    assert!(cast_offer(&game, spell).is_none());
}

/// After a convoke tap pays part of the cost (CR 601.2h), a mana ability
/// that sacrifices its source is no longer offered (CR 601.2g); a plain
/// land tap commutes with the tap already made and still is.
#[test]
fn convoke_tap_ends_the_mana_abilities_but_keeps_land_taps() {
    let mut game = payment_game(370, [("Forest", 37), ("Mountain", 2), ("Gray Ogre", 2)]);
    game.keep_opening_hands();
    game.mana_floats[PAYER.0] = ManaFloats::All;
    let creature = put(&mut game, "Gray Ogre");
    let treasure = put(&mut game, "Mountain");
    let mountain = put(&mut game, "Mountain");
    let object = game.permanent_object(treasure).unwrap();
    game.state[object].mana_abilities.clear();
    game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![
            PaymentCost::source(How::Tapped),
            PaymentCost::source(How::Sacrificed),
        ],
        effects: vec![Effect::add_mana(Mana::parse("R"))],
        ..Default::default()
    }];
    let spell = only_card_in_main(&mut game, PAYER, "Gray Ogre");
    game.state[spell].mana_cost = Some(ManaCost::parse("1R"));
    game.state[spell].additional_costs = vec![AdditionalCost::Convoke];
    game.scenario_refresh_priority().unwrap();
    game.step(cast_offer(&game, spell).unwrap()).unwrap();

    assert!(offer(&game, &activate(treasure, 0)));
    step_action(
        &mut game,
        Action::WaterbendTap {
            player: PAYER,
            permanent: creature,
        },
    )
    .unwrap();
    step_action(
        &mut game,
        Action::ChooseMode {
            player: PAYER,
            mode: TapPayment {
                toward: Toward::Convoke,
                color: Color::Generic,
            }
            .mode(),
        },
    )
    .unwrap();
    assert!(!offer(&game, &activate(treasure, 0)));
    assert!(offer(&game, &tap(mountain)));
    step_action(&mut game, tap(mountain)).unwrap();
    finish_payment(&mut game);
    assert_eq!(game.state.stack_objects.len(), 1);
    assert!(game.state.permanents[treasure].is_some());
}

#[test]
fn delve_witness_can_tap_a_sacrifice_but_skips_an_owed_tap() {
    use crate::flow::mana::{PaymentStep, SourcePolicy, SourceReservation};

    let mut game = payment_game(371, [("Forest", 38), ("Gray Ogre", 2)]);
    game.keep_opening_hands();
    let first = put(&mut game, "Forest");
    let second = put(&mut game, "Forest");
    let grantor = put(&mut game, "Gray Ogre");
    let object = game.permanent_object(grantor).unwrap();
    game.state[object].statics.push(StaticAbility::SpellsHave {
        predicate: CardPredicate::default(),
        cost: AdditionalCost::Delve,
    });
    let spell = only_card_in_main(&mut game, PAYER, "Gray Ogre");
    let help = Help {
        delve: Some(spell),
        ..Default::default()
    };
    let priced = ManaCost::parse("1G");
    let cost = help.cost_after_arrivals(&priced, 1);
    let obligations = game.cost_obligations(
        PAYER,
        &cost,
        CostPermissionContext::from_help(help),
        0,
        true,
    );
    for (reservation, payer) in [
        (SourceReservation::owed(first, false, true), first),
        (SourceReservation::tap(first), second),
    ] {
        let mut model = game.payment_model_with_help(PAYER, None, help, None);
        model.reserve(reservation);
        let coupled = model.coupled.as_ref().unwrap();
        let pool = game.pooled_mana(PAYER);
        let witness = coupled.fixed_delve_witness(&model, &pool, &obligations, SourcePolicy::All);
        assert_eq!(
            witness,
            Some(vec![PaymentStep::Fixed(payer), PaymentStep::Spend])
        );
        assert_eq!(
            witness,
            coupled.plan(pool, obligations.clone(), SourcePolicy::All, None)
        );
    }
}

#[test]
fn delve_search_tries_the_next_card_when_it_changes_a_convoke_color() {
    let mut game = payment_game(371, [("Forest", 37), ("Gray Ogre", 3)]);
    game.keep_opening_hands();
    let helper = put(&mut game, "Gray Ogre");
    let object = game.permanent_object(helper).unwrap();
    game.state[object].statics = vec![StaticAbility::continuous(
        StaticScope::This,
        Some(Condition::GraveyardAtLeast {
            count: 1,
            predicate: CardPredicate::creature(),
        }),
        vec![Modification::SetColors(Default::default())],
    )];
    let spell = only_card_in_main(&mut game, PAYER, "Gray Ogre");
    let forest = put_forest_in_graveyard(&mut game);
    let ogre = put(&mut game, "Gray Ogre");
    let ogre = game.move_object(game.permanent_object(ogre).unwrap(), ZoneType::Graveyard);
    assert_eq!(game.graveyard_payers(PAYER, spell), [forest, ogre]);
    game.state[spell].mana_cost = Some(ManaCost::parse("1R"));
    game.state[spell].additional_costs = vec![AdditionalCost::Delve, AdditionalCost::Convoke];
    game.scenario_refresh_priority().unwrap();

    // Exiling the first card pays {1} but leaves no red creature to convoke.
    game.step(cast_offer(&game, spell).expect("exiling the Ogre makes the helper red"))
        .unwrap();
    let exile = |object| Action::SelectCard {
        player: PAYER,
        object,
    };
    assert!(!offer(&game, &exile(forest)));
    step_action(&mut game, exile(ogre)).unwrap();
    step_action(
        &mut game,
        Action::WaterbendTap {
            player: PAYER,
            permanent: helper,
        },
    )
    .unwrap();
    finish_payment(&mut game);
    assert_eq!(game.graveyard_payers(PAYER, spell), [forest]);
    assert_eq!(game.state.stack_objects.len(), 1);
}

#[test]
fn coupled_improvise_must_tap_before_delve_removes_the_artifact_type() {
    let mut game = payment_game(368, [("Forest", 37), ("Mountain", 1), ("Gray Ogre", 2)]);
    game.keep_opening_hands();
    game.mana_floats[PAYER.0] = ManaFloats::All;
    let helper = put(&mut game, "Mountain");
    let object = game.permanent_object(helper).unwrap();
    game.state[object].mana_abilities.clear();
    game.state[object].statics = vec![StaticAbility::continuous(
        StaticScope::This,
        Some(Condition::GraveyardAtLeast {
            count: 1,
            predicate: CardPredicate::creature(),
        }),
        vec![Modification::AddTypes(vec![CardType::Artifact])],
    )];
    let spell = only_card_in_main(&mut game, PAYER, "Gray Ogre");
    let creature = put(&mut game, "Gray Ogre");
    let creature = game.permanent_object(creature).unwrap();
    let graveyard = game.move_object(creature, ZoneType::Graveyard);
    let forest = put_forest_in_graveyard(&mut game);
    game.state[spell].mana_cost = Some(ManaCost::parse("3GG"));
    game.state[spell].additional_costs = vec![AdditionalCost::Delve, AdditionalCost::Improvise];
    game.state
        .mana_pool_mut(PAYER)
        .add(&Mana::parse("GG"), None);
    game.scenario_refresh_priority().unwrap();
    game.step(cast_offer(&game, spell).unwrap()).unwrap();

    let improvise = Action::WaterbendTap {
        player: PAYER,
        permanent: helper,
    };
    let exile = Action::SelectCard {
        player: PAYER,
        object: graveyard,
    };
    // Both cards pay one pip, but only the creature keeps the helper an artifact.
    let exile_forest = Action::SelectCard {
        player: PAYER,
        object: forest,
    };
    assert!(offer(&game, &improvise));
    assert!(offer(&game, &exile_forest));
    assert!(!offer(&game, &exile));
    step_action(&mut game, exile_forest).unwrap();
    assert_eq!(
        game.action_space().unwrap().actions,
        vec![improvise.clone()]
    );
    step_action(&mut game, improvise).unwrap();
    assert_eq!(game.action_space().unwrap().actions, vec![exile.clone()]);
    step_action(&mut game, exile).unwrap();
    finish_payment(&mut game);
    assert_eq!(game.state.stack_objects.len(), 1);
    assert_eq!(game.state.zones.size(ZoneType::Exile, PAYER), 2);
}

#[test]
fn coupled_damage_prevention_is_needed_before_sacrifice() {
    let mut game = payment_game(
        357,
        [("Forest", 38), ("Gray Ogre", 1), ("Tarnished Citadel", 1)],
    );
    game.keep_opening_hands();
    game.scenario_set_life(PAYER, 3);
    let protection = put(&mut game, "Gray Ogre");
    let citadel = put(&mut game, "Tarnished Citadel");
    let object = game.permanent_object(protection).unwrap();
    game.state[object].replacement_effects = vec![ReplacementEffect::ModifyDamage {
        source: DamageSource::any(Actor::AnyPlayer),
        recipient: DamageRecipient::any(Actor::You),
        combat: Some(false),
        transform: DamageTransform::PreventAll,
    }];
    game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![
            PaymentCost::source(How::Tapped),
            PaymentCost::source(How::Sacrificed),
        ],
        effects: vec![Effect::add_mana(Mana::parse("G"))],
        ..Default::default()
    }];
    pay_during_resolution(&mut game, "GR", 2);

    assert!(offer(&game, &activate(citadel, 0)));
    assert!(!offer(&game, &activate(protection, 0)));
    step_action(&mut game, activate(citadel, 0)).unwrap();
    choose_mana(&mut game, "R");
    step_action(&mut game, activate(protection, 0)).unwrap();
    choose_mana(&mut game, "G");
    finish_payment(&mut game);
    assert_eq!(game.state.players[PAYER.0].life, 1);
}

#[test]
fn coupled_audience_needs_the_counter_until_its_tap() {
    let mut game = payment_game(
        358,
        [("Forest", 38), ("Gray Ogre", 1), ("Raucous Audience", 1)],
    );
    game.keep_opening_hands();
    let ogre = put(&mut game, "Gray Ogre");
    let audience = put(&mut game, "Raucous Audience");
    let kind = CounterKind::PlusOnePlusOne;
    game.state.change_counters(ogre, kind, 2);
    let object = game.permanent_object(ogre).unwrap();
    game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::remove_counters(kind, 1)],
        effects: vec![Effect::add_mana(Mana::parse("R"))],
        ..Default::default()
    }];
    pay_during_resolution(&mut game, "GGR", 0);
    assert!(offer(&game, &activate(audience, 0)));
    assert!(!offer(&game, &activate(ogre, 0)));
    step_action(&mut game, activate(audience, 0)).unwrap();
    choose_mana(&mut game, "GG");
    step_action(&mut game, activate(ogre, 0)).unwrap();
    choose_mana(&mut game, "R");
    finish_payment(&mut game);
}

#[test]
fn coupled_sacrifice_history_counts_a_treasure_token() {
    let mut game = payment_game(359, [("Forest", 39), ("Gray Ogre", 1)]);
    game.keep_opening_hands();
    let ogre = put(&mut game, "Gray Ogre");
    let object = game.permanent_object(ogre).unwrap();
    game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: vec![Effect::If {
            condition: Condition::this_turn_at_least(
                PlayerSelector::You,
                TurnCount::PermanentsSacrificed,
                1,
            ),
            then: vec![Effect::add_mana(Mana::parse("GG"))],
            otherwise: vec![Effect::add_mana(Mana::parse("G"))],
        }],
        ..Default::default()
    }];
    game.run_frame(EffectFrame::new(
        PAYER,
        vec![Effect::create_tokens("token.treasure", 1)],
    ));
    let treasure = game
        .iter_battlefield_permanents(PAYER)
        .find(|id| *id != ogre)
        .unwrap();
    pay_during_resolution(&mut game, "GGR", 0);

    assert!(!offer(&game, &activate(ogre, 0)));
    step_action(&mut game, activate(treasure, 0)).unwrap();
    choose_mana(&mut game, "R");
    step_action(&mut game, activate(ogre, 0)).unwrap();
    choose_mana(&mut game, "GG");
    finish_payment(&mut game);
}

#[test]
fn coupled_tile_and_kyoshi_count_creatures_before_sacrifice() {
    for name in ["White Lotus Tile", "The Legend of Kyoshi"] {
        let mut game = payment_game(360, [("Forest", 37), ("Gray Ogre", 2), (name, 1)]);
        game.keep_opening_hands();
        let reader = put(&mut game, name);
        let sacrifice = put(&mut game, "Gray Ogre");
        let object = game.permanent_object(sacrifice).unwrap();
        game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
            costs: vec![
                PaymentCost::source(How::Tapped),
                PaymentCost::source(How::Sacrificed),
            ],
            effects: vec![Effect::add_mana(Mana::parse("R"))],
            ..Default::default()
        }];
        // A second Ogre supplies the Tile's shared type. Kyoshi needs a
        // stronger creature for sacrificing the Ogre to change her output.
        let (mana, cost) = if name == "White Lotus Tile" {
            put(&mut game, "Gray Ogre");
            ("GG", "GGR")
        } else {
            game.transform_permanent(reader, crate::flow::zones::TransformCause::Instruction);
            game.state
                .change_counters(sacrifice, CounterKind::PlusOnePlusOne, 4);
            ("GGGGGG", "GGGGGGR")
        };
        pay_during_resolution(&mut game, cost, 0);

        assert!(offer(&game, &activate(reader, 0)));
        assert!(!offer(&game, &activate(sacrifice, 0)));
        step_action(&mut game, activate(reader, 0)).unwrap();
        choose_mana(&mut game, mana);
        step_action(&mut game, activate(sacrifice, 0)).unwrap();
        choose_mana(&mut game, "R");
        finish_payment(&mut game);
    }
}
