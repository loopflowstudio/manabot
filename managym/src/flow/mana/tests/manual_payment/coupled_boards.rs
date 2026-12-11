//! Constructed boards where one payment step changes the next step's rules.

use super::{counter_replacement_mana_setup, only_card_in_main, payment_game, step_action};
use crate::state::ability::DamageKind;
use crate::state::card::{ManaPaymentAssist, ManaPaymentAssists};
use crate::state::cost_modification::{CostModification, CostSubject};
use crate::{
    agent::action::Action,
    flow::{
        decision::{Decision, EffectFrame},
        game::Game,
        payment::{
            CostComponent, CostPermissionContext, CostPip, Help, PaymentProgress, TapPayment,
        },
    },
    state::{
        ability::{
            Actor, Aggregate, Condition, Effect, EffectValue, ObjectProperty, ObjectSelector,
            PaymentCost, PlayerSelector, TurnCount,
        },
        card::{
            ActivatedAbilityDefinition, ActivationRestrictions, AdditionalCost, CardType,
            DamageRecipient, DamageSource, DamageTransform, Keyword, Keywords, ManaAbility,
            ReplacementEffect, Restriction, StaticAbility, StaticKeywordGrant, StaticScope,
        },
        effect::{EffectDuration, Modification},
        game_object::{ObjectId, PermanentId, PlayerId},
        mana::{Color, Mana, ManaCost},
        payment::{How, Toward},
        permanent::CounterKind,
        player::{ManaFloats, ManaPayment},
        predicate::CardPredicate,
        stack_object::StackObject,
        zone::ZoneType,
    },
};

const PAYER: PlayerId = PlayerId(0);

fn put(game: &mut Game, name: &str) -> PermanentId {
    game.scenario_force_battlefield(PAYER, name, true).unwrap()
}

fn put_in_graveyard(game: &mut Game, name: &str) -> ObjectId {
    let card = game
        .state
        .zones
        .zone_objects(ZoneType::Library, PAYER)
        .iter()
        .copied()
        .find(|&card| game.state[card].name == name)
        .unwrap();
    game.move_object(card, ZoneType::Graveyard)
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
fn nyxbloom_still_multiplies_after_the_last_mana_trigger_leaves() {
    let mut game = payment_game(
        361,
        [
            ("Nyxbloom Ancient", 1),
            ("Kinnan, Bonder Prodigy", 1),
            ("Sol Ring", 1),
            ("Forest", 37),
        ],
    );
    game.keep_opening_hands();
    put(&mut game, "Nyxbloom Ancient");
    put(&mut game, "Sol Ring");
    let kinnan = put(&mut game, "Kinnan, Bonder Prodigy");
    let source = game.live_permanent(kinnan).object;
    let seven = ManaCost::parse("{7}");
    assert_eq!(game.producible_mana(PAYER), Mana::parse("CCCCCCC"));
    assert!(game.can_pay_mana_cost(PAYER, &seven));

    game.move_object(source, ZoneType::Graveyard);
    assert!(game.with_layer_board(|board| board.mana_trigger_sources[PAYER.0].is_empty()));
    assert_eq!(game.producible_mana(PAYER), Mana::parse("CCCCCC"));
    assert!(!game.can_pay_mana_cost(PAYER, &seven));
    assert!(game.can_pay_mana_cost(PAYER, &ManaCost::parse("{6}")));
}

#[test]
fn announced_counted_taps_cannot_spend_the_same_tap_as_mana() {
    let mut game = payment_game(363, [("Forest", 37), ("Mountain", 1), ("Gray Ogre", 2)]);
    game.keep_opening_hands();
    let source = put(&mut game, "Forest");
    let red = put(&mut game, "Mountain");
    let first = put(&mut game, "Gray Ogre");
    let source_object = game.permanent_object(source).unwrap();
    game.state[source_object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::tap(
            CardPredicate {
                any_of: ["Mountain", "Gray Ogre"]
                    .into_iter()
                    .map(|name| CardPredicate {
                        named: Some(name.into()),
                        ..Default::default()
                    })
                    .collect(),
                ..Default::default()
            },
            2,
        )],
        mana_cost: ManaCost::parse("R"),
        effects: vec![Effect::gain_life(1)],
        ..Default::default()
    }];
    game.mana_floats[PAYER.0] = ManaFloats::All;
    only_card_in_main(&mut game, PAYER, "Forest");
    game.scenario_refresh_priority().unwrap();
    assert!(!offer(&game, &activate(source, 0)));

    let second = put(&mut game, "Gray Ogre");
    game.state
        .change_counters(second, CounterKind::PlusOnePlusOne, 1);
    game.scenario_refresh_priority().unwrap();
    step_action(&mut game, activate(source, 0)).unwrap();
    let select = |permanent| Action::SelectCard {
        player: PAYER,
        object: game.permanent_object(permanent).unwrap(),
    };
    let [red_as_cost, first_choice, second_choice] = [red, first, second].map(select);
    assert!(!offer(&game, &red_as_cost));
    assert!(offer(&game, &first_choice));
    assert!(offer(&game, &second_choice));
    step_action(&mut game, first_choice).unwrap();
    assert!(!offer(&game, &red_as_cost));
    step_action(&mut game, second_choice).unwrap();
    assert!(!game.live_permanent(first).tapped);
    assert!(!game.live_permanent(second).tapped);
    step_action(&mut game, tap(red)).unwrap();
    finish_payment(&mut game);
    assert!(game.live_permanent(first).tapped);
    assert!(game.live_permanent(second).tapped);
    assert!(game.live_permanent(red).tapped);
}

#[test]
fn coupled_payer_replacement_requires_the_completing_order() {
    let output = Effect::If {
        condition: Box::new(Condition::at_least(
            ObjectSelector::each_you_control(CardPredicate {
                min_power: Some(6),
                ..CardPredicate::creature()
            })
            .count(),
            1,
        )),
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
                        candidate.effect.declared(),
                        Some(ReplacementEffect::ModifyCounters { additional: 1, .. })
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
            Effect::deal_damage(1, ObjectSelector::Players(PlayerSelector::EachOpponent)),
        ],
        ..Default::default()
    }];
    game.state[damage_object].replacement_effects = [
        DamageTransform::Double,
        DamageTransform::add(EffectValue::Fixed(1)),
    ]
    .into_iter()
    .map(|transform| ReplacementEffect::ModifyDamage {
        source: DamageSource::This,
        recipient: DamageRecipient::player_or_their_permanents(Actor::Opponent),
        kind: DamageKind::Noncombat,
        transform,
    })
    .collect();
    let reader_object = game.permanent_object(reader).unwrap();
    let green_for_damage = |amount| Effect::If {
        condition: Box::new(Condition::at_least(
            EffectValue::this_turn_count(PlayerSelector::EachOpponent, TurnCount::LifeLost),
            amount,
        )),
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
                Modification::replacement(ReplacementEffect::exile_this_instead_of_dying()),
                EffectDuration::Indefinite,
            );
        }
        let spell = only_card_in_main(&mut game, PAYER, "Gray Ogre");
        game.state[spell].mana_cost = Some(ManaCost::parse("1G"));
        game.state[spell].mana_assists = ManaPaymentAssists::new([ManaPaymentAssist::Delve]);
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
            condition: Some(Condition::at_least(
                ObjectSelector::This.property(ObjectProperty::Counters(kind), Aggregate::Sum),
                1,
            )),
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
                with_counter: Some(CounterKind::PlusOnePlusOne),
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
    game.state[discount_object].statics.push(
        CostModification::reduce_with_floor(
            CostSubject::activated(CardPredicate {
                with_counter: Some(CounterKind::PlusOnePlusOne),
                ..CardPredicate::creature()
            }),
            1,
            1,
        )
        .into(),
    );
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
            cost_modifications: vec![CostModification::reduce(
                CostSubject::This,
                ObjectSelector::each_you_control(CardPredicate::excluding(
                    CardPredicate::namesake(),
                ))
                .count(),
            )],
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
        cost_modifications: vec![CostModification::reduce(
            CostSubject::This,
            ObjectSelector::each_you_control(CardPredicate {
                named: Some("Forest".into()),
                tapped: true,
                ..Default::default()
            })
            .count(),
        )],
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

/// Losing hexproof on tap is unread by payment, so the only payment
/// (both Druids for black) is folded as on a board without the grant.
#[test]
fn forced_druid_taps_skip_the_payment_decision() {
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

    assert_eq!(game.state.stack_objects.len(), 1);
    for druid in [first, second] {
        assert!(game.live_permanent(druid).tapped);
    }
}

#[test]
fn wolfrider_feasibility_finds_red_before_searching_another_sacrifice() {
    use crate::flow::mana::PaymentQuery;

    let mut game = payment_game(
        545,
        [("Kessig Wolfrider", 1), ("Gray Ogre", 4), ("Swamp", 35)],
    );
    game.keep_opening_hands();
    let rider = put(&mut game, "Kessig Wolfrider");
    for _ in 0..4 {
        let source = put(&mut game, "Gray Ogre");
        let object = game.live_permanent(source).object;
        game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
            costs: vec![PaymentCost::source(How::Sacrificed)],
            effects: vec![Effect::any_color_mana()],
            ..Default::default()
        }];
    }
    for _ in 0..2 {
        put(&mut game, "Swamp");
        put_in_graveyard(&mut game, "Swamp");
    }
    super::announce_activation(&mut game, PAYER, rider);

    let model = game.payment_model(PAYER, None);
    let obligations = game.payment_obligations_for(PAYER, &model);
    let before = game.payment_cache.borrow().coupled.source_models;
    assert!(model.payable(PaymentQuery::new(&game.pooled_mana(PAYER), &obligations)));
    assert_eq!(
        game.payment_cache.borrow().coupled.source_models - before,
        2,
        "only the initial board and the board after the first sacrifice need source models"
    );
}

#[test]
fn wolfrider_alternate_mana_output_still_spends_the_activation_fee() {
    let mut game = payment_game(
        545,
        [
            ("Kessig Wolfrider", 1),
            ("Gray Ogre", 1),
            ("Mountain", 1),
            ("Swamp", 37),
        ],
    );
    game.keep_opening_hands();
    let rider = put(&mut game, "Kessig Wolfrider");
    let source = put(&mut game, "Gray Ogre");
    let object = game.live_permanent(source).object;
    game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("U"),
        costs: vec![PaymentCost::source(How::Sacrificed)],
        effects: vec![Effect::any_color_mana()],
        ..Default::default()
    }];
    put(&mut game, "Mountain");
    put_in_graveyard(&mut game, "Swamp");
    put_in_graveyard(&mut game, "Swamp");
    game.state.mana_pool_mut(PAYER).add(&Mana::parse("U"), None);
    game.scenario_refresh_priority().unwrap();
    assert!(
        !offer(&game, &activate(rider, 0)),
        "the blue mana funds the sacrifice and cannot also fund Wolfrider"
    );

    game.state.mana_pool_mut(PAYER).add(&Mana::parse("B"), None);
    game.scenario_refresh_priority().unwrap();
    assert!(offer(&game, &activate(rider, 0)));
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
    put_in_graveyard(&mut game, "Forest");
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
        Modification::replacement(ReplacementEffect::exile_this_instead_of_dying()),
        EffectDuration::Indefinite,
    );
    put_in_graveyard(&mut game, "Forest");
    put_in_graveyard(&mut game, "Forest");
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
                condition: needs_hexproof.then_some(
                    Condition::at_least(
                        ObjectSelector::each_you_control(CardPredicate {
                            keyword: Some(Keyword::Hexproof),
                            ..Default::default()
                        })
                        .count(),
                        1,
                    )
                    .into(),
                ),
                ..Default::default()
            },
            effects: vec![Effect::add_mana(Mana::parse("CC"))],
            ..Default::default()
        }];
        let spell = only_card_in_main(&mut game, PAYER, "Gray Ogre");
        game.state[spell].mana_cost = Some(ManaCost::parse("2BB"));
        game.scenario_refresh_priority().unwrap();
        game.step(cast_offer(&game, spell).unwrap()).unwrap();

        if !needs_hexproof {
            // Nothing reads hexproof: the one payment needs no decision.
            assert_eq!(game.state.stack_objects.len(), 1);
            continue;
        }
        // Tapping the Druid first switches off the two mana needed from the
        // third creature.
        assert!(!offer(&game, &activate(druid, 0)));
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
fn coupled_counted_tap_leaves_the_pre_payment_board_for_mana() {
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
    let mountain = put(&mut game, "Mountain");
    game.mana_floats[PAYER.0] = ManaFloats::All;
    let forest_object = game.permanent_object(forest).unwrap();
    let source_object = game.permanent_object(source).unwrap();
    let named = |name: &str| CardPredicate {
        named: Some(name.into()),
        ..Default::default()
    };
    game.state[forest_object].statics = vec![StaticAbility::continuous(
        StaticScope::all(named("Mountain")),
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
    assert!(offer(&game, &activate(source, 0)));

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
    let begin = game.state.events.len();
    step_action(
        &mut game,
        Action::SelectCard {
            player: PAYER,
            object: forest_object,
        },
    )
    .unwrap();
    assert!(!game.live_permanent(forest).tapped);
    assert!(!offer(&game, &tap(forest)));
    assert!(offer(&game, &tap(mountain)));
    assert!(game
        .pending_receipt()
        .unwrap()
        .paid_as(How::Tapped)
        .any(|o| o == forest_object));

    step_action(&mut game, tap(mountain)).unwrap();
    finish_payment(&mut game);
    assert!(game.live_permanent(forest).tapped);
    assert!(!game.live_permanent(island).tapped);
    assert_eq!(game.state.stack_objects.len(), 1);
    let taps: Vec<_> = game
        .state
        .events
        .iter()
        .skip(begin)
        .filter_map(|event| match event {
            crate::flow::event::GameEvent::PermanentTapped {
                permanent,
                for_mana,
                ..
            } => Some((*permanent, *for_mana)),
            _ => None,
        })
        .collect();
    assert_eq!(taps, [(mountain, true), (forest, false)]);
}

#[test]
fn announced_mana_stays_in_pool_until_the_last_ability_produces() {
    for choose_output in [false, true] {
        let mut game = payment_game(
            371,
            [("Forest", 37), ("Kyoshi Village", 1), ("Gray Ogre", 2)],
        );
        game.keep_opening_hands();
        only_card_in_main(&mut game, PAYER, "Gray Ogre");
        let land = put(
            &mut game,
            if choose_output {
                "Kyoshi Village"
            } else {
                "Forest"
            },
        );
        let reader = put(&mut game, "Gray Ogre");
        let reader_object = game.permanent_object(reader).unwrap();
        game.state[reader_object]
            .statics
            .push(StaticAbility::continuous(
                StaticScope::This,
                Some(Condition::UnspentManaAtLeast { count: 1 }),
                vec![Modification::GrantActivated(Box::new(
                    ActivatedAbilityDefinition {
                        costs: vec![PaymentCost::source(How::Tapped)],
                        effects: vec![Effect::add_mana(Mana::parse("RR"))],
                        ..Default::default()
                    },
                ))],
            ));
        game.scenario_refresh_priority().unwrap();
        let cast = game
            .action_space()
            .unwrap()
            .actions
            .iter()
            .find(|action| {
                action.action_type() == crate::agent::action::ActionType::PriorityCastSpell
            })
            .unwrap()
            .clone();
        step_action(&mut game, cast).unwrap();
        assert!(!offer(&game, &activate(reader, 0)));
        if choose_output {
            step_action(&mut game, activate(land, 1)).unwrap();
            choose_mana(&mut game, "G");
        } else {
            step_action(&mut game, tap(land)).unwrap();
        }
        assert_eq!(game.pooled_mana(PAYER), Mana::parse("G"));
        let cost = game.pending_payment(PAYER).unwrap().mana().0;
        assert_eq!(cost.cost, ManaCost::parse("2R").cost);
        assert_eq!(game.pending_receipt().unwrap().total(), 0);
        assert!(offer(&game, &activate(reader, 0)));
        step_action(&mut game, activate(reader, 0)).unwrap();
        choose_mana(&mut game, "RR");
        finish_payment(&mut game);
        assert_eq!(game.pooled_mana(PAYER).total(), 0);
        assert_eq!(game.state.stack_objects.len(), 1);
    }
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
        effects: vec![Effect::ChooseOne {
            options: ["G", "R"]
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
fn coupled_upfront_fee_can_use_another_source_to_save_pooled_green() {
    let mut game = payment_game(364, [("Mountain", 39), ("Gray Ogre", 1)]);
    game.keep_opening_hands();
    let mountain = put(&mut game, "Mountain");
    let source = put(&mut game, "Gray Ogre");
    let object = game.permanent_object(source).unwrap();
    game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("1"),
        costs: vec![
            PaymentCost::source(How::Tapped),
            PaymentCost::AddCounters {
                kind: CounterKind::Charge,
                count: 1,
            },
        ],
        effects: vec![Effect::add_mana(Mana::parse("B"))],
        ..Default::default()
    }];
    game.state.mana_pool_mut(PAYER).add(&Mana::parse("G"), None);
    pay_during_resolution(&mut game, "BG", 0);

    // The pool can pay {1}, but only the Mountain leaves {G} for the caller.
    step_action(&mut game, activate(source, 0)).unwrap();
    step_action(&mut game, Action::PayCost { player: PAYER }).unwrap();
    choose_mana(&mut game, "B");
    finish_payment(&mut game);
    assert!(game.state.permanents[mountain].as_ref().unwrap().tapped);
    assert_eq!(game.pooled_mana(PAYER).total(), 0);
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
    // The spend is nested inside the mana ability, which stays the subject.
    let context = game.decision_context(PAYER).unwrap();
    assert_eq!(context.source.0.unwrap().label, "Gray Ogre");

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
fn delve_with_combat_and_cast_rules_uses_the_pure_solver() {
    let mut game = payment_game(
        365,
        [
            ("Forest", 36),
            ("Teval, Arbiter of Virtue", 1),
            ("Ovika, Enigma Goliath", 1),
            ("Gray Ogre", 2),
        ],
    );
    game.keep_opening_hands();
    put(&mut game, "Teval, Arbiter of Virtue");
    let ovika = put(&mut game, "Ovika, Enigma Goliath");
    let mut spirits = EffectFrame::new(PAYER, vec![Effect::create_tokens("token.spirit", 1)]);
    spirits.completion = crate::flow::decision::FrameCompletion::Continue;
    game.run_frame(spirits);
    for _ in 0..10 {
        put(&mut game, "Forest");
        put_in_graveyard(&mut game, "Forest");
    }
    let spell = only_card_in_main(&mut game, PAYER, "Gray Ogre");
    game.state[spell].mana_cost = Some(ManaCost::parse("4R"));
    game.scenario_refresh_priority().unwrap();
    assert!(cast_offer(&game, spell).is_none());
    assert_eq!(game.payment_cache.borrow().coupled.searches, 0);

    game.state[spell].mana_cost = Some(ManaCost::parse("4G"));
    game.scenario_refresh_priority().unwrap();
    assert!(cast_offer(&game, spell).is_some());
    assert_eq!(game.payment_cache.borrow().coupled.searches, 0);

    let flash = StaticAbility::FlashIf(Condition::at_least(
        ObjectSelector::Zone(ZoneType::Graveyard).count(),
        1,
    ));
    let grant = StaticAbility::continuous(
        StaticScope::This,
        None,
        vec![Modification::GrantStatic(Box::new(flash.clone()))],
    );
    let source = game.permanent_object(ovika).unwrap();
    for ability in [flash.clone(), grant] {
        game.state[source].statics.push(ability);
        game.scenario_refresh_priority().unwrap();
        assert!(game
            .characteristics(ovika)
            .static_abilities
            .contains(&flash));
        assert!(cast_offer(&game, spell).is_some());
        assert_eq!(game.payment_cache.borrow().coupled.searches, 0);
        game.state[source].statics.pop();
    }
}

#[test]
fn exile_arrival_updates_a_static_that_counts_exiled_cards() {
    let mut game = payment_game(365, [("Forest", 39), ("Gray Ogre", 1)]);
    game.keep_opening_hands();
    let source = put(&mut game, "Gray Ogre");
    let object = game.permanent_object(source).unwrap();
    game.state[object]
        .statics
        .push(StaticAbility::KeywordGrant(StaticKeywordGrant {
            scope: StaticScope::This,
            condition: Some(Condition::at_least(
                ObjectSelector::Zone(ZoneType::Exile).count(),
                1,
            )),
            keywords: Keywords::of(&[Keyword::Flying]),
        }));
    let library = game.state.zones.zone_objects(ZoneType::Library, PAYER)[0];
    assert!(!game.characteristics(source).keywords.has(Keyword::Flying));
    let exile = game.move_object(library, ZoneType::Exile);
    assert!(game.characteristics(source).keywords.has(Keyword::Flying));
    game.move_object(exile, ZoneType::Library);
    assert!(!game.characteristics(source).keywords.has(Keyword::Flying));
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
                condition: Box::new(Condition::at_least(
                    ObjectSelector::graveyard(Actor::You, CardPredicate::default()).count(),
                    1,
                )),
                then: vec![Effect::add_mana(Mana::parse("GG"))],
                otherwise: vec![Effect::add_mana(Mana::parse("G"))],
            }],
            ..Default::default()
        }];
        let spell = only_card_in_main(&mut game, PAYER, "Gray Ogre");
        let graveyard = put_in_graveyard(&mut game, "Forest");
        game.state[spell].mana_cost = Some(ManaCost::parse("1GGG"));
        game.state[spell].mana_assists = ManaPaymentAssists::new([ManaPaymentAssist::Delve]);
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

fn delve_board() -> (Game, PermanentId, PermanentId, ObjectId) {
    let mut game = payment_game(
        365,
        [
            ("Forest", 35),
            ("Island", 8),
            ("Swamp", 8),
            ("Teval, Arbiter of Virtue", 1),
            ("Theorix Metamage", 1),
            ("Raucous Audience", 1),
            ("Gray Ogre", 1),
        ],
    );
    game.keep_opening_hands();
    let teval = put(&mut game, "Teval, Arbiter of Virtue");
    let theorix = put(&mut game, "Theorix Metamage");
    let spell = only_card_in_main(&mut game, PAYER, "Gray Ogre");
    for _ in 0..10 {
        put(&mut game, "Forest");
    }
    // Move distinct printings so grouping by the card's name would still
    // take extra branches on this count-only board.
    for name in ["Island", "Swamp"] {
        put_in_graveyard(&mut game, name);
    }
    for _ in 0..13 {
        put_in_graveyard(&mut game, "Forest");
    }
    (game, teval, theorix, spell)
}

fn delve_payable(game: &Game, spell: ObjectId, cost: &ManaCost, improvise: bool) -> bool {
    game.payable_with_help(
        PAYER,
        &Mana::default(),
        cost,
        CostPermissionContext::from_help(Help {
            delve: Some(spell),
            improvise,
            ..Default::default()
        }),
    )
}

#[test]
fn coupled_delve_groups_cards_that_only_count_toward_threshold() {
    let (game, _, _, spell) = delve_board();
    let cost = ManaCost::parse("4R");
    let before = game.payment_cache.borrow().coupled.as_ref().clone();
    assert!(!delve_payable(&game, spell, &cost, false));
    let cache = game.payment_cache.borrow();
    assert_eq!(cache.coupled.searches - before.searches, 1);
    assert_eq!(
        cache.coupled.states - before.states,
        usize::from(cost.generic()) + 1
    );
}

#[test]
fn coupled_delve_keeps_audience_before_the_threshold_drops() {
    let (mut game, teval, theorix, spell) = delve_board();
    game.mana_floats[PAYER.0] = ManaFloats::All;
    let audience = put(&mut game, "Raucous Audience");
    let teval = game.permanent_object(teval).unwrap();
    let theorix = game.permanent_object(theorix).unwrap();
    game.state[teval].power = Some(3);
    game.state[theorix].power = Some(3);
    let StaticAbility::Continuous(threshold) = &mut game.state[theorix].statics[0] else {
        panic!("expected Theorix's threshold static");
    };
    threshold.condition = Some(Condition::at_least(
        ObjectSelector::Zone(ZoneType::Graveyard).count(),
        15,
    ));
    let cost = ManaCost::parse("4R");
    let before = game.payment_cache.borrow().coupled.states;
    assert!(!delve_payable(&game, spell, &cost, false));
    let visited = game.payment_cache.borrow().coupled.states - before;
    assert!(
        visited <= 5 * (usize::from(cost.generic()) + 1),
        "{visited}"
    );

    let cards = game
        .state
        .zones
        .zone_objects(ZoneType::Graveyard, PAYER)
        .to_vec();
    let exile = |object| Action::SelectCard {
        player: PAYER,
        object,
    };
    game.state[spell].mana_cost = Some(ManaCost::parse("1GGGGGGGGGGGG"));
    game.scenario_refresh_priority().unwrap();
    game.step(cast_offer(&game, spell).unwrap()).unwrap();
    assert!(cards.iter().all(|&card| !offer(&game, &exile(card))));

    step_action(&mut game, activate(audience, 0)).unwrap();
    choose_mana(&mut game, "GG");
    let before = game.payment_cache.borrow().coupled.searches;
    let payment = game.pending_payment(PAYER).unwrap();
    assert_eq!(game.delve_payment_objects(PAYER, payment, None), cards);
    assert_eq!(game.payment_cache.borrow().coupled.searches - before, 1);
    step_action(&mut game, exile(cards[0])).unwrap();
    finish_payment(&mut game);
    assert_eq!(game.state.zones.size(ZoneType::Exile, PAYER), 1);
}

#[test]
fn coupled_delve_keeps_the_only_creature_for_filtered_mana() {
    let mut game = payment_game(365, [("Forest", 37), ("Swamp", 1), ("Gray Ogre", 2)]);
    game.keep_opening_hands();
    game.mana_floats[PAYER.0] = ManaFloats::All;
    let source = put(&mut game, "Gray Ogre");
    let object = game.permanent_object(source).unwrap();
    game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: vec![Effect::If {
            condition: Box::new(Condition::at_least(
                ObjectSelector::graveyard(Actor::You, CardPredicate::creature()).count(),
                1,
            )),
            then: vec![Effect::add_mana(Mana::parse("G"))],
            otherwise: vec![Effect::add_mana(Mana::parse("B"))],
        }],
        ..Default::default()
    }];
    let spell = only_card_in_main(&mut game, PAYER, "Swamp");
    game.state[spell].types.types = [CardType::Sorcery].into();
    game.state[spell].mana_cost = Some(ManaCost::parse("1G"));
    game.state[spell].mana_assists = ManaPaymentAssists::new([ManaPaymentAssist::Delve]);
    let creature = put_in_graveyard(&mut game, "Gray Ogre");
    let forest = put_in_graveyard(&mut game, "Forest");
    game.scenario_refresh_priority().unwrap();
    game.step(cast_offer(&game, spell).unwrap()).unwrap();
    let exile = |object| Action::SelectCard {
        player: PAYER,
        object,
    };
    assert!(!offer(&game, &exile(creature)));
    assert!(!offer(&game, &exile(forest)));
    // The graveyard-reading ability must be activated before either exile.
    step_action(&mut game, activate(source, 0)).unwrap();
    choose_mana(&mut game, "G");
    assert!(offer(&game, &exile(creature)));
    assert!(offer(&game, &exile(forest)));
    step_action(&mut game, exile(creature)).unwrap();
    finish_payment(&mut game);
    assert_eq!(game.state.zones.size(ZoneType::Exile, PAYER), 1);
}

#[test]
fn coupled_improvise_groups_equivalent_lands_that_lose_artifact_type() {
    let (mut game, _, theorix, spell) = delve_board();
    let lands: Vec<_> = game
        .iter_battlefield_permanents(PAYER)
        .filter_map(|id| game.permanent_object(id))
        .filter(|&object| game.state[object].name == "Forest")
        .collect();
    assert_eq!(lands.len(), 10);
    for &land in &lands {
        game.state[land].subtypes.clear();
        game.state[land].mana_abilities.clear();
    }
    let theorix = game.permanent_object(theorix).unwrap();
    game.state[theorix].statics.push(StaticAbility::continuous(
        StaticScope::you_control(CardPredicate {
            card_type: Some(CardType::Land),
            ..Default::default()
        }),
        Some(Condition::at_least(
            ObjectSelector::Zone(ZoneType::Graveyard).count(),
            15,
        )),
        vec![Modification::AddTypes(vec![CardType::Artifact])],
    ));

    let cost = ManaCost::parse("4R");
    let before = game.payment_cache.borrow().coupled.states;
    assert!(!delve_payable(&game, spell, &cost, true));
    let visited = game.payment_cache.borrow().coupled.states - before;
    assert!(
        visited <= (lands.len() + 1) * (usize::from(cost.generic()) + 1),
        "{visited}"
    );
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
    // Ozai's flying and indestructible are payment-inert; a lifelink grant
    // on the same unspent-mana condition keeps the search coupled.
    game.state[object]
        .statics
        .push(StaticAbility::KeywordGrant(StaticKeywordGrant {
            scope: StaticScope::This,
            condition: Some(Condition::UnspentManaAtLeast { count: 6 }),
            keywords: Keywords::of(&[Keyword::Lifelink]),
        }));
    let affected = game.affected_permanent(gran).unwrap();
    game.record_continuous(
        Some(object),
        Some(object),
        PAYER,
        [affected],
        Modification::Restriction(Restriction::DoesntUntap),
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

/// A coupled board (Ozai's unspent-mana reads) still offers the fixed land
/// taps a waterbend cost needs before its creature taps (CR 601.2g-h).
#[test]
fn coupled_waterbend_offers_fixed_taps_before_helper_taps() {
    let mut game = payment_game(
        373,
        [
            ("Forest", 36),
            ("Gray Ogre", 2),
            ("Ozai, the Phoenix King", 1),
        ],
    );
    game.keep_opening_hands();
    let forest = put(&mut game, "Forest");
    let other = put(&mut game, "Forest");
    let ozai = put(&mut game, "Ozai, the Phoenix King");
    let object = game.permanent_object(ozai).unwrap();
    game.state[object]
        .statics
        .push(StaticAbility::KeywordGrant(StaticKeywordGrant {
            scope: StaticScope::This,
            condition: Some(Condition::UnspentManaAtLeast { count: 6 }),
            keywords: Keywords::of(&[Keyword::Lifelink]),
        }));
    let spell = only_card_in_main(&mut game, PAYER, "Gray Ogre");
    game.state[spell].mana_cost = Some(ManaCost::default());
    game.state[spell].additional_costs = vec![AdditionalCost::Pay(PaymentCost::Waterbend {
        generic: 3,
        x: 0,
    })];
    game.scenario_refresh_priority().unwrap();
    game.step(cast_offer(&game, spell).unwrap()).unwrap();

    assert!(offer(&game, &tap(forest)) || offer(&game, &tap(other)));
    for _ in 0..2 {
        let next = if offer(&game, &tap(forest)) {
            forest
        } else {
            other
        };
        assert!(offer(&game, &tap(next)));
        step_action(&mut game, tap(next)).unwrap();
    }
    step_action(
        &mut game,
        Action::WaterbendTap {
            player: PAYER,
            permanent: ozai,
        },
    )
    .unwrap();
    finish_payment(&mut game);
    assert_eq!(game.state.stack_objects.len(), 1);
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

#[test]
fn counted_mana_tap_commits_after_funding_and_before_output() {
    use crate::flow::event::GameEvent;

    let mut game = payment_game(
        370,
        [
            ("Forest", 37),
            ("Island", 1),
            ("Mountain", 1),
            ("Gray Ogre", 1),
        ],
    );
    game.keep_opening_hands();
    game.mana_floats[PAYER.0] = ManaFloats::All;
    let payer = put(&mut game, "Island");
    let funder = put(&mut game, "Mountain");
    let filter = put(&mut game, "Gray Ogre");
    let payer_object = game.permanent_object(payer).unwrap();
    let island = CardPredicate {
        named: Some("Island".into()),
        ..Default::default()
    };
    let island_tapped = Condition::at_least(
        ObjectSelector::each_you_control(CardPredicate {
            tapped: true,
            ..island.clone()
        })
        .count(),
        1,
    );
    let funder_object = game.permanent_object(funder).unwrap();
    game.state[funder_object].mana_abilities.clear();
    game.state[funder_object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: vec![Effect::If {
            condition: Box::new(island_tapped.clone()),
            then: vec![Effect::add_mana(Mana::parse("C"))],
            otherwise: vec![Effect::add_mana(Mana::parse("G"))],
        }],
        ..Default::default()
    }];
    game.state[payer_object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Sacrificed)],
        effects: vec![Effect::add_mana(Mana::parse("G"))],
        ..Default::default()
    }];
    let filter_object = game.permanent_object(filter).unwrap();
    game.state[filter_object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::tap(island, 1)],
        mana_cost: ManaCost::parse("G"),
        effects: vec![Effect::If {
            condition: Box::new(island_tapped),
            then: vec![Effect::add_mana(Mana::parse("R"))],
            otherwise: vec![Effect::add_mana(Mana::parse("C"))],
        }],
        ..Default::default()
    }];
    game.scenario_refresh_priority().unwrap();
    let start_events = game.state.events.len();
    step_action(&mut game, activate(filter, 0)).unwrap();
    step_action(
        &mut game,
        Action::SelectCard {
            player: PAYER,
            object: payer_object,
        },
    )
    .unwrap();

    assert!(!game.live_permanent(payer).tapped);
    assert!(!offer(&game, &tap(payer)));
    assert!(!offer(&game, &activate(payer, 0)));
    assert!(game.continuation_frames(PAYER).iter().any(|frame| {
        frame
            .effect_execution_references
            .contains(&game.visible_reference(payer_object, PAYER))
    }));
    let mut fork = game.clone();
    step_action(&mut fork, activate(funder, 0)).unwrap();
    assert!(!fork.live_permanent(payer).tapped);
    choose_mana(&mut fork, "G");
    if offer(&fork, &Action::PayCost { player: PAYER }) {
        step_action(&mut fork, Action::PayCost { player: PAYER }).unwrap();
    }
    choose_mana(&mut fork, "R");
    finish_payment(&mut fork);
    assert!(fork.live_permanent(payer).tapped);
    assert!(!game.live_permanent(payer).tapped);
    assert_eq!(fork.pooled_mana(PAYER), Mana::parse("R"));
    let taps: Vec<_> = fork
        .state
        .events
        .iter()
        .skip(start_events)
        .filter_map(|event| match event {
            GameEvent::PermanentTapped {
                permanent,
                for_mana,
                ..
            } => Some((*permanent, *for_mana)),
            _ => None,
        })
        .collect();
    assert_eq!(taps, [(funder, true), (payer, false)]);
}

/// A convoke, improvise or waterbend tap pays the cost (CR 601.2h), after
/// the mana abilities (CR 601.2g): a mana ability can't read the helper's
/// tap, so the colored pip it would pay stays unpaid.
#[test]
fn help_tap_cannot_enable_the_mana_for_a_colored_pip() {
    for (assists, extra, helper_name, printed) in [
        (
            ManaPaymentAssists::new([ManaPaymentAssist::Improvise]),
            None,
            "White Lotus Tile",
            "1G",
        ),
        (
            ManaPaymentAssists::default(),
            Some(AdditionalCost::Pay(PaymentCost::waterbend(1))),
            "White Lotus Tile",
            "G",
        ),
        (
            ManaPaymentAssists::new([ManaPaymentAssist::Convoke]),
            None,
            "Gray Ogre",
            "1G",
        ),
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
                condition: Box::new(Condition::at_least(
                    ObjectSelector::each_you_control(CardPredicate {
                        named: Some(helper_name.into()),
                        tapped: true,
                        ..Default::default()
                    })
                    .count(),
                    1,
                )),
                then: vec![Effect::add_mana(Mana::parse("G"))],
                otherwise: vec![Effect::add_mana(Mana::parse("C"))],
            }],
            ..Default::default()
        }];
        let spell = only_card_in_main(&mut game, PAYER, "Gray Ogre");
        game.state[spell].mana_cost = Some(ManaCost::parse(printed));
        game.state[spell].mana_assists = assists;
        game.state[spell].additional_costs = extra.into_iter().collect();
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
    game.state[spell].mana_assists =
        ManaPaymentAssists::new([ManaPaymentAssist::Convoke, ManaPaymentAssist::Delve]);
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
    game.state[spell].mana_assists = ManaPaymentAssists::new([ManaPaymentAssist::Convoke]);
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
            mode: TapPayment::fixed(Toward::Convoke, Color::Generic).mode(),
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
    game.state[object]
        .statics
        .push(StaticAbility::SpellsHaveAssist {
            predicate: CardPredicate::default(),
            assist: ManaPaymentAssist::Delve,
        });
    // Keep the cost on the coupled path even though the remaining pip
    // only needs a fixed tap. This layer reads the graveyard, not taps.
    game.state[object].statics.push(StaticAbility::continuous(
        StaticScope::This,
        Some(Condition::at_least(
            ObjectSelector::graveyard(Actor::You, CardPredicate::default()).count(),
            1,
        )),
        vec![Modification::pump(1, 1)],
    ));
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
        0.into(),
        true,
    );
    for (reservation, payer) in [
        (SourceReservation::owed(first, false, true), first),
        (SourceReservation::tap(first), second),
    ] {
        let mut model = game.payment_model_with_help(PAYER, None, help, None, None, false);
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
        Some(Condition::at_least(
            ObjectSelector::graveyard(Actor::You, CardPredicate::creature()).count(),
            1,
        )),
        vec![Modification::SetColors(Default::default())],
    )];
    let spell = only_card_in_main(&mut game, PAYER, "Gray Ogre");
    let forest = put_in_graveyard(&mut game, "Forest");
    let ogre = put(&mut game, "Gray Ogre");
    let ogre = game.move_object(game.permanent_object(ogre).unwrap(), ZoneType::Graveyard);
    assert_eq!(game.graveyard_payers(PAYER, spell), [forest, ogre]);
    game.state[spell].mana_cost = Some(ManaCost::parse("1R"));
    game.state[spell].mana_assists =
        ManaPaymentAssists::new([ManaPaymentAssist::Delve, ManaPaymentAssist::Convoke]);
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
    let mut game = payment_game(368, [("Forest", 38), ("Mountain", 1), ("Gray Ogre", 1)]);
    game.keep_opening_hands();
    game.mana_floats[PAYER.0] = ManaFloats::All;
    let helper = put(&mut game, "Mountain");
    let object = game.permanent_object(helper).unwrap();
    game.state[object].mana_abilities.clear();
    game.state[object].statics = vec![StaticAbility::continuous(
        StaticScope::This,
        Some(Condition::at_least(
            ObjectSelector::graveyard(Actor::You, CardPredicate::default()).count(),
            1,
        )),
        vec![Modification::AddTypes(vec![CardType::Artifact])],
    )];
    let spell = only_card_in_main(&mut game, PAYER, "Gray Ogre");
    let graveyard = put_in_graveyard(&mut game, "Forest");
    game.state[spell].mana_cost = Some(ManaCost::parse("2GG"));
    game.state[spell].mana_assists =
        ManaPaymentAssists::new([ManaPaymentAssist::Delve, ManaPaymentAssist::Improvise]);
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
    assert_eq!(
        game.action_space().unwrap().actions,
        vec![improvise.clone()]
    );
    step_action(&mut game, improvise).unwrap();
    assert_eq!(game.action_space().unwrap().actions, vec![exile.clone()]);
    step_action(&mut game, exile).unwrap();
    finish_payment(&mut game);
    assert_eq!(game.state.stack_objects.len(), 1);
    assert_eq!(game.state.zones.size(ZoneType::Exile, PAYER), 1);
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
        source: DamageSource::any(),
        recipient: DamageRecipient::player_or_their_permanents(Actor::You),
        kind: DamageKind::Noncombat,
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
            condition: Box::new(Condition::at_least(
                EffectValue::this_turn_count(PlayerSelector::You, TurnCount::PermanentsSacrificed),
                1,
            )),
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

#[test]
fn waterbend_help_taps_match_restored_payment() {
    check_published_help_taps(true);
}

#[test]
fn staged_help_taps_match_restored_payment() {
    check_published_help_taps(false);
}

fn check_published_help_taps(waterbend: bool) {
    use crate::agent::observation::Observation;
    use crate::flow::game::{ActivationSource, PendingChoice};
    use crate::flow::payment::Operation;
    use crate::state::player::PlayerConfig;

    let mut env = crate::Env::new(372, false, false);
    env.reset(vec![
        PlayerConfig::new(
            "payer",
            [("Mountain".into(), 38), ("Gray Ogre".into(), 2)].into(),
        ),
        PlayerConfig::new("opponent", [("Forest".into(), 40)].into()),
    ])
    .unwrap();
    let game = env.fixture_game_mut();
    game.keep_opening_hands();
    let helper = put(game, "Gray Ogre");
    let object = game.permanent_object(helper).unwrap();
    game.state[object].color_override = Some([Color::White, Color::Red].into_iter().collect());
    game.state[object].types.types.insert(CardType::Artifact);
    let spell = only_card_in_main(game, PAYER, "Gray Ogre");
    game.state[spell].mana_cost = Some(ManaCost::parse(if waterbend { "WR" } else { "1WR" }));
    game.state[spell].mana_assists =
        ManaPaymentAssists::new([ManaPaymentAssist::Convoke, ManaPaymentAssist::Improvise]);
    if waterbend {
        game.state[spell]
            .additional_costs
            .push(AdditionalCost::Pay(PaymentCost::Waterbend {
                generic: 1,
                x: 0,
            }));
    }
    game.state
        .mana_pool_mut(PAYER)
        .add(&Mana::parse("CWR"), None);
    game.scenario_refresh_priority().unwrap();
    let cast = cast_offer(game, spell).unwrap();
    let decision = game.published_decision.take().unwrap();
    game.execute_published_choice(&decision.space, cast)
        .unwrap();
    // An evicted tap table must stay cold when the staged actions are
    // verified. Waterbend builds its actions for the first time at publication.
    game.state.help_taps.take();
    game.finish_published_choice(decision.space.player, cast)
        .unwrap();

    let tap = Action::WaterbendTap {
        player: PAYER,
        permanent: helper,
    };
    assert_eq!(
        game.action_description(&tap).as_deref(),
        Some(if waterbend {
            "Tap Gray Ogre to pay {W} or {R} or {1} (convoke) or {1} (improvise) or {1} (waterbend)"
        } else {
            "Tap Gray Ogre to pay {W} or {R} or {1} (convoke) or {1} (improvise)"
        })
    );
    let mut restored = env.snapshot().unwrap().restore(Default::default()).unwrap();
    let cold = restored.fixture_game_mut();
    let live = env.fixture_game_mut();
    assert_eq!(live.state.help_taps.get().is_some(), waterbend);
    assert!(cold.state.help_taps.get().is_none());
    let viewers = |game: &Game| {
        [PAYER, PlayerId(1)].map(|viewer| Observation::for_player(game, viewer).to_json())
    };
    assert_eq!(viewers(live), viewers(cold));

    let mut tapped = live.clone();
    tapped.state.tap(helper);
    assert!(tapped.execute_action(&tap).is_err());

    // An announcement can reserve the very same permanent with {T}.
    let mut reserved = live.clone();
    let Some(PendingChoice::Pay { payment, .. }) = &mut reserved.pending_choice else {
        panic!("expected an announced payment");
    };
    payment.operation =
        Operation::activation(ActivationSource::Permanent(helper), 0, Box::default(), 0);
    payment.owed.push(CostComponent::Source(How::Tapped));
    assert!(reserved.execute_action(&tap).is_err());

    for action in [
        tap,
        Action::ChooseMode {
            player: PAYER,
            mode: TapPayment::fixed(Toward::Improvise, Color::Generic).mode(),
        },
    ] {
        step_action(live, action.clone()).unwrap();
        step_action(cold, action).unwrap();
        assert_eq!(live.action_space(), cold.action_space());
        assert_eq!(viewers(live), viewers(cold));
    }
}

#[test]
fn convoke_tap_pays_hybrid_and_phyrexian_pips() {
    for pip in [
        CostPip::Hybrid {
            hybrid: [Color::Red, Color::White],
        },
        CostPip::Phyrexian {
            phyrexian: Color::Red,
        },
    ] {
        convoke_pip(pip);
    }
}

fn convoke_pip(pip: CostPip) {
    let mut game = payment_game(372, [("Mountain", 38), ("Gray Ogre", 2)]);
    game.keep_opening_hands();
    let creature = put(&mut game, "Gray Ogre");
    let mountain = put(&mut game, "Mountain");
    let _extra_mountain = put(&mut game, "Mountain");
    let spell = only_card_in_main(&mut game, PAYER, "Gray Ogre");
    let symbol = pip.symbol();
    game.state[spell].mana_cost = Some(ManaCost::parse(&format!("{{1}}{symbol}")));
    game.state[spell].mana_assists = ManaPaymentAssists::new([ManaPaymentAssist::Convoke]);
    game.scenario_refresh_priority().unwrap();
    game.step(cast_offer(&game, spell).unwrap()).unwrap();

    let tap_action = Action::WaterbendTap {
        player: PAYER,
        permanent: creature,
    };
    let tap_label = game
        .action_description(&tap_action)
        .expect("convoke tap has a label");
    assert!(
        tap_label.contains(&symbol),
        "expected {symbol} in tap offer label, got {tap_label:?}"
    );
    crate::scene::project(&game)
        .and_then(crate::scene::Scene::admit)
        .expect("scene admits convoke tap offer");

    step_action(&mut game, tap_action).unwrap();
    let payment = TapPayment {
        toward: Toward::Convoke,
        pip,
    };
    let mode_action = Action::ChooseMode {
        player: PAYER,
        mode: payment.mode(),
    };
    let mode_label = game
        .action_description(&mode_action)
        .expect("convoke mode has a label");
    assert!(
        mode_label.contains(&symbol),
        "expected {symbol} in mode label, got {mode_label:?}"
    );
    crate::scene::project(&game)
        .and_then(crate::scene::Scene::admit)
        .expect("scene admits convoke mode choice");

    step_action(&mut game, mode_action).unwrap();
    let context = game.decision_context(PAYER).unwrap();
    assert_eq!(
        context
            .mana_progress
            .as_ref()
            .map(|progress| progress.remaining.as_str()),
        Some("{1}")
    );

    step_action(&mut game, tap(mountain)).unwrap();
    finish_payment(&mut game);
    assert_eq!(game.state.stack_objects.len(), 1);
    assert!(game.state.permanents[creature].as_ref().unwrap().tapped);
}

/// A payment-relevant mana-reading static makes every tap stateful (the
/// coupled model), which empties the help actions while a fixed land is still
/// needed. Every waterbend still has an action: `Auto` and `Manual` with
/// floats off both finish the payment.
#[test]
fn coupled_announced_waterbend_always_offers_a_legal_action() {
    for (generic, creatures) in [(3u8, 1usize), (6, 4)] {
        for mode in [ManaPayment::Auto, ManaPayment::Manual] {
            let mut game = payment_game(371, [("Swamp", 20), ("Gray Ogre", 20)]);
            game.keep_opening_hands();
            game.mana_payment[PAYER.0] = mode;
            game.mana_floats[PAYER.0] = ManaFloats::Off;
            let stateful = put(&mut game, "Gray Ogre");
            let object = game.live_permanent(stateful).object;
            game.state[object]
                .statics
                .push(StaticAbility::KeywordGrant(StaticKeywordGrant {
                    scope: StaticScope::This,
                    condition: Some(Condition::UnspentManaAtLeast { count: 6 }),
                    keywords: Keywords::of(&[Keyword::Haste]),
                }));
            assert!(game.with_layer_board(|board| board.arithmetic.stateful_tap()));
            let swamp = put(&mut game, "Swamp");
            for _ in 0..creatures {
                put(&mut game, "Gray Ogre");
            }
            let spell = only_card_in_main(&mut game, PAYER, "Gray Ogre");
            game.state[spell].mana_cost = Some(ManaCost::parse("0"));
            game.state[spell].additional_costs =
                vec![AdditionalCost::Pay(PaymentCost::waterbend(generic))];
            game.scenario_refresh_priority().unwrap();
            let cast = game
                .action_space()
                .unwrap()
                .actions
                .iter()
                .position(|a| matches!(a, Action::CastSpell { object, .. } if *object == spell))
                .expect("waterbend cast is offered");
            game.step(cast).unwrap();
            let on_stack = |game: &Game| {
                game.paying().is_none()
                    && matches!(game.state.stack_objects.as_slice(), [StackObject::Spell(_)])
            };
            for _ in 0..40 {
                if on_stack(&game) {
                    break;
                }
                let space = game.action_space().unwrap();
                assert!(!space.actions.is_empty(), "{mode:?} waterbend {generic}");
                let pick = space
                    .actions
                    .iter()
                    .position(|a| matches!(a, Action::WaterbendTap { .. } | Action::PayCost { .. }))
                    .or_else(|| {
                        space
                            .actions
                            .iter()
                            .position(|a| matches!(a, Action::TapForMana { .. }))
                    })
                    .unwrap_or(0);
                game.step(pick).unwrap();
                if game
                    .state
                    .zones
                    .zone_objects(ZoneType::Stack, PAYER)
                    .contains(spell)
                {
                    break;
                }
            }
            assert!(
                on_stack(&game),
                "{mode:?} waterbend {generic} finished casting"
            );
            // The creatures alone fall one short, so the Swamp must have paid.
            assert!(
                game.state.permanents[swamp].as_ref().unwrap().tapped,
                "{mode:?} waterbend {generic} taps the Swamp"
            );
        }
    }
}

/// Indestructible on tapped creatures changes nothing payment reads until a
/// mana ability inspects keywords; then every tap is ordered.
#[test]
fn tapped_keyword_grant_orders_taps_only_for_a_keyword_reader() {
    for reads_keyword in [false, true] {
        let mut game = payment_game(
            547,
            [("Adept Watershaper", 1), ("Gray Ogre", 1), ("Forest", 38)],
        );
        game.keep_opening_hands();
        put(&mut game, "Adept Watershaper");
        let reader = put(&mut game, "Gray Ogre");
        let object = game.live_permanent(reader).object;
        game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
            costs: vec![PaymentCost::source(How::Tapped)],
            restrictions: ActivationRestrictions {
                condition: reads_keyword.then_some(
                    Condition::at_least(
                        ObjectSelector::each_you_control(CardPredicate {
                            keyword: Some(Keyword::Indestructible),
                            ..Default::default()
                        })
                        .count(),
                        1,
                    )
                    .into(),
                ),
                ..Default::default()
            },
            effects: vec![Effect::add_mana(Mana::parse("C"))],
            ..Default::default()
        }];
        game.scenario_refresh_priority().unwrap();
        let profile = game.with_layer_board(|board| board.arithmetic);
        assert_eq!(profile.stateful_tap(), reads_keyword);
    }
}

/// Offering the fixed taps of a coupled waterbend must not enumerate every
/// subset of the remaining helper creatures (measured: 56 states).
#[test]
fn coupled_waterbend_offers_fixed_taps_within_a_state_bound() {
    let mut game = payment_game(
        374,
        [
            ("Forest", 30),
            ("Gray Ogre", 8),
            ("Ozai, the Phoenix King", 1),
        ],
    );
    game.keep_opening_hands();
    let forests: Vec<_> = (0..4).map(|_| put(&mut game, "Forest")).collect();
    for _ in 0..6 {
        put(&mut game, "Gray Ogre");
    }
    let ozai = put(&mut game, "Ozai, the Phoenix King");
    let object = game.permanent_object(ozai).unwrap();
    game.state[object]
        .statics
        .push(StaticAbility::KeywordGrant(StaticKeywordGrant {
            scope: StaticScope::This,
            condition: Some(Condition::UnspentManaAtLeast { count: 6 }),
            keywords: Keywords::of(&[Keyword::Lifelink]),
        }));
    let spell = only_card_in_main(&mut game, PAYER, "Gray Ogre");
    game.state[spell].mana_cost = Some(ManaCost::default());
    game.state[spell].additional_costs = vec![AdditionalCost::Pay(PaymentCost::Waterbend {
        generic: 10,
        x: 0,
    })];
    game.scenario_refresh_priority().unwrap();
    let before = game.payment_cache.borrow().coupled.states;
    game.step(cast_offer(&game, spell).unwrap()).unwrap();
    assert!(forests.iter().any(|&forest| offer(&game, &tap(forest))));
    let visited = game.payment_cache.borrow().coupled.states - before;
    assert!(visited < 500, "{visited}");
}

/// A resolution waterbend ("unless pays {3}") on a coupled board completes
/// under both payment modes instead of stranding in an empty action space.
#[test]
fn coupled_resolution_waterbend_offers_fixed_taps_in_both_modes() {
    for mode in [ManaPayment::Auto, ManaPayment::Manual] {
        let mut game = payment_game(
            375,
            [
                ("Forest", 30),
                ("Gray Ogre", 8),
                ("Ozai, the Phoenix King", 1),
            ],
        );
        game.keep_opening_hands();
        game.mana_payment[PAYER.0] = mode;
        let forests: Vec<_> = (0..3).map(|_| put(&mut game, "Forest")).collect();
        put(&mut game, "Gray Ogre");
        let ozai = put(&mut game, "Ozai, the Phoenix King");
        let object = game.permanent_object(ozai).unwrap();
        game.state[object]
            .statics
            .push(StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::This,
                condition: Some(Condition::UnspentManaAtLeast { count: 6 }),
                keywords: Keywords::of(&[Keyword::Lifelink]),
            }));
        game.scenario_refresh_priority().unwrap();

        let mut payment = PaymentProgress::new(
            PAYER,
            vec![CostComponent::Mana {
                cost: ManaCost::default().with_generic(5),
                help: Help {
                    waterbend: 5,
                    ..Default::default()
                },
            }],
            Vec::new(),
            Vec::new(),
        );
        payment.committed = true;
        game.continue_resolution(
            EffectFrame::new(PAYER, Vec::new()),
            Some(Decision::Payment(payment)),
        );
        game.tick().unwrap();

        for _ in 0..16 {
            if game.state.suspended_decision.is_none() {
                break;
            }
            let actions = game.action_space().unwrap().actions.clone();
            assert!(!actions.is_empty(), "{mode:?}: stranded");
            let next = actions
                .iter()
                .find(|a| matches!(a, Action::TapForMana { .. }))
                .or_else(|| {
                    actions
                        .iter()
                        .find(|a| matches!(a, Action::WaterbendTap { .. }))
                })
                .or_else(|| actions.iter().find(|a| matches!(a, Action::PayCost { .. })))
                .unwrap()
                .clone();
            step_action(&mut game, next).unwrap();
        }
        assert!(game.state.suspended_decision.is_none(), "{mode:?}");
        assert!(forests
            .iter()
            .chain([&ozai])
            .any(|&p| game.state.permanents[p].as_ref().unwrap().tapped));
    }
}

/// Previewing a fixed tap inside a coupled waterbend reports that the player
/// still chooses the remaining taps, not that the payment is unavailable.
#[test]
fn coupled_waterbend_fixed_tap_previews_as_needs_choice() {
    let mut game = payment_game(
        376,
        [
            ("Forest", 30),
            ("Gray Ogre", 8),
            ("Ozai, the Phoenix King", 1),
        ],
    );
    game.keep_opening_hands();
    let forest = put(&mut game, "Forest");
    for _ in 0..6 {
        put(&mut game, "Gray Ogre");
    }
    let ozai = put(&mut game, "Ozai, the Phoenix King");
    let object = game.permanent_object(ozai).unwrap();
    game.state[object]
        .statics
        .push(StaticAbility::KeywordGrant(StaticKeywordGrant {
            scope: StaticScope::This,
            condition: Some(Condition::UnspentManaAtLeast { count: 6 }),
            keywords: Keywords::of(&[Keyword::Lifelink]),
        }));
    let spell = only_card_in_main(&mut game, PAYER, "Gray Ogre");
    game.state[spell].mana_cost = Some(ManaCost::default());
    game.state[spell].additional_costs = vec![AdditionalCost::Pay(PaymentCost::Waterbend {
        generic: 7,
        x: 0,
    })];
    game.scenario_refresh_priority().unwrap();
    game.step(cast_offer(&game, spell).unwrap()).unwrap();

    let index = game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .position(|action| *action == tap(forest))
        .expect("the fixed tap is offered");
    let frame = game.semantic_decision_frame().unwrap();
    let preview = game
        .payment_preview(PAYER, frame.revision, &frame.fingerprint, index)
        .unwrap();
    assert_eq!(
        preview.state,
        crate::flow::mana::preview::PaymentPreviewState::NeedsChoice
    );
}
