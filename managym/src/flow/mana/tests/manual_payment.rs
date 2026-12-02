//! Constructed positions for manual mana activations, their callers and their costs.
mod coupled_boards;

use crate::{
    agent::action::{Action, AgentError},
    flow::{
        decision::{
            Decision, EffectFrame, ManaProduction, ManaUpfrontActivation, SuspendedResolution,
        },
        game::{ActivationSource, Game, PendingChoice},
        mana::{preview::PaymentPreviewState, Obligation},
        payment::{CostComponent, Operation, Payment, PaymentProgress},
        turn::StepKind,
    },
    state::{
        ability::{
            Actor, Condition, Effect, EffectValue, ObjectSelector, PlayerSelector, TargetSpec,
        },
        card::{
            ActivatedAbilityDefinition, CardType, DamageRecipient, DamageSource, DamageTransform,
            Keyword, ManaAbility, ReplacementEffect, SacrificeCost, StaticAbility, StaticScope,
        },
        effect::{EffectDuration, Modification},
        game_object::{PermanentId, PlayerId, Target},
        mana::{Color, Mana, ManaCost},
        permanent::{CounterKind, EntryChoice},
        player::{ManaFloats, ManaPayment, PlayerConfig},
        predicate::CardPredicate,
        stack_object::StackObject,
        zone::ZoneType,
    },
    Env,
};
use std::sync::Arc;

fn payment_game<const N: usize>(seed: u64, deck: [(&str, usize); N]) -> Game {
    Game::new(
        vec![
            PlayerConfig::new(
                "payer",
                deck.into_iter()
                    .map(|(name, count)| (name.into(), count))
                    .collect(),
            ),
            PlayerConfig::new("opponent", [("Forest".into(), 40)].into()),
        ],
        seed,
        false,
    )
}

fn announce_activation(game: &mut Game, player: PlayerId, source: PermanentId) {
    let operation = Operation::Activation {
        source: ActivationSource::Permanent(source),
        ability_index: 0,
        ability: Box::new(game.characteristics(source).activated_abilities[0].clone()),
        targets: vec![],
        target_req_indices: vec![],
        target_divisions: vec![],
        x: 0,
    };
    let payment = Payment {
        owed: game.cost_components(player, &operation),
        operation,
        receipt: Default::default(),
    };
    game.pending_choice = Some(PendingChoice::Pay {
        player,
        payment: Box::new(payment),
    });
}

fn action_index(game: &Game, action: Action) -> usize {
    let actions = &game.action_space().unwrap().actions;
    actions
        .iter()
        .position(|offer| *offer == action)
        .unwrap_or_else(|| panic!("missing {action:?} in {actions:?}"))
}

fn step_action(game: &mut Game, action: Action) -> Result<bool, AgentError> {
    game.step(action_index(game, action))
}

fn only_card_in_main(
    game: &mut Game,
    player: PlayerId,
    name: &str,
) -> crate::state::game_object::ObjectId {
    game.scenario_clear_hand(player);
    game.scenario_force_card_in_hand(player, name).unwrap();
    let spell = game.state.zones.zone_objects(ZoneType::Hand, player)[0];
    game.tick().unwrap();
    for _ in 0..4 {
        if game.state.turn.current_step_kind() == StepKind::Main {
            break;
        }
        let holder = game.action_space().unwrap().player.unwrap();
        step_action(game, Action::PassPriority { player: holder }).unwrap();
    }
    assert_eq!(game.state.turn.current_step_kind(), StepKind::Main);
    spell
}

fn cast_only_card(game: &mut Game, player: PlayerId, name: &str) {
    let spell = only_card_in_main(game, player, name);
    let cast = game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .position(|action| matches!(action, Action::CastSpell { object, .. } if *object == spell))
        .unwrap_or_else(|| panic!("missing cast for {name}"));
    game.step(cast).unwrap();
}

#[test]
fn activation_x_can_pay_the_mana_alternative_to_sacrifice() {
    let player = PlayerId(0);
    let mut game = payment_game(343, [("Gray Ogre", 4), ("Forest", 36)]);
    game.keep_opening_hands();
    let source = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    let ability = ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("{X}{B}"),
        sacrifice: Some(SacrificeCost {
            predicate: CardPredicate::creature(),
            another: true,
            or_mana: Some(ManaCost::parse("{R}")),
        }),
        ..Default::default()
    };
    game.state
        .mana_pool_mut(player)
        .add(&Mana::parse("1B"), None);
    assert!(game
        .legal_activation_x_values(player, source, 0, &ability)
        .is_empty());
    game.state
        .mana_pool_mut(player)
        .add(&Mana::parse("R"), None);
    assert_eq!(
        game.legal_activation_x_values(player, source, 0, &ability),
        [0, 1]
    );
}

#[test]
fn non_x_activation_can_waterbend_with_either_sacrifice_branch() {
    let player = PlayerId(0);
    for sacrifice in [true, false] {
        let mut game = payment_game(343, [("Gray Ogre", 4), ("Forest", 36)]);
        game.keep_opening_hands();
        game.mana_payment[player.0] = ManaPayment::Manual;
        let source = game
            .scenario_force_battlefield(player, "Gray Ogre", true)
            .unwrap();
        let object = game.permanent_object(source).unwrap();
        game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
            mana_cost: ManaCost::parse("{1}{B}"),
            waterbend: true,
            sacrifice: Some(SacrificeCost {
                predicate: CardPredicate::creature(),
                another: true,
                or_mana: Some(ManaCost::parse("{R}")),
            }),
            effects: vec![Effect::gain_life(1)],
            ..Default::default()
        }];
        game.state
            .mana_pool_mut(player)
            .add(&Mana::parse("B"), None);
        game.tick().unwrap();
        let activate = Action::ActivateAbility {
            player,
            permanent: source,
            ability_index: 0,
        };
        assert!(!game.action_space().unwrap().actions.contains(&activate));

        let (choice, helper) = if sacrifice {
            let other = game
                .scenario_force_battlefield(player, "Gray Ogre", true)
                .unwrap();
            let object = game.permanent_object(other).unwrap();
            (Action::SelectCard { player, object }, other)
        } else {
            game.state
                .mana_pool_mut(player)
                .add(&Mana::parse("R"), None);
            (Action::PayCost { player }, source)
        };
        game.scenario_refresh_priority().unwrap();
        let helper_card = game
            .state
            .card_of(game.permanent_object(helper).unwrap())
            .unwrap();
        step_action(&mut game, activate).unwrap();
        assert_eq!(game.action_space().unwrap().actions, [choice.clone()]);
        step_action(&mut game, choice).unwrap();
        step_action(
            &mut game,
            Action::WaterbendTap {
                player,
                permanent: helper,
            },
        )
        .unwrap();
        while game.pending_choice.is_some() || game.state.suspended_decision.is_some() {
            assert_eq!(game.action_space().unwrap().actions.len(), 1);
            game.step(0).unwrap();
        }
        assert!(matches!(
            game.state.stack_objects.last(),
            Some(StackObject::ActivatedAbility(_))
        ));
        assert_eq!(game.pooled_mana(player), Mana::default());
        assert_eq!(
            game.state.zones.zone_of(game.state.object_of(helper_card)),
            Some(if sacrifice {
                ZoneType::Graveyard
            } else {
                ZoneType::Battlefield
            })
        );
    }
}

#[test]
fn owned_activation_keeps_its_targets_and_effect_when_mana_ends_the_grant() {
    let player = PlayerId(0);
    let opponent = PlayerId(1);
    for (announces_x, other_grant) in [(false, false), (false, true), (true, true)] {
        let mut game = payment_game(343, [("Island", 38), ("Mountain", 1), ("Gray Ogre", 1)]);
        game.keep_opening_hands();
        game.mana_floats[player.0] = ManaFloats::All;
        let source = game
            .scenario_force_battlefield(player, "Gray Ogre", true)
            .unwrap();
        let mountain = game
            .scenario_force_battlefield(player, "Mountain", true)
            .unwrap();
        game.scenario_force_battlefield(player, "Island", true)
            .unwrap();
        let damage = Effect::deal_damage(
            if announces_x {
                EffectValue::X
            } else {
                2.into()
            },
            ObjectSelector::Target(TargetSpec::Player),
        );
        let scope = StaticScope::YouControl(CardPredicate {
            named: Some("Gray Ogre".into()),
            ..Default::default()
        });
        let grant = |condition, ability| {
            StaticAbility::continuous(
                scope.clone(),
                condition,
                vec![Modification::GrantActivated(Box::new(ability))],
            )
        };
        let mut grants = vec![grant(
            Some(Condition::Not(Box::new(Condition::SourceTapped))),
            ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse(if announces_x { "{X}{R}" } else { "{R}" }),
                effects: vec![damage.clone()],
                ..Default::default()
            },
        )];
        if other_grant {
            grants.push(grant(
                None,
                ActivatedAbilityDefinition {
                    effects: vec![Effect::gain_life(5)],
                    ..Default::default()
                },
            ));
        }
        let mountain_object = game.permanent_object(mountain).unwrap();
        game.state[mountain_object].statics = grants;
        if announces_x {
            game.state
                .mana_pool_mut(player)
                .add(&Mana::parse("1"), None);
        }
        game.tick().unwrap();
        assert_eq!(
            game.characteristics(source).activated_abilities[0]
                .effects
                .as_slice(),
            std::slice::from_ref(&damage)
        );
        step_action(
            &mut game,
            Action::ActivateAbility {
                player,
                permanent: source,
                ability_index: 0,
            },
        )
        .unwrap();
        if announces_x {
            step_action(&mut game, Action::ChooseMode { player, mode: 1 }).unwrap();
        }
        let target = Target::Player(opponent);
        step_action(&mut game, Action::ChooseTarget { player, target }).unwrap();
        step_action(
            &mut game,
            Action::TapForMana {
                player,
                permanent: mountain,
            },
        )
        .unwrap();
        let view = game.characteristics(source);
        if other_grant {
            assert_eq!(view.activated_abilities[0].effects, [Effect::gain_life(5)]);
        } else {
            assert!(view.activated_abilities.is_empty());
        }
        if matches!(game.pending_choice, Some(PendingChoice::Pay { .. })) {
            step_action(&mut game, Action::PayCost { player }).unwrap();
        }
        let Some(StackObject::ActivatedAbility(ability)) = game.state.stack_objects.last() else {
            panic!(
                "the announced ability must reach the stack with announces_x={announces_x}, +                 other_grant={other_grant}: {:?}",
                game.action_space()
            );
        };
        assert_eq!(ability.ability_index, 0);
        assert_eq!(ability.effects, [damage]);
        assert_eq!(ability.targets, [target]);
        assert_eq!(ability.x, i32::from(announces_x));
        for _ in 0..2 {
            let holder = game.action_space().unwrap().player.unwrap();
            step_action(&mut game, Action::PassPriority { player: holder }).unwrap();
        }
        assert_eq!(game.state.players[player.0].life, 20);
        assert_eq!(
            game.state.players[opponent.0].life,
            if announces_x { 19 } else { 18 }
        );
    }
}

#[test]
fn mana_upfront_fee_can_remove_the_activated_ability() {
    let player = PlayerId(0);
    let deck = [("Mountain".into(), 39), ("Gray Ogre".into(), 1)].into();
    let mut env = Env::new(340, false, false);
    env.reset(vec![
        PlayerConfig::new("payer", deck),
        PlayerConfig::new("opponent", [("Mountain".into(), 40)].into()),
    ])
    .unwrap();
    let game = env.fixture_game_mut();
    game.keep_opening_hands();
    game.mana_floats[player.0] = ManaFloats::All;
    let source = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    game.scenario_force_battlefield(player, "Mountain", true)
        .unwrap();
    let cost = ManaCost::parse("{1}{R}");
    let grant = StaticAbility::continuous(
        StaticScope::This,
        Some(Condition::UnspentManaAtLeast { count: 1 }),
        vec![Modification::GrantActivated(Box::new(
            ActivatedAbilityDefinition {
                mana_cost: cost,
                tap_source: true,
                effects: vec![Effect::add_mana(Mana::parse("BB"))],
                ..Default::default()
            },
        ))],
    );
    game.apply_continuous(
        None,
        player,
        [game.affected_permanent(source).unwrap()],
        Modification::GrantStatic(Box::new(grant)),
        EffectDuration::Indefinite,
    );
    *game.state.mana_pool_mut(player) = Mana::parse("R").into();
    game.activate_mana_ability(player, source, 0).unwrap();
    assert!(matches!(
        game.state.suspended_decision.as_ref().unwrap().decision,
        Decision::ManaUpfront { permanent, ability_index: 0, .. } if permanent == source
    ));
    game.tick().unwrap();
    let pay = action_index(game, Action::PayCost { player });
    let announced = game.state.deterministic_hash();
    let mut fork = game.clone();
    let Decision::ManaUpfront { activation, .. } = &mut fork
        .state
        .suspended_decision_mut()
        .as_mut()
        .unwrap()
        .decision
    else {
        unreachable!();
    };
    activation.output = Effect::add_mana(Mana::parse("B"));
    assert_ne!(fork.state.deterministic_hash(), announced);

    let mut restored = env.snapshot().unwrap().restore(Default::default()).unwrap();
    assert_eq!(
        restored.fixture_game_mut().state.deterministic_hash(),
        announced
    );
    for branch in [&mut env, &mut restored] {
        branch.step(pay as i64).unwrap();
        let game = branch.fixture_game_mut();
        assert_eq!(game.pooled_mana(player).total(), 0);
        assert!(game.characteristics(source).activated_abilities.is_empty());
        assert!(game.state.permanents[source].as_ref().unwrap().tapped);
        assert!(matches!(
            &game.state.suspended_decision.as_ref().unwrap().decision,
            Decision::ManaChoice { choices, .. } if choices == &[Mana::parse("BB")]
        ));
        assert_eq!(
            game.action_space().unwrap().actions,
            [Action::ChooseMode { player, mode: 0 }]
        );
        branch.step(0).unwrap();
        assert_eq!(
            branch.fixture_game_mut().pooled_mana(player),
            Mana::parse("BB")
        );
    }
    assert_eq!(
        env.selected_witness().unwrap(),
        restored.selected_witness().unwrap()
    );
}

#[test]
fn mana_upfront_dynamic_output_reads_the_board_after_the_fee() {
    let player = PlayerId(0);
    let mut game = payment_game(
        341,
        [
            ("Forest", 37),
            ("The Great Henge", 1),
            ("Angel of Vitality", 1),
            ("Gray Ogre", 1),
        ],
    );
    game.keep_opening_hands();
    game.mana_floats[player.0] = ManaFloats::All;
    game.scenario_set_life(player, 22);
    // Keep an extra float available so the restored caller still offers
    // PayCost after the Henge has supplied the full fee.
    game.scenario_force_battlefield(player, "Forest", true)
        .unwrap();
    let henge = game
        .scenario_force_battlefield(player, "The Great Henge", true)
        .unwrap();
    game.scenario_force_battlefield(player, "Angel of Vitality", true)
        .unwrap();
    let source = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    let object = game.permanent_object(source).unwrap();
    let powerful = CardPredicate {
        min_power: Some(4),
        ..CardPredicate::creature()
    };
    game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("1G"),
        cost_reduction_per: Some(powerful.clone()),
        tap_source: true,
        effects: vec![Effect::If {
            condition: Condition::ControlsAtLeast {
                count: 1,
                distinct_names: false,
                predicate: powerful,
            },
            then: vec![Effect::add_mana(Mana::parse("GG"))],
            otherwise: vec![Effect::add_mana(Mana::parse("G"))],
        }],
        ..Default::default()
    }];
    assert_eq!(
        game.characteristics(source).activated_abilities[0].mana_choices(),
        Some(vec![Mana::parse("G")])
    );
    game.activate_mana_ability(player, source, 0).unwrap();
    game.tick().unwrap();

    step_action(
        &mut game,
        Action::ActivateAbility {
            player,
            permanent: henge,
            ability_index: 0,
        },
    )
    .unwrap();
    step_action(&mut game, Action::ChooseMode { player, mode: 0 }).unwrap();
    assert_eq!(game.state.players[0].life, 25);
    assert_eq!(
        game.characteristics(source).activated_abilities[0]
            .mana_cost
            .cost,
        ManaCost::parse("G").cost
    );
    step_action(&mut game, Action::PayCost { player }).unwrap();
    assert_eq!(game.pooled_mana(player).total(), 0);
    assert!(matches!(
        &game.state.suspended_decision.as_ref().unwrap().decision,
        Decision::ManaChoice { choices, .. } if choices == &[Mana::parse("GG")]
    ));
    step_action(&mut game, Action::ChooseMode { player, mode: 0 }).unwrap();
    assert_eq!(game.pooled_mana(player), Mana::parse("GG"));
}

#[test]
fn fixed_mana_suffix_reads_life_through_damage_replacement() {
    let player = PlayerId(0);
    let mut game = payment_game(
        343,
        [
            ("Forest", 37),
            ("Tarnished Citadel", 1),
            ("The Great Henge", 1),
            ("Gray Ogre", 1),
        ],
    );
    game.keep_opening_hands();
    game.scenario_set_life(player, 4);
    let citadel = game
        .scenario_force_battlefield(player, "Tarnished Citadel", true)
        .unwrap();
    let henge = game
        .scenario_force_battlefield(player, "The Great Henge", true)
        .unwrap();
    let source = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    let object = game.permanent_object(source).unwrap();
    game.state[object].replacement_effects = vec![ReplacementEffect::ModifyDamage {
        source: DamageSource::any(Actor::You),
        recipient: DamageRecipient::any(Actor::You),
        combat: Some(false),
        transform: DamageTransform::add(EffectValue::LifeGainedThisTurn(PlayerSelector::You)),
    }];
    game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("GGR"),
        life_cost: 2,
        effects: vec![Effect::gain_life(1)],
        ..Default::default()
    }];
    announce_activation(&mut game, player, source);
    let activate = |permanent| Action::ActivateAbility {
        player,
        permanent,
        ability_index: 0,
    };
    game.tick().unwrap();
    let actions = &game.action_space().unwrap().actions;
    assert!(actions.contains(&activate(citadel)));
    assert!(!actions.contains(&activate(henge)));
    assert!(game.payment_cache.borrow().coupled_searches > 0);

    step_action(&mut game, activate(citadel)).unwrap();
    assert_eq!(game.state.players[0].life, 1);
    step_action(&mut game, Action::ChooseMode { player, mode: 3 }).unwrap();
    step_action(&mut game, activate(henge)).unwrap();
    step_action(&mut game, Action::ChooseMode { player, mode: 0 }).unwrap();
    assert_eq!(game.state.players[0].life, 1);
    assert!(game.pending_choice.is_none());
    assert_eq!(game.state.stack_objects.len(), 1);
}

#[test]
fn mana_trigger_reads_keyword_changed_by_another_activation() {
    let player = PlayerId(0);
    let mut game = payment_game(
        344,
        [
            ("Forest", 37),
            ("Mountain", 1),
            ("Heartbeat of Spring", 1),
            ("Gray Ogre", 1),
        ],
    );
    game.keep_opening_hands();
    let mountain = game
        .scenario_force_battlefield(player, "Mountain", true)
        .unwrap();
    let heartbeat = game
        .scenario_force_battlefield(player, "Heartbeat of Spring", true)
        .unwrap();
    let ogre = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    let mountain_object = game.permanent_object(mountain).unwrap();
    let heartbeat_object = game.permanent_object(heartbeat).unwrap();
    let ogre_object = game.permanent_object(ogre).unwrap();
    game.state[heartbeat_object].triggered_mana_abilities[0]
        .predicate
        .keyword = Some(Keyword::Trample);
    game.state[mountain_object].activated_abilities = vec![ActivatedAbilityDefinition {
        remove_counters: Some((CounterKind::Trample, 1)),
        effects: vec![Effect::add_mana(Mana::parse("G"))],
        ..Default::default()
    }];
    game.state[ogre_object].activated_abilities = vec![ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("GRR"),
        effects: vec![Effect::gain_life(1)],
        ..Default::default()
    }];
    game.state
        .change_counters(mountain, CounterKind::Trample, 1);
    announce_activation(&mut game, player, ogre);

    let tap = Action::TapForMana {
        player,
        permanent: mountain,
    };
    let remove_counter = Action::ActivateAbility {
        player,
        permanent: mountain,
        ability_index: 0,
    };

    game.tick().unwrap();
    let actions = &game.action_space().unwrap().actions;
    assert!(actions.contains(&tap));
    assert!(!actions.contains(&remove_counter));

    step_action(&mut game, tap).unwrap();
    assert_eq!(
        game.pending_payment(player).unwrap().receipt.mana().len(),
        2
    );
    step_action(&mut game, remove_counter).unwrap();
    step_action(&mut game, Action::ChooseMode { player, mode: 0 }).unwrap();
    assert!(game.pending_choice.is_none());
    assert_eq!(game.state.stack_objects.len(), 1);
}

#[test]
fn coupled_payment_memoizes_citadel_orders() {
    let player = PlayerId(0);
    let mut game = payment_game(
        349,
        [
            ("Forest", 36),
            ("Tarnished Citadel", 2),
            ("Angel of Vitality", 1),
            ("Raucous Audience", 1),
        ],
    );
    game.keep_opening_hands();
    game.scenario_set_life(player, 28);
    for name in [
        "Tarnished Citadel",
        "Tarnished Citadel",
        "Angel of Vitality",
        "Raucous Audience",
    ] {
        game.scenario_force_battlefield(player, name, true).unwrap();
    }
    assert!(!game.can_pay_with_mana_abilities(player, &ManaCost::parse("5"), None));
    let cache = game.payment_cache.borrow();
    assert_eq!(cache.coupled_searches, 1);
    assert!(cache.coupled_states > 0);
    assert!(cache.coupled_memo_hits > 0);
}

#[test]
fn coupled_payment_bounds_rejection_with_ten_forests() {
    let player = PlayerId(0);
    let mut game = payment_game(
        351,
        [
            ("Forest", 36),
            ("Tarnished Citadel", 2),
            ("Angel of Vitality", 1),
            ("Raucous Audience", 1),
        ],
    );
    game.keep_opening_hands();
    game.scenario_set_life(player, 28);
    for name in ["Forest"; 10].into_iter().chain([
        "Tarnished Citadel",
        "Tarnished Citadel",
        "Angel of Vitality",
        "Raucous Audience",
    ]) {
        game.scenario_force_battlefield(player, name, true).unwrap();
    }
    assert!(!game.can_pay_with_mana_abilities(player, &ManaCost::parse("15"), None));
    let cache = game.payment_cache.borrow();
    assert_eq!(cache.coupled_searches, 1);
    assert_eq!(cache.coupled_states, 207);
}

#[test]
fn ordinary_mana_boards_stay_on_the_pure_solver() {
    let player = PlayerId(0);
    for (first, second, cost) in [
        ("Tarnished Citadel", "Heartbeat of Spring", "RR"),
        ("Sunbaked Canyon", "Heartbeat of Spring", "RR"),
        ("Badgermole Cub", "Forest", "GG"),
        ("Air Nomad Legacy", "Forest", "GG"),
        ("Raucous Audience", "Forest", "GG"),
    ] {
        let mut game = payment_game(350, [("Mountain", 38), (first, 1), (second, 1)]);
        game.keep_opening_hands();
        for name in [first, second] {
            game.scenario_force_battlefield(player, name, true).unwrap();
        }
        if matches!(first, "Badgermole Cub" | "Air Nomad Legacy") {
            let mut frame =
                EffectFrame::new(player, vec![Effect::create_tokens("token.treasure", 1)]);
            frame.completion = crate::flow::decision::FrameCompletion::Continue;
            game.run_frame(frame);
        }
        assert!(
            game.can_pay_with_mana_abilities(player, &ManaCost::parse(cost), None),
            "{first}"
        );
        assert_eq!(game.payment_cache.borrow().coupled_searches, 0, "{first}");
    }
}

#[test]
fn coupled_exact_batch_keeps_the_completing_tap_order() {
    let player = PlayerId(0);
    let mut game = payment_game(351, [("Forest", 39), ("Mountain", 1)]);
    game.keep_opening_hands();
    let forest = game
        .scenario_force_battlefield(player, "Forest", true)
        .unwrap();
    let mountain = game
        .scenario_force_battlefield(player, "Mountain", true)
        .unwrap();
    let forest_object = game.permanent_object(forest).unwrap();
    game.state[forest_object].statics = vec![StaticAbility::continuous(
        StaticScope::All(CardPredicate {
            named: Some("Mountain".into()),
            ..Default::default()
        }),
        Some(Condition::SourceTapped),
        vec![Modification::LoseAllAbilities],
    )];

    let cost = ManaCost::parse("RG");
    assert!(game.can_pay_automatic_mana(player, &cost));
    game.produce_mana(player, &cost).unwrap();
    assert_eq!(game.pooled_mana(player), Mana::parse("RG"));
    assert!(game.state.permanents[forest].as_ref().unwrap().tapped);
    assert!(game.state.permanents[mountain].as_ref().unwrap().tapped);
}

#[test]
fn fixed_mana_tap_can_open_a_bonus_choice() {
    let player = PlayerId(0);
    let mut game = payment_game(
        348,
        [
            ("Island", 37),
            ("Mountain", 1),
            ("Heartbeat of Spring", 1),
            ("Sokka, Bold Boomeranger", 1),
        ],
    );
    game.keep_opening_hands();
    game.mana_floats[player.0] = ManaFloats::All;
    let mountain = game
        .scenario_force_battlefield(player, "Mountain", true)
        .unwrap();
    let heartbeat = game
        .scenario_force_battlefield(player, "Heartbeat of Spring", true)
        .unwrap();
    let mountain_object = game.permanent_object(mountain).unwrap();
    let heartbeat_object = game.permanent_object(heartbeat).unwrap();
    game.state[mountain_object].mana_abilities = vec![ManaAbility {
        mana: Mana::parse("UR"),
    }];
    game.state[heartbeat_object].triggered_mana_abilities[0]
        .predicate
        .tapped = true;

    let mut automatic = game.clone();
    automatic.mana_payment[player.0] = ManaPayment::Auto;
    cast_only_card(&mut automatic, player, "Sokka, Bold Boomeranger");
    assert!(automatic.pending_choice.is_none());
    assert!(automatic.state.suspended_decision.is_none());
    assert!(matches!(
        automatic.state.stack_objects.as_slice(),
        [StackObject::Spell(_)]
    ));

    cast_only_card(&mut game, player, "Sokka, Bold Boomeranger");
    let tap = Action::TapForMana {
        player,
        permanent: mountain,
    };
    let frame = game.semantic_decision_frame().unwrap();
    let preview = game
        .payment_preview(
            player,
            frame.revision,
            &frame.fingerprint,
            action_index(&game, tap.clone()),
        )
        .unwrap();
    assert_eq!(preview.state, PaymentPreviewState::NeedsChoice);
    assert!(preview.sources.is_empty());

    step_action(&mut game, tap).unwrap();
    assert_eq!(game.pooled_mana(player), Mana::parse("UR"));
    assert!(game
        .pending_payment(player)
        .unwrap()
        .receipt
        .mana()
        .is_empty());
    let colors = [Mana::parse("U"), Mana::parse("R")];
    assert!(matches!(
        game.state.suspended_decision.as_ref().map(|s| &s.decision),
        Some(Decision::ManaChoice {
            player: chooser,
            choices,
            production: ManaProduction::Bonus { source, .. },
            ..
        }) if *chooser == player && *source == heartbeat_object
            && choices == &colors
    ));
    for (mode, color) in colors.into_iter().enumerate() {
        let mut fork = game.clone();
        step_action(&mut fork, Action::ChooseMode { player, mode }).unwrap();
        let [StackObject::Spell(spell)] = fork.state.stack_objects.as_slice() else {
            panic!("Sokka should reach the stack after paying");
        };
        let base_origin = game.mana_origin(mountain_object);
        assert_eq!(spell.spent.amounts(), Mana::parse("UR").mana);
        assert!(spell
            .spent
            .mana()
            .iter()
            .all(|unit| unit.source == Some(base_origin)));
        assert_eq!(fork.pooled_mana(player), color);
        let surplus = fork
            .state
            .mana_pool_mut(player)
            .spend_at(0, &Default::default());
        assert_eq!(surplus.source, Some(game.mana_origin(heartbeat_object)));
    }
}

#[test]
fn fixed_mana_bonus_choice_resumes_upfront_payment() {
    let player = PlayerId(0);
    let mut game = payment_game(
        348,
        [
            ("Island", 37),
            ("Mountain", 1),
            ("Heartbeat of Spring", 1),
            ("Gray Ogre", 1),
        ],
    );
    game.keep_opening_hands();
    let mountain = game
        .scenario_force_battlefield(player, "Mountain", true)
        .unwrap();
    let heartbeat = game
        .scenario_force_battlefield(player, "Heartbeat of Spring", true)
        .unwrap();
    let ogre = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    let mountain_object = game.permanent_object(mountain).unwrap();
    let heartbeat_object = game.permanent_object(heartbeat).unwrap();
    let ogre_object = game.permanent_object(ogre).unwrap();
    game.state[mountain_object].mana_abilities = vec![ManaAbility {
        mana: Mana::parse("UR"),
    }];
    game.state[heartbeat_object].triggered_mana_abilities[0]
        .predicate
        .any_of = vec![CardPredicate {
        tapped: true,
        ..Default::default()
    }];
    game.state[ogre_object].activated_abilities = vec![ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("UR"),
        tap_source: true,
        effects: vec![Effect::add_mana(Mana::parse("G"))],
        ..Default::default()
    }];
    game.activate_mana_ability(player, ogre, 0).unwrap();
    game.tick().unwrap();
    step_action(
        &mut game,
        Action::TapForMana {
            player,
            permanent: mountain,
        },
    )
    .unwrap();
    assert!(matches!(
        game.state.suspended_decision.as_ref().map(|s| &s.decision),
        Some(Decision::ManaChoice {
            production: ManaProduction::Bonus { .. },
            resume: Some(resume),
            ..
        }) if matches!(resume.as_ref(), Decision::ManaUpfront { permanent, .. } if *permanent == ogre)
    ));
    step_action(&mut game, Action::ChooseMode { player, mode: 1 }).unwrap();
    while game.state.suspended_decision.is_some() {
        assert_eq!(game.action_space().unwrap().actions.len(), 1);
        game.step(0).unwrap();
    }
    assert_eq!(game.pooled_mana(player), Mana::parse("RG"));
    assert!(game.state.permanents[ogre].as_ref().unwrap().tapped);
}

#[test]
fn repeatable_mana_suffix_uses_the_stack() {
    let player = PlayerId(0);
    let mut game = payment_game(345, [("Gray Ogre", 1), ("Forest", 39)]);
    game.keep_opening_hands();
    game.mana_floats[player.0] = ManaFloats::All;
    let permanent = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    let object = game.permanent_object(permanent).unwrap();
    game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        tap_source: true,
        effects: vec![
            Effect::add_mana(Mana::parse("G")),
            Effect::create_tokens("token.clue", 1),
            Effect::untap(ObjectSelector::This),
        ],
        ..Default::default()
    }];
    assert!(!game.characteristics(permanent).activated_abilities[0].is_mana_ability());
    assert!(!game.can_pay_with_mana_abilities(player, &ManaCost::parse("U"), None));
    game.tick().unwrap();

    let activate = Action::ActivateAbility {
        player,
        permanent,
        ability_index: 0,
    };
    assert!(!step_action(&mut game, activate).unwrap());
    assert_eq!(game.state.stack_objects.len(), 1);
    assert_eq!(game.pooled_mana(player), Mana::default());
    assert!(game.state.permanents[permanent].as_ref().unwrap().tapped);
}

#[test]
fn counter_cost_cannot_be_replenished_by_another_counter_only_mana_ability() {
    let green = || vec![Effect::add_mana(Mana::parse("G"))];
    let plus = (CounterKind::PlusOnePlusOne, 1);
    let charge = (CounterKind::Charge, 1);
    for (remove, add) in [(None, plus), (Some(plus), charge), (Some(charge), plus)] {
        let ability = ActivatedAbilityDefinition {
            remove_counters: remove,
            add_counters: Some(add),
            effects: green(),
            ..Default::default()
        };
        assert!(!ability.is_mana_ability());
        assert!(ability.mana_choices().is_none());
    }
    let ability = ActivatedAbilityDefinition {
        remove_counters: Some(plus),
        effects: green(),
        ..Default::default()
    };
    assert!(ability.is_mana_ability());
}

fn counter_replacement_mana_setup(output: Effect) -> (Env, PermanentId) {
    let player = PlayerId(0);
    let caradora = "Caradora, Heart of Alacria";
    let mut env = Env::new(347, false, false);
    env.reset(vec![
        PlayerConfig::new(
            "payer",
            [
                ("Forest".into(), 35),
                (caradora.into(), 1),
                ("Doubling Season".into(), 1),
                ("Gray Ogre".into(), 2),
                ("White Lotus Tile".into(), 1),
            ]
            .into(),
        ),
        PlayerConfig::new("opponent", [("Forest".into(), 40)].into()),
    ])
    .unwrap();
    let game = env.fixture_game_mut();
    game.keep_opening_hands();
    game.scenario_force_battlefield(player, caradora, true)
        .unwrap();
    let season = game
        .scenario_force_battlefield(player, "Doubling Season", true)
        .unwrap();
    let season = game.permanent_object(season).unwrap();
    // Let Doubling Season apply to costs too, so changing the order
    // changes the counter total.
    for effect in &mut game.state[season].replacement_effects {
        if let ReplacementEffect::ModifyCounters { effects_only, .. } = effect {
            *effects_only = false;
        }
    }
    let permanent = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    let object = game.permanent_object(permanent).unwrap();
    game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        tap_source: true,
        add_counters: Some((CounterKind::PlusOnePlusOne, 1)),
        effects: vec![output],
        ..Default::default()
    }];
    game.mana_floats[player.0] = ManaFloats::All;
    (env, permanent)
}

#[test]
fn mana_counter_cost_can_require_replacement_order() {
    let player = PlayerId(0);
    let fixed = Effect::add_mana(Mana::parse("G"));
    let dynamic = Effect::If {
        condition: Condition::ControlsAtLeast {
            count: 1,
            distinct_names: false,
            predicate: CardPredicate {
                min_power: Some(6),
                ..CardPredicate::creature()
            },
        },
        then: vec![Effect::add_mana(Mana::parse("GG"))],
        otherwise: vec![fixed.clone()],
    };
    for (output, depends_on_counters) in [(fixed, false), (dynamic, true)] {
        let (mut env, permanent) = counter_replacement_mana_setup(output);
        let game = env.fixture_game_mut();
        game.tick().unwrap();
        let activate = action_index(
            game,
            Action::ActivateAbility {
                player,
                permanent,
                ability_index: 0,
            },
        );
        env.step(activate as i64).unwrap();

        let game = env.fixture_game_mut();
        assert!(matches!(
            &game.state.suspended_decision.as_ref().unwrap().decision,
            Decision::OrderReplacement { player: chooser, candidates }
                if *chooser == player && candidates.len() == 2
        ));
        assert_eq!(
            game.action_space().unwrap().actions,
            [
                Action::ChooseMode { player, mode: 0 },
                Action::ChooseMode { player, mode: 1 },
            ]
        );
        assert_eq!(game.pooled_mana(player), Mana::default());
        let pending = game.state.deterministic_hash();
        let snapshot = env.snapshot().unwrap();
        let mut totals = Vec::new();
        for mode in [0, 1] {
            let mut restored = snapshot.restore(Default::default()).unwrap();
            let game = restored.fixture_game_mut();
            assert_eq!(game.state.deterministic_hash(), pending);
            let source = game.state.permanents[permanent].as_ref().unwrap();
            assert!(source.tapped);
            assert_eq!(source.counter_count(CounterKind::PlusOnePlusOne), 0);

            restored.step(mode).unwrap();
            let game = restored.fixture_game_mut();
            let counters = game.state.permanents[permanent]
                .as_ref()
                .unwrap()
                .counter_count(CounterKind::PlusOnePlusOne);
            totals.push(counters);
            let mana = if depends_on_counters && counters == 4 {
                Mana::parse("GG")
            } else {
                Mana::parse("G")
            };
            assert!(matches!(
                &game.state.suspended_decision.as_ref().unwrap().decision,
                Decision::ManaChoice { choices, .. } if choices == std::slice::from_ref(&mana)
            ));
            assert_eq!(game.pooled_mana(player), Mana::default());
            restored.step(0).unwrap();
            assert_eq!(restored.fixture_game_mut().pooled_mana(player), mana);
            if mode == 0 {
                env.step(mode).unwrap();
                env.step(0).unwrap();
                assert_eq!(
                    env.selected_witness().unwrap(),
                    restored.selected_witness().unwrap()
                );
            }
        }
        totals.sort_unstable();
        assert_eq!(totals, [3, 4]);
    }
}

#[test]
fn mana_sacrifice_cost_commits_before_counting_output() {
    let player = PlayerId(0);
    for chosen_color in [false, true] {
        let mut game = payment_game(348, [("Forest", 38), ("Gray Ogre", 2)]);
        game.keep_opening_hands();
        game.mana_floats[player.0] = ManaFloats::All;
        let permanent = game
            .scenario_force_battlefield(player, "Gray Ogre", true)
            .unwrap();
        game.scenario_force_battlefield(player, "Gray Ogre", true)
            .unwrap();
        let source = game.state.permanents[permanent].as_mut().unwrap();
        source.chosen = chosen_color.then(|| Arc::new(EntryChoice::Color(Color::Red)));
        let object = source.object;
        let amount = EffectValue::BattlefieldMatching {
            predicate: CardPredicate::creature(),
        };
        let output = if chosen_color {
            Effect::AddOneColorManaValue {
                amount,
                chosen_color: true,
                creature_purposes: Vec::new(),
            }
        } else {
            Effect::AddMana {
                mana: Mana::parse("G"),
                amount,
                until_end_of_combat: false,
            }
        };
        let counter = CounterKind::PlusOnePlusOne;
        game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
            tap_source: true,
            add_counters: Some((counter, 1)),
            sacrifice_source: true,
            effects: vec![output],
            ..Default::default()
        }];
        game.tick().unwrap();
        step_action(
            &mut game,
            Action::ActivateAbility {
                player,
                permanent,
                ability_index: 0,
            },
        )
        .unwrap();
        assert!(game.permanent_object(permanent).is_none());
        assert_eq!(game.object_lki(object).unwrap().counters.get(counter), 1);
        let mana = Mana::parse(if chosen_color { "R" } else { "G" });
        assert!(matches!(
            &game.state.suspended_decision.as_ref().unwrap().decision,
            Decision::ManaChoice { choices, .. } if choices == std::slice::from_ref(&mana)
        ));
        step_action(&mut game, Action::ChooseMode { player, mode: 0 }).unwrap();
        assert_eq!(game.pooled_mana(player), mana);
    }
}

#[test]
fn mana_counter_cost_preserves_enclosing_payment() {
    let player = PlayerId(0);
    for resolving in [false, true] {
        let (mut env, ogre) = counter_replacement_mana_setup(Effect::add_mana(Mana::parse("G")));
        let game = env.fixture_game_mut();
        let ogre_object = game.permanent_object(ogre).unwrap();
        game.state[ogre_object].activated_abilities[0]
            .effects
            .push(Effect::DealDamageToPlayer {
                player: PlayerSelector::You,
                amount: EffectValue::Fixed(1),
            });
        game.state[ogre_object].replacement_effects =
            [DamageTransform::Double, DamageTransform::PreventAll]
                .into_iter()
                .map(|transform| ReplacementEffect::ModifyDamage {
                    source: DamageSource::this(),
                    recipient: DamageRecipient::any(Actor::You),
                    combat: Some(false),
                    transform,
                })
                .collect();
        let outer = game
            .scenario_force_battlefield(player, "White Lotus Tile", true)
            .unwrap();
        let source = game.permanent_object(outer).unwrap();
        let counter = CounterKind::Charge;
        game.state.change_counters(outer, counter, 1);
        game.state[source].activated_abilities = vec![
            ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("G"),
                remove_counters: Some((counter, 1)),
                effects: vec![Effect::add_mana(Mana::parse("RRR"))],
                ..Default::default()
            },
            ActivatedAbilityDefinition {
                remove_counters: Some((counter, 1)),
                effects: vec![Effect::add_mana(Mana::parse("B"))],
                ..Default::default()
            },
            ActivatedAbilityDefinition {
                sacrifice_source: true,
                effects: vec![Effect::add_mana(Mana::parse("B"))],
                ..Default::default()
            },
        ];
        if resolving {
            let mut payment = PaymentProgress::new(
                player,
                vec![
                    CostComponent::mana(ManaCost::parse("2R")),
                    CostComponent::Life(2),
                ],
                Vec::new(),
                Vec::new(),
            );
            payment.committed = true;
            game.continue_resolution(
                EffectFrame::new(player, Vec::new()),
                Some(Decision::Payment(payment)),
            );
            game.tick().unwrap();
        } else {
            cast_only_card(game, player, "Gray Ogre");
        }

        for permanent in [outer, ogre] {
            step_action(
                game,
                Action::ActivateAbility {
                    player,
                    permanent,
                    ability_index: 0,
                },
            )
            .unwrap();
        }
        // The counter batch retains the unpaid caller. The damage suffix
        // also retains that caller through the now-computed ManaChoice.
        for has_output in [false, true] {
            let suspended = game.state.suspended_decision.as_ref().unwrap();
            assert!(matches!(
                suspended.decision,
                Decision::OrderReplacement { .. }
            ));
            assert_eq!(
                suspended
                    .decisions()
                    .any(|decision| matches!(decision, Decision::ManaChoice { .. })),
                has_output,
            );
            let model = game.payment_model(player, None);
            assert!(model
                .sources
                .iter()
                .find(|source| source.permanent == outer)
                .unwrap()
                .abilities
                .is_empty());
            let obligations = game.payment_obligations(player);
            assert!(
                matches!(&obligations[..3], [
                    Obligation::Pay { cost: fee, .. },
                    Obligation::Output { choices, .. },
                    Obligation::Pay { cost: cast, .. }
                ] if fee.cost == ManaCost::parse("G").cost
                    && choices.as_ref() == [Mana::parse("RRR")]
                    && cast.cost == ManaCost::parse("2R").cost
                ),
                "{obligations:?}"
            );
            assert_eq!(
                &obligations[3..],
                if resolving {
                    &[Obligation::PayLife(2)][..]
                } else {
                    &[]
                },
            );
            step_action(game, Action::ChooseMode { player, mode: 0 }).unwrap();
        }

        for _ in 0..2 {
            step_action(game, Action::ChooseMode { player, mode: 0 }).unwrap();
        }
        if resolving {
            step_action(game, Action::PayCost { player }).unwrap();
        }
        assert_eq!(game.pooled_mana(player), Mana::default());
        assert_eq!(
            game.state.players[player.0].life,
            if resolving { 18 } else { 20 }
        );
        assert_eq!(game.state.stack_objects.len(), usize::from(!resolving));
    }
}

#[test]
fn declinable_ward_with_life_allows_floating_mana() {
    let player = PlayerId(0);
    let mut game = payment_game(349, [("Forest", 39), ("Tarnished Citadel", 1)]);
    game.keep_opening_hands();
    game.mana_floats[player.0] = ManaFloats::All;
    let citadel = game
        .scenario_force_battlefield(player, "Tarnished Citadel", true)
        .unwrap();
    let forest = game
        .scenario_force_battlefield(player, "Forest", true)
        .unwrap();
    game.scenario_set_life(player, 4);
    game.state
        .mana_pool_mut(player)
        .add(&Mana::parse("2"), None);
    game.continue_resolution(
        EffectFrame::new(player, Vec::new()),
        Some(Decision::Payment(PaymentProgress::new(
            player,
            vec![
                CostComponent::mana(ManaCost::parse("2")),
                CostComponent::Life(2),
            ],
            Vec::new(),
            Vec::new(),
        ))),
    );
    game.tick().unwrap();
    assert!(game
        .action_space()
        .unwrap()
        .actions
        .contains(&Action::PayCost { player }));
    assert_eq!(game.saved_obligations(player), [Obligation::PayLife(2)]);

    step_action(
        &mut game,
        Action::ActivateAbility {
            player,
            permanent: citadel,
            ability_index: 0,
        },
    )
    .unwrap();
    step_action(&mut game, Action::ChooseMode { player, mode: 1 }).unwrap();

    step_action(
        &mut game,
        Action::TapForMana {
            player,
            permanent: forest,
        },
    )
    .unwrap();
    assert!(!game
        .action_space()
        .unwrap()
        .actions
        .contains(&Action::PayCost { player }));
    step_action(&mut game, Action::Decline { player }).unwrap();
    assert!(game.state.suspended_decision.is_none());
    assert_eq!(game.state.players[player.0].life, 1);
    assert_eq!(game.pooled_mana(player), Mana::parse("2UG"));
}

#[test]
fn pending_mana_activation_reserves_its_counter() {
    let player = PlayerId(0);
    let mut game = payment_game(346, [("Forest", 40)]);
    let permanent = game
        .scenario_force_battlefield(player, "Forest", true)
        .unwrap();
    let object = game.permanent_object(permanent).unwrap();
    let kind = CounterKind::Charge;
    let activation = ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("U"),
        remove_counters: Some((kind, 1)),
        effects: vec![Effect::add_mana(Mana::parse("GG"))],
        ..Default::default()
    };
    game.state[object].activated_abilities = vec![
        activation.clone(),
        ActivatedAbilityDefinition {
            mana_cost: ManaCost::default(),
            remove_counters: Some((kind, 1)),
            effects: vec![Effect::add_mana(Mana::parse("U"))],
            ..Default::default()
        },
        ActivatedAbilityDefinition {
            sacrifice_source: true,
            effects: vec![Effect::add_mana(Mana::parse("U"))],
            ..Default::default()
        },
    ];
    game.state.change_counters(permanent, kind, 1);
    assert!(!game.can_activate_mana_ability(player, permanent, 0));
    *game.state.suspended_decision_mut() = Some(SuspendedResolution {
        frame: EffectFrame::new(player, Vec::new()),
        decision: Decision::ManaUpfront {
            player,
            permanent,
            ability_index: 0,
            tap_remaining: 0,
            exiled: Vec::new(),
            activation: Box::new(ManaUpfrontActivation::new(
                activation.mana_cost.clone(),
                &activation,
            )),
            resume: None,
        },
    });
    assert!(game.payment_model(player, None).sources[0]
        .abilities
        .is_empty());
    assert!(!game.can_activate_mana_ability(player, permanent, 1));
    assert!(!game.can_activate_mana_ability(player, permanent, 2));
    game.state.change_counters(permanent, kind, 1);
    assert!(game.can_activate_mana_ability(player, permanent, 1));
    assert!(!game.can_activate_mana_ability(player, permanent, 2));
}

#[test]
fn sacrificing_treasure_changes_battlefield_mana_conditions() {
    let player = PlayerId(0);
    let mut game = payment_game(342, [("Gray Ogre", 1), ("Forest", 39)]);
    game.keep_opening_hands();
    let treasure = game.create_token("token.treasure", player).unwrap();
    let source = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    let object = game.permanent_object(source).unwrap();
    game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        condition: Some(Condition::ControlsAtLeast {
            count: 1,
            distinct_names: false,
            predicate: CardPredicate::card_type(CardType::Artifact),
        }),
        tap_source: true,
        effects: vec![Effect::add_mana(Mana::parse("G"))],
        ..Default::default()
    }];
    let offers_mana = |game: &Game| {
        let _scan = game.payment_scan();
        game.can_activate_mana_ability(player, source, 0)
    };
    assert!(offers_mana(&game));
    game.activate_mana_ability(player, treasure, 0).unwrap();
    assert!(!offers_mana(&game));
}

/// Gray Ogre with "{T}, exile `count` cards from your graveyard: Add {R}"
/// and `in_graveyard` hand cards moved to the graveyard, at priority in main.
fn graveyard_mana_game(
    count: u8,
    in_graveyard: usize,
) -> (Game, PermanentId, Vec<crate::state::game_object::ObjectId>) {
    let player = PlayerId(0);
    let mut game = payment_game(
        351,
        [
            ("Gray Ogre", 4),
            ("Mountain", 4),
            ("Lightning Bolt", 1),
            ("Think Twice", 1),
            ("Forest", 30),
        ],
    );
    game.keep_opening_hands();
    game.mana_floats[player.0] = ManaFloats::All;
    let ogre = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    let object = game.permanent_object(ogre).unwrap();
    game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        tap_source: true,
        exile_from_graveyard: Some(crate::state::card::GraveyardExileCost {
            predicate: CardPredicate::default(),
            count,
        }),
        effects: vec![Effect::add_mana(Mana::parse("R"))],
        ..Default::default()
    }];
    let graveyard = (0..in_graveyard)
        .map(|_| {
            let card = game.state.zones.zone_objects(ZoneType::Hand, player)[0];
            game.move_object(card, ZoneType::Graveyard)
        })
        .collect();
    game.tick().unwrap();
    (game, ogre, graveyard)
}

#[test]
fn mana_sources_respect_tap_costs_and_activation_prohibitions() {
    let player = PlayerId(0);
    let (mut game, ogre, _) = graveyard_mana_game(1, 1);
    let object = game.permanent_object(ogre).unwrap();
    game.state[object].mana_abilities = vec![ManaAbility {
        mana: Mana::parse("G"),
    }];
    game.state[object]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            sacrifice_source: true,
            effects: vec![Effect::add_mana(Mana::parse("B"))],
            ..Default::default()
        });
    // Green uses the fixed tap, red taps and exiles, black only sacrifices.
    let payable = |game: &Game| {
        ["G", "R", "B"]
            .map(|cost| game.can_pay_with_mana_abilities(player, &ManaCost::parse(cost), None))
    };
    assert_eq!(payable(&game), [true, true, true]);
    game.state.set_tapped(ogre, true);
    assert_eq!(payable(&game), [false, false, true]);
    game.state.set_tapped(ogre, false);
    game.apply_continuous(
        None,
        player,
        [game.affected_permanent(ogre).unwrap()],
        Modification::CantActivateAbilities,
        EffectDuration::EndOfTurn,
    );
    assert_eq!(payable(&game), [false; 3]);
}

#[test]
fn graveyard_exile_cost_keeps_a_mana_ability_off_the_stack() {
    let player = PlayerId(0);
    let (mut game, ogre, graveyard) = graveyard_mana_game(1, 2);
    assert!(game.characteristics(ogre).activated_abilities[0].is_mana_ability());
    let activate = Action::ActivateAbility {
        player,
        permanent: ogre,
        ability_index: 0,
    };
    step_action(&mut game, activate).unwrap();
    // Interchangeable copies are offered once; each offer is a graveyard card.
    let choices = game.action_space().unwrap().actions.clone();
    assert!(!choices.is_empty());
    assert!(choices.iter().all(|action| matches!(
        action,
        Action::SelectCard { object, .. } if graveyard.contains(object)
    )));
    let Action::SelectCard { object: chosen, .. } = choices[0] else {
        unreachable!()
    };
    step_action(&mut game, choices[0].clone()).unwrap();
    while game.state.suspended_decision.is_some() {
        assert_eq!(game.action_space().unwrap().actions.len(), 1);
        game.step(0).unwrap();
    }
    assert!(game.state.stack_objects.is_empty());
    assert_eq!(game.pooled_mana(player), Mana::parse("R"));
    assert!(game.state.permanents[ogre].as_ref().unwrap().tapped);
    assert!(!game.state.zones.is_latest(chosen));
    assert_eq!(
        game.state
            .zones
            .zone_objects(ZoneType::Graveyard, player)
            .len(),
        1
    );
    assert_eq!(
        game.state.zones.zone_objects(ZoneType::Exile, player).len(),
        1
    );
}

#[test]
fn graveyard_exile_mana_ability_needs_the_cards_and_none_is_no_cost() {
    let player = PlayerId(0);
    let activate = |ogre| Action::ActivateAbility {
        player,
        permanent: ogre,
        ability_index: 0,
    };
    let (game, ogre, _) = graveyard_mana_game(2, 1);
    let red = ManaCost::parse("R");
    assert!(!game.can_pay_with_mana_abilities(player, &red, None));
    assert!(!game
        .action_space()
        .unwrap()
        .actions
        .contains(&activate(ogre)));

    let (mut game, ogre, _) = graveyard_mana_game(0, 0);
    assert!(game.can_pay_with_mana_abilities(player, &red, None));
    let ability = &game.characteristics(ogre).activated_abilities[0];
    assert!(ability.is_simple_mana_tap());
    step_action(&mut game, activate(ogre)).unwrap();
    // Only the output choice follows: no graveyard step.
    assert!(matches!(
        game.state.suspended_decision.as_ref().map(|s| &s.decision),
        Some(Decision::ManaChoice { .. })
    ));
    game.step(0).unwrap();
    assert!(game.state.stack_objects.is_empty());
    assert_eq!(game.pooled_mana(player), Mana::parse("R"));
}

#[test]
fn nested_graveyard_mana_ability_leaves_the_callers_reserved_card() {
    let player = PlayerId(0);
    let (mut game, ogre, graveyard) = graveyard_mana_game(1, 2);
    let source = game
        .scenario_force_battlefield(player, "Forest", true)
        .unwrap();
    let object = game.permanent_object(source).unwrap();
    // "{R}, exile a card from your graveyard: You gain 1 life."
    game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("R"),
        exile_from_graveyard: Some(crate::state::card::GraveyardExileCost {
            predicate: CardPredicate::default(),
            count: 1,
        }),
        effects: vec![Effect::gain_life(1)],
        ..Default::default()
    }];
    game.scenario_refresh_priority().unwrap();
    // The Ogre's graveyard-exile mana is the only {R}: the outer activation
    // is offered because the two cards cover both exile costs.
    step_action(
        &mut game,
        Action::ActivateAbility {
            player,
            permanent: source,
            ability_index: 0,
        },
    )
    .unwrap();
    let reserved = game.action_space().unwrap().actions[0].clone();
    let Action::SelectCard {
        object: reserved_card,
        ..
    } = reserved
    else {
        panic!("graveyard choice expected, got {reserved:?}")
    };
    step_action(&mut game, reserved).unwrap();
    let other = graveyard
        .iter()
        .copied()
        .find(|&object| object != reserved_card)
        .unwrap();
    let nested = Action::ActivateAbility {
        player,
        permanent: ogre,
        ability_index: 0,
    };
    assert!(game.action_space().unwrap().actions.contains(&nested));
    step_action(&mut game, nested).unwrap();
    assert_eq!(
        game.action_space().unwrap().actions,
        [Action::SelectCard {
            player,
            object: other,
        }]
    );
    step_action(
        &mut game,
        Action::SelectCard {
            player,
            object: other,
        },
    )
    .unwrap();
    while game.pending_choice.is_some() || game.state.suspended_decision.is_some() {
        let actions = game.action_space().unwrap().actions.clone();
        let index = actions
            .iter()
            .position(|action| matches!(action, Action::PayCost { .. }))
            .or_else(|| {
                actions
                    .iter()
                    .position(|action| matches!(action, Action::ChooseMode { .. }))
            })
            .unwrap_or(0);
        game.step(index).unwrap();
    }
    assert_eq!(game.state.stack_objects.len(), 1);
    assert_eq!(
        game.state.zones.zone_objects(ZoneType::Exile, player).len(),
        2
    );
    assert_eq!(
        game.state
            .zones
            .zone_objects(ZoneType::Graveyard, player)
            .len(),
        0
    );
}

#[test]
fn nested_graveyard_mana_needs_a_card_for_each_exile_cost() {
    let player = PlayerId(0);
    let (mut game, _, _) = graveyard_mana_game(1, 1);
    let source = game
        .scenario_force_battlefield(player, "Forest", true)
        .unwrap();
    let object = game.permanent_object(source).unwrap();
    // "{R}, exile a card from your graveyard: You gain 1 life."
    game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("R"),
        exile_from_graveyard: Some(crate::state::card::GraveyardExileCost {
            predicate: CardPredicate::default(),
            count: 1,
        }),
        effects: vec![Effect::gain_life(1)],
        ..Default::default()
    }];
    game.scenario_refresh_priority().unwrap();
    // One card cannot pay both the outer cost and the Ogre's.
    assert!(!game
        .action_space()
        .unwrap()
        .actions
        .contains(&Action::ActivateAbility {
            player,
            permanent: source,
            ability_index: 0,
        }));
}

/// A mana ability's graveyard picks are part of its decision's context:
/// the source is the ability's permanent, the chosen card is paid "chosen
/// for exile" and listed as pending, and the opponent sees none of it.
#[test]
fn graveyard_mana_picks_are_in_the_decision_context() {
    let player = PlayerId(0);
    let (mut game, ogre, _) = graveyard_mana_game(2, 2);
    step_action(
        &mut game,
        Action::ActivateAbility {
            player,
            permanent: ogre,
            ability_index: 0,
        },
    )
    .unwrap();
    let Some(Action::SelectCard { object: chosen, .. }) =
        game.action_space().unwrap().actions.first().cloned()
    else {
        panic!("a graveyard card to choose");
    };
    step_action(
        &mut game,
        Action::SelectCard {
            player,
            object: chosen,
        },
    )
    .unwrap();
    let name = game.observed_object_name(chosen);
    for game in [game.clone(), game] {
        let context = serde_json::to_value(game.decision_context(player).unwrap()).unwrap();
        assert_eq!(context["source"]["label"], "Gray Ogre", "{context}");
        assert_eq!(
            context["paid"][0]["phrase"],
            format!("{name}, chosen for exile"),
            "{context}"
        );
        assert!(
            context["pending"]
                .as_array()
                .unwrap()
                .iter()
                .any(|line| line.as_str().unwrap().contains(&name)),
            "{context}"
        );
        let other = serde_json::to_value(game.decision_context(PlayerId(1)).unwrap()).unwrap();
        assert!(other.get("paid").is_none(), "{other}");
        assert!(other["source"].is_null(), "{other}");
    }
}

#[test]
fn graveyard_exile_mana_alone_casts_a_spell() {
    let player = PlayerId(0);
    let (mut game, ogre, graveyard) = graveyard_mana_game(1, 1);
    game.mana_floats[player.0] = ManaFloats::Off;
    let bolt = only_card_in_main(&mut game, player, "Lightning Bolt");
    let cast = game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .find(|action| matches!(action, Action::CastSpell { object, .. } if *object == bolt))
        .cloned()
        .expect("Bolt is castable from graveyard-exile mana");
    step_action(&mut game, cast).unwrap();
    for _ in 0..12 {
        if game.pending_choice.is_none() && game.state.suspended_decision.is_none() {
            break;
        }
        let actions = game.action_space().unwrap().actions.clone();
        let index = actions
            .iter()
            .position(|action| {
                matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == ogre)
            })
            .unwrap_or(0);
        game.step(index).unwrap();
    }
    assert_eq!(game.state.stack_objects.len(), 1);
    assert!(game.state.permanents[ogre].as_ref().unwrap().tapped);
    assert!(!game.state.zones.is_latest(graveyard[0]));
    assert_eq!(
        game.state.zones.zone_objects(ZoneType::Exile, player).len(),
        1
    );
}

/// Two Forests, the graveyard-exile Ogre producing {U}, Think Twice in the
/// graveyard beside `others` hand cards, in main with mana floats `floats`.
fn flashback_from_graveyard_mana_game(
    others: usize,
    floats: ManaFloats,
) -> (Game, PermanentId, crate::state::game_object::ObjectId) {
    let player = PlayerId(0);
    let (mut game, ogre, _) = graveyard_mana_game(1, 0);
    game.mana_floats[player.0] = floats;
    let object = game.permanent_object(ogre).unwrap();
    game.state[object].activated_abilities[0].effects = vec![Effect::add_mana(Mana::parse("U"))];
    for _ in 0..2 {
        game.scenario_force_battlefield(player, "Forest", true)
            .unwrap();
    }
    let in_hand = only_card_in_main(&mut game, player, "Think Twice");
    let think_twice = game.move_object(in_hand, ZoneType::Graveyard);
    for _ in 0..others {
        game.scenario_force_card_in_hand(player, "Gray Ogre")
            .unwrap();
        let card = game.state.zones.zone_objects(ZoneType::Hand, player)[0];
        game.move_object(card, ZoneType::Graveyard);
    }
    game.scenario_refresh_priority().unwrap();
    (game, ogre, think_twice)
}

fn casts(game: &Game, spell: crate::state::game_object::ObjectId) -> Option<Action> {
    game.action_space()
        .unwrap()
        .actions
        .iter()
        .find(|action| matches!(action, Action::CastSpell { object, .. } if *object == spell))
        .cloned()
}

#[test]
fn flashback_spell_never_pays_for_itself_with_graveyard_mana() {
    let player = PlayerId(0);
    for floats in [ManaFloats::Off, ManaFloats::All] {
        // Think Twice is the only graveyard card: it cannot fund its own
        // flashback (CR 601.2a), so no cast is offered.
        let (game, _, think_twice) = flashback_from_graveyard_mana_game(0, floats);
        assert_eq!(casts(&game, think_twice), None, "{floats:?}");
    }

    let (mut game, ogre, think_twice) = flashback_from_graveyard_mana_game(1, ManaFloats::Off);
    let other = *game
        .state
        .zones
        .zone_objects(ZoneType::Graveyard, player)
        .iter()
        .find(|object| **object != think_twice)
        .unwrap();
    let cast = casts(&game, think_twice).expect("castable");
    step_action(&mut game, cast).unwrap();
    for _ in 0..16 {
        if game.pending_choice.is_none() && game.state.suspended_decision.is_none() {
            break;
        }
        let actions = game.action_space().unwrap().actions.clone();
        assert!(
            !actions.iter().any(|action| matches!(
                action,
                Action::SelectCard { object, .. } if *object == think_twice
            )),
            "{actions:?}"
        );
        let index = actions
            .iter()
            .position(|action| {
                matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == ogre)
            })
            .unwrap_or(0);
        game.step(index).unwrap();
    }
    assert_eq!(game.state.stack_objects.len(), 1);
    assert!(!game.state.zones.is_latest(other));
    assert_eq!(
        game.state.zones.zone_objects(ZoneType::Exile, player).len(),
        1
    );
}

#[test]
fn reserved_source_offers_no_graveyard_mana() {
    let player = PlayerId(0);
    let (mut game, ogre, _) = graveyard_mana_game(1, 1);
    let mountain = game
        .scenario_force_battlefield(player, "Mountain", true)
        .unwrap();
    let object = game.permanent_object(ogre).unwrap();
    // "{R}, {T}: You gain 1 life."
    game.state[object]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            mana_cost: ManaCost::parse("R"),
            tap_source: true,
            effects: vec![Effect::gain_life(1)],
            ..Default::default()
        });
    game.scenario_refresh_priority().unwrap();
    step_action(
        &mut game,
        Action::ActivateAbility {
            player,
            permanent: ogre,
            ability_index: 1,
        },
    )
    .unwrap();
    let snapshot = game.clone();
    let own_mana = Action::ActivateAbility {
        player,
        permanent: ogre,
        ability_index: 0,
    };
    let actions = game.action_space().unwrap().actions.clone();
    assert!(!actions.contains(&own_mana), "{actions:?}");
    // The Ogre's tap is reserved by its own cost: the Mountain pays.
    let mut game = snapshot;
    for _ in 0..8 {
        if game.pending_choice.is_none() && game.state.suspended_decision.is_none() {
            break;
        }
        let actions = game.action_space().unwrap().actions.clone();
        let index = actions
            .iter()
            .position(|action| {
                matches!(action, Action::TapForMana { permanent, .. } if *permanent == mountain)
            })
            .unwrap_or(0);
        game.step(index).unwrap();
    }
    assert_eq!(game.state.stack_objects.len(), 1);
    assert!(game.state.permanents[mountain].as_ref().unwrap().tapped);
    assert!(game.state.permanents[ogre].as_ref().unwrap().tapped);
}

#[test]
fn tap_dependent_discount_plans_graveyard_mana_natively() {
    let player = PlayerId(0);
    let (mut game, ogre, graveyard) = graveyard_mana_game(1, 1);
    let forest = game
        .scenario_force_battlefield(player, "Forest", true)
        .unwrap();
    let object = game.permanent_object(ogre).unwrap();
    game.state[object]
        .activated_abilities
        .push(forest_discount_mana());
    game.scenario_refresh_priority().unwrap();
    assert!(game.payment_model(player, None).coupled.is_some());
    let actions = game.action_space().unwrap().actions.clone();
    let exile_mana = Action::ActivateAbility {
        player,
        permanent: ogre,
        ability_index: 0,
    };
    assert!(actions.contains(&exile_mana), "{actions:?}");
    step_action(&mut game, exile_mana).unwrap();
    assert_eq!(
        game.action_space().unwrap().actions,
        [Action::SelectCard {
            player,
            object: graveyard[0],
        }]
    );
    step_action(
        &mut game,
        Action::SelectCard {
            player,
            object: graveyard[0],
        },
    )
    .unwrap();
    // The fixture keeps trivial decisions: the one output choice remains.
    step_action(&mut game, Action::ChooseMode { player, mode: 0 }).unwrap();
    assert!(game.pending_choice.is_none() && game.state.suspended_decision.is_none());
    assert_eq!(game.pooled_mana(player), Mana::parse("R"));
    assert!(!game.state.zones.is_latest(graveyard[0]));
    assert!(game.state.permanents[ogre].as_ref().unwrap().tapped);
    assert!(!game.state.permanents[forest].as_ref().unwrap().tapped);
}

/// "{2}: Add {G}{G}. This ability costs {1} less for each tapped Forest you
/// control. Activate only once each turn." Its tap-dependent price couples
/// the payment board.
fn forest_discount_mana() -> ActivatedAbilityDefinition {
    ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("2"),
        once_each_turn: true,
        cost_reduction_per: Some(CardPredicate {
            subtype: Some("Forest".into()),
            tapped: true,
            ..Default::default()
        }),
        effects: vec![Effect::add_mana(Mana::parse("GG"))],
        ..Default::default()
    }
}

/// On a coupled board, an announced graveyard-exile cost offers only the
/// cards that leave the mana ability its own: Hill Giant's "{R}, exile a
/// card from your graveyard: You gain 1 life" beside the Ogre exiling an
/// instant for {R}, with Gray Ogre and Lightning Bolt in the graveyard.
#[test]
fn coupled_board_leaves_the_card_a_graveyard_mana_ability_needs() {
    let player = PlayerId(0);
    let (mut game, ogre, _, cards) = instant_exile_mana_game(
        "R",
        &["Forest"],
        "Teval, Arbiter of Virtue",
        &["Gray Ogre", "Lightning Bolt"],
    );
    let object = game.permanent_object(ogre).unwrap();
    game.state[object]
        .activated_abilities
        .push(forest_discount_mana());
    let giant = game
        .scenario_force_battlefield(player, "Hill Giant", true)
        .unwrap();
    let object = game.permanent_object(giant).unwrap();
    game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("R"),
        exile_from_graveyard: Some(crate::state::card::GraveyardExileCost {
            predicate: CardPredicate::default(),
            count: 1,
        }),
        effects: vec![Effect::gain_life(1)],
        ..Default::default()
    }];
    game.scenario_refresh_priority().unwrap();
    assert!(game.payment_model(player, None).coupled.is_some());
    step_action(
        &mut game,
        Action::ActivateAbility {
            player,
            permanent: giant,
            ability_index: 0,
        },
    )
    .unwrap();
    assert_eq!(offered_cards(&game), [cards[0]]);
    step_action(
        &mut game,
        Action::SelectCard {
            player,
            object: cards[0],
        },
    )
    .unwrap();
    for _ in 0..8 {
        if game.pending_choice.is_none() && game.state.suspended_decision.is_none() {
            break;
        }
        let actions = game.action_space().unwrap().actions.clone();
        assert!(!actions.is_empty());
        let index = actions
            .iter()
            .position(|action| {
                matches!(action, Action::ActivateAbility { permanent, ability_index: 0, .. } if *permanent == ogre)
            })
            .unwrap_or(0);
        game.step(index).unwrap();
    }
    assert_eq!(game.state.stack_objects.len(), 1);
    assert!(cards.iter().all(|card| !game.state.zones.is_latest(*card)));
}

/// A mana ability whose output reads the graveyard it exiles from is priced
/// after the exile: with one instant in the graveyard and a Forest, Gray
/// Ogre ({2}{R}) is castable only when emptying the graveyard yields {R}{R}.
#[test]
fn graveyard_exile_prices_the_output_after_the_exile() {
    let nonempty = Condition::GraveyardAtLeast {
        count: 1,
        predicate: CardPredicate::default(),
    };
    for (then, otherwise, expected) in [("RR", "R", false), ("R", "RR", true)] {
        let (mut game, ogre, spell, cards) =
            instant_exile_mana_game("R", &["Forest"], "Gray Ogre", &["Lightning Bolt"]);
        let object = game.permanent_object(ogre).unwrap();
        game.state[object].activated_abilities[0].effects = vec![Effect::If {
            condition: nonempty.clone(),
            then: vec![Effect::add_mana(Mana::parse(then))],
            otherwise: vec![Effect::add_mana(Mana::parse(otherwise))],
        }];
        game.scenario_refresh_priority().unwrap();
        assert_eq!(castable(&game, spell), expected, "{then} if nonempty");
        if !expected {
            continue;
        }
        let cast = game
            .action_space()
            .unwrap()
            .actions
            .iter()
            .find(|action| matches!(action, Action::CastSpell { object, .. } if *object == spell))
            .cloned()
            .unwrap();
        step_action(&mut game, cast).unwrap();
        for _ in 0..8 {
            if game.pending_choice.is_none() && game.state.suspended_decision.is_none() {
                break;
            }
            let actions = game.action_space().unwrap().actions.clone();
            assert!(!actions.is_empty());
            let index = actions
                .iter()
                .position(|action| {
                    matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == ogre)
                })
                .unwrap_or(0);
            game.step(index).unwrap();
        }
        assert_eq!(game.state.stack_objects.len(), 1);
        assert!(!game.state.zones.is_latest(cards[0]));
    }
}

/// Gray Ogre on the battlefield with "{T}, exile an instant card from your
/// graveyard: Add `output`" as `player`'s only mana source, `extra` in play,
/// `spell` the only card in hand and `graveyard` (card names) in the
/// graveyard, at priority in main.
fn instant_exile_mana_game(
    output: &str,
    extra: &[&str],
    spell: &str,
    graveyard: &[&str],
) -> (
    Game,
    PermanentId,
    crate::state::game_object::ObjectId,
    Vec<crate::state::game_object::ObjectId>,
) {
    let player = PlayerId(0);
    let mut game = payment_game(
        353,
        [
            ("Gray Ogre", 6),
            ("Teval, Arbiter of Virtue", 1),
            ("Feed the Cycle", 1),
            ("Lightning Bolt", 2),
            ("Hill Giant", 4),
            ("Forest", 26),
        ],
    );
    game.keep_opening_hands();
    let ogre = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    let object = game.permanent_object(ogre).unwrap();
    game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        tap_source: true,
        exile_from_graveyard: Some(crate::state::card::GraveyardExileCost {
            predicate: CardPredicate::card_type(CardType::Instant),
            count: 1,
        }),
        effects: vec![Effect::add_mana(Mana::parse(output))],
        ..Default::default()
    }];
    for name in extra {
        game.scenario_force_battlefield(player, name, true).unwrap();
    }
    let spell = only_card_in_main(&mut game, player, spell);
    let graveyard = graveyard
        .iter()
        .map(|name| {
            game.scenario_force_card_in_hand(player, name).unwrap();
            let card = *game
                .state
                .zones
                .zone_objects(ZoneType::Hand, player)
                .iter()
                .find(|object| **object != spell)
                .unwrap();
            game.move_object(card, ZoneType::Graveyard)
        })
        .collect();
    game.scenario_refresh_priority().unwrap();
    (game, ogre, spell, graveyard)
}

fn castable(game: &Game, spell: crate::state::game_object::ObjectId) -> bool {
    game.action_space()
        .unwrap()
        .actions
        .iter()
        .any(|action| matches!(action, Action::CastSpell { object, .. } if *object == spell))
}

fn offered_cards(game: &Game) -> Vec<crate::state::game_object::ObjectId> {
    game.action_space()
        .unwrap()
        .actions
        .iter()
        .filter_map(|action| match action {
            Action::SelectCard { object, .. } => Some(*object),
            _ => None,
        })
        .collect()
}

/// Delve and a mana ability's graveyard exile pay with different cards (CR
/// 601.2h): Gray Ogre ({2}{R}) under Teval, the instant-exiling Ogre its
/// only red source, needs two cards for delve beside the instant.
#[test]
fn delve_leaves_the_card_a_graveyard_mana_ability_needs() {
    let teval = ["Teval, Arbiter of Virtue"];
    for (graveyard, expected) in [
        (&["Lightning Bolt", "Hill Giant"][..], false),
        (&["Hill Giant", "Hill Giant"][..], false),
        (&["Lightning Bolt", "Hill Giant", "Hill Giant"][..], true),
    ] {
        let (game, _, spell, _) = instant_exile_mana_game("R", &teval, "Gray Ogre", graveyard);
        assert_eq!(castable(&game, spell), expected, "{graveyard:?}");
    }

    let player = PlayerId(0);
    let (mut game, ogre, spell, cards) = instant_exile_mana_game(
        "R",
        &teval,
        "Gray Ogre",
        &["Lightning Bolt", "Hill Giant", "Hill Giant"],
    );
    let cast = game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .find(|action| matches!(action, Action::CastSpell { object, .. } if *object == spell))
        .cloned()
        .unwrap();
    step_action(&mut game, cast).unwrap();
    // The Bolt pays the Ogre's exile; only the (interchangeable) Giants are
    // offered to delve.
    for _ in 0..2 {
        let offered = offered_cards(&game);
        assert!(
            offered.len() == 1 && cards[1..].contains(&offered[0]),
            "{offered:?}"
        );
        step_action(
            &mut game,
            Action::SelectCard {
                player,
                object: offered[0],
            },
        )
        .unwrap();
    }
    step_action(
        &mut game,
        Action::ActivateAbility {
            player,
            permanent: ogre,
            ability_index: 0,
        },
    )
    .unwrap();
    for _ in 0..8 {
        if game.pending_choice.is_none() && game.state.suspended_decision.is_none() {
            break;
        }
        game.step(0).unwrap();
    }
    // Gray Ogre and Teval's cast trigger.
    assert_eq!(game.state.stack_objects.len(), 2);
    assert!(cards.iter().all(|card| !game.state.zones.is_latest(*card)));
}

/// Forage's three cards and a mana ability's graveyard exile pay with
/// different cards: Feed the Cycle ({1}{B}) with a Forest and the Ogre
/// exiling an instant for {B} forages the three creatures, never the Bolt.
#[test]
fn forage_leaves_the_card_a_graveyard_mana_ability_needs() {
    let player = PlayerId(0);
    let graveyard = ["Lightning Bolt", "Hill Giant", "Hill Giant", "Hill Giant"];
    let (mut game, ogre, spell, cards) =
        instant_exile_mana_game("B", &["Forest", "Gray Ogre"], "Feed the Cycle", &graveyard);
    assert!(castable(&game, spell));
    let cast = game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .find(|action| matches!(action, Action::CastSpell { object, .. } if *object == spell))
        .cloned()
        .unwrap();
    step_action(&mut game, cast).unwrap();
    let target = game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .find(|action| matches!(action, Action::ChooseTarget { target: Target::Permanent(permanent), .. } if *permanent != ogre))
        .cloned()
        .expect("another Gray Ogre is a target");
    step_action(&mut game, target).unwrap();
    // Forage offers the (interchangeable) creatures; the Bolt pays the Ogre.
    for _ in 0..3 {
        let offered: Vec<_> = offered_cards(&game)
            .into_iter()
            .filter(|object| cards.contains(object))
            .collect();
        assert!(
            offered.len() == 1 && cards[1..].contains(&offered[0]),
            "{offered:?}"
        );
        step_action(
            &mut game,
            Action::SelectCard {
                player,
                object: offered[0],
            },
        )
        .unwrap();
    }
    for _ in 0..8 {
        if game.pending_choice.is_none() && game.state.suspended_decision.is_none() {
            break;
        }
        let actions = game.action_space().unwrap().actions.clone();
        let index = actions
            .iter()
            .position(|action| {
                matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == ogre)
            })
            .unwrap_or(0);
        game.step(index).unwrap();
    }
    assert_eq!(game.state.stack_objects.len(), 1);
    assert!(cards.iter().all(|card| !game.state.zones.is_latest(*card)));
}
