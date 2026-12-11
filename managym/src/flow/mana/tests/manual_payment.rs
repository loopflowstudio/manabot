//! Constructed positions for manual mana activations, their callers and their costs.
mod coupled_boards;

use crate::state::ability::DamageKind;
use crate::state::ability::TriggerCondition;
use crate::state::ability::TriggerSubject;
use crate::state::card::{ManaPaymentAssist, ManaPaymentAssists};
use crate::state::cost_modification::{CostModification, CostSubject};
use crate::state::{ability::PaymentCost, payment::How};
use crate::{
    agent::action::{Action, ActionSpaceKind, AgentError},
    flow::{
        decision::{
            CastOffer, Decision, EffectFrame, ManaProduction, ManaUpfrontActivation, OfferedCards,
            SuspendedResolution,
        },
        game::{ActivationSource, Game, PendingChoice},
        mana::{preview::PaymentPreviewState, Obligation},
        payment::{CostComponent, Operation, Payment, PaymentProgress},
        turn::StepKind,
    },
    state::{
        ability::{
            Actor, Condition, Effect, EffectValue, ObjectSelector, PlayerSelector, TargetSpec,
            TurnCount,
        },
        card::{
            ActivatedAbilityDefinition, ActivationRestrictions, CardType, DamageRecipient,
            DamageSource, DamageTransform, EffectiveActivation, Keyword, ManaAbility,
            ReplacementEffect, SacrificeCost, StaticAbility, StaticScope,
        },
        effect::{EffectDuration, Modification},
        game_object::{PermanentId, PlayerId, Target},
        mana::{Color, Mana, ManaCost},
        permanent::{CounterKind, ValueChoice},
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
    let operation = Operation::activation(
        ActivationSource::Permanent(source),
        0,
        Box::new(game.characteristics(source).activated_abilities[0].clone()),
        0,
    );
    let payment = Payment {
        stage: Default::default(),
        owed: game.cost_components(player, &operation).unwrap(),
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
fn phyrexian_cast_waits_for_the_player_in_auto_mode() {
    let player = PlayerId(0);
    let mut game = payment_game(419, [("Forest", 38), ("Swamp", 1), ("Gray Ogre", 1)]);
    game.keep_opening_hands();
    game.mana_payment[player.0] = ManaPayment::Auto;
    let forest = game
        .scenario_force_battlefield(player, "Forest", true)
        .unwrap();
    let swamp = game
        .scenario_force_battlefield(player, "Swamp", true)
        .unwrap();
    let spell = only_card_in_main(&mut game, player, "Gray Ogre");
    game.state[spell].mana_cost = Some(ManaCost::parse("{1}{B/P}"));
    game.tick().unwrap();
    let cast = game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .find(|action| matches!(action, Action::CastSpell { object, .. } if *object == spell))
        .unwrap()
        .clone();
    step_action(&mut game, cast).unwrap();
    let life = Action::ChooseMode {
        player,
        mode: Color::Black as usize,
    };
    let pay = Action::PayCost { player };
    assert!(game.action_space().unwrap().actions.contains(&life));
    assert!(game.action_space().unwrap().actions.contains(&pay));
    assert_eq!(
        game.action_description(&life).as_deref(),
        Some("Pay 2 life for {B/P}")
    );
    let context = game.decision_context(player).unwrap();
    assert_eq!(context.mana_cost.0.as_deref(), Some("{1}{B/P}"));
    assert_eq!(context.mana_progress.unwrap().remaining, "{1}{B/P}");
    let frame = game.semantic_decision_frame().unwrap();
    let index = game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .position(|action| *action == life)
        .unwrap();
    let preview = game
        .payment_preview(player, frame.revision, &frame.fingerprint, index)
        .unwrap();
    assert_eq!(preview.state, PaymentPreviewState::NotApplicable);
    crate::scene::project(&game).unwrap().admit().unwrap();
    assert_eq!(game.state.players[player.0].life, 20);
    assert!(!game.state.permanents[forest].as_ref().unwrap().tapped);
    assert!(!game.state.permanents[swamp].as_ref().unwrap().tapped);

    let mut mana = game.clone();
    step_action(&mut mana, pay).unwrap();
    assert_eq!(mana.state.players[player.0].life, 20);
    assert!(mana.state.permanents[swamp].as_ref().unwrap().tapped);
    assert!(mana.state.permanents[forest].as_ref().unwrap().tapped);
    let [StackObject::Spell(spell)] = mana.state.stack_objects.as_slice() else {
        panic!("the mana-paid spell should be on the stack");
    };
    assert_eq!(spell.spent.life(), 0);
    assert_eq!(spell.spent.mana().len(), 2);

    step_action(&mut game, life).unwrap();
    assert_eq!(game.state.players[player.0].life, 18);
    assert_ne!(
        game.state.permanents[swamp].as_ref().unwrap().tapped,
        game.state.permanents[forest].as_ref().unwrap().tapped
    );
    let [StackObject::Spell(spell)] = game.state.stack_objects.as_slice() else {
        panic!("the life-paid spell should be on the stack");
    };
    assert_eq!(spell.spent.life(), 2);
    assert_eq!(spell.spent.mana().len(), 1);
}

#[test]
fn phyrexian_cast_counts_a_mana_ability_life_fee() {
    let player = PlayerId(0);
    let mut game = payment_game(
        419,
        [("Forest", 38), ("Sunbaked Canyon", 1), ("Gray Ogre", 1)],
    );
    game.keep_opening_hands();
    let canyon = game
        .scenario_force_battlefield(player, "Sunbaked Canyon", true)
        .unwrap();
    let spell = only_card_in_main(&mut game, player, "Gray Ogre");
    game.state[spell].mana_cost = Some(ManaCost::parse("{W}{B/P}"));
    let cast = |game: &Game| {
        game.action_space()
            .unwrap()
            .actions
            .iter()
            .find(|action| matches!(action, Action::CastSpell { object, .. } if *object == spell))
            .cloned()
    };
    game.state.players[player.0].life = 2;
    game.tick().unwrap();
    assert!(cast(&game).is_none());

    game.state.players[player.0].life = 4;
    game.tick().unwrap();
    let cast = cast(&game).unwrap();
    step_action(&mut game, cast).unwrap();
    let life = Action::ChooseMode {
        player,
        mode: Color::Black as usize,
    };
    step_action(&mut game, life).unwrap();
    assert_eq!(game.state.players[player.0].life, 4);
    step_action(
        &mut game,
        Action::ActivateAbility {
            player,
            permanent: canyon,
            ability_index: 0,
        },
    )
    .unwrap();
    step_action(&mut game, Action::ChooseMode { player, mode: 1 }).unwrap();
    assert_eq!(game.state.players[player.0].life, 1);
}

#[test]
fn resolving_cast_payornot_mana_ability() {
    let player = PlayerId(0);
    let mut game = payment_game(
        419,
        [("Forest", 38), ("Tarnished Citadel", 1), ("Gray Ogre", 1)],
    );
    game.keep_opening_hands();
    game.state.turn.active_player = PlayerId(1);
    game.restart_priority_round();
    game.scenario_clear_hand(player);
    let citadel = game
        .scenario_force_battlefield(player, "Tarnished Citadel", true)
        .unwrap();
    game.scenario_force_card_in_hand(player, "Gray Ogre")
        .unwrap();
    let ogre = game.state.zones.zone_objects(ZoneType::Hand, player)[0];
    game.state
        .mana_pool_mut(player)
        .add(&Mana::parse("2"), None);
    game.continue_resolution(
        EffectFrame::new(player, vec![Effect::gain_life(1)]),
        Some(Decision::CastDuringResolution {
            player,
            offer: CastOffer::new(OfferedCards::Zone(ZoneType::Hand)),
            spends: None,
        }),
    );
    game.tick().unwrap();
    step_action(
        &mut game,
        Action::SelectCard {
            player,
            object: ogre,
        },
    )
    .unwrap();
    let space = game.action_space().unwrap();
    assert_eq!(space.kind, ActionSpaceKind::PayOrNot);
    assert_eq!(space.player, Some(player));
    assert_ne!(game.state.priority.holder, player);

    let activate = Action::ActivateAbility {
        player,
        permanent: citadel,
        ability_index: 0,
    };
    let mut automatic = game.clone();
    automatic.mana_payment[player.0] = ManaPayment::Auto;
    assert_eq!(
        automatic.automatic_payment_action(space).unwrap(),
        Some(activate.clone())
    );

    step_action(&mut game, activate).unwrap();
    step_action(&mut game, Action::ChooseMode { player, mode: 3 }).unwrap();
    automatic.tick().unwrap();

    for game in [game, automatic] {
        assert!(game.pending_choice.is_none());
        assert!(game.state.cast_caller.is_none());
        assert!(matches!(
            game.state.stack_objects.as_slice(),
            [StackObject::Spell(spell)]
                if spell.controller == player && game.state[spell.object].name == "Gray Ogre"
        ));
        assert_eq!(
            game.state.players[player.0].life, 18,
            "Citadel deals 3 and the caller gains 1"
        );
    }
}

#[test]
fn rallier_counts_each_waterbend_or_mana_tap_once_at_priority() {
    let player = PlayerId(0);
    let mut game = payment_game(
        343,
        [
            ("Forest", 38),
            ("Water Tribe Rallier", 1),
            ("Llanowar Elves", 1),
        ],
    );
    game.keep_opening_hands();
    let rallier = game
        .scenario_force_battlefield(player, "Water Tribe Rallier", false)
        .unwrap();
    let elves = game
        .scenario_force_battlefield(player, "Llanowar Elves", true)
        .unwrap();
    game.mana_payment[player.0] = ManaPayment::Auto;
    game.state
        .mana_pool_mut(player)
        .add(&Mana::parse("2"), None);
    game.tick().unwrap();
    let activate = Action::ActivateAbility {
        player,
        permanent: rallier,
        ability_index: 0,
    };
    assert!(!game.action_space().unwrap().actions.contains(&activate));

    game.state
        .mana_pool_mut(player)
        .add(&Mana::parse("1"), None);
    game.scenario_refresh_priority().unwrap();
    step_action(&mut game, activate).unwrap();
    assert!(matches!(
        game.state.stack_objects.last(),
        Some(StackObject::ActivatedAbility(_))
    ));
    assert!(game.live_permanent(rallier).tapped && game.live_permanent(elves).tapped);
    assert_eq!(game.pooled_mana(player), Mana::default());
}

#[test]
fn counted_sacrifices_offer_only_cards_that_can_fund_delve() {
    use crate::state::card::AdditionalCost;

    let player = PlayerId(0);
    let mut game = payment_game(
        343,
        [("Gray Ogre", 4), ("Runeclaw Bear", 4), ("Forest", 32)],
    );
    game.keep_opening_hands();
    let spell = only_card_in_main(&mut game, player, "Gray Ogre");
    let soldier = game.create_token("token.soldier", player).unwrap();
    let token = game.live_permanent(soldier).object;
    let [ogre, bear] = ["Gray Ogre", "Runeclaw Bear"].map(|name| {
        let id = game.scenario_force_battlefield(player, name, true).unwrap();
        game.live_permanent(id).object
    });
    game.state[spell].mana_cost = Some(ManaCost::parse("2"));
    game.state[spell].mana_assists = ManaPaymentAssists::new([ManaPaymentAssist::Delve]);
    game.state[spell].additional_costs =
        vec![AdditionalCost::Pay(PaymentCost::Sacrifice(SacrificeCost {
            predicate: CardPredicate::creature(),
            another: false,
            count: 2,
            attached_to_source: false,
        }))];
    game.scenario_refresh_priority().unwrap();
    let cast = game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .position(|action| matches!(action, Action::CastSpell { object, .. } if *object == spell))
        .unwrap();
    game.step(cast).unwrap();

    let select = |object| Action::SelectCard { player, object };
    assert_eq!(
        game.action_space().unwrap().actions,
        [select(ogre), select(bear)]
    );
    assert!(game.pay_with_object(player, token).is_err());
    step_action(&mut game, select(bear)).unwrap();
    assert_eq!(game.action_space().unwrap().actions, [select(ogre)]);
    assert!(game.pay_with_object(player, bear).is_err());
    step_action(&mut game, select(ogre)).unwrap();
}

#[test]
fn non_x_activation_can_waterbend_before_committing_multiple_sacrifices() {
    let player = PlayerId(0);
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
        costs: vec![PaymentCost::Sacrifice(SacrificeCost {
            predicate: CardPredicate::creature(),
            another: true,
            count: 2,
            attached_to_source: false,
        })],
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

    game.scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    game.scenario_refresh_priority().unwrap();
    assert!(!game.action_space().unwrap().actions.contains(&activate));
    game.scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    game.scenario_refresh_priority().unwrap();
    assert!(game.action_space().unwrap().actions.contains(&activate));
    step_action(&mut game, activate).unwrap();
    let helper = {
        let first = game
            .action_space()
            .unwrap()
            .actions
            .iter()
            .find_map(|action| match action {
                Action::SelectCard { object, .. } => Some(*object),
                _ => None,
            })
            .expect("a first sacrifice is offered");
        step_action(
            &mut game,
            Action::SelectCard {
                player,
                object: first,
            },
        )
        .unwrap();
        let [Action::SelectCard { object: second, .. }] = &game.action_space().unwrap().actions[..]
        else {
            panic!("only the remaining sacrifice should be offered");
        };
        assert_ne!(first, *second);
        let choice = Action::SelectCard {
            player,
            object: *second,
        };
        step_action(&mut game, choice).unwrap();
        game.state
            .permanent_of(first)
            .expect("sacrifice waits for mana")
    };
    let helper_card = game
        .state
        .card_of(game.permanent_object(helper).unwrap())
        .unwrap();
    let tap = Action::WaterbendTap {
        player,
        permanent: helper,
    };
    assert_eq!(game.action_description(&tap), None);
    step_action(&mut game, tap).unwrap();
    while game.pending_choice.is_some() || game.state.suspended_decision.is_some() {
        assert_eq!(game.action_space().unwrap().actions.len(), 1);
        game.step(0).unwrap();
    }
    assert!(matches!(
        game.state.stack_objects.last(),
        Some(StackObject::ActivatedAbility(_))
    ));
    assert_eq!(game.pooled_mana(player), Mana::parse(""));
    assert_eq!(
        game.state.zones.zone_of(game.state.object_of(helper_card)),
        Some(ZoneType::Graveyard)
    );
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
            ObjectSelector::target(TargetSpec::player()),
        );
        let scope = StaticScope::you_control(CardPredicate {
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
        assert_eq!(ability.answers.chosen, [target]);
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
fn phyrexian_mana_fee_leaves_the_saved_callers_life_choice() {
    let player = PlayerId(0);
    for coupled in [false, true] {
        let mut game = payment_game(419, [("Forest", 37), ("Swamp", 1), ("Gray Ogre", 2)]);
        game.keep_opening_hands();
        game.mana_floats[player.0] = ManaFloats::Off;
        let source = game
            .scenario_force_battlefield(player, "Gray Ogre", true)
            .unwrap();
        let swamp = game
            .scenario_force_battlefield(player, "Swamp", true)
            .unwrap();
        let mut costs = vec![PaymentCost::source(How::Tapped)];
        if coupled {
            costs.push(PaymentCost::AddCounters {
                kind: CounterKind::PlusOnePlusOne,
                count: 1,
            });
        }
        let source_object = game.permanent_object(source).unwrap();
        game.state[source_object].activated_abilities = vec![ActivatedAbilityDefinition {
            mana_cost: ManaCost::parse("{B/P}"),
            costs,
            effects: vec![Effect::add_mana(Mana::parse("R"))],
            ..Default::default()
        }];
        assert_eq!(game.payment_model(player, None).coupled.is_some(), coupled);
        let spell = only_card_in_main(&mut game, player, "Gray Ogre");
        game.state[spell].mana_cost = Some(ManaCost::parse("{R}{W/P}"));
        game.tick().unwrap();
        let cast = game
            .action_space()
            .unwrap()
            .actions
            .iter()
            .find(|action| matches!(action, Action::CastSpell { object, .. } if *object == spell))
            .unwrap()
            .clone();
        step_action(&mut game, cast).unwrap();
        step_action(
            &mut game,
            Action::ActivateAbility {
                player,
                permanent: source,
                ability_index: 0,
            },
        )
        .unwrap();
        let fee_life = Action::ChooseMode {
            player,
            mode: Color::Black as usize,
        };
        let pay = Action::PayCost { player };
        assert!(game.action_space().unwrap().actions.contains(&pay));
        assert_eq!(
            game.action_description(&fee_life).as_deref(),
            Some("Pay 2 life for {B/P}")
        );
        assert_eq!(game.state.players[0].life, 20);
        crate::scene::project(&game).unwrap().admit().unwrap();

        for (fee, life_left, swamp_tapped) in [(pay.clone(), 20, true), (fee_life, 18, false)] {
            let mut branch = game.clone();
            step_action(&mut branch, fee).unwrap();
            assert_eq!(branch.state.players[0].life, life_left);
            assert_eq!(
                branch.state.permanents[swamp].as_ref().unwrap().tapped,
                swamp_tapped
            );
            step_action(&mut branch, Action::ChooseMode { player, mode: 0 }).unwrap();
            step_action(
                &mut branch,
                Action::ChooseMode {
                    player,
                    mode: Color::White as usize,
                },
            )
            .unwrap();
            if branch.action_space().unwrap().actions.contains(&pay) {
                step_action(&mut branch, pay.clone()).unwrap();
            }
            assert_eq!(branch.state.players[0].life, life_left - 2);
            let [StackObject::Spell(spell)] = branch.state.stack_objects.as_slice() else {
                panic!("the caller should be on the stack");
            };
            assert_eq!(spell.spent.life(), 2);
            assert_eq!(spell.spent.mana().len(), 1);
        }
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
                costs: vec![PaymentCost::source(How::Tapped)],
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
        cost_modifications: vec![CostModification::reduce(
            CostSubject::This,
            ObjectSelector::each_you_control(powerful.clone()).count(),
        )],
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: vec![Effect::If {
            condition: Box::new(Condition::at_least(
                ObjectSelector::each_you_control(powerful).count(),
                1,
            )),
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
        source: DamageSource::controlled_by(Actor::You),
        recipient: DamageRecipient::player_or_their_permanents(Actor::You),
        kind: DamageKind::Noncombat,
        transform: DamageTransform::add(EffectValue::this_turn_count(
            PlayerSelector::You,
            TurnCount::LifeGained,
        )),
    }];
    game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::Life(2)],
        mana_cost: ManaCost::parse("GGR"),
        effects: vec![Effect::gain_life(1)],
        ..Default::default()
    }];
    let citadel_damage = |game: &Game| {
        let scan = game.shared_payment_sources(player);
        scan.sources
            .iter()
            .find(|source| source.permanent == citadel)
            .unwrap()
            .abilities[0]
            .life_delta
    };
    assert_eq!(citadel_damage(&game), -3);
    let mut fork = game.clone();
    fork.change_life(player, 1);
    assert_eq!(citadel_damage(&fork), -4);
    assert_eq!(citadel_damage(&game), -3);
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
    assert!(game.payment_cache.borrow().coupled.searches > 0);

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
fn fixed_taps_follow_printed_and_temporary_activation_restrictions() {
    use crate::state::card::Restriction::CantActivateAbilities;

    let player = PlayerId(0);
    let mut game = payment_game(490, [("Forest", 40)]);
    game.keep_opening_hands();
    let land = game
        .scenario_force_battlefield(player, "Forest", true)
        .unwrap();
    let object = game.permanent_object(land).unwrap();
    let can_pay =
        |game: &Game| game.can_pay_with_mana_abilities(player, &ManaCost::parse("G"), None);
    assert!(can_pay(&game));
    game.state[object].statics.push(StaticAbility::restriction(
        StaticScope::This,
        CantActivateAbilities,
    ));
    assert!(!can_pay(&game));
    game.state[object].statics.clear();
    assert!(can_pay(&game));
    game.apply_continuous(
        None,
        player,
        [game.affected_permanent(land).unwrap()],
        Modification::Restriction(CantActivateAbilities),
        EffectDuration::EndOfTurn,
    );
    assert!(!can_pay(&game));
    game.end_turn_effects();
    assert!(can_pay(&game));
}

#[test]
fn mana_triggers_keep_battlefield_order_and_read_delayed_bonuses_at_production() {
    use crate::{
        flow::trigger::{DelayedEffects, DelayedTrigger, DelayedTriggerEvent},
        state::{
            ability::{DelayedExpiry, DelayedFrequency},
            game_object::AbilitySource,
        },
    };

    let player = PlayerId(0);
    let mut game = payment_game(490, [("Forest", 38), ("Heartbeat of Spring", 2)]);
    game.keep_opening_hands();
    let land = game
        .scenario_force_battlefield(player, "Forest", true)
        .unwrap();
    let [first, second] = std::array::from_fn(|_| {
        let id = game
            .scenario_force_battlefield(player, "Heartbeat of Spring", true)
            .unwrap();
        game.permanent_object(id).unwrap()
    });
    game.state
        .zones
        .reposition(ZoneType::Battlefield, player, second, 0);
    let tapped = game.tapped_for_mana(player, land);
    let bonuses = |game: &Game| {
        game.production_bonuses(player, &tapped)
            .into_iter()
            .map(|bonus| (bonus.source, bonus.printed_index))
            .collect::<Vec<_>>()
    };
    assert_eq!(bonuses(&game), [(second, Some(0)), (first, Some(0))]);
    assert_eq!(game.producible_mana(player), Mana::parse("GGG"));

    game.phase_out([game.lookup_current_permanent(second).unwrap()]);
    assert_eq!(bonuses(&game), [(first, Some(0))]);
    let can_pay_red =
        |game: &Game| game.can_pay_with_mana_abilities(player, &ManaCost::parse("R"), None);
    assert!(!can_pay_red(&game));
    let board = game.layer_board();
    let land_object = game.permanent_object(land).unwrap();
    game.add_delayed_trigger(DelayedTrigger {
        departed: None,
        source_identity: AbilitySource::exact(land_object),
        controller: player,
        event: DelayedTriggerEvent::Whenever(Box::new(TriggerCondition::TappedForMana {
            subject: TriggerSubject::you_control(CardPredicate::card_type(CardType::Land)),
        })),
        effects: DelayedEffects::new(vec![Effect::add_mana(Mana::parse("R"))]),
        remembered: vec![],
        frequency: DelayedFrequency::Once,
        expiry: DelayedExpiry::Never,
        x: 0,
    });
    assert!(Arc::ptr_eq(&board, &game.layer_board()));
    assert_eq!(bonuses(&game), [(first, Some(0)), (land_object, None)]);
    assert_eq!(game.producible_mana(player), Mana::parse("GGR"));
    assert!(can_pay_red(&game));
    game.phase_out([game.lookup_current_permanent(first).unwrap()]);
    assert_eq!(bonuses(&game), [(land_object, None)]);
    assert!(can_pay_red(&game));
    assert_eq!(game.producible_mana(player), Mana::parse("GR"));
    game.state.delayed_triggers_mut().clear();
    assert!(!can_pay_red(&game));
    assert_eq!(game.producible_mana(player), Mana::parse("G"));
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
        costs: vec![PaymentCost::remove_counters(CounterKind::Trample, 1)],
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
    assert!(game
        .pending_payment(player)
        .unwrap()
        .receipt
        .mana()
        .is_empty());
    assert_eq!(game.pooled_mana(player), Mana::parse("RR"));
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
    assert_eq!(cache.coupled.searches, 1);
    assert!(cache.coupled.states > 0);
    assert!(cache.coupled.memo_hits > 0);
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
    assert_eq!(cache.coupled.searches, 1);
    assert!(
        cache.coupled.states <= 155,
        "{} states",
        cache.coupled.states
    );
    drop(cache);
    assert!(game.can_pay_with_mana_abilities(player, &ManaCost::parse("14"), None));
}

#[test]
fn coupled_payment_skips_sensitive_sources_without_mutators_on_graveyard_shortfall() {
    let player = PlayerId(0);
    let mut game = payment_game(
        352,
        [
            ("Forest", 34),
            ("A Realm Reborn", 1),
            ("Three Tree Mascot", 2),
            ("Kessig Wolfrider", 1),
            ("Gray Ogre", 2),
        ],
    );
    game.keep_opening_hands();
    for name in [
        "A Realm Reborn",
        "Three Tree Mascot",
        "Three Tree Mascot",
        "Gray Ogre",
        "Gray Ogre",
    ] {
        game.scenario_force_battlefield(player, name, true).unwrap();
    }
    let wolfrider = game
        .scenario_force_battlefield(player, "Kessig Wolfrider", true)
        .unwrap();
    let ability = game.characteristics(wolfrider).activated_abilities[0].clone();
    game.payment_cache.borrow_mut().coupled = Default::default();
    assert!(!game.activation_payable(
        player,
        crate::flow::game::ActivationSource::Permanent(wolfrider),
        0,
        &ability,
        0,
    ));
    let cache = game.payment_cache.borrow();
    assert_eq!(cache.coupled.searches, 1);
    assert!(cache.coupled.states <= 4, "{} states", cache.coupled.states);
    drop(cache);
    // A Treasure token sacrifices itself as a mutator, but tokens cannot
    // supply graveyard cards (CR 111.7) so the shortfall still rejects in O(1).
    game.create_token("token.treasure", player).unwrap();
    game.payment_cache.borrow_mut().coupled = Default::default();
    assert!(!game.activation_payable(
        player,
        crate::flow::game::ActivationSource::Permanent(wolfrider),
        0,
        &ability,
        0,
    ));
    let cache = game.payment_cache.borrow();
    assert_eq!(cache.coupled.searches, 1);
    assert!(
        cache.coupled.states <= 4,
        "{} states with Treasure token",
        cache.coupled.states
    );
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
        assert_eq!(game.payment_cache.borrow().coupled.searches, 0, "{first}");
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
        StaticScope::all(CardPredicate {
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
    let Operation::Spell { object, .. } = &game.pending_payment(player).unwrap().operation else {
        panic!("an announced spell");
    };
    crate::scene::tests::check_bonus_mana_choice(
        &game,
        heartbeat_object,
        mountain_object,
        game.state[*object].definition_id,
    );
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
        costs: vec![PaymentCost::source(How::Tapped)],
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
    crate::scene::tests::check_bonus_mana_choice(
        &game,
        heartbeat_object,
        mountain_object,
        game.state[ogre_object].definition_id,
    );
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
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: vec![
            Effect::add_mana(Mana::parse("G")),
            Effect::create_tokens("token.clue", 1),
            Effect::untap(ObjectSelector::This),
        ],
        ..Default::default()
    }];
    assert!(!game.characteristics(permanent).activated_abilities[0].pays_inline());
    assert!(game.characteristics(permanent).activated_abilities[0].is_mana_ability());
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
fn distributed_counter_cost_accepts_more_than_u32_counters() {
    let player = PlayerId(0);
    let mut game = payment_game(347, [("Gray Ogre", 40)]);
    let id = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    let payer = game.state.permanents[id].as_mut().unwrap();
    for kind in [CounterKind::Charge, CounterKind::Quest, CounterKind::Stun] {
        payer.change_counters(kind, i32::MAX);
    }
    let source = payer.object;
    assert!(game.nonmana_parts_payable(
        player,
        source,
        CostComponent::resolving(&PaymentCost::RemoveCounters {
            from: ObjectSelector::each_you_control(CardPredicate::creature()),
            kind: None,
            count: 6
        }),
        None
    ));
}

#[test]
fn counter_cost_cannot_be_replenished_by_another_counter_only_mana_ability() {
    let green = || vec![Effect::add_mana(Mana::parse("G"))];
    let plus = CounterKind::PlusOnePlusOne;
    let charge = CounterKind::Charge;
    let add = |kind| PaymentCost::AddCounters { kind, count: 1 };
    let remove = |kind| PaymentCost::remove_counters(kind, 1);
    for costs in [
        vec![add(plus)],
        vec![remove(plus), add(charge)],
        vec![remove(charge), add(plus)],
    ] {
        let ability = ActivatedAbilityDefinition {
            costs,
            effects: green(),
            ..Default::default()
        };
        assert!(!ability.pays_inline());
        assert!(ability.mana_choices().is_none());
        assert!(ability.is_mana_ability());
    }
    let ability = ActivatedAbilityDefinition {
        costs: vec![remove(plus)],
        effects: green(),
        ..Default::default()
    };
    assert!(ability.pays_inline());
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
        costs: vec![
            PaymentCost::source(How::Tapped),
            PaymentCost::AddCounters {
                kind: CounterKind::PlusOnePlusOne,
                count: 1,
            },
        ],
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
        condition: Box::new(Condition::at_least(
            ObjectSelector::each_you_control(CardPredicate {
                min_power: Some(6),
                ..CardPredicate::creature()
            })
            .count(),
            1,
        )),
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
        source.chosen = chosen_color.then(|| Arc::new(ValueChoice::Color(Color::Red)));
        let object = source.object;
        let amount = ObjectSelector::each_you_control(CardPredicate::creature()).count();
        let output = if chosen_color {
            Effect::AddOneColorManaValue {
                amount,
                chosen_color: true,
                restriction: None,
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
            costs: vec![
                PaymentCost::source(How::Tapped),
                PaymentCost::source(How::Sacrificed),
                PaymentCost::AddCounters {
                    kind: counter,
                    count: 1,
                },
            ],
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
            .push(Effect::deal_damage(1, ObjectSelector::you()));
        game.state[ogre_object].replacement_effects =
            [DamageTransform::Double, DamageTransform::PreventAll]
                .into_iter()
                .map(|transform| ReplacementEffect::ModifyDamage {
                    source: DamageSource::This,
                    recipient: DamageRecipient::player_or_their_permanents(Actor::You),
                    kind: DamageKind::Noncombat,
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
                costs: vec![PaymentCost::remove_counters(counter, 1)],
                mana_cost: ManaCost::parse("G"),
                effects: vec![Effect::add_mana(Mana::parse("RRR"))],
                ..Default::default()
            },
            ActivatedAbilityDefinition {
                costs: vec![PaymentCost::remove_counters(counter, 1)],
                effects: vec![Effect::add_mana(Mana::parse("B"))],
                ..Default::default()
            },
            ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Sacrificed)],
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
            let life = [Obligation::PayLife(2.into())];
            assert_eq!(&obligations[3..], if resolving { &life[..] } else { &[] });
            step_action(game, Action::ChooseMode { player, mode: 0 }).unwrap();
        }

        for _ in 0..2 {
            step_action(game, Action::ChooseMode { player, mode: 0 }).unwrap();
        }
        if resolving || game.pending_choice.is_some() {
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
    assert_eq!(
        game.saved_obligations(player),
        [Obligation::PayLife(2.into())]
    );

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
fn chosen_mana_sacrifice_rejects_reserved_and_stale_objects() {
    let player = PlayerId(0);
    let mut game = payment_game(
        343,
        [("Gray Ogre", 3), ("Runeclaw Bear", 1), ("Forest", 36)],
    );
    let [source, leaving, tapped] = std::array::from_fn(|_| {
        game.scenario_force_battlefield(player, "Gray Ogre", true)
            .unwrap()
    });
    let source_object = game.permanent_object(source).unwrap();
    assert!(game.tap_permanent(tapped, false));
    let reserved = game.permanent_object(tapped).unwrap();
    let stale = game.permanent_object(leaving).unwrap();
    let exiled = game.move_object(stale, ZoneType::Exile);
    let returned = game.move_object(exiled, ZoneType::Battlefield);
    let bear = game
        .scenario_force_battlefield(player, "Runeclaw Bear", true)
        .unwrap();
    let other_name = game.permanent_object(bear).unwrap();
    game.state[source_object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::Sacrifice(SacrificeCost {
            predicate: CardPredicate::namesake(),
            another: true,
            count: 2,
            attached_to_source: false,
        })],
        effects: vec![Effect::add_mana(Mana::parse("R"))],
        ..Default::default()
    }];
    game.begin_mana_activation(player, source, 0);
    let select = |object| Action::SelectCard { player, object };
    assert_eq!(
        game.mana_chosen_cost_actions(player, None),
        [select(reserved), select(returned)]
    );
    game.execute_decision_action(&select(reserved)).unwrap();
    // The last sacrifice settles the zero-mana fee on its fork.
    let source_models = game.payment_cache.borrow().coupled.source_models;
    assert!(source_models > 0, "choosing two sacrifices needs sources");
    assert_eq!(
        game.mana_chosen_cost_actions(player, None),
        [select(returned)]
    );
    assert_eq!(
        game.payment_cache.borrow().coupled.source_models,
        source_models
    );

    let before = game.state.deterministic_hash();
    for invalid in [source_object, reserved, stale, other_name] {
        let error = game.execute_decision_action(&select(invalid)).unwrap_err();
        assert_eq!(error.0, "illegal mana cost selection");
        assert_eq!(game.state.deterministic_hash(), before);
    }
    game.execute_decision_action(&select(returned)).unwrap();
    assert!(game.state.permanent_of(reserved).is_none());
    assert!(game.state.permanent_of(returned).is_none());
}

#[test]
fn chosen_mana_tap_must_leave_the_activation_fee_payable() {
    let player = PlayerId(0);
    let mut game = payment_game(343, [("Gray Ogre", 1), ("Island", 1), ("Forest", 38)]);
    game.mana_floats[player.0] = ManaFloats::All;
    let [source, island, forest] = ["Gray Ogre", "Island", "Forest"]
        .map(|name| game.scenario_force_battlefield(player, name, true).unwrap());
    let source_object = game.permanent_object(source).unwrap();
    game.state[source_object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::tap(
            CardPredicate::card_type(CardType::Land),
            1,
        )],
        mana_cost: ManaCost::parse("G"),
        effects: vec![Effect::add_mana(Mana::parse("R"))],
        ..Default::default()
    }];
    game.begin_mana_activation(player, source, 0);
    let select = |permanent| Action::SelectCard {
        player,
        object: game.permanent_object(permanent).unwrap(),
    };
    let (unpayable, payable) = (select(forest), select(island));
    assert_eq!(
        game.mana_chosen_cost_actions(player, None),
        [payable.clone()]
    );
    assert!(game.execute_decision_action(&unpayable).is_err());
    game.execute_decision_action(&payable).unwrap();
    assert!(!game.live_permanent(island).tapped);
    assert!(!game.live_permanent(forest).tapped);
    assert_eq!(game.pooled_mana(player), Mana::default());

    game.execute_decision_action(&Action::PayCost { player })
        .unwrap();
    assert!(game.live_permanent(island).tapped);
    assert!(game.live_permanent(forest).tapped);
    game.execute_decision_action(&Action::ChooseMode { player, mode: 0 })
        .unwrap();
    assert_eq!(game.pooled_mana(player), Mana::parse("R"));
}

/// CR 602.5b — a mana ability keeps its used mark when an earlier nonmana
/// ability is lost and it moves up the list.
#[test]
fn spent_mana_ability_stays_spent_after_losing_nonmana_abilities() {
    use crate::state::effect::{Affected, EffectDuration, Modification};

    let player = PlayerId(0);
    for (once_each_turn, once_only) in [(true, false), (false, true)] {
        let mut game = payment_game(491, [("Forest", 36), ("Gray Ogre", 4)]);
        game.keep_opening_hands();
        game.state.turn.active_player = player;
        let ogre = game
            .scenario_force_battlefield(player, "Gray Ogre", true)
            .unwrap();
        let object = game.permanent_object(ogre).unwrap();
        let restrictions = ActivationRestrictions {
            once_each_turn,
            once_only,
            ..Default::default()
        };
        game.state[object].activated_abilities =
            [Effect::gain_life(1), Effect::add_mana(Mana::parse("U"))]
                .map(|effect| ActivatedAbilityDefinition {
                    restrictions: restrictions.clone(),
                    effects: vec![effect],
                    ..Default::default()
                })
                .to_vec();
        let view = game.characteristics(ogre);
        game.record_activation(ogre, &view.activated_abilities[1]);
        game.apply_continuous(
            None,
            player,
            [Affected::Object(object)],
            Modification::LoseNonManaAbilities,
            EffectDuration::EndOfTurn,
        );

        let view = game.characteristics(ogre);
        assert_eq!(view.activated_abilities.len(), 1);
        let permanent = game.state.permanents[ogre].as_ref().unwrap();
        assert!(game.activation_used(
            permanent,
            &view.activated_abilities[0],
            game.activation_limits(player),
        ));
    }
}

#[test]
fn mana_activation_use_step_and_stack_invalidate_sources_at_equal_revisions() {
    use crate::flow::turn::PhaseKind;

    let player = PlayerId(0);
    let mut game = payment_game(490, [("Forest", 36), ("Gray Ogre", 4)]);
    game.keep_opening_hands();
    game.state.turn.active_player = player;
    game.state.turn.current_phase = PhaseKind::PrecombatMain as usize;
    game.state.turn.current_step = 0;
    let ogre = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    let object = game.permanent_object(ogre).unwrap();
    let ability = ActivatedAbilityDefinition {
        restrictions: ActivationRestrictions {
            once_each_turn: true,
            sorcery_timing: true,
            ..Default::default()
        },
        effects: vec![Effect::add_mana(Mana::parse("U"))],
        ..Default::default()
    };
    game.state[object].activated_abilities = vec![ability.clone()];
    let blue = |game: &Game| {
        assert_eq!(
            *game.shared_payment_sources(player).sources,
            game.payment_sources(player)
        );
        game.can_pay_with_mana_abilities(player, &ManaCost::parse("U"), None)
    };
    assert!(blue(&game));

    let mut fork = game.clone();
    fork.record_activation(ogre, &EffectiveActivation::printed(0, ability));
    assert!(!blue(&fork));
    assert!(blue(&game));
    let mut fork = game.clone();
    fork.state.advance_step_from(0, &mut Default::default());
    assert!(!blue(&fork));
    // Only the step moved: the layer board's other inputs didn't.
    let mut stepped = game.state.revisions();
    stepped.speed_and_step += 1;
    assert_eq!(stepped, fork.state.revisions());

    game.scenario_clear_hand(player);
    game.scenario_force_card_in_hand(player, "Gray Ogre")
        .unwrap();
    let spell = game.state.zones.zone_objects(ZoneType::Hand, player)[0];
    game.push_spell_to_stack(
        game.latest_appearance(spell).unwrap(),
        player,
        Default::default(),
        Default::default(),
    )
    .unwrap();
    assert!(!blue(&game));
    let revisions = game.state.revisions();
    game.state.stack_objects_mut().pop().unwrap();
    assert!(blue(&game));
    assert_eq!(game.state.revisions(), revisions);
}

#[test]
fn tap_ceiling_rejects_a_shortfall_before_indexing_and_keeps_the_boundary_payable() {
    let player = PlayerId(0);
    let mut game = payment_game(490, [("Mountain", 39), ("Gray Ogre", 1)]);
    let [land, _] = ["Mountain", "Gray Ogre"]
        .map(|name| game.scenario_force_battlefield(player, name, true).unwrap());
    let object = game.permanent_object(land).unwrap();
    game.state[object].mana_abilities = vec![ManaAbility {
        mana: Mana::parse("RR"),
    }];
    // The land's two modes compete for the same tap. The Ogre can waterbend.
    game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: vec![Effect::add_mana(Mana::parse("UUU"))],
        ..Default::default()
    }];
    let pool = Mana::parse("W");
    let payable = |cost, split| {
        let owed = super::waterbend(&ManaCost::parse(cost), split);
        game.payment_model(player, None)
            .payable(super::PaymentQuery::new(&pool, &owed))
    };
    assert!(!payable("2UUUW", 1));
    assert!(game.shared_payment_sources(player).supply.get().is_none());
    assert!(payable("1UUUW", 1));
    assert!(!payable("1RRUW", 1));
}

#[test]
fn summoning_sick_sources_can_waterbend_or_pay_a_nontap_mana_cost() {
    let player = PlayerId(0);
    let mut game = payment_game(
        490,
        [("Forest", 38), ("Gray Ogre", 1), ("Instant Ramen", 1)],
    );
    let [ogre, ramen, _land] = ["Gray Ogre", "Instant Ramen", "Forest"].map(|name| {
        game.scenario_force_battlefield(player, name, false)
            .unwrap()
    });
    let object = game.permanent_object(ogre).unwrap();
    game.state[object].activated_abilities = vec![
        ActivatedAbilityDefinition {
            costs: vec![PaymentCost::source(How::Tapped)],
            effects: vec![Effect::add_mana(Mana::parse("U"))],
            ..Default::default()
        },
        ActivatedAbilityDefinition {
            costs: vec![PaymentCost::source(How::Sacrificed)],
            effects: vec![Effect::add_mana(Mana::parse("R"))],
            ..Default::default()
        },
    ];
    assert_eq!(game.waterbend_candidates(player), [ogre, ramen]);
    assert!(!game.can_pay_with_mana_abilities(player, &ManaCost::parse("U"), None));
    assert!(game.can_pay_with_mana_abilities(player, &ManaCost::parse("R"), None));
    game.state.clear_summoning_sickness(ogre);
    assert!(game.can_pay_with_mana_abilities(player, &ManaCost::parse("U"), None));
    game.state.tap(ogre);
    assert_eq!(game.waterbend_candidates(player), [ramen]);
    assert!(!game.can_pay_with_mana_abilities(player, &ManaCost::parse("U"), None));
    assert!(game.can_pay_with_mana_abilities(player, &ManaCost::parse("R"), None));
}

#[test]
fn colored_cost_with_improvise_and_reserved_tap_reuses_scan_supply() {
    use crate::flow::payment::{CostPermissionContext, Help};

    let player = PlayerId(0);
    let mut game = payment_game(343, [("Mountain", 39), ("Instant Ramen", 1)]);
    let [mountain, ramen] = ["Mountain", "Instant Ramen"]
        .map(|name| game.scenario_force_battlefield(player, name, true).unwrap());
    let permissions = CostPermissionContext::from_help(Help {
        improvise: true,
        ..Help::default()
    });
    let pool = Mana::default();
    let red = ManaCost::parse("R");
    // Ramen is not a mana source. Reserving the Mountain leaves no way to
    // pay red, even though the spell has improvise.
    assert!(!game.payable_with_help(
        player,
        &pool,
        &red,
        permissions.with_reserved_tap(Some(mountain)),
    ));
    assert!(game.state.payment_sources[player.0]
        .get()
        .unwrap()
        .supply
        .get()
        .is_some());
    assert!(game.payable_with_help(player, &pool, &red, permissions));
    let generic_and_red = ManaCost::parse("1R");
    assert!(game.payable_with_help(player, &pool, &generic_and_red, permissions));
    assert!(!game.payable_with_help(
        player,
        &pool,
        &generic_and_red,
        permissions.with_reserved_tap(Some(ramen)),
    ));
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
        costs: vec![PaymentCost::remove_counters(kind, 1)],
        mana_cost: ManaCost::parse("U"),
        effects: vec![Effect::add_mana(Mana::parse("GG"))],
        ..Default::default()
    };
    game.state[object].activated_abilities = vec![
        activation.clone(),
        ActivatedAbilityDefinition {
            costs: vec![PaymentCost::remove_counters(kind, 1)],
            mana_cost: ManaCost::default(),
            effects: vec![Effect::add_mana(Mana::parse("U"))],
            ..Default::default()
        },
        ActivatedAbilityDefinition {
            costs: vec![PaymentCost::source(How::Sacrificed)],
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
            sacrifice_remaining: 0,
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
        restrictions: ActivationRestrictions {
            condition: Some(
                Condition::at_least(
                    ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Artifact))
                        .count(),
                    1,
                )
                .into(),
            ),
            ..Default::default()
        },
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: vec![Effect::add_mana(Mana::parse("G"))],
        ..Default::default()
    }];
    let offers_mana = |game: &Game| game.can_activate_mana_ability(player, source, 0);
    assert!(offers_mana(&game));
    game.activate_mana_ability(player, treasure, 0).unwrap();
    assert!(!offers_mana(&game));
}

/// A mana ability activated while paying for a spell is its own pending cost
/// (CR 605.3a): the acting player's decision context names the mana source,
/// its fee and its chosen taps, with the spell kept as its caller. The
/// opponent sees only the waiting view, and both survive snapshot/restore.
#[test]
fn active_mana_upfront_decision_context_uses_mana_frame_and_keeps_spell_caller_across_snapshot() {
    use crate::agent::continuation::{kind, obligation};
    use crate::state::card::TapCost;
    use crate::state::payment::Toward;

    let player = PlayerId(0);
    let opponent = PlayerId(1);
    let mut env = Env::new(351, false, false);
    env.reset(vec![
        PlayerConfig::new(
            "payer",
            [("Mountain".into(), 34), ("Gray Ogre".into(), 6)].into(),
        ),
        PlayerConfig::new("opponent", [("Forest".into(), 40)].into()),
    ])
    .unwrap();
    let game = env.fixture_game_mut();
    game.keep_opening_hands();
    game.mana_floats[player.0] = ManaFloats::All;
    let source = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    let helpers = [(); 2].map(|_| {
        game.scenario_force_battlefield(player, "Gray Ogre", true)
            .unwrap()
    });
    game.scenario_force_battlefield(player, "Mountain", true)
        .unwrap();
    let source_object = game.permanent_object(source).unwrap();
    game.state[source_object].activated_abilities = vec![ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("{R}"),
        costs: vec![PaymentCost::Tap(
            TapCost {
                predicate: CardPredicate {
                    card_type: Some(CardType::Creature),
                    ..Default::default()
                },
                count: 2,
                another: false,
            },
            Toward::Printed,
        )],
        effects: vec![Effect::add_mana(Mana::parse("RRR"))],
        ..Default::default()
    }];
    cast_only_card(game, player, "Gray Ogre");
    assert!(matches!(
        game.pending_choice,
        Some(PendingChoice::Pay { .. })
    ));
    let spell = game.state.stack_objects[0].source_object().unwrap();
    step_action(
        game,
        Action::ActivateAbility {
            player,
            permanent: source,
            ability_index: 0,
        },
    )
    .unwrap();
    let tapped = game.permanent_object(helpers[0]).unwrap();
    step_action(
        game,
        Action::SelectCard {
            player,
            object: tapped,
        },
    )
    .unwrap();
    assert!(matches!(
        game.state.suspended_decision.as_ref().unwrap().decision,
        Decision::ManaUpfront {
            tap_remaining: 1,
            ..
        }
    ));

    let expect = |game: &Game| {
        let acting = game.decision_context(player).unwrap();
        assert_eq!(acting.stage, "tap_payment");
        let shown = acting.source.0.as_ref().unwrap();
        let shown_as = |object| game.object_reference(object, player).object;
        assert_eq!(Some(shown.display_id as _), shown_as(source_object));
        assert_eq!(acting.mana_cost.0.as_deref(), Some("{R}"));
        assert_eq!(acting.announcing, None);
        let paid: Vec<_> = acting
            .paid
            .iter()
            .map(|paid| Some(paid.object.as_ref().unwrap().display_id as _))
            .collect();
        assert_eq!(paid, [shown_as(tapped)]);

        let frames = game.build_continuation_frames(player, true);
        let mana = frames
            .iter()
            .position(|frame| {
                frame.kind == kind::OBLIGATION && frame.decision == obligation::MANA_UPFRONT
            })
            .unwrap();
        // The activation's own (empty) effect frame sits between the mana
        // obligation and the spell announcement it pays toward.
        let mut caller = &frames[mana];
        while caller.kind != kind::ANNOUNCEMENT {
            caller = &frames[caller.parent.expect("mana frame keeps its spell caller")];
        }
        assert_eq!(caller.source.object, shown_as(spell));

        let waiting = game.decision_context(opponent).unwrap();
        assert!(waiting.instruction.starts_with("Waiting for Seat 1."));
        assert!(waiting.source.0.is_none());
        assert!(waiting.paid.is_empty());
        assert!(waiting.mana_cost.0.is_none());
        (
            serde_json::to_string(&acting).unwrap(),
            serde_json::to_string(&waiting).unwrap(),
            frames,
        )
    };
    let live = expect(env.fixture_game_mut());
    let mut restored = env.snapshot().unwrap().restore(Default::default()).unwrap();
    assert_eq!(expect(restored.fixture_game_mut()), live);

    // Paying the fee keeps the mana frame and adds its spent mana.
    for branch in [&mut env, &mut restored] {
        let game = branch.fixture_game_mut();
        let other = game.permanent_object(helpers[1]).unwrap();
        step_action(
            game,
            Action::SelectCard {
                player,
                object: other,
            },
        )
        .unwrap();
        let context = game.decision_context(player).unwrap();
        assert_eq!(
            Some(context.source.0.unwrap().display_id as _),
            game.object_reference(source_object, player).object
        );
        assert!(context.paid.len() >= 2, "{:?}", context.paid);
    }
}

#[test]
fn opposing_equip_alternative_leaves_life_paying_sources_on_the_pure_solver() {
    let (payer, kili_owner) = (PlayerId(0), PlayerId(1));
    let mut game = Game::new(
        vec![
            PlayerConfig::new(
                "payer",
                [
                    ("Plains".into(), 36),
                    ("Forest".into(), 1),
                    ("Mountain".into(), 1),
                    ("Voldaren Estate".into(), 1),
                    ("Dwarven Mauler".into(), 1),
                ]
                .into(),
            ),
            PlayerConfig::new(
                "opponent",
                [("Plains".into(), 39), ("Kíli the Resourceful".into(), 1)].into(),
            ),
        ],
        352,
        false,
    );
    game.keep_opening_hands();
    let mut lands = Vec::new();
    for name in ["Forest", "Mountain", "Voldaren Estate"] {
        lands.push(game.scenario_force_battlefield(payer, name, true).unwrap());
    }
    game.scenario_force_battlefield(kili_owner, "Kíli the Resourceful", true)
        .unwrap();
    cast_only_card(&mut game, payer, "Dwarven Mauler");

    // Kíli prices only equip abilities, which no mana payment activates, so
    // Voldaren Estate's life payment cannot change it; only the Mountain pays {R}.
    let taps: Vec<_> = game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .filter_map(|action| match action {
            Action::TapForMana { permanent, .. } => Some(*permanent),
            _ => None,
        })
        .collect();
    assert_eq!(taps, vec![lands[1]]);
}
