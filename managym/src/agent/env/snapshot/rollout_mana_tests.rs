use super::*;
use crate::{
    agent::action::Action,
    flow::{
        decision::{Decision, EffectFrame, ManaProduction},
        payment::{CostComponent, PaymentProgress},
    },
    state::{
        mana::{Mana, ManaCost},
        zone::ZoneType,
    },
};

fn manual_game() -> Env {
    let mut env = Env::new(23, false, false);
    env.reset(GameSetup {
        mana_floats: [ManaFloats::All; 2],
        ..vec![
            PlayerConfig::new("payer", [("Island".into(), 40)].into()),
            PlayerConfig::new("opponent", [("Plains".into(), 40)].into()),
        ]
        .into()
    })
    .unwrap();
    env.game.as_mut().unwrap().keep_opening_hands();
    env
}

fn auto_rollout() -> RestoreOptions {
    RestoreOptions {
        mana_payment: Some([ManaPayment::Auto; 2]),
        external_choosers: true,
        ..Default::default()
    }
}

fn step_offer(env: &mut Env, predicate: impl Fn(&Action) -> bool) {
    let index = env
        .game
        .as_ref()
        .unwrap()
        .action_space()
        .unwrap()
        .actions
        .iter()
        .position(predicate)
        .expect("fixture must offer the action");
    let (_, _, _, truncated, _) = env.step(index as i64).unwrap();
    assert!(!truncated);
}

fn decision(env: &Env) -> Option<&Decision> {
    env.game
        .as_ref()
        .unwrap()
        .state
        .suspended_decision
        .as_ref()
        .map(|state| &state.decision)
}

#[test]
fn rollout_auto_mana_keeps_priority_action_order_with_floats() {
    let mut env = manual_game();
    let game = env.game.as_mut().unwrap();
    let player = game.action_space().unwrap().player.unwrap();
    game.scenario_force_battlefield(player, "Island", true)
        .unwrap();
    game.scenario_refresh_priority().unwrap();
    let root = env.snapshot().unwrap();
    let manual = root.restore(Default::default()).unwrap();
    let auto = root.restore(auto_rollout()).unwrap();
    let space = auto.game.as_ref().unwrap().action_space().unwrap();
    assert_eq!(space.kind, ActionSpaceKind::Priority);
    assert!(space
        .actions
        .iter()
        .any(|a| matches!(a, Action::TapForMana { .. })));
    assert_eq!(Some(space), manual.game.as_ref().unwrap().action_space());
    assert_eq!(auto.state_digest().unwrap(), root.state_digest());
    assert_eq!(
        auto.game.as_ref().unwrap().mana_payment,
        [ManaPayment::Auto; 2]
    );
    assert_eq!(
        env.game.as_ref().unwrap().mana_payment,
        [ManaPayment::Manual; 2]
    );
}

#[test]
fn rollout_auto_mana_preserves_optional_pay_or_decline_and_finishes_spending() {
    let mut env = manual_game();
    let game = env.game.as_mut().unwrap();
    let player = game.action_space().unwrap().player.unwrap();
    let hand_before = game.state.zones.size(ZoneType::Hand, player);
    game.state
        .mana_pool_mut(player)
        .add(&Mana::parse("UUGG"), None);
    game.continue_resolution(
        EffectFrame::new(player, Vec::new()),
        Some(Decision::Payment(PaymentProgress::new(
            player,
            vec![CostComponent::mana(ManaCost::parse("{2}"))],
            vec![crate::state::ability::Effect::draw_cards(1.into())],
            vec![],
        ))),
    );
    game.tick().unwrap();
    let root = env.snapshot().unwrap();
    let mut decline = root.restore(auto_rollout()).unwrap();
    step_offer(&mut decline, |a| matches!(a, Action::Decline { .. }));
    assert_eq!(
        decline
            .game
            .as_ref()
            .unwrap()
            .state
            .zones
            .size(ZoneType::Hand, player),
        hand_before
    );
    let mut pay = root.restore(auto_rollout()).unwrap();
    step_offer(&mut pay, |a| matches!(a, Action::PayCost { .. }));
    assert!(decision(&pay).is_none());
    assert_eq!(
        pay.game
            .as_ref()
            .unwrap()
            .state
            .zones
            .size(ZoneType::Hand, player),
        hand_before + 1
    );
    assert_eq!(env.state_digest().unwrap(), root.state_digest());

    step_offer(&mut env, |a| matches!(a, Action::PayCost { .. }));
    assert!(matches!(decision(&env), Some(Decision::ManaSpend { .. })));
    let spend = env.snapshot().unwrap();
    let mut auto = spend.restore(auto_rollout()).unwrap();
    step_offer(&mut auto, |a| matches!(a, Action::ChooseMode { .. }));
    assert!(decision(&auto).is_none());
    assert_eq!(env.state_digest().unwrap(), spend.state_digest());
}

#[test]
fn rollout_auto_mana_resumes_a_committed_payment_from_its_color_choice() {
    let mut env = manual_game();
    let game = env.game.as_mut().unwrap();
    let player = game.action_space().unwrap().player.unwrap();
    let mut payment = PaymentProgress::new(
        player,
        vec![CostComponent::mana(ManaCost::parse("{1}"))],
        vec![],
        vec![],
    );
    payment.committed = true;
    game.suspend_rule_decision(Decision::ManaChoice {
        player,
        choices: vec![Mana::parse("U"), Mana::parse("G")],
        production: ManaProduction::Output {
            source: None,
            tapped: None,
            then: vec![],
        },
        resume: Some(Box::new(Decision::Payment(payment))),
    });
    game.tick().unwrap();
    assert!(matches!(decision(&env), Some(Decision::ManaChoice { .. })));

    let root = env.snapshot().unwrap();
    let mut auto = root.restore(auto_rollout()).unwrap();
    step_offer(&mut auto, |a| matches!(a, Action::ChooseMode { .. }));
    assert!(decision(&auto).is_none());
    assert!(matches!(decision(&env), Some(Decision::ManaChoice { .. })));
}

#[test]
fn rollout_auto_mana_pays_a_coupled_waterbend_restored_mid_payment() {
    use crate::state::{
        ability::{Condition, Effect, EffectValue, PaymentCost},
        card::{Keyword, Keywords, StaticAbility, StaticKeywordGrant, StaticScope},
    };
    let mut env = Env::new(23, false, false);
    env.reset(GameSetup {
        mana_floats: [ManaFloats::Off; 2],
        ..vec![
            PlayerConfig::new(
                "payer",
                [("Swamp".into(), 20), ("Gray Ogre".into(), 20)].into(),
            ),
            PlayerConfig::new("opponent", [("Plains".into(), 40)].into()),
        ]
        .into()
    })
    .unwrap();
    let game = env.game.as_mut().unwrap();
    game.keep_opening_hands();
    let player = crate::state::game_object::PlayerId(0);
    let stateful = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    let object = game.state.permanents[stateful].as_ref().unwrap().object;
    game.state[object]
        .statics
        .push(StaticAbility::KeywordGrant(StaticKeywordGrant {
            scope: StaticScope::This,
            condition: Some(Condition::UnspentManaAtLeast { count: 6 }),
            keywords: Keywords::of(&[Keyword::Haste]),
        }));
    let swamp = game
        .scenario_force_battlefield(player, "Swamp", true)
        .unwrap();
    for _ in 0..2 {
        game.scenario_force_battlefield(player, "Gray Ogre", true)
            .unwrap();
    }
    game.run_frame(EffectFrame::new(
        player,
        vec![Effect::OptionalPayment {
            cost: Box::new(PaymentCost::waterbend(2)),
            if_paid: vec![Effect::draw_cards(EffectValue::Fixed(2))],
            if_declined: Vec::new(),
        }],
    ));
    game.publish_action_space(game.suspended_decision_action_space().unwrap());
    let hand_before = game.state.zones.size(ZoneType::Hand, player);
    let root = env.snapshot().unwrap();
    let mut auto = root.restore(auto_rollout()).unwrap();
    for _ in 0..8 {
        if decision(&auto).is_none() {
            break;
        }
        step_offer(&mut auto, |a| {
            matches!(a, Action::PayCost { .. } | Action::WaterbendTap { .. })
        });
    }
    assert!(decision(&auto).is_none());
    assert_eq!(
        auto.game
            .as_ref()
            .unwrap()
            .state
            .zones
            .size(ZoneType::Hand, player),
        hand_before + 2
    );
    // Two creatures cover waterbend {2}; the Swamp stays untapped.
    assert!(
        !auto.game.as_ref().unwrap().state.permanents[swamp]
            .as_ref()
            .unwrap()
            .tapped
    );
}
