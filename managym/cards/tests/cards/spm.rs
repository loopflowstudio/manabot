//! Supportive Parents consumes shared taps without summoning-sickness or
//! mana-tap semantics.
use crate::support::inspect::{top_spell, zone_of};
use crate::support::{
    game::{five_color_unfunded_setup, move_to_hand},
    play::command,
};
use managym::{
    agent::{
        action::Action, observation::Observation, observation_encoder::ObservationEncoderConfig,
        observation_rows::InputRows,
    },
    state::{game_object::PlayerId, mana::Mana, zone::ZoneType},
};

/// Two activations pay one spell from four distinct creatures. Each
/// activation's taps commit together before its output exists, the
/// continuation states the unpaid count, and selecting a creature for the
/// cost is not tapping it for mana.
#[test]
fn supportive_parents_repeats_only_with_distinct_shared_creatures() {
    let mut s = five_color_unfunded_setup(&[
        "Supportive Parents",
        "Gray Ogre",
        "Badgermole Cub",
        "Scarecrow Guide",
    ]);
    let first = s.force_permanent_on_battlefield(0, "Supportive Parents");
    let second = s.force_permanent_on_battlefield(0, "Supportive Parents");
    let third = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let fourth = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Badgermole Cub");
    let spell = move_to_hand(&mut s, "Scarecrow Guide");
    s.game_mut().scenario_refresh_priority().unwrap();
    command(
        &mut s,
        |action| matches!(action, Action::CastSpell { object, .. } if *object == spell),
    );
    for (made, (source, taps, color)) in [(first, [first, third], 1), (first, [second, fourth], 3)]
        .into_iter()
        .enumerate()
    {
        command(
            &mut s,
            |action| matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == source),
        );
        for (index, permanent) in taps.into_iter().enumerate() {
            let observation = Observation::for_player(s.game(), PlayerId(0));
            assert_eq!(
                observation.continuation.last().unwrap().mode,
                Some(2 - index)
            );
            InputRows::read(&observation, &ObservationEncoderConfig::default()).unwrap();
            let object = s.game().state.permanents[permanent]
                .as_ref()
                .unwrap()
                .object;
            command(
                &mut s,
                |action| matches!(action, Action::SelectCard { object: selected, .. } if *selected == object),
            );
        }
        // Costs produce no mana; an output waits in the pool until the
        // spell's cost is paid (CR 601.2g-h).
        assert_eq!(s.game().state.players[0].mana_pool.total(), made as u16);
        command(
            &mut s,
            |action| matches!(action, Action::ChooseMode { mode, .. } if *mode == color),
        );
    }
    // Both outputs paid the parent spell. Badgermole Cub adds no green mana.
    assert_eq!(s.game().state.players[0].mana_pool, Mana::default());
    assert_eq!(top_spell(&s).spent.amounts(), [0, 1, 0, 1, 0, 0]);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Stack));
    assert!([first, second, third, fourth]
        .iter()
        .all(|id| s.game().state.permanents[*id].as_ref().unwrap().tapped));
    assert!(!s.action_space().actions.iter().any(|action| matches!(
        action,
        Action::ActivateAbility { permanent, .. } if *permanent == first || *permanent == second
    )));
}

/// Two sources with one other creature have three creatures, not four taps.
#[test]
fn supportive_parents_cannot_double_count_creatures_across_sources() {
    let mut s = five_color_unfunded_setup(&["Supportive Parents", "Gray Ogre", "Scarecrow Guide"]);
    s.force_permanent_on_battlefield(0, "Supportive Parents");
    s.force_permanent_on_battlefield(0, "Supportive Parents");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let spell = move_to_hand(&mut s, "Scarecrow Guide");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|action| matches!(action, Action::CastSpell { object, .. } if *object == spell)));
}

/// The two creatures of one tap cost become tapped together (CR 601.2h,
/// 605.3b): a state trigger never sees exactly one of them tapped (CR 603.8).
#[test]
fn supportive_parents_taps_both_creatures_at_once() {
    use crate::support::{game::inject_ability, inspect::card_of, play::settle};
    use managym::state::{
        ability::{Ability, CompareOp, Condition, Effect, EffectValue, TriggerCondition},
        predicate::CardPredicate,
    };

    let mut s = five_color_unfunded_setup(&["Supportive Parents", "Gray Ogre", "Sol Ring"]);
    let parents = s.force_permanent_on_battlefield(0, "Supportive Parents");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
    let ring_object = card_of(&s, ring);
    inject_ability(
        &mut s,
        ring_object,
        Ability::Triggered {
            condition: TriggerCondition::State(Condition::compare(
                EffectValue::BattlefieldMatching {
                    predicate: CardPredicate {
                        tapped: true,
                        ..CardPredicate::creature()
                    },
                },
                CompareOp::Eq,
                1,
            )),
            intervening_if: None,
            effects: vec![Effect::gain_life(1)],
        },
    );
    s.allow_priority_floats();
    command(
        &mut s,
        |action| matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == parents),
    );
    let tapped = |s: &crate::support::game::Scenario| {
        [parents, ogre]
            .iter()
            .filter(|id| s.game().state.permanents[**id].as_ref().unwrap().tapped)
            .count()
    };
    for permanent in [parents, ogre] {
        assert_eq!(tapped(&s), 0, "a pick waits for the whole cost");
        let object = card_of(&s, permanent);
        command(
            &mut s,
            |action| matches!(action, Action::SelectCard { object: selected, .. } if *selected == object),
        );
    }
    assert_eq!(tapped(&s), 2);
    command(&mut s, |action| matches!(action, Action::ChooseMode { .. }));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 1);
    settle(&mut s);
    assert_eq!(s.life(0), 20);
}
