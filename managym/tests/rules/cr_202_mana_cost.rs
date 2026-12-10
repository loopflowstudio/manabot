//! Printed colors and mana value from mana symbols (CR 202.2–202.3).

use managym::state::{
    card::PrintedCharacteristics,
    mana::{Color, Colors, ManaCost},
};

#[test]
fn cr_202_2a_colored_pips_define_default_colors() {
    for (cost, colors) in [
        ("{2}{W}", Colors::from([Color::White])),
        ("{2}", Colors::default()),
        ("{2}{W}{B}", Colors::from([Color::White, Color::Black])),
    ] {
        let printed = PrintedCharacteristics {
            mana_cost: Some(ManaCost::parse(cost)),
            ..Default::default()
        };
        assert_eq!(printed.colors(), colors);
    }
}

#[test]
fn cr_202_3_mana_value_counts_generic_and_colored_pips() {
    assert_eq!(ManaCost::parse("{3}{U}{U}").mana_value, 5);
}

#[test]
fn cr_202_3f_each_two_color_hybrid_symbol_counts_as_one() {
    assert_eq!(ManaCost::parse("{1}{W/U}{W/U}").mana_value, 3);
}

#[test]
fn cr_202_3b_clone_of_ravager_has_no_mana_cost() {
    use crate::support::{
        game::five_color_setup,
        inspect::{observed, permanent_of},
        play::{cast_clone_as, settle_targeting_opponent},
    };
    use managym::flow::turn::StepKind;

    let mut s = five_color_setup(&["Huntmaster of the Fells", "Clone"]);
    let huntmaster = s.force_permanent_on_battlefield(0, "Huntmaster of the Fells");
    s.advance_to_active_step(1, StepKind::Upkeep);
    settle_targeting_opponent(&mut s);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "3U");
    let clone = cast_clone_as(&mut s, huntmaster);
    let clone = permanent_of(&s, clone).unwrap();
    let copy = observed(&s, clone);
    assert_eq!(s.game().characteristics(clone).name, "Ravager of the Fells");
    assert_eq!(copy.mana_value(), 0);
    assert_eq!(observed(&s, huntmaster).mana_value(), 4);
}

#[test]
fn cr_202_3b_insectile_aberration_copying_ravager_keeps_its_physical_face() {
    use crate::support::{
        game::{five_color_setup, inject_ability, move_card, pin_top},
        inspect::{card_of, observed, offered_cards},
        play::{cast, choose, pass_until, select_card, settle},
    };
    use managym::{
        agent::{
            action::{Action, ActionSpaceKind},
            observation::Observation,
        },
        flow::turn::StepKind,
        state::{
            ability::{Ability, Actor, Effect, ObjectSelector, TargetSpec, TriggerCondition},
            game_object::{PlayerId, Target},
            predicate::CardPredicate,
            zone::ZoneType,
        },
    };

    let mut s = five_color_setup(&[
        "Delver of Secrets",
        "Huntmaster of the Fells",
        "Lightning Bolt",
        "Gray Ogre",
    ]);
    let delver = s.force_permanent_on_battlefield(0, "Delver of Secrets");
    let huntmaster = s.force_permanent_on_battlefield(1, "Huntmaster of the Fells");
    s.advance_to_active_step(1, StepKind::Upkeep);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    settle(&mut s);
    let object = card_of(&s, delver);
    let [top] = pin_top(&mut s, &["Lightning Bolt"]).try_into().unwrap();
    s.advance_to_active_step(0, StepKind::Upkeep);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(offered_cards(&s), [top]);
    let seen = |s: &crate::support::game::Scenario| {
        Observation::for_player(s.game(), PlayerId(1))
            .opponent
            .known_library
            .get(&0)
            .copied()
    };
    assert_eq!(seen(&s), None);
    let mut private = s.clone();
    choose(&mut private, |action| {
        matches!(action, Action::Decline { .. })
    });
    assert_eq!(seen(&private), None);
    assert_eq!(private.game().state[object].name, "Delver of Secrets");

    select_card(&mut s, top);
    settle(&mut s);
    assert_eq!(seen(&s), Some(s.game().state[top].definition_id.0 as u32));
    assert_eq!(s.game().state[object].name, "Insectile Aberration");
    assert_eq!(observed(&s, delver).mana_value(), 1);

    inject_ability(
        &mut s,
        object,
        Ability::Triggered {
            condition: TriggerCondition::casts(Actor::You, CardPredicate::default()),
            intervening_if: None,
            program: vec![Effect::BecomeCopy {
                what: ObjectSelector::This,
                of: ObjectSelector::target(TargetSpec::creature()),
                exceptions: vec![],
                retain_ability: false,
                duration: None,
            }]
            .into(),
        },
    );
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "2R");
    cast(&mut s, "Gray Ogre");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(huntmaster)));
    settle(&mut s);
    assert_eq!(card_of(&s, delver), object);
    assert_eq!(s.game().state[object].name, "Ravager of the Fells");
    let shown = observed(&s, delver);
    assert_eq!(shown.back_face_up, Some(true));
    assert_eq!(shown.mana_value(), 0);

    s.game_mut()
        .transform_permanent(delver, managym::flow::zones::TransformCause::Instruction);
    assert_eq!(s.game().state[object].name, "Ravager of the Fells");
    let shown = observed(&s, delver);
    assert_eq!(shown.back_face_up, Some(false));
    assert_eq!(shown.mana_value(), 0);
    let graveyard = move_card(&mut s, object, ZoneType::Graveyard);
    assert_eq!(s.game().state[graveyard].name, "Delver of Secrets");
}
