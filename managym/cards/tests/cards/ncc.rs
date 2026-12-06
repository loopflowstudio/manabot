//! New Capenna Commander behavior through ordinary play.
#[test]
fn named_coil_upkeep_copies_only_another_controlled_nonland() {
    use crate::support::inspect::offered_targets;
    use crate::support::{game::five_color_setup, inspect::card_of, play::settle};
    use managym::flow::turn::StepKind;
    use managym::state::game_object::{PlayerId, Target};
    use managym::state::{
        ability::{Ability, Effect, TriggerCondition, TriggerSubject},
        effect::{Affected, EffectDuration, Modification},
    };
    let mut s = five_color_setup(&["Extravagant Replication", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Extravagant Replication");
    let coil = s
        .game_mut()
        .create_token("token.komas_coil", PlayerId(0))
        .unwrap();
    let clue = s
        .game_mut()
        .create_token("token.clue", PlayerId(0))
        .unwrap();
    s.force_permanent_on_battlefield(0, "Island");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(s.game().state.stack_objects.is_empty() && offered_targets(&s).is_empty());
    s.advance_to_active_step(0, StepKind::Upkeep);
    let targets = offered_targets(&s);
    assert_eq!(targets.len(), 2);
    for candidate in [coil, clue] {
        assert!(targets.contains(&Target::Permanent(candidate)));
    }
    assert!(s.choose_target(Target::Permanent(coil)));
    let object = card_of(&s, coil);
    s.game_mut().apply_continuous(
        None,
        PlayerId(0),
        [Affected::Object(object)],
        Modification::GrantTriggered(Box::new(Ability::Triggered {
            condition: TriggerCondition::dies(TriggerSubject::This),
            intervening_if: None,
            program: vec![Effect::gain_life(3)].into(),
        })),
        EffectDuration::EndOfTurn,
    );
    settle(&mut s);
    let coils = s.battlefield_permanents_named(0, "Koma's Coil");
    assert_eq!(coils.len(), 2);
    for id in coils {
        assert_eq!(
            s.game().characteristics(id).triggered_abilities.len(),
            usize::from(id == coil)
        );
    }
}
