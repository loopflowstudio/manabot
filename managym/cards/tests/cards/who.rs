//! Tests for cards filed in `src/who.rs`, in card order.

use crate::support::{
    game::{five_color_setup, force_new_card_in_hand, inject_ability, Scenario},
    inspect::{counters_of, current_object, permanent_of, zone_of},
    play::{cast_card, choose, resolve_top, settle},
};
use managym::{
    agent::action::Action,
    flow::turn::StepKind,
    state::{
        ability::{Ability, Actor, Effect, ObjectSelector, TriggerCondition, TurnStep},
        card::StaticAbility,
        effect::{Affected, EffectDuration, Modification},
        game_object::{ObjectId, PermanentId, PlayerId, Target},
        permanent::CounterKind,
        zone::ZoneType,
    },
};

/// Cast a Flesh Duplicate from player 0's hand and copy `creature`.
fn duplicate(s: &mut Scenario, creature: PermanentId) -> ObjectId {
    let card = force_new_card_in_hand(s, 0, "Flesh Duplicate");
    cast_card(s, card);
    resolve_top(s);
    assert!(s.choose_target(Target::Permanent(creature)));
    settle(s);
    card
}

fn time_counters(s: &Scenario, card: ObjectId) -> i32 {
    counters_of(
        s,
        permanent_of(s, card).expect("on the battlefield"),
        CounterKind::Time,
    )
}

/// The copiable values' vanishing abilities.
fn vanishing(s: &Scenario, card: ObjectId) -> Vec<StaticAbility> {
    current_object(s, card)
        .statics
        .iter()
        .filter(|ability| matches!(ability, StaticAbility::Vanishing(_)))
        .cloned()
        .collect()
}

/// Run player 0's next upkeep, resolving its triggers.
fn next_upkeep(s: &mut Scenario) {
    s.advance_to_active_step(1, StepKind::Upkeep);
    settle(s);
    s.advance_to_active_step(0, StepKind::Upkeep);
    settle(s);
}

/// CR 702.63a: a copy of a creature without vanishing gains vanishing 3. It
/// enters with three time counters, loses one only in its controller's
/// upkeep, and is sacrificed as the last is removed.
#[test]
fn flesh_duplicate_vanishes_after_three_of_its_controllers_upkeeps() {
    let mut s = five_color_setup(&["Flesh Duplicate", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let flesh = duplicate(&mut s, ogre);
    assert_eq!(current_object(&s, flesh).name, "Gray Ogre");
    assert_eq!(vanishing(&s, flesh), vec![StaticAbility::Vanishing(3)]);
    assert_eq!(time_counters(&s, flesh), 3);

    s.advance_to_active_step(1, StepKind::Upkeep);
    settle(&mut s);
    assert_eq!(time_counters(&s, flesh), 3, "not on an opponent's upkeep");
    s.advance_to_active_step(0, StepKind::Upkeep);
    settle(&mut s);
    assert_eq!(time_counters(&s, flesh), 2);
    next_upkeep(&mut s);
    assert_eq!(time_counters(&s, flesh), 1);
    next_upkeep(&mut s);
    assert_eq!(zone_of(&s, flesh), Some(ZoneType::Graveyard));
    assert_eq!(current_object(&s, flesh).name, "Flesh Duplicate");
    assert!(s.game().state.permanents[ogre].is_some());
}

/// CR 702.63a: removing every remaining time counter at once is the last
/// removal too, and sacrifices it once.
#[test]
fn flesh_duplicate_is_sacrificed_when_another_effect_removes_its_last_counters() {
    let mut s = five_color_setup(&["Flesh Duplicate", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let flesh = duplicate(&mut s, ogre);
    let object = s.game().state.permanents[permanent_of(&s, flesh).unwrap()]
        .as_ref()
        .unwrap()
        .object;
    inject_ability(
        &mut s,
        object,
        Ability::Triggered {
            intervening_if: None,
            condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
            effects: vec![Effect::RemoveAllCounters {
                from: ObjectSelector::This,
                kind: Some(CounterKind::Time),
            }],
        },
    );
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(zone_of(&s, flesh), Some(ZoneType::Graveyard));
}

/// Copying a creature that already has vanishing adds none (Flesh
/// Duplicate's exception, CR 707.9b): a duplicate of a duplicate has one
/// vanishing 3, enters with three counters and loses one per upkeep.
#[test]
fn flesh_duplicate_of_a_flesh_duplicate_keeps_a_single_vanishing() {
    let mut s = five_color_setup(&["Flesh Duplicate", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let first = duplicate(&mut s, ogre);
    let copied = permanent_of(&s, first).unwrap();
    let second = duplicate(&mut s, copied);
    assert_eq!(current_object(&s, second).name, "Gray Ogre");
    assert_eq!(vanishing(&s, second), vec![StaticAbility::Vanishing(3)]);
    assert_eq!(time_counters(&s, second), 3);
    next_upkeep(&mut s);
    assert_eq!(time_counters(&s, first), 2);
    assert_eq!(time_counters(&s, second), 2);
}

/// Vanishing granted by a continuous effect (layer 6) brings both of its
/// triggers (CR 702.63a), each its own ability of the grant.
#[test]
fn granted_vanishing_triggers_are_distinct_abilities_of_the_grant() {
    let mut s = five_color_setup(&["Flesh Duplicate", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let object = s.game().state.permanents[ogre].as_ref().unwrap().object;
    s.game_mut().apply_continuous(
        None,
        PlayerId(0),
        [Affected::Object(object)],
        Modification::GrantStatic(Box::new(StaticAbility::Vanishing(0))),
        EffectDuration::EndOfTurn,
    );
    let characteristics = s.game().characteristics(ogre);
    let granted: Vec<_> = characteristics
        .triggered_abilities
        .iter()
        .filter(|trigger| trigger.acquired.is_some())
        .collect();
    assert_eq!(granted.len(), 2, "upkeep and last-counter triggers");
    let indices: Vec<_> = granted.iter().map(|t| t.ability_index).collect();
    assert_eq!(indices, vec![0, 1]);
}

/// Declining the copy leaves a 0/0 Flesh Duplicate without vanishing, which
/// dies to state-based actions.
#[test]
fn flesh_duplicate_declined_enters_as_itself_and_dies() {
    let mut s = five_color_setup(&["Flesh Duplicate", "Gray Ogre"]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = force_new_card_in_hand(&mut s, 0, "Flesh Duplicate");
    cast_card(&mut s, card);
    resolve_top(&mut s);
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    assert_eq!(current_object(&s, card).name, "Flesh Duplicate");
}
