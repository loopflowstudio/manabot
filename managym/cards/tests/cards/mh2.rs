//! Modern Horizons 2 card behavior.

#[test]
fn foundations_5d_vile_entomber() {
    use managym::state::zone::ZoneType;
    crate::assert_required_library_search("Vile Entomber", ZoneType::Graveyard);
}

#[test]
fn cr_606_5_carth_changes_positive_and_negative_loyalty_costs() {
    use crate::support::{
        game::{five_color_setup, set_counters, until_end_of_turn},
        inspect::has_action,
        play::{activate, settle},
    };
    use managym::{
        agent::action::Action,
        state::{
            card::CardType, effect::Modification, game_object::Target, permanent::CounterKind,
        },
    };

    let mut s = five_color_setup(&["Carth the Lion", "Chandra, Flameshaper", "Bear Cub"]);
    s.force_permanent_on_battlefield(0, "Carth the Lion");
    let walker = s.force_permanent_on_battlefield(0, "Chandra, Flameshaper");
    let bear = s.force_permanent_on_battlefield(0, "Bear Cub");
    set_counters(&mut s, walker, CounterKind::Loyalty, 3);
    let mut plus = s.clone();
    activate(&mut plus, walker, 1);
    assert!(plus.choose_target(Target::Permanent(bear)));
    assert_eq!(
        plus.game().state.permanents[walker]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::Loyalty),
        5
    );

    let mut nonplaneswalker = s.clone();
    until_end_of_turn(
        &mut nonplaneswalker,
        walker,
        Modification::SetTypes {
            types: vec![CardType::Artifact],
            subtypes: vec![],
        },
    );
    activate(&mut nonplaneswalker, walker, 1);
    assert!(nonplaneswalker.choose_target(Target::Permanent(bear)));
    assert_eq!(
        nonplaneswalker.game().state.permanents[walker]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::Loyalty),
        4
    );

    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(has_action(
        &s,
        |a| matches!(a, Action::ActivateAbility { permanent, ability_index: 2, .. } if *permanent == walker)
    ));
    activate(&mut s, walker, 2);
    crate::support::play::choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert!(
        s.game().state.permanents[walker].is_none(),
        "the cost removed all three loyalty"
    );
    settle(&mut s);
}
