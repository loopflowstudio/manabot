//! Type lines and single creature-type choices (CR 205, 302.3 and 305.5).

use crate::support::{
    game::five_color_setup,
    inspect::{library_card, permanent_of},
    play::{cast, choose_entry_value, resolve_top, spend_colorless},
};
use managym::state::card::{CardType, CardTypes, PrintedCharacteristics};

#[test]
fn cr_205_3b_302_3_305_5_subtypes_are_separate_entries() {
    let s = five_color_setup(&["Trusty Boomerang"]);
    let mountain = &s.game().state[library_card(&s, 0, "Mountain")];
    let equipment = &s.game().state[library_card(&s, 0, "Trusty Boomerang")];
    let goblin_wizard = PrintedCharacteristics {
        types: CardTypes::new([CardType::Creature]),
        subtypes: vec!["Goblin".into(), "Wizard".into()],
        ..Default::default()
    };
    assert!(mountain.types.is_land() && mountain.has_subtype("Mountain"));
    assert!(mountain.creature_types().is_empty());
    let creature_types = goblin_wizard.creature_types();
    assert!(goblin_wizard.types.is_creature());
    assert!(creature_types.contains("Goblin") && creature_types.contains("Wizard"));
    assert!(!creature_types.contains("Goblin Wizard"));
    assert!(equipment.types.is_artifact() && equipment.has_subtype("Equipment"));
    assert!(equipment.creature_types().is_empty());
}

#[test]
fn cr_205_3e_choose_one_actual_creature_type() {
    let mut s = five_color_setup(&["Adaptive Automaton"]);
    let card = cast(&mut s, "Adaptive Automaton");
    spend_colorless(&mut s);
    resolve_top(&mut s);

    let mut choices = Vec::new();
    let mut scopes = vec![s.clone()];
    while let Some(scope) = scopes.pop() {
        let frame = scope.game().semantic_decision_frame().unwrap();
        for (index, offer) in frame.offers.iter().enumerate() {
            if let Some(choice) = offer.label.strip_prefix("Choose ") {
                choices.push(choice.to_owned());
            } else {
                assert!(offer.label.starts_with("Types "));
                let mut child = scope.clone();
                child.step_action(index);
                scopes.push(child);
            }
        }
    }
    for name in ["Merfolk Wizard", "artifact", "opponent", "Swamp", "truck"] {
        assert!(!choices
            .iter()
            .any(|choice| choice.eq_ignore_ascii_case(name)));
    }
    for name in ["Merfolk", "Wizard"] {
        assert!(choices.iter().any(|choice| choice == name));
        let mut branch = s.clone();
        choose_entry_value(&mut branch, name);
        let permanent = permanent_of(&branch, card).unwrap();
        assert!(branch.game().characteristics(permanent).has_subtype(name));
    }
}

#[test]
fn food_shrine_and_vehicle_are_not_creature_types() {
    use managym::state::subtype::is_creature_type;

    for subtype in ["Food", "Shrine", "Vehicle"] {
        assert!(!is_creature_type(subtype), "{subtype}");
    }
    assert!(is_creature_type("Construct"));
}
