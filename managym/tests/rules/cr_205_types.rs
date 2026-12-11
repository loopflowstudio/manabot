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
    for name in [
        "Merfolk Wizard",
        "artifact",
        "legendary",
        "opponent",
        "Swamp",
        "truck",
        "Food",
        "Shrine",
        "Vehicle",
    ] {
        assert!(!choices
            .iter()
            .any(|choice| choice.eq_ignore_ascii_case(name)));
    }
    for name in ["Merfolk", "Wizard", "Construct", "Dwarf", "Warrior"] {
        assert!(choices.iter().any(|choice| choice == name));
        let mut branch = s.clone();
        choose_entry_value(&mut branch, name);
        let permanent = permanent_of(&branch, card).unwrap();
        assert!(branch.game().characteristics(permanent).has_subtype(name));
    }
}

#[test]
fn cr_205_3d_702_73a_noncreature_with_changeling_has_no_creature_types() {
    use crate::support::{
        game::move_to_hand,
        play::{activate, cast_card, pay_rest, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::player::ManaPayment,
        state::{
            card::{Keyword, Keywords},
            game_object::Target,
        },
    };

    let mut face = PrintedCharacteristics {
        types: CardTypes::new([CardType::Land]),
        keywords: Keywords::of(&[Keyword::Changeling]),
        ..Default::default()
    };
    assert!(!face.has_all_creature_types());
    assert!(face.creature_types().is_empty());
    assert!(!face.has_subtype("Elf"));
    face.types.types.insert(CardType::Creature);
    assert!(face.has_all_creature_types());
    assert!(face.creature_types().is_all());

    // Animate Soulstone Sanctuary, then have Omni-Changeling enter as a copy
    // of it with changeling. Under CR 707.2 the copy is a noncreature Land
    // with Changeling, so CR 205.3d gives it no creature types and debug
    // `assert_finished` must agree with `build_source_seed`.
    let mut s = five_color_setup(&["Omni-Changeling", "Soulstone Sanctuary"]);
    let sanctuary = s.force_permanent_on_battlefield(0, "Soulstone Sanctuary");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "4");
    activate(&mut s, sanctuary, 0);
    settle(&mut s);
    assert!(s.game().characteristics(sanctuary).is_creature());

    let omni = move_to_hand(&mut s, "Omni-Changeling");
    s.set_player_mana_pool(0, "3UU");
    cast_card(&mut s, omni);
    pay_rest(&mut s);
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(sanctuary)));
    settle(&mut s);

    let copy = permanent_of(&s, omni).expect("copy stays on the battlefield as a Land");
    let view = s.game().characteristics(copy);
    assert!(view.is_land() && !view.is_creature());
    assert!(!view.has_all_creature_types());
    assert!(view.creature_types.is_empty());
}
