//! Morningtide Promos.

/// Door of Destinies counts spells of the chosen creature type and pumps that
/// type for each charge counter, putting the counter before the spell resolves.
#[test]
fn door_of_destinies_counts_chosen_type_spells() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::{counters_of, permanent_named},
        play::{cast_card, choose_entry_value, resolve_top, settle, spend_colorless},
    };
    use managym::state::permanent::CounterKind;

    let mut s = five_color_setup(&["Door of Destinies", "Llanowar Elves", "Gray Ogre"]);
    let door_card = force_new_card_in_hand(&mut s, 0, "Door of Destinies");
    cast_card(&mut s, door_card);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Elf");
    settle(&mut s);
    let door = permanent_named(&s, "Door of Destinies");
    assert_eq!(counters_of(&s, door, CounterKind::Charge), 0);

    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    cast_card(&mut s, ogre);
    settle(&mut s);
    assert_eq!(counters_of(&s, door, CounterKind::Charge), 0);

    let elves = force_new_card_in_hand(&mut s, 0, "Llanowar Elves");
    cast_card(&mut s, elves);
    settle(&mut s);
    assert_eq!(counters_of(&s, door, CounterKind::Charge), 1);
    let elves = permanent_named(&s, "Llanowar Elves");
    assert_eq!(s.game().characteristics(elves).pt(), (2, 2));
}

/// A creature with several types counts for any one of them: choosing Druid
/// pumps an Elf Druid.
#[test]
fn door_of_destinies_counts_any_one_of_a_creatures_types() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::{counters_of, permanent_named},
        play::{cast_card, choose_entry_value, resolve_top, settle, spend_colorless},
    };
    use managym::state::permanent::CounterKind;

    let mut s = five_color_setup(&["Door of Destinies", "Leaf-Crowned Visionary"]);
    let door_card = force_new_card_in_hand(&mut s, 0, "Door of Destinies");
    cast_card(&mut s, door_card);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Druid");
    settle(&mut s);
    let door = permanent_named(&s, "Door of Destinies");

    let visionary = force_new_card_in_hand(&mut s, 0, "Leaf-Crowned Visionary");
    cast_card(&mut s, visionary);
    settle(&mut s);
    assert_eq!(counters_of(&s, door, CounterKind::Charge), 1);
    let visionary = permanent_named(&s, "Leaf-Crowned Visionary");
    assert_eq!(s.game().characteristics(visionary).pt(), (2, 2));
}
