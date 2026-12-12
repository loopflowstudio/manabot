
#[test]
fn sunken_citadel_enters_tapped_and_adds_two_only_for_land_abilities() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{permanent, permanent_named},
        play::{choose_entry_value, play_land},
    };
    use managym::state::mana::{ManaRestriction, SpendingContext};

    let mut s = five_color_unfunded_setup(&["Sunken Citadel", "Eldrazi Temple", "Gray Ogre"]);
    play_land(&mut s, "Sunken Citadel");
    choose_entry_value(&mut s, "Red");
    let citadel = permanent_named(&s, "Sunken Citadel");
    assert!(permanent(&s, citadel).tapped);
    let view = s.game().characteristics(citadel);
    let two = view.activated_abilities[1].mana_choices().unwrap();
    let (class, amounts) = two[0].amounts_by_class().next().unwrap();
    assert_eq!(amounts[3], 2);
    let restriction: ManaRestriction = class.unwrap().restriction.clone().unwrap();
    assert_eq!(restriction.describe(), "abilities of land sources");
    // A land source in any zone qualifies (CR 109.2c); a spell does not.
    let land = view.activated_abilities[0].mana_cost.purpose.clone();
    assert!(restriction.allows(&land));
    assert!(!restriction.allows(&SpendingContext::cast(
        [],
        [managym::state::card::CardType::Land]
    )));
}

#[test]
fn sunken_citadel_enters_tapped_and_adds_two_only_for_land_abilities() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{permanent, permanent_named},
        play::{choose_entry_value, play_land},
    };
    use managym::state::mana::{ManaRestriction, SpendingContext};

    let mut s = five_color_unfunded_setup(&["Sunken Citadel", "Eldrazi Temple", "Gray Ogre"]);
    play_land(&mut s, "Sunken Citadel");
    choose_entry_value(&mut s, "Red");
    let citadel = permanent_named(&s, "Sunken Citadel");
    assert!(permanent(&s, citadel).tapped);
    let view = s.game().characteristics(citadel);
    let two = view.activated_abilities[1].mana_choices().unwrap();
    let (class, amounts) = two[0].amounts_by_class().next().unwrap();
    assert_eq!(amounts[3], 2);
    let restriction: ManaRestriction = class.unwrap().restriction.clone().unwrap();
    assert_eq!(restriction.describe(), "abilities of land sources");
    // A land source in any zone qualifies (CR 109.2c); a spell does not.
    let land = view.activated_abilities[0].mana_cost.purpose.clone();
    assert!(restriction.allows(&land));
    assert!(!restriction.allows(&SpendingContext::cast(
        [],
        [managym::state::card::CardType::Land]
    )));
}

#[test]
fn sunken_citadel_enters_tapped_and_adds_two_only_for_land_abilities() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{permanent, permanent_named},
        play::{choose_entry_value, play_land},
    };
    use managym::state::mana::{ManaRestriction, SpendingContext};

    let mut s = five_color_unfunded_setup(&["Sunken Citadel", "Eldrazi Temple", "Gray Ogre"]);
    play_land(&mut s, "Sunken Citadel");
    choose_entry_value(&mut s, "Red");
    let citadel = permanent_named(&s, "Sunken Citadel");
    assert!(permanent(&s, citadel).tapped);
    let view = s.game().characteristics(citadel);
    let two = view.activated_abilities[1].mana_choices().unwrap();
    let (class, amounts) = two[0].amounts_by_class().next().unwrap();
    assert_eq!(amounts[3], 2);
    let restriction: ManaRestriction = class.unwrap().restriction.clone().unwrap();
    assert_eq!(restriction.describe(), "abilities of land sources");
    // A land source in any zone qualifies (CR 109.2c); a spell does not.
    let land = view.activated_abilities[0].mana_cost.purpose.clone();
    assert!(restriction.allows(&land));
    assert!(!restriction.allows(&SpendingContext::cast(
        [],
        [managym::state::card::CardType::Land]
    )));
}
