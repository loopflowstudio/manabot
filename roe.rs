
#[test]
fn eldrazi_temple_mana_pays_only_colorless_eldrazi() {
    use crate::support::game::five_color_unfunded_setup;
    use managym::state::{
        mana::{Mana, SpendingContext},
        zone::ZoneType,
    };

    let mut s = five_color_unfunded_setup(&[
        "Eldrazi Temple",
        "Three Tree Mascot",
        "Chomping Changeling",
        "Gray Ogre",
    ]);
    let temple = s.force_permanent_on_battlefield(0, "Eldrazi Temple");
    // Changelings are Eldrazi; only the colorless one qualifies.
    let colorless = s.force_permanent_on_battlefield(0, "Three Tree Mascot");
    let outputs = s.game().characteristics(temple).activated_abilities[1]
        .mana_choices()
        .unwrap();
    let (class, amounts) = outputs[0].amounts_by_class().next().unwrap();
    assert_eq!(amounts[5], 2);
    let restriction = class.unwrap().restriction.clone().unwrap();
    assert_eq!(
        restriction.describe(),
        "colorless Eldrazi spells or abilities of colorless Eldrazi"
    );
    let purpose = s.game().characteristics(colorless).activated_abilities[0]
        .mana_cost
        .purpose
        .clone();
    assert!(restriction.allows(&purpose));
    // "Abilities of colorless Eldrazi" names permanents (CR 109.2).
    let SpendingContext::Activate { source, equip, .. } = purpose else {
        panic!("an activation");
    };
    assert!(!restriction.allows(&SpendingContext::Activate {
        zone: ZoneType::Hand,
        source,
        equip,
    }));
    assert_ne!(outputs[0], Mana::parse("CC"));
}

#[test]
fn eldrazi_temple_mana_pays_only_colorless_eldrazi() {
    use crate::support::game::five_color_unfunded_setup;
    use managym::state::{
        mana::{Mana, SpendingContext},
        zone::ZoneType,
    };

    let mut s = five_color_unfunded_setup(&[
        "Eldrazi Temple",
        "Three Tree Mascot",
        "Chomping Changeling",
        "Gray Ogre",
    ]);
    let temple = s.force_permanent_on_battlefield(0, "Eldrazi Temple");
    // Changelings are Eldrazi; only the colorless one qualifies.
    let colorless = s.force_permanent_on_battlefield(0, "Three Tree Mascot");
    let outputs = s.game().characteristics(temple).activated_abilities[1]
        .mana_choices()
        .unwrap();
    let (class, amounts) = outputs[0].amounts_by_class().next().unwrap();
    assert_eq!(amounts[5], 2);
    let restriction = class.unwrap().restriction.clone().unwrap();
    assert_eq!(
        restriction.describe(),
        "colorless Eldrazi spells or abilities of colorless Eldrazi"
    );
    let purpose = s.game().characteristics(colorless).activated_abilities[0]
        .mana_cost
        .purpose
        .clone();
    assert!(restriction.allows(&purpose));
    // "Abilities of colorless Eldrazi" names permanents (CR 109.2).
    let SpendingContext::Activate { source, equip, .. } = purpose else {
        panic!("an activation");
    };
    assert!(!restriction.allows(&SpendingContext::Activate {
        zone: ZoneType::Hand,
        source,
        equip,
    }));
    assert_ne!(outputs[0], Mana::parse("CC"));
}

#[test]
fn eldrazi_temple_mana_pays_only_colorless_eldrazi() {
    use crate::support::game::five_color_unfunded_setup;
    use managym::state::{
        mana::{Mana, SpendingContext},
        zone::ZoneType,
    };

    let mut s = five_color_unfunded_setup(&[
        "Eldrazi Temple",
        "Three Tree Mascot",
        "Chomping Changeling",
        "Gray Ogre",
    ]);
    let temple = s.force_permanent_on_battlefield(0, "Eldrazi Temple");
    // Changelings are Eldrazi; only the colorless one qualifies.
    let colorless = s.force_permanent_on_battlefield(0, "Three Tree Mascot");
    let outputs = s.game().characteristics(temple).activated_abilities[1]
        .mana_choices()
        .unwrap();
    let (class, amounts) = outputs[0].amounts_by_class().next().unwrap();
    assert_eq!(amounts[5], 2);
    let restriction = class.unwrap().restriction.clone().unwrap();
    assert_eq!(
        restriction.describe(),
        "colorless Eldrazi spells or abilities of colorless Eldrazi"
    );
    let purpose = s.game().characteristics(colorless).activated_abilities[0]
        .mana_cost
        .purpose
        .clone();
    assert!(restriction.allows(&purpose));
    // "Abilities of colorless Eldrazi" names permanents (CR 109.2).
    let SpendingContext::Activate { source, equip, .. } = purpose else {
        panic!("an activation");
    };
    assert!(!restriction.allows(&SpendingContext::Activate {
        zone: ZoneType::Hand,
        source,
        equip,
    }));
    assert_ne!(outputs[0], Mana::parse("CC"));
}
