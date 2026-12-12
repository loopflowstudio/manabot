
#[test]
fn meteor_crater_adds_a_color_among_your_permanents() {
    use crate::support::game::five_color_unfunded_setup;
    use managym::state::mana::Mana;

    let mut s =
        five_color_unfunded_setup(&["Meteor Crater", "Gray Ogre", "Grizzly Bears", "Ornithopter"]);
    let crater = s.force_permanent_on_battlefield(0, "Meteor Crater");
    s.force_permanent_on_battlefield(0, "Ornithopter");
    s.force_permanent_on_battlefield(1, "Grizzly Bears");
    let offered = |s: &crate::support::game::Scenario| {
        s.game().characteristics(crater).activated_abilities[0]
            .mana_choices()
            .unwrap()
    };
    // Colorless is not a color, and an opponent's permanents don't count.
    assert_eq!(offered(&s), [Mana::default()]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert_eq!(offered(&s), [Mana::parse("R")]);
    s.force_permanent_on_battlefield(0, "Grizzly Bears");
    assert_eq!(offered(&s), [Mana::parse("R"), Mana::parse("G")]);
}

#[test]
fn meteor_crater_adds_a_color_among_your_permanents() {
    use crate::support::game::five_color_unfunded_setup;
    use managym::state::mana::Mana;

    let mut s =
        five_color_unfunded_setup(&["Meteor Crater", "Gray Ogre", "Grizzly Bears", "Ornithopter"]);
    let crater = s.force_permanent_on_battlefield(0, "Meteor Crater");
    s.force_permanent_on_battlefield(0, "Ornithopter");
    s.force_permanent_on_battlefield(1, "Grizzly Bears");
    let offered = |s: &crate::support::game::Scenario| {
        s.game().characteristics(crater).activated_abilities[0]
            .mana_choices()
            .unwrap()
    };
    // Colorless is not a color, and an opponent's permanents don't count.
    assert_eq!(offered(&s), [Mana::default()]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert_eq!(offered(&s), [Mana::parse("R")]);
    s.force_permanent_on_battlefield(0, "Grizzly Bears");
    assert_eq!(offered(&s), [Mana::parse("R"), Mana::parse("G")]);
}

#[test]
fn meteor_crater_adds_a_color_among_your_permanents() {
    use crate::support::game::five_color_unfunded_setup;
    use managym::state::mana::Mana;

    let mut s =
        five_color_unfunded_setup(&["Meteor Crater", "Gray Ogre", "Grizzly Bears", "Ornithopter"]);
    let crater = s.force_permanent_on_battlefield(0, "Meteor Crater");
    s.force_permanent_on_battlefield(0, "Ornithopter");
    s.force_permanent_on_battlefield(1, "Grizzly Bears");
    let offered = |s: &crate::support::game::Scenario| {
        s.game().characteristics(crater).activated_abilities[0]
            .mana_choices()
            .unwrap()
    };
    // Colorless is not a color, and an opponent's permanents don't count.
    assert_eq!(offered(&s), [Mana::default()]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert_eq!(offered(&s), [Mana::parse("R")]);
    s.force_permanent_on_battlefield(0, "Grizzly Bears");
    assert_eq!(offered(&s), [Mana::parse("R"), Mana::parse("G")]);
}
