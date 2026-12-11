
#[test]
fn reflecting_pool_adds_only_types_other_lands_could_produce() {
    use crate::support::{game::five_color_unfunded_setup, inspect::permanent};
    use managym::state::mana::Mana;

    let mut s = five_color_unfunded_setup(&[
        "Reflecting Pool",
        "Forest",
        "Island",
        "Plaza of Heroes",
        "Gaea's Cradle",
    ]);
    let pool = s.force_permanent_on_battlefield(0, "Reflecting Pool");
    s.force_permanent_on_battlefield(0, "Reflecting Pool");
    s.force_permanent_on_battlefield(1, "Island");
    let offered = |s: &crate::support::game::Scenario| {
        s.game().characteristics(pool).activated_abilities[0]
            .mana_choices()
            .unwrap()
    };
    // Two Pools alone help each other with nothing, and an opponent's lands
    // don't count (CR 106.7). Activating stays legal.
    assert_eq!(offered(&s), [Mana::default()]);
    assert!(permanent(&s, pool).controller.0 == 0);
    s.assert_action_available(managym::agent::action::ActionType::TapForMana);
    // A tapped land still counts.
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    s.game_mut().state.permanents[forest].as_mut().unwrap().tapped = true;
    assert_eq!(offered(&s), [Mana::parse("G")]);
    // Plaza's restriction is dropped and its colorless is a type too.
    s.force_permanent_on_battlefield(0, "Plaza of Heroes");
    assert_eq!(
        offered(&s),
        ["W", "U", "B", "R", "G", "C"].map(Mana::parse)
    );
}

#[test]
fn reflecting_pool_gets_nothing_from_a_land_that_would_add_no_mana() {
    use crate::support::game::five_color_unfunded_setup;
    use managym::state::mana::Mana;

    let mut s = five_color_unfunded_setup(&["Reflecting Pool", "Gaea's Cradle", "Gray Ogre"]);
    let pool = s.force_permanent_on_battlefield(0, "Reflecting Pool");
    s.force_permanent_on_battlefield(0, "Gaea's Cradle");
    let offered = |s: &crate::support::game::Scenario| {
        s.game().characteristics(pool).activated_abilities[0]
            .mana_choices()
            .unwrap()
    };
    assert_eq!(offered(&s), [Mana::default()]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert_eq!(offered(&s), [Mana::parse("G")]);
}

#[test]
fn reflecting_pool_adds_only_types_other_lands_could_produce() {
    use crate::support::{game::five_color_unfunded_setup, inspect::permanent};
    use managym::state::mana::Mana;

    let mut s = five_color_unfunded_setup(&[
        "Reflecting Pool",
        "Forest",
        "Island",
        "Plaza of Heroes",
        "Gaea's Cradle",
    ]);
    let pool = s.force_permanent_on_battlefield(0, "Reflecting Pool");
    s.force_permanent_on_battlefield(0, "Reflecting Pool");
    s.force_permanent_on_battlefield(1, "Island");
    let offered = |s: &crate::support::game::Scenario| {
        s.game().characteristics(pool).activated_abilities[0]
            .mana_choices()
            .unwrap()
    };
    // Two Pools alone help each other with nothing, and an opponent's lands
    // don't count (CR 106.7). Activating stays legal.
    assert_eq!(offered(&s), [Mana::default()]);
    assert!(permanent(&s, pool).controller.0 == 0);
    s.assert_action_available(managym::agent::action::ActionType::TapForMana);
    // A tapped land still counts.
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    s.game_mut().state.permanents[forest].as_mut().unwrap().tapped = true;
    assert_eq!(offered(&s), [Mana::parse("G")]);
    // Plaza's restriction is dropped and its colorless is a type too.
    s.force_permanent_on_battlefield(0, "Plaza of Heroes");
    assert_eq!(
        offered(&s),
        ["W", "U", "B", "R", "G", "C"].map(Mana::parse)
    );
}

#[test]
fn reflecting_pool_gets_nothing_from_a_land_that_would_add_no_mana() {
    use crate::support::game::five_color_unfunded_setup;
    use managym::state::mana::Mana;

    let mut s = five_color_unfunded_setup(&["Reflecting Pool", "Gaea's Cradle", "Gray Ogre"]);
    let pool = s.force_permanent_on_battlefield(0, "Reflecting Pool");
    s.force_permanent_on_battlefield(0, "Gaea's Cradle");
    let offered = |s: &crate::support::game::Scenario| {
        s.game().characteristics(pool).activated_abilities[0]
            .mana_choices()
            .unwrap()
    };
    assert_eq!(offered(&s), [Mana::default()]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert_eq!(offered(&s), [Mana::parse("G")]);
}

#[test]
fn reflecting_pool_adds_only_types_other_lands_could_produce() {
    use crate::support::{game::five_color_unfunded_setup, inspect::permanent};
    use managym::state::mana::Mana;

    let mut s = five_color_unfunded_setup(&[
        "Reflecting Pool",
        "Forest",
        "Island",
        "Plaza of Heroes",
        "Gaea's Cradle",
    ]);
    let pool = s.force_permanent_on_battlefield(0, "Reflecting Pool");
    s.force_permanent_on_battlefield(0, "Reflecting Pool");
    s.force_permanent_on_battlefield(1, "Island");
    let offered = |s: &crate::support::game::Scenario| {
        s.game().characteristics(pool).activated_abilities[0]
            .mana_choices()
            .unwrap()
    };
    // Two Pools alone help each other with nothing, and an opponent's lands
    // don't count (CR 106.7). Activating stays legal.
    assert_eq!(offered(&s), [Mana::default()]);
    assert!(permanent(&s, pool).controller.0 == 0);
    s.assert_action_available(managym::agent::action::ActionType::TapForMana);
    // A tapped land still counts.
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    s.game_mut().state.permanents[forest].as_mut().unwrap().tapped = true;
    assert_eq!(offered(&s), [Mana::parse("G")]);
    // Plaza's restriction is dropped and its colorless is a type too.
    s.force_permanent_on_battlefield(0, "Plaza of Heroes");
    assert_eq!(
        offered(&s),
        ["W", "U", "B", "R", "G", "C"].map(Mana::parse)
    );
}

#[test]
fn reflecting_pool_gets_nothing_from_a_land_that_would_add_no_mana() {
    use crate::support::game::five_color_unfunded_setup;
    use managym::state::mana::Mana;

    let mut s = five_color_unfunded_setup(&["Reflecting Pool", "Gaea's Cradle", "Gray Ogre"]);
    let pool = s.force_permanent_on_battlefield(0, "Reflecting Pool");
    s.force_permanent_on_battlefield(0, "Gaea's Cradle");
    let offered = |s: &crate::support::game::Scenario| {
        s.game().characteristics(pool).activated_abilities[0]
            .mana_choices()
            .unwrap()
    };
    assert_eq!(offered(&s), [Mana::default()]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert_eq!(offered(&s), [Mana::parse("G")]);
}
