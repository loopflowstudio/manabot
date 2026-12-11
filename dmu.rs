
#[test]
fn plaza_of_heroes_reads_legends_and_restricts_its_any_color_mana() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{card_of, zone_of},
        play::{activate, can_activate, settle},
    };
    use managym::state::{game_object::Target, mana::Mana, zone::ZoneType};

    let mut s = five_color_unfunded_setup(&[
        "Plaza of Heroes",
        "Sram, Senior Edificer",
        "Gray Ogre",
        "Forest",
    ]);
    let plaza = s.force_permanent_on_battlefield(0, "Plaza of Heroes");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let among = |s: &crate::support::game::Scenario| {
        s.game().characteristics(plaza).activated_abilities[2]
            .mana_choices()
            .unwrap()
    };
    assert_eq!(among(&s), [Mana::default()]);
    let sram = s.force_permanent_on_battlefield(0, "Sram, Senior Edificer");
    assert_eq!(among(&s), [Mana::parse("W")]);
    let restricted = s.game().characteristics(plaza).activated_abilities[1]
        .mana_choices()
        .unwrap();
    assert_eq!(restricted.len(), 5);
    let (class, _) = restricted[0].amounts_by_class().next().unwrap();
    assert_eq!(
        class.unwrap().restriction.as_ref().unwrap().describe(),
        "legendary spells"
    );

    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Forest");
    }
    let card = card_of(&s, plaza);
    assert!(can_activate(&s, plaza));
    activate(&mut s, plaza, 3);
    assert!(s.choose_target(Target::Permanent(sram)));
    crate::support::play::pay_rest(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    let keywords = s.game().characteristics(sram).keywords;
    assert!(keywords.has(managym::state::card::Keyword::Hexproof));
    assert!(keywords.has(managym::state::card::Keyword::Indestructible));
}

#[test]
fn plaza_of_heroes_reads_legends_and_restricts_its_any_color_mana() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{card_of, zone_of},
        play::{activate, can_activate, settle},
    };
    use managym::state::{game_object::Target, mana::Mana, zone::ZoneType};

    let mut s = five_color_unfunded_setup(&[
        "Plaza of Heroes",
        "Sram, Senior Edificer",
        "Gray Ogre",
        "Forest",
    ]);
    let plaza = s.force_permanent_on_battlefield(0, "Plaza of Heroes");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let among = |s: &crate::support::game::Scenario| {
        s.game().characteristics(plaza).activated_abilities[2]
            .mana_choices()
            .unwrap()
    };
    assert_eq!(among(&s), [Mana::default()]);
    let sram = s.force_permanent_on_battlefield(0, "Sram, Senior Edificer");
    assert_eq!(among(&s), [Mana::parse("W")]);
    let restricted = s.game().characteristics(plaza).activated_abilities[1]
        .mana_choices()
        .unwrap();
    assert_eq!(restricted.len(), 5);
    let (class, _) = restricted[0].amounts_by_class().next().unwrap();
    assert_eq!(
        class.unwrap().restriction.as_ref().unwrap().describe(),
        "legendary spells"
    );

    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Forest");
    }
    let card = card_of(&s, plaza);
    assert!(can_activate(&s, plaza));
    activate(&mut s, plaza, 3);
    assert!(s.choose_target(Target::Permanent(sram)));
    crate::support::play::pay_rest(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    let keywords = s.game().characteristics(sram).keywords;
    assert!(keywords.has(managym::state::card::Keyword::Hexproof));
    assert!(keywords.has(managym::state::card::Keyword::Indestructible));
}

#[test]
fn plaza_of_heroes_reads_legends_and_restricts_its_any_color_mana() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{card_of, zone_of},
        play::{activate, can_activate, settle},
    };
    use managym::state::{game_object::Target, mana::Mana, zone::ZoneType};

    let mut s = five_color_unfunded_setup(&[
        "Plaza of Heroes",
        "Sram, Senior Edificer",
        "Gray Ogre",
        "Forest",
    ]);
    let plaza = s.force_permanent_on_battlefield(0, "Plaza of Heroes");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let among = |s: &crate::support::game::Scenario| {
        s.game().characteristics(plaza).activated_abilities[2]
            .mana_choices()
            .unwrap()
    };
    assert_eq!(among(&s), [Mana::default()]);
    let sram = s.force_permanent_on_battlefield(0, "Sram, Senior Edificer");
    assert_eq!(among(&s), [Mana::parse("W")]);
    let restricted = s.game().characteristics(plaza).activated_abilities[1]
        .mana_choices()
        .unwrap();
    assert_eq!(restricted.len(), 5);
    let (class, _) = restricted[0].amounts_by_class().next().unwrap();
    assert_eq!(
        class.unwrap().restriction.as_ref().unwrap().describe(),
        "legendary spells"
    );

    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Forest");
    }
    let card = card_of(&s, plaza);
    assert!(can_activate(&s, plaza));
    activate(&mut s, plaza, 3);
    assert!(s.choose_target(Target::Permanent(sram)));
    crate::support::play::pay_rest(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    let keywords = s.game().characteristics(sram).keywords;
    assert!(keywords.has(managym::state::card::Keyword::Hexproof));
    assert!(keywords.has(managym::state::card::Keyword::Indestructible));
}
