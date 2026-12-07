//! Shards of Alara card behavior.

#[test]
fn foundations_5d_death_baron() {
    use crate::support::game::{five_color_setup, move_card, until_end_of_turn};
    use crate::support::inspect::{card_of, keywords};
    use managym::state::card::Keyword;
    use managym::state::effect::Modification;
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Death Baron", "Hungry Ghoul", "Gray Ogre"]);
    let zombie = s.force_permanent_on_battlefield(0, "Hungry Ghoul");
    let enemy = s.force_permanent_on_battlefield(1, "Hungry Ghoul");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let baron = s.force_permanent_on_battlefield(0, "Death Baron");
    assert_eq!(s.game().characteristics(baron).pt(), (2, 2));
    assert_eq!(s.game().characteristics(zombie).pt(), (3, 3));
    assert!(!keywords(&s, baron).has(Keyword::Deathtouch));
    until_end_of_turn(
        &mut s,
        zombie,
        Modification::AddSubtypes(vec!["Skeleton".into()]),
    );
    until_end_of_turn(
        &mut s,
        baron,
        Modification::AddSubtypes(vec!["Skeleton".into()]),
    );
    assert_eq!(s.game().characteristics(zombie).pt(), (3, 3));
    assert_eq!(s.game().characteristics(baron).pt(), (3, 3));
    assert!(keywords(&s, baron).has(Keyword::Deathtouch));
    assert!(keywords(&s, zombie).has(Keyword::Deathtouch));
    assert!(!keywords(&s, enemy).has(Keyword::Deathtouch));
    assert!(!keywords(&s, ogre).has(Keyword::Deathtouch));
    let source = card_of(&s, baron);
    move_card(&mut s, source, ZoneType::Graveyard);
    assert_eq!(s.game().characteristics(zombie).pt(), (2, 2));
    assert!(!keywords(&s, zombie).has(Keyword::Deathtouch));
}

/// Dragon Fodder creates two 1/1 red Goblin creature tokens.
#[test]
fn dragon_fodder_creates_two_goblin_tokens() {
    use crate::support::{game::five_color_setup, play::play_and_settle};
    let mut s = five_color_setup(&["Dragon Fodder"]);
    play_and_settle(&mut s, "Dragon Fodder");
    crate::assert_creature_tokens(
        &s,
        "Goblin",
        2,
        (1, 1),
        &[managym::state::mana::Color::Red],
        &[],
    );
}

#[test]
fn death_baron_leaving_makes_marked_damage_lethal() {
    use crate::support::{
        game::five_color_setup,
        inspect::{card_of, permanent, zone_of},
        play::{cast, settle},
    };
    use managym::state::{game_object::Target, zone::ZoneType};

    let mut s = five_color_setup(&["Death Baron", "Hungry Ghoul", "Sorin's Thirst", "Unsummon"]);
    let baron = s.force_permanent_on_battlefield(0, "Death Baron");
    let ghoul = s.force_permanent_on_battlefield(0, "Hungry Ghoul");
    let card = card_of(&s, ghoul);
    cast(&mut s, "Sorin's Thirst");
    assert!(s.choose_target(Target::Permanent(ghoul)));
    settle(&mut s);
    assert_eq!(permanent(&s, ghoul).damage, 2);
    cast(&mut s, "Unsummon");
    assert!(s.choose_target(Target::Permanent(baron)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}
