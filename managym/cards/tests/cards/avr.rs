#[test]
fn token_producer_maalfeld_twins() {
    use crate::support::{game::five_color_setup, play::enter_and_settle};
    let mut s = five_color_setup(&["Maalfeld Twins"]);
    let source = enter_and_settle(&mut s, "Maalfeld Twins");
    crate::support::play::move_and_settle(
        &mut s,
        source,
        managym::state::zone::ZoneType::Graveyard,
    );
    crate::assert_creature_tokens(
        &s,
        "Zombie",
        2,
        (2, 2),
        &[managym::state::mana::Color::Black],
        &[],
    );
}

/// When Driver of the Dead dies it returns a creature card with mana value 2
/// or less from its controller's graveyard, not a costlier one and not the
/// opponent's.
#[test]
fn driver_of_the_dead_returns_a_cheap_creature_from_its_own_graveyard() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::{now, zone_of},
        play::{enter_and_settle, move_and_settle},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&[
        "Driver of the Dead",
        "Healer's Hawk",
        "Gray Ogre",
        "Healer's Hawk",
    ]);
    let driver = enter_and_settle(&mut s, "Driver of the Dead");
    let hawk = plant_in_graveyard(&mut s, 0, "Healer's Hawk");
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let enemy_hawk = plant_in_graveyard(&mut s, 1, "Healer's Hawk");
    move_and_settle(&mut s, driver, ZoneType::Graveyard);
    assert_eq!(zone_of(&s, now(&s, hawk)), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, now(&s, ogre)), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, now(&s, enemy_hawk)), Some(ZoneType::Graveyard));
}
