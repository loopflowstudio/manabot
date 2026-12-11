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

#[test]
fn driver_of_the_dead_can_return_a_simultaneous_death_including_its_own_copy() {
    use crate::support::{
        game::{five_color_setup, move_to_hand},
        inspect::{card_of, find_owned_card, permanent_of, zone_of},
        play::{cast_card, play_and_settle, resolve_top, settle},
    };
    use managym::state::{game_object::Target, player::ManaPayment, zone::ZoneType};

    for copy in [false, true] {
        let mut s = five_color_setup(&[
            "Driver of the Dead",
            "Healer's Hawk",
            "Clone",
            "Day of Judgment",
        ]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let driver = s.force_permanent_on_battlefield(0, "Driver of the Dead");
        let cheap = if copy {
            // Give the cheap card Clone's entry-copy replacement for this fixture.
            let template = find_owned_card(&s, 0, "Clone");
            let entry_copy = s.game().state[template].replacement_effects.clone();
            let hawk = move_to_hand(&mut s, "Healer's Hawk");
            s.game_mut().state[hawk].replacement_effects = entry_copy;
            cast_card(&mut s, hawk);
            resolve_top(&mut s);
            assert!(s.choose_target(Target::Permanent(driver)));
            settle(&mut s);
            let permanent = permanent_of(&s, hawk).unwrap();
            assert_eq!(
                s.game().characteristics(permanent).name,
                "Driver of the Dead"
            );
            // Remove the original without a death trigger. The copy must target itself.
            let original = card_of(&s, driver);
            crate::support::game::move_card(&mut s, original, ZoneType::Hand);
            hawk
        } else {
            let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk");
            card_of(&s, hawk)
        };
        play_and_settle(&mut s, "Day of Judgment");
        assert_eq!(zone_of(&s, cheap), Some(ZoneType::Battlefield));
        assert_eq!(
            s.game()
                .characteristics(permanent_of(&s, cheap).unwrap())
                .name,
            "Healer's Hawk"
        );
    }
}

#[test]
fn craterhoof_behemoth_pumps_by_the_creature_count_and_grants_trample() {
    use crate::support::{
        game::five_color_setup,
        inspect::{keywords, permanent_of},
        play::{enter_and_settle, play_and_settle},
    };
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Craterhoof Behemoth", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let hoof = enter_and_settle(&mut s, "Craterhoof Behemoth");
    let hoof = permanent_of(&s, hoof).expect("Craterhoof entered");
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 4));
    assert_eq!(s.game().characteristics(hoof).pt(), (7, 7));
    assert!(keywords(&s, ogre).has(Keyword::Trample));
    // The set and X are fixed as the ability resolves (CR 611.2c).
    let late = play_and_settle(&mut s, "Hill Giant");
    let late = permanent_of(&s, late).expect("Hill Giant entered");
    assert_eq!(s.game().characteristics(late).pt(), (3, 3));
    assert!(!keywords(&s, late).has(Keyword::Trample));
}
