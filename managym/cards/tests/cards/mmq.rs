//! Tests for cards filed in `src/mmq.rs`, in card order.

use managym::{
    agent::{action::ActionSpaceKind, observation::Observation},
    state::{game_object::PlayerId, zone::ZoneType},
};

use crate::support::game::move_card;
use crate::support::inspect::{permanent_of, zone_of};
use crate::support::{
    game::five_color_setup,
    inspect::{card_of, library_card},
    play::{cast, resolve_top, select_card, settle, spend_colorless, target_opponent},
};

/// Bribery shows the searcher the opponent's library, not their hand, and
/// puts the chosen creature onto the battlefield under the caster's control.
#[test]
fn bribery_puts_a_creature_from_the_opponents_library_under_your_control() {
    let mut s = five_color_setup(&["Bribery", "Cloudblazer"]);
    let held = library_card(&s, 1, "Island");
    let held = move_card(&mut s, held, ZoneType::Hand);
    let creature = library_card(&s, 1, "Cloudblazer");
    cast(&mut s, "Bribery");
    target_opponent(&mut s);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);

    let library = s.game().state.zones.size(ZoneType::Library, PlayerId(1));
    let observation = Observation::for_player(s.game(), PlayerId(0));
    let shown = |zone: ZoneType| {
        observation
            .opponent_cards
            .iter()
            .filter(|object| object.zone == zone)
            .count()
    };
    assert_eq!(shown(ZoneType::Library), library);
    assert_eq!(shown(ZoneType::Hand), 0, "the hand stays hidden");

    // The searched library is exact for the searcher, so a sampled world
    // keeps it (and the hidden hand it implies) in place.
    let zones = |game: &managym::flow::game::Game| {
        [ZoneType::Hand, ZoneType::Library]
            .map(|zone| game.state.zones.zone_objects(zone, PlayerId(1)).to_vec())
    };
    let mut sampled = s.game().clone();
    sampled.determinize(PlayerId(0), 7).unwrap();
    assert_eq!(zones(&sampled), zones(s.game()));

    let hands = [0, 1].map(|player| s.zone_size(player, ZoneType::Hand));
    select_card(&mut s, creature);
    settle(&mut s);
    let taken = permanent_of(&s, creature).expect("entered");
    let permanent = s.game().state.permanents[taken].as_ref().unwrap();
    assert_eq!(permanent.controller, PlayerId(0));
    assert_eq!(s.game().state[card_of(&s, taken)].owner, PlayerId(1));
    s.assert_zone_size(0, ZoneType::Hand, hands[0] + 2);
    s.assert_zone_size(1, ZoneType::Hand, hands[1]);
    s.assert_life(0, 22);
    s.assert_life(1, 20);
    assert_eq!(
        zone_of(&s, held),
        Some(ZoneType::Hand),
        "only the library is searched"
    );
}

#[test]
fn rishadan_port_can_make_mana_or_tap_another_land() {
    use crate::support::{
        inspect::tapped,
        play::{activate, tap_for_mana},
    };
    use managym::state::{game_object::Target, mana::Mana};

    let mut s = five_color_setup(&["Rishadan Port", "Gray Ogre"]);
    let port = s.force_permanent_on_battlefield(0, "Rishadan Port");
    let island = s.force_permanent_on_battlefield(1, "Island");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "0");
    let mut mana = s.clone();
    mana.allow_priority_floats();
    tap_for_mana(&mut mana, port);
    assert!(tapped(&mana, port));
    assert_eq!(
        mana.game().state.players[0].mana_pool.mana(),
        &Mana::parse("C")
    );
    assert!(!tapped(&mana, island));

    s.set_player_mana_pool(0, "1");
    activate(&mut s, port, 0);
    assert!(!s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(island)));
    assert!(tapped(&s, port));
    assert!(!tapped(&s, island));
    settle(&mut s);
    assert!(tapped(&s, island));
}

#[test]
fn dust_bowl_sacrifices_a_land_to_destroy_a_nonbasic_one() {
    use crate::support::{
        game::five_color_setup,
        inspect::offered_targets,
        play::{activate, pay_rest, settle, spend_colorless},
    };
    use managym::state::game_object::Target;

    let mut s = five_color_setup(&["Dust Bowl", "Strip Mine"]);
    let bowl = s.force_permanent_on_battlefield(0, "Dust Bowl");
    s.force_permanent_on_battlefield(0, "Forest");
    let basic = s.force_permanent_on_battlefield(1, "Forest");
    let mine = s.force_permanent_on_battlefield(1, "Strip Mine");
    s.set_player_mana_pool(0, "3");
    activate(&mut s, bowl, 0);
    assert!(!offered_targets(&s).contains(&Target::Permanent(basic)));
    assert!(s.choose_target(Target::Permanent(mine)));
    spend_colorless(&mut s);
    pay_rest(&mut s);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Strip Mine").is_empty());
}

#[test]
fn high_market_gains_one_life_for_a_creature() {
    use crate::support::{
        game::five_color_setup,
        play::{activate, offers_ability, settle},
    };

    let mut s = five_color_setup(&["High Market", "Gray Ogre"]);
    let market = s.force_permanent_on_battlefield(0, "High Market");
    assert!(
        !offers_ability(&mut s, market, 0),
        "no creature to sacrifice"
    );
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    activate(&mut s, market, 0);
    settle(&mut s);
    s.assert_life(0, 21);
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
}
