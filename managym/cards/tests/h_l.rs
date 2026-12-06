use managym_test_support as support;
#[allow(unused_imports)]
use managym_test_support::cards::*;

#[path = "cards/hou.rs"]
mod hou;
#[path = "cards/ice.rs"]
mod ice;
#[path = "cards/iko.rs"]
mod iko;
#[path = "cards/inv.rs"]
mod inv;
#[path = "cards/isd.rs"]
mod isd;
#[path = "cards/j22.rs"]
mod j22;
#[path = "cards/j25.rs"]
mod j25;
#[path = "cards/jmp.rs"]
mod jmp;
#[path = "cards/jou.rs"]
mod jou;
#[path = "cards/khc.rs"]
mod khc;
#[path = "cards/khm.rs"]
mod khm;
#[path = "cards/kld.rs"]
mod kld;
#[path = "cards/ktk.rs"]
mod ktk;
#[path = "cards/lci.rs"]
mod lci;
#[path = "cards/lea.rs"]
mod lea;
#[path = "cards/lrw.rs"]
mod lrw;

fn lord_departure_makes_marked_damage_lethal(lord: &str, follower: &str) {
    use managym::state::{game_object::Target, zone::ZoneType};
    use support::{
        game::five_color_setup,
        inspect::{card_of, permanent, zone_of},
        play::{cast, settle},
    };

    let mut s = five_color_setup(&[lord, follower, "Burst Lightning", "Unsummon"]);
    let lord = s.force_permanent_on_battlefield(0, lord);
    let follower = s.force_permanent_on_battlefield(0, follower);
    let card = card_of(&s, follower);
    s.set_player_mana_pool(0, "R");
    cast(&mut s, "Burst Lightning");
    assert!(s.choose_target(Target::Permanent(follower)));
    settle(&mut s);
    assert_eq!(permanent(&s, follower).damage, 2);
    s.set_player_mana_pool(0, "U");
    cast(&mut s, "Unsummon");
    assert!(s.choose_target(Target::Permanent(lord)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}
