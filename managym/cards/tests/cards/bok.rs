#[test]
fn cr_614_12_orb_of_dreams_does_not_tap_its_own_entry() {
    use crate::support::{
        game::five_color_setup,
        inspect::{permanent_of, tapped},
        play::{cast, settle, spend_colorless},
    };

    let mut s = five_color_setup(&["Orb of Dreams", "Gray Ogre"]);
    let orb = cast(&mut s, "Orb of Dreams");
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(!tapped(&s, permanent_of(&s, orb).unwrap()));
    let ogre = cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(tapped(&s, permanent_of(&s, ogre).unwrap()));
}
