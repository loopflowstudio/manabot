//! Tests for cards filed in `src/c21.rs`, in card order.

use crate::support::{
    game::five_color_setup,
    play::{cast_owned, settle, spend_colorless},
};

/// Adrix and Nev doubles tokens its controller creates, and only theirs.
#[test]
fn adrix_and_nev_doubles_your_tokens() {
    let mut s = five_color_setup(&["Adrix and Nev, Twincasters", "Deduce"]);
    s.force_permanent_on_battlefield(0, "Adrix and Nev, Twincasters");
    cast_owned(&mut s, "Deduce");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 2);
}
