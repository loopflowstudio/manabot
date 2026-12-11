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

/// Additional tokens copy everything the creating effect specified, counters included.
#[test]
fn adrix_and_nev_extra_tokens_carry_the_original_counters() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::counters,
    };
    let mut s = five_color_unfunded_setup(&["Adrix and Nev, Twincasters", "Snarl Song"]);
    s.force_permanent_on_battlefield(0, "Adrix and Nev, Twincasters");
    s.set_player_mana_pool(0, "CCCCCG");
    cast_owned(&mut s, "Snarl Song");
    settle(&mut s);
    let fractals = s.battlefield_permanents_named(0, "Fractal Token");
    assert_eq!(fractals.len(), 4);
    for fractal in fractals {
        assert_eq!(counters(&s, fractal), 1);
    }
}
