
#[test]
fn grove_of_the_burnwillows_gives_life_only_with_colored_mana() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::permanent,
        play::{cast, pay_rest, settle, tap_for_mana},
    };

    let mut s = five_color_unfunded_setup(&["Grove of the Burnwillows", "Grizzly Bears"]);
    let first = s.force_permanent_on_battlefield(0, "Grove of the Burnwillows");
    let second = s.force_permanent_on_battlefield(0, "Grove of the Burnwillows");
    // Paying {1}{G} with both: the colored mode gains the opponent 1 at once.
    cast(&mut s, "Grizzly Bears");
    pay_rest(&mut s);
    assert!(permanent(&s, first).tapped && permanent(&s, second).tapped);
    settle(&mut s);
    assert!((20..=22).contains(&s.life(1)));
    assert!(s.life(1) >= 21);
    s.assert_life(0, 20);
    let _ = tap_for_mana;
}

#[test]
fn grove_of_the_burnwillows_gives_life_only_with_colored_mana() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::permanent,
        play::{cast, pay_rest, settle, tap_for_mana},
    };

    let mut s = five_color_unfunded_setup(&["Grove of the Burnwillows", "Grizzly Bears"]);
    let first = s.force_permanent_on_battlefield(0, "Grove of the Burnwillows");
    let second = s.force_permanent_on_battlefield(0, "Grove of the Burnwillows");
    // Paying {1}{G} with both: the colored mode gains the opponent 1 at once.
    cast(&mut s, "Grizzly Bears");
    pay_rest(&mut s);
    assert!(permanent(&s, first).tapped && permanent(&s, second).tapped);
    settle(&mut s);
    assert!((20..=22).contains(&s.life(1)));
    assert!(s.life(1) >= 21);
    s.assert_life(0, 20);
    let _ = tap_for_mana;
}

#[test]
fn grove_of_the_burnwillows_gives_life_only_with_colored_mana() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::permanent,
        play::{cast, pay_rest, settle, tap_for_mana},
    };

    let mut s = five_color_unfunded_setup(&["Grove of the Burnwillows", "Grizzly Bears"]);
    let first = s.force_permanent_on_battlefield(0, "Grove of the Burnwillows");
    let second = s.force_permanent_on_battlefield(0, "Grove of the Burnwillows");
    // Paying {1}{G} with both: the colored mode gains the opponent 1 at once.
    cast(&mut s, "Grizzly Bears");
    pay_rest(&mut s);
    assert!(permanent(&s, first).tapped && permanent(&s, second).tapped);
    settle(&mut s);
    assert!((20..=22).contains(&s.life(1)));
    assert!(s.life(1) >= 21);
    s.assert_life(0, 20);
    let _ = tap_for_mana;
}
