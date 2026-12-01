//! Printed colors and mana value from mana symbols (CR 202.2–202.3).

use managym::state::{
    card::PrintedCharacteristics,
    mana::{Color, Colors, ManaCost},
};

#[test]
fn cr_202_2a_colored_pips_define_default_colors() {
    for (cost, colors) in [
        ("{2}{W}", Colors::from([Color::White])),
        ("{2}", Colors::default()),
        ("{2}{W}{B}", Colors::from([Color::White, Color::Black])),
    ] {
        let printed = PrintedCharacteristics {
            mana_cost: Some(ManaCost::parse(cost)),
            ..Default::default()
        };
        assert_eq!(printed.colors(), colors);
    }
}

#[test]
fn cr_202_3_mana_value_counts_generic_and_colored_pips() {
    assert_eq!(ManaCost::parse("{3}{U}{U}").mana_value, 5);
}

#[test]
fn cr_202_3f_each_two_color_hybrid_symbol_counts_as_one() {
    assert_eq!(ManaCost::parse("{1}{W/U}{W/U}").mana_value, 3);
}
