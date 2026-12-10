//! Tests for cards filed in `src/ddn.rs`, in card order.

use crate::support::play::tapped_dual_land_pays_either_color;

/// The clan tri-lands enter tapped and pay any one of their three colors.
#[test]
fn tri_lands_enter_tapped_and_supply_any_of_three_colors() {
    for (name, colors) in [("Mystic Monastery", "URW"), ("Nomad Outpost", "RWB")] {
        tapped_dual_land_pays_either_color(name, colors, |_, _| {});
    }
}
