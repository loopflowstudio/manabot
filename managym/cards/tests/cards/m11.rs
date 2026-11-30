//! Magic 2011 card behavior.

use crate::support::{
    game::five_color_setup,
    play::{cast, settle},
};
use managym::{flow::turn::StepKind, state::game_object::Target};

#[test]
fn diminish_changes_base_stats_without_erasing_pump() {
    let mut s = five_color_setup(&["Diminish", "Giant Growth", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    for spell in ["Giant Growth", "Diminish"] {
        cast(&mut s, spell);
        assert!(s.choose_target(Target::Permanent(giant)));
        settle(&mut s);
    }
    assert_eq!(s.game().characteristics(giant).pt(), (4, 4));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(giant).pt(), (3, 3));
}
