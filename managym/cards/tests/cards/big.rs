//! Big Score card behavior.

/// Simulacrum Synthesizer makes a Construct only for another artifact you
/// control with mana value 3 or greater; the Construct counts every artifact
/// you control, itself included, and keeps counting as artifacts come and go.
#[test]
fn simulacrum_synthesizer_makes_constructs_for_big_artifacts_only() {
    use crate::support::{game::five_color_setup, inspect::observed, play::enter_and_settle};

    let mut s = five_color_setup(&["Simulacrum Synthesizer", "Sol Ring", "Fireshrieker"]);
    s.force_permanent_on_battlefield(0, "Simulacrum Synthesizer");

    enter_and_settle(&mut s, "Sol Ring");
    assert!(s
        .battlefield_permanents_named(0, "Construct Token")
        .is_empty());

    enter_and_settle(&mut s, "Fireshrieker");
    let constructs = s.battlefield_permanents_named(0, "Construct Token");
    assert_eq!(constructs.len(), 1);
    // Synthesizer, Sol Ring, Fireshrieker and the Construct itself.
    let row = observed(&s, constructs[0]);
    assert_eq!((row.power, row.toughness), (4, 4));
}

/// An artifact cast with {X} has mana value 0 for X on the battlefield, so it
/// never meets Simulacrum Synthesizer's mana-value-3 threshold (CR 202.3e).
#[test]
fn simulacrum_synthesizer_reads_x_as_zero_for_an_artifact_cast_with_x() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, choose_mode, settle},
    };
    use managym::state::player::ManaPayment;

    let mut s = five_color_setup(&["Simulacrum Synthesizer", "Marketback Walker"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    s.force_permanent_on_battlefield(0, "Simulacrum Synthesizer");
    s.set_player_mana_pool(0, "8");
    cast(&mut s, "Marketback Walker");
    choose_mode(&mut s, 3);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Marketback Walker").len(),
        1
    );
    assert!(s
        .battlefield_permanents_named(0, "Construct Token")
        .is_empty());
}
