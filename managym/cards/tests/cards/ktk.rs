//! Tests for cards filed in `src/ktk.rs`, in card order.

use crate::support::{
    game::five_color_setup,
    inspect::top_spell,
    play::{cast, settle, spend_colorless, spend_named, tapped_dual_land_pays_either_color},
};
use managym::agent::action::ActionSpaceKind;

#[test]
fn prowess_resolves_above_the_noncreature_spell() {
    let mut s = five_color_setup(&["Monastery Swiftspear", "Abandon Attachments"]);
    let swift = s.force_permanent_on_battlefield(0, "Monastery Swiftspear");
    cast(&mut s, "Abandon Attachments");
    spend_named(&mut s, |label| label.starts_with("Spend {U}"));
    spend_colorless(&mut s);
    assert_eq!(top_spell(&s).spent.amounts(), [0, 1, 0, 0, 0, 1]);
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.game().characteristics(swift).power, 2);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);
}

#[test]
fn prowess_ignores_artifact_creatures_and_land_plays() {
    use crate::support::play::play_land;
    let mut s = five_color_setup(&["Monastery Swiftspear", "Juggernaut", "Abandon Attachments"]);
    let swift = s.force_permanent_on_battlefield(0, "Monastery Swiftspear");
    play_land(&mut s, "Mountain");
    assert!(s.game().state.stack_objects.is_empty());
    s.set_player_mana_pool(0, "4");
    cast(&mut s, "Juggernaut");
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);
    assert_eq!(s.game().characteristics(swift).pt(), (1, 2));

    s.set_player_mana_pool(0, "1U");
    cast(&mut s, "Abandon Attachments");
    settle(&mut s);
    assert_eq!(s.game().characteristics(swift).pt(), (2, 3));
}

#[test]
fn prowess_still_resolves_if_the_noncreature_spell_is_countered() {
    use crate::support::cards::counter_pending_spell;
    let mut s = five_color_setup(&[
        "Monastery Swiftspear",
        "Abandon Attachments",
        "Counterspell",
    ]);
    let swift = s.force_permanent_on_battlefield(0, "Monastery Swiftspear");
    s.set_player_mana_pool(0, "1U");
    let spell = cast(&mut s, "Abandon Attachments");
    s.set_player_mana_pool(1, "UU");
    counter_pending_spell(&mut s, spell, 1);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert_eq!(s.game().characteristics(swift).pt(), (1, 2));
    settle(&mut s);
    assert_eq!(s.game().characteristics(swift).pt(), (2, 3));
}

/// The ten gain-lands enter tapped, gain 1 life as they enter and pay either
/// of their two colors, and no other.
#[test]
fn gain_lands_enter_tapped_gain_one_life_and_supply_either_color() {
    let lands = [
        ("Bloodfell Caves", "BR"),
        ("Blossoming Sands", "GW"),
        ("Dismal Backwater", "UB"),
        ("Jungle Hollow", "BG"),
        ("Rugged Highlands", "RG"),
        ("Scoured Barrens", "WB"),
        ("Swiftwater Cliffs", "UR"),
        ("Thornwood Falls", "GU"),
        ("Tranquil Cove", "WU"),
        ("Wind-Scarred Crag", "RW"),
    ];
    for (name, colors) in lands {
        tapped_dual_land_pays_either_color(name, colors, |s, _| {
            settle(s);
            s.assert_life(0, 21);
        });
    }
}

/// The clan tri-lands enter tapped and pay any one of their three colors.
#[test]
fn tri_lands_enter_tapped_and_supply_any_of_three_colors() {
    for (name, colors) in [
        ("Frontier Bivouac", "GUR"),
        ("Opulent Palace", "BGU"),
        ("Sandsteppe Citadel", "WBG"),
    ] {
        crate::support::play::tapped_dual_land_pays_either_color(name, colors, |_, _| {});
    }
}
