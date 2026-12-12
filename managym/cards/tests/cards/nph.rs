//! Tests for cards filed in `src/nph.rs`, in card order.

use crate::support::{
    game::{clear_summoning_sickness, five_color_setup},
    play::{cast_owned, settle, spend_colorless},
};
use managym::state::card::Keyword;

/// Dismember's Phyrexian mana can be paid with colored mana; -5/-5 kills a 2/2.
#[test]
fn dismember_gives_a_creature_minus_five_minus_five() {
    let mut s = five_color_setup(&["Dismember", "Gray Ogre", "Craw Wurm"]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Craw Wurm");
    cast_owned(&mut s, "Dismember");
    s.choose_target_named("Craw Wurm");
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Craw Wurm").is_empty());
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 1);
}

#[test]
fn triumph_of_the_hordes_pumps_and_grants_trample_and_infect_to_your_creatures() {
    let mut s = five_color_setup(&["Triumph of the Hordes", "Gray Ogre", "Craw Wurm"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    clear_summoning_sickness(&mut s, ogre);
    cast_owned(&mut s, "Triumph of the Hordes");
    spend_colorless(&mut s);
    settle(&mut s);
    let mine = s.game().characteristics(ogre);
    assert_eq!(mine.pt(), (3, 3));
    assert!(mine.keywords.has(Keyword::Infect) && mine.keywords.has(Keyword::Trample));
    assert_eq!(s.game().characteristics(wurm).pt(), (6, 4));
}

/// A Phyrexian symbol counts 1 toward mana value even when life pays for it.
#[test]
fn dismember_mana_value_is_three_when_life_pays_the_phyrexian_symbols() {
    use crate::support::game::move_to_hand;
    let mut s = five_color_setup(&["Dismember"]);
    let card = move_to_hand(&mut s, "Dismember");
    assert_eq!(s.game().state[card].mana_value_with_x(0), 3);
}

/// Beast Within: the destroyed permanent's controller (not the caster) gets the
/// Beast, and an indestructible permanent survives yet still yields one.
#[test]
fn beast_within_gives_the_beast_to_the_targets_controller() {
    use crate::support::play::cast;
    use managym::state::game_object::Target;

    for (target, survives) in [("Gray Ogre", false), ("Darksteel Colossus", true)] {
        let mut s = five_color_setup(&["Beast Within", target]);
        let victim = s.force_permanent_on_battlefield(1, target);
        cast(&mut s, "Beast Within");
        spend_colorless(&mut s);
        assert!(s.choose_target(Target::Permanent(victim)));
        settle(&mut s);
        assert_eq!(s.battlefield_permanents_named(1, "Beast Token").len(), 1);
        assert!(s.battlefield_permanents_named(0, "Beast Token").is_empty());
        assert_eq!(
            s.battlefield_permanents_named(1, target).len(),
            usize::from(survives)
        );
    }
}
