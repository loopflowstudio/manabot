//! Tests for cards filed in `src/pcy.rs`, in card order.

use crate::support::{
    game::five_color_setup,
    inspect::hand,
    play::{cast, choose, choose_mode, pass_until, settle, spend_colorless},
};
use managym::agent::action::{Action, ActionSpaceKind};

/// Any opposing spell (creature or not) asks the caster to pay {1}; unpaid,
/// Study's controller may draw. The caster's own spells don't trigger it.
#[test]
fn rhystic_study_draws_unless_the_caster_pays_one() {
    for pay in [false, true] {
        let mut s = five_color_setup(&["Rhystic Study", "Gray Ogre", "Pyroclasm"]);
        s.force_permanent_on_battlefield(1, "Rhystic Study");
        let before = hand(&s, 1).len();
        cast(&mut s, "Gray Ogre");
        spend_colorless(&mut s);
        pass_until(&mut s, ActionSpaceKind::PayOrNot);
        assert_eq!(s.action_space().player.unwrap().0, 0, "the caster decides");
        let pool = s.game().state.players[0].mana_pool.total();
        if pay {
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
            spend_colorless(&mut s);
            assert_eq!(s.game().state.players[0].mana_pool.total(), pool - 1);
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
            assert_eq!(s.action_space().player.unwrap().0, 1);
            choose_mode(&mut s, 0);
        }
        settle(&mut s);
        assert_eq!(hand(&s, 1).len(), before + usize::from(!pay));
    }
}

/// The payment prompt appears when the trigger resolves, with the spell that
/// caused it still on the stack.
#[test]
fn rhystic_study_trigger_resolves_before_the_spell_that_caused_it() {
    use crate::support::inspect::zone_of;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Rhystic Study", "Gray Ogre"]);
    s.force_permanent_on_battlefield(1, "Rhystic Study");
    let ogre = cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Stack));
}

/// Rhystic Study only watches opposing spells: its controller's own spell
/// raises no payment prompt and draws nothing.
#[test]
fn rhystic_study_ignores_its_controllers_own_spell() {
    use crate::support::inspect::zone_of;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Rhystic Study", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Rhystic Study");
    let ogre = cast(&mut s, "Gray Ogre");
    let before = hand(&s, 0).len();
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Battlefield));
    assert_eq!(hand(&s, 0).len(), before, "no draw from our own Study");
}
