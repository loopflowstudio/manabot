//! Dominaria United Commander card behavior.

use crate::support::{
    game::five_color_setup,
    inspect::{card_of, observed},
    play::{activate, settle},
};
use managym::state::ability::{Aggregate, ObjectProperty, ObjectSelector};
use managym::state::cost_modification::{CostModification, CostSubject};

#[test]
fn cr_201_5b_dane_keeps_its_self_reference_as_a_copy() {
    let mut s = five_color_setup(&["The Ever-Changing 'Dane", "Runeclaw Bear", "Hill Giant"]);
    let dane = s.force_permanent_on_battlefield(0, "The Ever-Changing 'Dane");
    let original = card_of(&s, dane);

    for (name, pt) in [("Runeclaw Bear", (2, 2)), ("Hill Giant", (3, 3))] {
        s.force_permanent_on_battlefield(0, name);
        s.set_player_mana_pool(0, "1");
        activate(&mut s, dane, 0);
        settle(&mut s);
        let view = s.game().characteristics(dane);
        assert_eq!(view.name, name);
        assert_eq!(view.pt(), pt);
        assert_eq!(card_of(&s, dane), original);
        // The retained ability is printed text: its policy row carries only
        // catalog tokens, not the activation's spending context.
        let copy = observed(&s, dane).copy.expect("copy row");
        assert_eq!(copy.name, name);
        assert_eq!(copy.exceptions.len(), 1);
    }
}

#[test]
fn dane_retains_its_written_cost_when_the_activation_was_discounted() {
    let mut s = five_color_setup(&["The Ever-Changing 'Dane", "Aegis Turtle"]);
    let dane = s.force_permanent_on_battlefield(0, "The Ever-Changing 'Dane");
    let source = card_of(&s, dane);
    // An injected source-power reduction can take the actual {1} all the
    // way to zero. Aegis Turtle's zero power leaves the copied cost unchanged.
    s.game_mut().state[source].activated_abilities[0].cost_modifications =
        vec![CostModification::reduce(
            CostSubject::This,
            ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum),
        )];
    s.force_permanent_on_battlefield(0, "Aegis Turtle");
    s.set_player_mana_pool(0, "0");

    assert_eq!(
        s.game().characteristics(dane).activated_abilities[0]
            .mana_cost
            .generic(),
        0
    );
    activate(&mut s, dane, 0);
    settle(&mut s);

    let view = s.game().characteristics(dane);
    assert_eq!(view.name, "Aegis Turtle");
    assert_eq!(view.activated_abilities[0].mana_cost.generic(), 1);
}
