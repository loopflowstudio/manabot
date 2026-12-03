use managym::state::ability::PaymentCost;
use managym::state::payment::How;
use managym::state::{
    ability::{Effect, EffectValue},
    card::ActivatedAbilityDefinition,
    mana::Mana,
    predicate::CardPredicate,
};

use crate::support::{
    game::five_color_unfunded_setup,
    inspect::{card_of, tapped},
    play::{offers_ability, tap_for_mana},
};

#[test]
fn cr_605_2_zero_output_or_a_tapped_source_does_not_change_ability_kind() {
    let mut s = five_color_unfunded_setup(&["Sol Ring", "Gray Ogre"]);
    let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
    let object = card_of(&s, artifact);
    let object = &mut s.game_mut().state[object];
    object.mana_abilities.clear();
    object.activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: vec![Effect::AddMana {
            mana: Mana::parse("G"),
            amount: EffectValue::BattlefieldMatching {
                predicate: CardPredicate::creature(),
            },
            until_end_of_combat: false,
        }],
        ..Default::default()
    }];
    s.allow_priority_floats();
    assert!(s.game().characteristics(artifact).activated_abilities[0].is_mana_ability());
    tap_for_mana(&mut s, artifact);
    assert!(tapped(&s, artifact));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    assert!(s.game().state.stack_objects.is_empty());

    s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(s.game().characteristics(artifact).activated_abilities[0].is_mana_ability());
    assert!(!offers_ability(&mut s, artifact, 0));
}
