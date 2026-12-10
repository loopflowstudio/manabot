//! An effect can still refer to the same object after it changes type (CR 700.7).

use crate::support::{
    game::{five_color_setup, move_to_hand, until_end_of_turn},
    inspect::{card_of, zone_of},
    play::{cast_card, resolve_top, spend_colorless},
};
use managym::{
    flow::turn::StepKind,
    state::{
        ability::{Effect, ObjectSelector, TargetSpec},
        card::CardType,
        effect::Modification,
        game_object::Target,
        zone::ZoneType,
    },
};

#[test]
fn cr_700_7_delayed_destruction_finds_a_subject_that_stopped_being_a_creature() {
    let mut s = five_color_setup(&["Gray Ogre", "Day of Judgment"]);
    let creature = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = card_of(&s, creature);
    assert!(s.game().characteristics(creature).is_creature());

    let spell = move_to_hand(&mut s, "Day of Judgment");
    let target = ObjectSelector::target(TargetSpec::creature());
    s.game_mut().state[spell].spell_effects = vec![
        Effect::ApplyContinuous {
            affected: target.clone(),
            modification: Modification::pump(2, 2),
            duration: managym::state::effect::EffectDuration::EndOfTurn,
        },
        Effect::at_next_end_step(target, vec![Effect::destroy(ObjectSelector::Remembered)]),
    ]
    .into();
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(creature)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.game().characteristics(creature).pt(), (4, 4));

    until_end_of_turn(
        &mut s,
        creature,
        Modification::SetTypes {
            types: vec![CardType::Land],
            subtypes: vec![],
        },
    );
    assert!(!s.game().characteristics(creature).is_creature());
    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}
