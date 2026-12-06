//! Tests for cards filed in `src/j25.rs`.

use crate::support::{
    game::five_color_setup,
    inspect::{card_of, keywords, offered_cards, permanent},
    play::{cast, resolve_top, select_card, settle, spend_colorless},
};
use managym::state::{card::Keyword, game_object::Target, stack_object::StackObject};

#[test]
fn cr_707_10e_frontline_heroism_chooses_one_of_two_created_soldiers() {
    let mut s = five_color_setup(&[
        "Anointed Procession",
        "Frontline Heroism",
        "Moment of Triumph",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Anointed Procession");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "2R");
    cast(&mut s, "Frontline Heroism");
    spend_colorless(&mut s);
    settle(&mut s);
    let old_soldiers = s.battlefield_permanents_named(0, "Soldier Token");
    assert_eq!(old_soldiers.len(), 2);

    s.set_player_mana_pool(0, "W");
    cast(&mut s, "Moment of Triumph");
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    let soldiers: Vec<_> = s
        .battlefield_permanents_named(0, "Soldier Token")
        .into_iter()
        .filter(|id| !old_soldiers.contains(id))
        .collect();
    let [first, second] = soldiers[..] else {
        panic!("expected two new Soldiers")
    };
    let offered = offered_cards(&s);
    for id in soldiers {
        assert!(keywords(&s, id).has(Keyword::Haste));
        assert!(offered.contains(&card_of(&s, id)));
    }
    assert_eq!(offered.len(), 2);
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [StackObject::Spell(_), StackObject::TriggeredAbility(_)]
    ));
    for (chosen, other) in [(first, second), (second, first)] {
        let mut branch = s.clone();
        let choice = permanent(&branch, chosen).object;
        select_card(&mut branch, choice);
        let [StackObject::Spell(_), StackObject::Spell(copy)] =
            branch.game().state.stack_objects.as_slice()
        else {
            panic!("the spell and its copy remain after the trigger resolves")
        };
        assert_eq!(copy.targets, [Target::Permanent(chosen)]);
        resolve_top(&mut branch);
        assert_eq!(branch.game().characteristics(chosen).power, 3);
        assert_eq!(branch.game().characteristics(other).power, 1);
        assert_eq!(branch.game().characteristics(ogre).power, 2);
        branch.assert_life(0, 22);
        settle(&mut branch);
        assert_eq!(branch.game().characteristics(ogre).power, 4);
        branch.assert_life(0, 24);
    }
}

#[test]
fn frontline_heroism_still_makes_a_soldier_when_the_original_is_countered() {
    use crate::support::{game::force_new_card_in_hand, play::cast_card};

    let mut s = five_color_setup(&[
        "Frontline Heroism",
        "Moment of Triumph",
        "Gray Ogre",
        "Counterspell",
    ]);
    s.force_permanent_on_battlefield(0, "Frontline Heroism");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Moment of Triumph");
    assert!(s.choose_target(Target::Permanent(ogre)));
    let [spell, StackObject::TriggeredAbility(_)] = s.game().state.stack_objects.as_slice() else {
        panic!("Heroism's trigger must be above the spell");
    };
    let original = spell.as_target();
    let counter = force_new_card_in_hand(&mut s, 1, "Counterspell");
    s.set_player_mana_pool(1, "UU");
    s.pass_priority();
    cast_card(&mut s, counter);
    assert!(s.choose_target(original));
    resolve_top(&mut s);
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [StackObject::TriggeredAbility(_)]
    ));
    settle(&mut s);
    let [soldier] = s.battlefield_permanents_named(0, "Soldier Token")[..] else {
        panic!("one Soldier");
    };
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
    assert_eq!(s.game().characteristics(soldier).pt(), (3, 3));
    s.assert_life(0, 22);
}

#[test]
fn frontline_heroism_retargets_every_occurrence_of_the_same_target() {
    use crate::support::{game::move_to_hand, play::cast_card};
    use managym::state::{
        ability::{Effect, ObjectSelector, TargetRequirement, TargetSpec},
        effect::Modification,
    };

    for same_creature in [false, true] {
        let mut s = five_color_setup(&["Frontline Heroism", "Moment of Triumph", "Gray Ogre"]);
        s.force_permanent_on_battlefield(0, "Frontline Heroism");
        let original = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let other = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let spell = move_to_hand(&mut s, "Moment of Triumph");
        // Separate instances of "target" can name the same object (CR 115.3).
        s.game_mut().state[spell].targeting.clear();
        s.game_mut().state[spell].spell_effects = (0..2)
            .map(|index| Effect::TargetClause {
                requirement: TargetRequirement::one(TargetSpec::creature()),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::ClauseTarget(index),
                    Modification::pump(1, 0),
                )],
            })
            .collect();
        cast_card(&mut s, spell);
        assert!(s.choose_target(Target::Permanent(original)));
        assert!(s.choose_target(Target::Permanent(if same_creature {
            original
        } else {
            other
        })));

        if same_creature {
            resolve_top(&mut s);
            let [soldier] = s.battlefield_permanents_named(0, "Soldier Token")[..] else {
                panic!("one Soldier");
            };
            let [StackObject::Spell(_), StackObject::Spell(copy)] =
                s.game().state.stack_objects.as_slice()
            else {
                panic!("the spell and its copy remain after the trigger resolves");
            };
            assert_eq!(copy.targets, [Target::Permanent(soldier); 2]);
            resolve_top(&mut s);
            assert_eq!(s.game().characteristics(soldier).pt(), (3, 1));
            assert_eq!(s.game().characteristics(original).pt(), (2, 2));
        } else {
            settle(&mut s);
            assert!(s
                .battlefield_permanents_named(0, "Soldier Token")
                .is_empty());
        }
    }
}

#[test]
fn frontline_heroism_copies_an_aura_spell_without_doubling_the_aura_token() {
    use crate::support::inspect::{hand, permanent_of};
    use managym::state::{game_object::ObjectKind, player::ManaPayment};

    let mut s = five_color_setup(&[
        "Frontline Heroism",
        "Anointed Procession",
        "Sheltering Boughs",
        "Gray Ogre",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "Frontline Heroism");
    s.force_permanent_on_battlefield(0, "Anointed Procession");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let aura = cast(&mut s, "Sheltering Boughs");
    assert!(s.choose_target(Target::Permanent(ogre)));
    let before = hand(&s, 0).len();
    resolve_top(&mut s);
    let soldiers = s.battlefield_permanents_named(0, "Soldier Token");
    assert_eq!(soldiers.len(), 2);
    let soldier = card_of(&s, soldiers[0]);
    select_card(&mut s, soldier);
    settle(&mut s);

    assert_eq!(hand(&s, 0).len(), before + 2, "both Auras enter");
    let original = permanent_of(&s, aura).unwrap();
    let auras = s.battlefield_permanents_named(0, "Sheltering Boughs");
    assert_eq!(
        auras.len(),
        2,
        "Procession doubles the Soldier, not the Aura"
    );
    let copy = auras.into_iter().find(|&id| id != original).unwrap();
    assert_eq!(s.game().state[card_of(&s, copy)].kind(), ObjectKind::Token);
    assert_eq!(permanent(&s, copy).attached_object(), Some(soldier));
    assert_eq!(
        permanent(&s, original).attached_object(),
        Some(card_of(&s, ogre))
    );
}
