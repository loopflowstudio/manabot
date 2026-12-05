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
