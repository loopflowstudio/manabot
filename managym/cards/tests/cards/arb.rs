//! Tests for cards filed in `src/arb.rs`, in card order.

use crate::support::{
    game::{five_color_setup, move_card},
    play::{cast, settle},
};
use managym::state::{game_object::Target, zone::ZoneType};

/// Maelstrom Pulse destroys its target and every other permanent with the
/// same name, on either side, at once. A target gone before resolution
/// leaves the spell without a legal target, and nothing is destroyed.
#[test]
fn maelstrom_pulse_destroys_the_target_and_its_namesakes() {
    for target_leaves in [false, true] {
        let mut s = five_color_setup(&["Maelstrom Pulse", "Gray Ogre", "Hill Giant"]);
        let target = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let namesakes = [
            s.force_permanent_on_battlefield(1, "Gray Ogre"),
            s.force_permanent_on_battlefield(0, "Gray Ogre"),
        ];
        let other = s.force_permanent_on_battlefield(1, "Hill Giant");
        cast(&mut s, "Maelstrom Pulse");
        assert!(s.choose_target(Target::Permanent(target)));
        if target_leaves {
            let object = s.game().permanent_object(target).unwrap();
            move_card(&mut s, object, ZoneType::Hand);
        }
        settle(&mut s);
        for namesake in namesakes {
            assert_eq!(
                s.game().state.permanents[namesake].is_some(),
                target_leaves,
                "namesakes survive only a fizzle"
            );
        }
        assert!(s.game().state.permanents[other].is_some());
    }
}

#[test]
fn maelstrom_pulse_checks_only_its_target_and_matches_actual_token_names() {
    use crate::support::{
        game::until_end_of_turn,
        inspect::{card_of, offered_targets, top_spell, zone_of},
        play::play_and_settle,
    };
    use managym::state::{
        card::{Keyword, Keywords},
        effect::Modification,
        game_object::PlayerId,
    };

    let mut s = five_color_setup(&["Maelstrom Pulse", "Resolute Reinforcements"]);
    play_and_settle(&mut s, "Resolute Reinforcements");
    let [soldier] = s.battlefield_permanents_named(0, "Soldier Token")[..] else {
        panic!("Reinforcements makes a Soldier Token");
    };
    let namesake = s
        .game_mut()
        .create_token("token.soldier", PlayerId(1))
        .unwrap();
    let different_name = s
        .game_mut()
        .create_token("token.cat_1_1_w", PlayerId(1))
        .unwrap();
    let kept = card_of(&s, soldier);
    let destroyed = card_of(&s, namesake);
    let other = card_of(&s, different_name);
    for (permanent, keyword) in [
        (soldier, Keyword::Indestructible),
        (namesake, Keyword::Hexproof),
    ] {
        until_end_of_turn(
            &mut s,
            permanent,
            Modification::AddKeywords(Keywords::of(&[keyword])),
        );
    }
    cast(&mut s, "Maelstrom Pulse");
    assert!(!offered_targets(&s).contains(&Target::Permanent(namesake)));
    assert!(s.choose_target(Target::Permanent(soldier)));
    crate::support::play::spend_colorless(&mut s);
    assert_eq!(top_spell(&s).answers.chosen, [Target::Permanent(soldier)]);
    let mut illegal = s.clone();
    move_card(&mut illegal, kept, ZoneType::Exile);
    settle(&mut illegal);
    assert_eq!(zone_of(&illegal, destroyed), Some(ZoneType::Battlefield));
    settle(&mut s);
    assert_eq!(zone_of(&s, kept), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, destroyed), None);
    assert_eq!(zone_of(&s, other), Some(ZoneType::Battlefield));
}

/// Sen Triplets' upkeep trigger lets its controller cast spells and play
/// lands from the targeted opponent's hand for the turn, and not before the
/// trigger resolves.
#[test]
fn sen_triplets_opens_the_opponents_hand_to_its_controller() {
    use crate::support::{
        game::move_from_library,
        inspect::{can_cast, can_play_land},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        flow::turn::StepKind,
        state::game_object::PlayerId,
    };

    let mut s = five_color_setup(&["Sen Triplets", "Gray Ogre", "Dryad Arbor"]);
    s.force_permanent_on_battlefield(0, "Sen Triplets");
    let mine = crate::support::game::move_to_hand(&mut s, "Gray Ogre");
    let spell = move_from_library(&mut s, 1, "Gray Ogre", ZoneType::Hand);
    let land = move_from_library(&mut s, 1, "Dryad Arbor", ZoneType::Hand);
    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Mountain");
    }
    assert!(can_cast(&s, mine), "baseline");
    assert!(!can_cast(&s, spell) && !can_play_land(&s, land));
    // Back in a new turn's upkeep, the trigger targets the lone opponent.
    s.advance_to_active_step(0, StepKind::Upkeep);
    while s.action_space().kind != ActionSpaceKind::Priority
        || s.action_space().player != Some(PlayerId(0))
    {
        if s.choose_target(managym::state::game_object::Target::Player(PlayerId(1))) {
            continue;
        }
        s.pass_priority();
    }
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(can_cast(&s, mine), "own hand still castable");
    assert!(can_cast(&s, spell), "opponent's hand spell is castable");
    assert!(can_play_land(&s, land), "opponent's hand land is playable");
}
