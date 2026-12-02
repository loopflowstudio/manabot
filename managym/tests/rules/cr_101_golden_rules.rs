use managym::{
    flow::{event::GameEvent, turn::StepKind},
    state::{
        ability::{Ability, Effect, TriggerCondition, TriggerSubject},
        game_object::PlayerId,
        predicate::CardPredicate,
        zone::ZoneType,
    },
};

use crate::support::{
    game::{five_color_setup, inject_ability, move_to_hand},
    inspect::{card_of, offered_cards, zone_of},
    play::{cast_card, resolve_top, select_card, settle},
};

#[test]
fn cr_101_4_each_player_chooses_before_either_sacrifice() {
    let mut s = five_color_setup(&["Gray Ogre", "Bear Cub", "Unsummon"]);
    let choices = [0, 1].map(|player| {
        ["Gray Ogre", "Bear Cub"].map(|name| {
            let creature = s.force_permanent_on_battlefield(player, name);
            card_of(&s, creature)
        })
    });
    // Each departing creature witnesses the other's death only if both
    // departures share the same pre-event battlefield snapshot.
    for [chosen, _] in choices {
        inject_ability(
            &mut s,
            chosen,
            Ability::Triggered {
                condition: TriggerCondition::Dies {
                    subject: TriggerSubject::another(CardPredicate::creature()),
                },
                intervening_if: None,
                effects: vec![Effect::gain_life(1)],
            },
        );
    }
    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();
    s.set_player_mana_pool(0, "U");
    let spell = move_to_hand(&mut s, "Unsummon");
    s.game_mut().state[spell].spell_effects = vec![Effect::EachPlayerSacrifices {
        predicate: CardPredicate::creature(),
        count: 1,
    }];
    s.game_mut().skip_trivial = false;
    cast_card(&mut s, spell);
    resolve_top(&mut s);

    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert_eq!(offered_cards(&s), choices[1]);
    // The engine offers the complementary choice of which creature to keep.
    select_card(&mut s, choices[1][1]);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert_eq!(offered_cards(&s), choices[0]);
    for card in choices.into_iter().flatten() {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
    }
    let events = s.drain_events();
    assert!(!events
        .iter()
        .any(|e| matches!(e, GameEvent::PermanentSacrificed { .. })));
    select_card(&mut s, choices[0][1]);

    for [chosen, spared] in choices {
        assert_eq!(zone_of(&s, chosen), Some(ZoneType::Graveyard));
        assert_eq!(zone_of(&s, spared), Some(ZoneType::Battlefield));
    }
    settle(&mut s);
    s.assert_life(0, 21);
    s.assert_life(1, 21);
}
