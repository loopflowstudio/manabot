//! CR 303.4: Aura entry and enchantment legality.

use crate::support::{
    game::{move_to_hand, plant_in_graveyard, response_priority_setup},
    inspect::{card_of, permanent, permanent_of, zone_of},
    play::{cast_card, settle},
};
use managym::{
    flow::event::GameEvent,
    state::{
        ability::{Actor, AttachHost, Effect, ObjectSelector, TargetSpec},
        card::CardType,
        predicate::CardPredicate,
        zone::ZoneType,
    },
};

#[test]
fn cr_303_4f_g_returned_aura_needs_a_legal_host() {
    for legal_host in [false, true] {
        let mut s = response_priority_setup(&["Fumigate", "Pacifism", "Gray Ogre"]);
        let host = legal_host.then(|| s.force_permanent_on_battlefield(1, "Gray Ogre"));
        let aura = plant_in_graveyard(&mut s, 0, "Pacifism");
        let spell = move_to_hand(&mut s, "Fumigate");
        // Replenish's untargeted return, with only one enchantment in the pool.
        s.game_mut().state[spell].spell_effects = vec![Effect::put_onto_battlefield(
            ObjectSelector::graveyard(Actor::You, CardPredicate::card_type(CardType::Enchantment)),
            false,
        )];
        cast_card(&mut s, spell);
        settle(&mut s);
        assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
        if let Some(host) = host {
            let entered = permanent_of(&s, aura).expect("the Aura enters");
            assert_eq!(
                permanent(&s, entered).attached_object(),
                Some(card_of(&s, host))
            );
            assert_eq!(
                s.drain_events()
                    .iter()
                    .filter(|event| matches!(event, GameEvent::CardMoved {
                        to: ZoneType::Battlefield,
                        departed: Some(id),
                        ..
                    } if *id == aura))
                    .count(),
                1,
            );
        } else {
            assert_eq!(zone_of(&s, aura), Some(ZoneType::Graveyard));
            assert!(!s.drain_events().iter().any(|event| matches!(event,
                GameEvent::CardMoved { departed: Some(id), .. } if *id == aura
            )));
        }
    }
}

#[test]
fn cr_303_4i_an_aura_enters_only_if_it_can_enchant_the_specified_host() {
    use managym::state::ability::Ability;

    for (zone, legal) in [
        (ZoneType::Hand, false),
        (ZoneType::Graveyard, false),
        (ZoneType::Graveyard, true),
    ] {
        let mut s = response_priority_setup(&["Pacifism", "Helpful Hunter"]);
        let aura = if zone == ZoneType::Hand {
            move_to_hand(&mut s, "Pacifism")
        } else {
            plant_in_graveyard(&mut s, 0, "Pacifism")
        };
        if !legal {
            s.game_mut().state[aura].spell_effects = vec![Effect::enchant(TargetSpec::permanent(
                CardPredicate::card_type(CardType::Land),
            ))];
        }

        let mut entry = Effect::put_onto_battlefield(ObjectSelector::Selected, false);
        let Effect::Move { attach_to, .. } = &mut entry else {
            unreachable!()
        };
        *attach_to = Some(AttachHost::Permanent(ObjectSelector::This));
        let hunt = move_to_hand(&mut s, "Helpful Hunter");
        s.game_mut().state[hunt].abilities = vec![Ability::enters(vec![Effect::select_cards(
            ObjectSelector::Zone(zone),
            CardPredicate::subtype("Aura"),
            1,
            1.into(),
            vec![entry],
            vec![],
        )])];

        cast_card(&mut s, hunt);
        settle(&mut s);

        let hunter = permanent_of(&s, hunt).expect("the host enters");
        if legal {
            let entered = permanent_of(&s, aura).expect("the Aura enters");
            assert_eq!(
                permanent(&s, entered).attached_object(),
                Some(card_of(&s, hunter))
            );
        } else {
            assert_eq!(zone_of(&s, aura), Some(zone));
            assert!(!s.drain_events().iter().any(|event| matches!(event,
                GameEvent::CardMoved { departed: Some(id), .. } if *id == aura
            )));
        }
    }
}
