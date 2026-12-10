//! CR 303.4: Aura entry and enchantment legality.

use crate::support::{
    game::{move_from_library, move_to_hand, plant_in_graveyard, response_priority_setup},
    inspect::{card_of, permanent, permanent_of, zone_of},
    play::{cast, cast_card, settle},
};
use managym::{
    flow::event::GameEvent,
    state::{
        ability::{AttachHost, Effect, ObjectSelector},
        predicate::CardPredicate,
        zone::ZoneType,
    },
};

#[test]
fn cr_303_4f_g_returned_aura_needs_a_legal_host() {
    for legal_host in [false, true] {
        let mut s =
            response_priority_setup(&["Return to the Light Realms", "Pacifism", "Gray Ogre"]);
        let host = legal_host.then(|| s.force_permanent_on_battlefield(1, "Gray Ogre"));
        let aura = plant_in_graveyard(&mut s, 0, "Pacifism");
        let spell = cast(&mut s, "Return to the Light Realms");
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

    for (zone, aura_name) in [
        (ZoneType::Hand, "New Horizons"),
        (ZoneType::Graveyard, "New Horizons"),
        (ZoneType::Graveyard, "Pacifism"),
    ] {
        let mut s = response_priority_setup(&[aura_name, "Helpful Hunter"]);
        let aura = move_from_library(&mut s, 0, aura_name, zone);
        let mut entry = Effect::put_onto_battlefield(ObjectSelector::Selected, false);
        let Effect::Move { attach_to, .. } = &mut entry else {
            unreachable!()
        };
        *attach_to = Some(AttachHost::Permanent(Box::new(ObjectSelector::This)));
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
        if aura_name == "Pacifism" {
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
