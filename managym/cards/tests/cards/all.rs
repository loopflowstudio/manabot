#[test]
fn cr_713_8c_false_demise_returns_both_meld_cards_under_its_control() {
    use crate::support::{
        cards::meld_chittering_host,
        game::five_color_setup,
        inspect::{permanent, permanent_of, zone_of},
        play::{cast, settle, spend_colorless},
    };
    use managym::{
        flow::turn::StepKind,
        state::{
            game_object::{PlayerId, Target},
            zone::ZoneType,
        },
    };

    let mut s = five_color_setup(&[
        "Graf Rats",
        "Midnight Scavengers",
        "False Demise",
        "Day of Judgment",
    ]);
    let (host, cards) = meld_chittering_host(&mut s, 1);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "4UWW");
    let demise = cast(&mut s, "False Demise");
    assert!(s.choose_target(Target::Permanent(host)));
    spend_colorless(&mut s);
    settle(&mut s);
    cast(&mut s, "Day of Judgment");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, demise), Some(ZoneType::Graveyard));
    assert!(s
        .battlefield_permanents_named(1, "Chittering Host")
        .is_empty());
    for card in cards {
        assert_eq!(
            permanent(&s, permanent_of(&s, card).unwrap()).controller,
            PlayerId(0)
        );
    }
}
