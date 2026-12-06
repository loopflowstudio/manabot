use crate::support::{
    game::{five_color_unfunded_setup, move_to_hand},
    inspect::{card_of, now, offered_cards, top_spell, zone_of},
    play::{cast_profile, select_card},
};
use managym::{
    agent::action::Action,
    flow::turn::StepKind,
    state::{card::SpellProfile, player::ManaPayment, zone::ZoneType},
};

#[test]
fn cr_716_3a_adventure_offers_respect_timing_and_sacrifice_cost() {
    use SpellProfile::{Adventure, Front};
    for (step, can_sacrifice, expected) in [
        (StepKind::Upkeep, false, &[][..]),
        (StepKind::Upkeep, true, &[Adventure][..]),
        (StepKind::Main, false, &[Front][..]),
        (StepKind::Main, true, &[Front, Adventure][..]),
    ] {
        let mut s = five_color_unfunded_setup(&["My Precious", "Gray Ogre", "Bear Cub"]);
        s.game_mut().skip_trivial = true;
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.force_permanent_on_battlefield(0, "Mountain");
        s.allow_priority_floats();
        s.advance_to_active_step(0, step);
        let sacrifices = can_sacrifice.then(|| {
            ["Gray Ogre", "Bear Cub"].map(|name| {
                let creature = s.force_permanent_on_battlefield(0, name);
                card_of(&s, creature)
            })
        });
        let card = move_to_hand(&mut s, "My Precious");
        s.set_player_mana_pool(0, "BBB");
        s.game_mut().scenario_refresh_priority().unwrap();
        let profiles: Vec<_> = s
            .action_space()
            .actions
            .iter()
            .filter_map(|action| match action {
                Action::CastSpell {
                    object, profile, ..
                } if *object == card => Some(*profile),
                _ => None,
            })
            .collect();
        assert_eq!(
            profiles.len(),
            expected.len(),
            "{step:?}, sacrifice {can_sacrifice}"
        );
        for &profile in expected {
            assert!(
                profiles.contains(&profile),
                "{profile:?} missing from {profiles:?}"
            );
            let mut cast = s.clone();
            cast_profile(&mut cast, card, profile);
            if profile == Adventure {
                assert_eq!(offered_cards(&cast).len(), 2);
                let [chosen, spared] = sacrifices.unwrap();
                select_card(&mut cast, chosen);
                assert_eq!(zone_of(&cast, chosen), Some(ZoneType::Graveyard));
                assert_eq!(zone_of(&cast, spared), Some(ZoneType::Battlefield));
            }
            let spell = top_spell(&cast);
            assert_eq!(spell.object, now(&cast, card));
            assert_eq!(spell.profile, profile);
            assert_eq!(
                spell.spent.total(),
                if profile == Adventure { 2 } else { 3 }
            );
        }
    }
}
