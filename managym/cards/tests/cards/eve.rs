//! Tests for Eventide cards.

use crate::support::{
    game::{
        clear_summoning_sickness, five_color_unfunded_setup, move_to_hand, until_end_of_turn,
        Scenario,
    },
    inspect::{assert_choice_contract, tapped, zone_of},
    play::{activate, cast_card, castable, choose_mode, offers_ability},
};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    state::{
        card::CardType,
        effect::Modification,
        game_object::{PermanentId, PlayerId},
        mana::{Color, Mana},
        zone::ZoneType,
    },
};

fn tap_bloom_tender(s: &mut Scenario, tender: PermanentId) {
    activate(s, tender, 0);
    if s.action_space().kind == ActionSpaceKind::Modal && s.action_space().actions.len() == 1 {
        choose_mode(s, 0);
    }
}

#[test]
fn bloom_tender_taps_for_its_own_color_when_ready() {
    let mut s = five_color_unfunded_setup(&["Bloom Tender"]);
    let tender = s.force_permanent_on_battlefield(0, "Bloom Tender");
    s.allow_priority_floats();
    assert!(!offers_ability(&mut s, tender, 0));

    clear_summoning_sickness(&mut s, tender);
    tap_bloom_tender(&mut s, tender);
    assert!(tapped(&s, tender));
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("G"));
}

#[test]
fn bloom_tender_counts_distinct_effective_colors_of_controlled_permanents() {
    let mut s = five_color_unfunded_setup(&["Bloom Tender", "Gray Ogre", "Progenitus"]);
    let tender = s.force_permanent_on_battlefield(0, "Bloom Tender");
    let twin = s.force_permanent_on_battlefield(0, "Bloom Tender");
    let plains = s.force_permanent_on_battlefield(0, "Plains");
    until_end_of_turn(
        &mut s,
        plains,
        Modification::SetColors([Color::White, Color::Black].into()),
    );
    s.force_permanent_on_battlefield(0, "Island");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut()
        .create_token("token.treasure", PlayerId(0))
        .unwrap();
    clear_summoning_sickness(&mut s, tender);
    clear_summoning_sickness(&mut s, twin);
    s.allow_priority_floats();

    tap_bloom_tender(&mut s, tender);
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("WBG"));

    s.force_permanent_on_battlefield(0, "Progenitus");
    tap_bloom_tender(&mut s, twin);
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("WWUBBRGG"));
}

#[test]
fn bloom_tender_triggers_heartbeat_only_when_it_produces_mana() {
    let mut s = five_color_unfunded_setup(&["Bloom Tender", "Heartbeat of Spring"]);
    let tender = s.force_permanent_on_battlefield(0, "Bloom Tender");
    s.force_permanent_on_battlefield(1, "Heartbeat of Spring");
    clear_summoning_sickness(&mut s, tender);
    // Heartbeat listens to lands tapped for mana, so give Tender the land type.
    until_end_of_turn(&mut s, tender, Modification::AddTypes(vec![CardType::Land]));
    until_end_of_turn(&mut s, tender, Modification::SetColors(Default::default()));
    s.allow_priority_floats();

    let mut no_colors = s.clone();
    assert!(no_colors
        .game()
        .semantic_decision_frame()
        .unwrap()
        .offers
        .iter()
        .any(|offer| offer.label == "Tap Bloom Tender for no mana"));
    tap_bloom_tender(&mut no_colors, tender);
    assert!(tapped(&no_colors, tender));
    assert_eq!(no_colors.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(no_colors.game().state.players[0].mana_pool.total(), 0);

    until_end_of_turn(
        &mut s,
        tender,
        Modification::SetColors([Color::Blue, Color::Green].into()),
    );
    tap_bloom_tender(&mut s, tender);
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("UG"));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().actions.len(), 2);
    assert_choice_contract(&s);
    choose_mode(&mut s, 0);
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("UUG"));
}

#[test]
fn bloom_tender_payment_uses_a_color_before_sacrificing_its_only_source() {
    let mut s = five_color_unfunded_setup(&["Bloom Tender", "Dictate of Kruphix"]);
    let tender = s.force_permanent_on_battlefield(0, "Bloom Tender");
    clear_summoning_sickness(&mut s, tender);
    let treasure = s
        .game_mut()
        .create_token("token.treasure", PlayerId(0))
        .unwrap();
    until_end_of_turn(
        &mut s,
        treasure,
        Modification::SetColors([Color::Blue].into()),
    );
    s.allow_priority_floats();
    let dictate = move_to_hand(&mut s, "Dictate of Kruphix");
    assert!(castable(&mut s, dictate));

    let mut sacrificed_first = s.clone();
    activate(&mut sacrificed_first, treasure, 0);
    choose_mode(&mut sacrificed_first, Color::Blue as usize);
    assert_eq!(
        sacrificed_first.game().state.players[0].mana_pool,
        Mana::parse("U")
    );
    assert!(!castable(&mut sacrificed_first, dictate));

    assert_choice_contract(&s);
    cast_card(&mut s, dictate);
    assert!(!s.action_space().actions.iter().any(|action| matches!(
        action,
        Action::ActivateAbility { permanent, .. } if *permanent == treasure
    )));
    tap_bloom_tender(&mut s, tender);
    activate(&mut s, treasure, 0);
    choose_mode(&mut s, Color::Blue as usize);
    assert_eq!(zone_of(&s, dictate), Some(ZoneType::Stack));
    assert!(tapped(&s, tender));
    assert!(s.game().state.permanents[treasure].is_none());
}
