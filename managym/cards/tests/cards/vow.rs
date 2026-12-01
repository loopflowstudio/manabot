//! Tests for cards filed in `src/vow.rs`, in card order.

use crate::support::{
    game::{five_color_setup, move_from_library, Scenario},
    inspect::{can_activate, can_activate_card, permanent_of},
    play::{activate, activate_card, activate_named, choose, select_card, settle},
};
use managym::{
    agent::action::Action,
    flow::turn::StepKind,
    state::{
        game_object::{ObjectId, PermanentId, PlayerId},
        zone::ZoneType,
    },
};

fn blood(s: &mut Scenario, player: usize) -> PermanentId {
    s.game_mut()
        .create_token("token.blood", PlayerId(player))
        .expect("Blood token")
}

fn object(s: &Scenario, permanent: PermanentId) -> ObjectId {
    s.game().state.permanents[permanent]
        .as_ref()
        .unwrap()
        .object
}

/// The permanents the pending sacrifice payment offers.
fn sacrifice_offers(s: &Scenario) -> Vec<ObjectId> {
    s.action_space()
        .actions
        .iter()
        .filter_map(|action| match action {
            Action::SelectCard { object, .. } => Some(*object),
            _ => None,
        })
        .collect()
}

#[test]
fn blood_token_discards_then_draws_and_needs_a_card_in_hand() {
    let mut s = five_color_setup(&["Llanowar Elves"]);
    let token = blood(&mut s, 0);
    crate::support::game::clear_hand(&mut s, 0);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, token), "no card to discard");

    s.force_card_in_hand(0, "Llanowar Elves");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_activate(&s, token));
    let library = s.zone_size(0, ZoneType::Library);
    activate(&mut s, token, 0);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    settle(&mut s);
    assert!(s.game().state.permanents[token].is_none());
    s.assert_zone_size(0, ZoneType::Hand, 1);
    s.assert_zone_size(0, ZoneType::Library, library - 1);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 1);
}

#[test]
fn falkenrath_forebear_returns_by_sacrificing_two_distinct_blood_tokens() {
    let mut s = five_color_setup(&["Falkenrath Forebear"]);
    let forebear = move_from_library(&mut s, 0, "Falkenrath Forebear", ZoneType::Graveyard);
    let first = blood(&mut s, 0);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        !can_activate_card(&s, forebear),
        "one Blood token is not two"
    );

    let second = blood(&mut s, 0);
    s.set_player_mana_pool(0, "");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate_card(&s, forebear), "{{B}} is owed too");

    s.set_player_mana_pool(0, "B");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_activate_card(&s, forebear));
    activate_card(&mut s, forebear, 0);
    let tokens = [object(&s, first), object(&s, second)];
    // Interchangeable Blood tokens share one offer.
    let [chosen] = sacrifice_offers(&s)[..] else {
        panic!("one offer for two identical Blood tokens")
    };
    assert!(tokens.contains(&chosen));
    select_card(&mut s, chosen);
    let [other] = sacrifice_offers(&s)[..] else {
        panic!("the other Blood token is offered next")
    };
    assert!(
        tokens.contains(&other) && other != chosen,
        "never the same token twice"
    );
    select_card(&mut s, other);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Blood").is_empty());
    let forebear = permanent_of(&s, forebear).expect("Forebear returned");
    assert!(!s.game().state.permanents[forebear].as_ref().unwrap().tapped);
}

/// A Blood token that sacrifices itself for the {B} cannot also be one of the
/// two sacrificed: with two Blood tokens, one of them the only {B} source,
/// the cost cannot be paid; a third token makes it payable, and the mana
/// source is never offered. (A source that only taps for mana may tap and
/// then be sacrificed, CR 601.2g-h.)
#[test]
fn falkenrath_forebear_never_sacrifices_the_blood_that_pays_its_mana() {
    use crate::support::game::until_end_of_turn;
    use managym::state::{
        ability::Effect, card::ActivatedAbilityDefinition, effect::Modification, mana::Mana,
    };
    let mut s = five_color_setup(&["Falkenrath Forebear"]);
    let forebear = move_from_library(&mut s, 0, "Falkenrath Forebear", ZoneType::Graveyard);
    s.set_player_mana_pool(0, "");
    let source = blood(&mut s, 0);
    until_end_of_turn(
        &mut s,
        source,
        Modification::GrantActivated(Box::new(ActivatedAbilityDefinition {
            tap_source: true,
            sacrifice_source: true,
            effects: vec![Effect::add_mana(Mana::parse("B"))],
            ..Default::default()
        })),
    );
    blood(&mut s, 0);
    crate::support::game::clear_hand(&mut s, 0);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        !can_activate_card(&s, forebear),
        "the only {{B}} source is one of the two Blood tokens"
    );

    blood(&mut s, 0);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_activate_card(&s, forebear));
    let mut paying = s.clone();
    activate_card(&mut paying, forebear, 0);
    let source = object(&paying, source);
    assert!(
        !sacrifice_offers(&paying).contains(&source),
        "sacrificing the mana source leaves {{B}} unpaid"
    );
    let first = sacrifice_offers(&paying)[0];
    select_card(&mut paying, first);
    assert!(!sacrifice_offers(&paying).contains(&source));
    let second = sacrifice_offers(&paying)[0];
    select_card(&mut paying, second);
    settle(&mut paying);
    assert!(permanent_of(&paying, forebear).is_some());
    assert!(
        paying.battlefield_permanents_named(0, "Blood").is_empty(),
        "two sacrificed for the cost, the third for its mana"
    );
}

#[test]
fn falkenrath_forebear_creates_blood_on_combat_damage_to_a_player() {
    use crate::support::play::attack_with;
    let mut s = five_color_setup(&["Falkenrath Forebear"]);
    crate::support::play::enter_and_settle(&mut s, "Falkenrath Forebear");
    crate::support::game::ready(&mut s, "Falkenrath Forebear");
    let forebear = crate::support::inspect::permanent_named(&s, "Falkenrath Forebear");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, forebear);
    s.advance_to_step(StepKind::CombatDamage);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Blood").len(), 1);
    s.assert_life(1, 17);
}

#[test]
fn restless_bloodseeker_bleeds_after_life_gain_and_transforms_for_two_blood() {
    let mut s = five_color_setup(&["Restless Bloodseeker"]);
    crate::support::play::enter_and_settle(&mut s, "Restless Bloodseeker");
    let seeker = crate::support::inspect::permanent_named(&s, "Restless Bloodseeker");

    // No life gained: the end step makes no Blood.
    let mut quiet = s.clone();
    quiet.advance_to_step(StepKind::End);
    settle(&mut quiet);
    assert!(quiet.battlefield_permanents_named(0, "Blood").is_empty());

    // A Food's life gain makes the end step create Blood.
    s.game_mut().create_token("token.food", PlayerId(0));
    activate_named(&mut s, "Food", 0);
    settle(&mut s);
    s.assert_life(0, 23);
    let mut fed = s.clone();
    fed.advance_to_step(StepKind::End);
    settle(&mut fed);
    assert_eq!(fed.battlefield_permanents_named(0, "Blood").len(), 1);

    blood(&mut s, 0);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, seeker), "one Blood token is not two");
    blood(&mut s, 0);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_activate(&s, seeker));
    activate(&mut s, seeker, 0);
    for _ in 0..2 {
        choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    }
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Blood").is_empty());
    let reveler = crate::support::inspect::permanent_named(&s, "Bloodsoaked Reveler");
    let view = s.game().characteristics(reveler);
    assert_eq!((view.power, view.toughness), (3, 3));
    activate(&mut s, reveler, 0);
    settle(&mut s);
    s.assert_life(0, 25);
    s.assert_life(1, 18);
}

#[test]
fn restless_bloodseeker_transforms_only_at_sorcery_speed() {
    let mut s = five_color_setup(&["Restless Bloodseeker"]);
    crate::support::play::enter_and_settle(&mut s, "Restless Bloodseeker");
    let seeker = crate::support::inspect::permanent_named(&s, "Restless Bloodseeker");
    blood(&mut s, 0);
    blood(&mut s, 0);
    s.advance_to_active_step(0, StepKind::Upkeep);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, seeker));
}
