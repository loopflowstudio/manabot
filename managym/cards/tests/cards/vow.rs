//! Tests for cards filed in `src/vow.rs`, in card order, then the day/night
//! interactions the werewolves share.

use crate::support::{
    game::{
        clear_summoning_sickness, five_color_setup, five_color_unfunded_setup, force_lands,
        force_new_card_in_hand, pin_top, until_end_of_turn, Scenario,
    },
    inspect::{hand, keywords},
    play::{
        activate, cast, cast_card, castable, pass_until, select_card, settle, spend_colorless,
        target_opponent,
    },
};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    flow::turn::StepKind,
    state::{
        ability::DayNight,
        card::Keyword,
        effect::Modification,
        game_object::{PermanentId, Target},
        zone::ZoneType,
    },
};

fn day_night(s: &Scenario) -> Option<DayNight> {
    s.game().state.turn.day_night
}

fn name(s: &Scenario, id: PermanentId) -> String {
    s.game().characteristics(id).name.clone()
}

fn only(s: &Scenario, player: usize, name: &str) -> PermanentId {
    let found = s.battlefield_permanents_named(player, name);
    assert_eq!(found.len(), 1, "{name}");
    found[0]
}

/// Wolfkin Outcast costs {2} less while you control a Wolf or Werewolf.
#[test]
fn wolfkin_outcast_costs_two_less_with_a_werewolf() {
    for with_werewolf in [false, true] {
        let mut s = five_color_unfunded_setup(&["Wolfkin Outcast", "Fearful Villager"]);
        force_lands(&mut s, 0, "Forest", 4);
        if with_werewolf {
            s.force_permanent_on_battlefield(0, "Fearful Villager");
        }
        s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
        let outcast = force_new_card_in_hand(&mut s, 0, "Wolfkin Outcast");
        assert_eq!(castable(&mut s, outcast), with_werewolf);
    }
}

/// Lambholt Raconteur pings for 1 when you cast a noncreature spell; Into
/// the Night's resolution then makes it night and Lambholt Ravager pings 2.
#[test]
fn lambholt_raconteur_pings_one_by_day_and_two_by_night() {
    let mut s = five_color_setup(&["Lambholt Raconteur", "Into the Night"]);
    let raconteur = s.force_permanent_on_battlefield(0, "Lambholt Raconteur");
    cast(&mut s, "Into the Night");
    settle(&mut s);
    s.assert_life(1, 19);
    assert_eq!(day_night(&s), Some(DayNight::Night));
    assert_eq!(name(&s, raconteur), "Lambholt Ravager");
    s.set_player_mana_pool(0, "20RRRR");
    cast(&mut s, "Into the Night");
    settle(&mut s);
    s.assert_life(1, 17);
}

/// At night Avabruck Caretaker enters as Hollowhenge Huntmaster, whose
/// other permanents have hexproof.
#[test]
fn avabruck_caretaker_enters_as_hollowhenge_huntmaster_at_night() {
    let mut s = five_color_setup(&["Avabruck Caretaker", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().scenario_set_day_night(DayNight::Night);
    cast(&mut s, "Avabruck Caretaker");
    settle(&mut s);
    only(&s, 0, "Hollowhenge Huntmaster");
    assert!(keywords(&s, ogre).has(Keyword::Hexproof));
}

/// Child of the Pack makes 2/2 Wolves; Savage Packmate gives other
/// creatures you control +1/+0.
#[test]
fn child_of_the_pack_makes_wolves_and_savage_packmate_pumps_them() {
    let mut s = five_color_setup(&["Child of the Pack"]);
    let child = s.force_permanent_on_battlefield(0, "Child of the Pack");
    activate(&mut s, child, 0);
    settle(&mut s);
    let wolf = only(&s, 0, "Wolf");
    assert_eq!(s.game().characteristics(wolf).pt(), (2, 2));
    s.game_mut().scenario_set_day_night(DayNight::Night);
    assert_eq!(name(&s, child), "Savage Packmate");
    assert_eq!(s.game().characteristics(wolf).pt(), (3, 2));
    assert_eq!(s.game().characteristics(child).pt(), (5, 5));
}

/// A daybound card entering at night enters transformed, so Infested
/// Werewolf's own enter trigger makes two Insects.
#[test]
fn infestation_expert_enters_transformed_at_night_and_makes_two_insects() {
    for (night, insects) in [(false, 1), (true, 2)] {
        let mut s = five_color_setup(&["Infestation Expert"]);
        if night {
            s.game_mut().scenario_set_day_night(DayNight::Night);
        }
        cast(&mut s, "Infestation Expert");
        settle(&mut s);
        assert_eq!(s.battlefield_permanents_named(0, "Insect").len(), insects);
        let expected = if night {
            "Infested Werewolf"
        } else {
            "Infestation Expert"
        };
        only(&s, 0, expected);
        // A daybound permanent entering while it is neither makes it day.
        assert_eq!(
            day_night(&s),
            Some(if night {
                DayNight::Night
            } else {
                DayNight::Day
            })
        );
    }
}

/// Wolf Strike's bite gets +2/+0 only at night.
#[test]
fn wolf_strike_bites_harder_at_night() {
    for (night, giant_dies) in [(false, false), (true, true)] {
        let mut s = five_color_setup(&["Wolf Strike", "Gray Ogre", "Hill Giant"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        if night {
            s.game_mut().scenario_set_day_night(DayNight::Night);
        }
        cast(&mut s, "Wolf Strike");
        assert!(s.choose_target(Target::Permanent(ogre)));
        assert!(s.choose_target(Target::Permanent(giant)));
        settle(&mut s);
        assert_eq!(s.game().state.permanents[giant].is_none(), giant_dies);
    }
}

/// Into the Night makes it night from neither, then discards any number and
/// draws that many plus one.
#[test]
fn into_the_night_makes_it_night_and_draws_one_more_than_it_discards() {
    for discard in [false, true] {
        let mut s = five_color_setup(&[
            "Into the Night",
            "Fearful Villager",
            "Gray Ogre",
            "Hill Giant",
        ]);
        let villager = s.force_permanent_on_battlefield(0, "Fearful Villager");
        assert_eq!(day_night(&s), None, "a forced permanent did not enter");
        let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        let giant = force_new_card_in_hand(&mut s, 0, "Hill Giant");
        let spell = force_new_card_in_hand(&mut s, 0, "Into the Night");
        cast_card(&mut s, spell);
        spend_colorless(&mut s);
        s.pass_priority();
        s.pass_priority();
        assert_eq!(day_night(&s), Some(DayNight::Night));
        assert_eq!(name(&s, villager), "Fearsome Werewolf");
        if discard {
            select_card(&mut s, ogre);
            select_card(&mut s, giant);
        }
        settle(&mut s);
        let drawn = if discard { 3 } else { 1 };
        let kept = if discard { 0 } else { 2 };
        assert_eq!(hand(&s, 0).len(), drawn + kept);
        s.assert_zone_size(0, ZoneType::Graveyard, 1 + 2 - kept);
    }
}

/// Howlpack Piper puts a creature card from your hand onto the battlefield
/// and untaps only if it put a Wolf or Werewolf; declining puts nothing.
#[test]
fn howlpack_piper_untaps_only_for_a_wolf_or_werewolf() {
    for (card, untaps) in [
        (Some("Fearful Villager"), true),
        (Some("Gray Ogre"), false),
        (None, false),
    ] {
        let mut s = five_color_setup(&["Howlpack Piper", "Fearful Villager", "Gray Ogre"]);
        let piper = s.force_permanent_on_battlefield(0, "Howlpack Piper");
        clear_summoning_sickness(&mut s, piper);
        let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        let villager = force_new_card_in_hand(&mut s, 0, "Fearful Villager");
        activate(&mut s, piper, 0);
        spend_colorless(&mut s);
        s.pass_priority();
        s.pass_priority();
        assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
        match card {
            Some("Gray Ogre") => select_card(&mut s, ogre),
            Some(_) => select_card(&mut s, villager),
            None => {}
        }
        settle(&mut s);
        if let Some(card) = card {
            only(&s, 0, card);
        }
        assert_eq!(hand(&s, 0).len(), 2 - usize::from(card.is_some()));
        assert_eq!(
            s.game().state.permanents[piper].as_ref().unwrap().tapped,
            !untaps
        );
    }
}

/// Wildsong Howler's ability triggers when night turns Howlpack Piper over
/// and when the card enters at night, never when day turns it back.
#[test]
fn wildsong_howler_triggers_on_entering_or_transforming_into_it() {
    let stack = |s: &Scenario| s.game().state.stack_objects.len();
    let mut s = five_color_setup(&["Howlpack Piper", "Gray Ogre"]);
    let piper = s.force_permanent_on_battlefield(0, "Howlpack Piper");
    s.game_mut().scenario_set_day_night(DayNight::Night);
    assert_eq!(name(&s, piper), "Wildsong Howler");
    s.pass_priority();
    assert_eq!(stack(&s), 1, "turning to Wildsong Howler triggers");
    let ogre = pin_top(&mut s, &["Gray Ogre"])[0];
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, ogre);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 1);

    s.game_mut().scenario_set_day_night(DayNight::Day);
    assert_eq!(name(&s, piper), "Howlpack Piper");
    s.pass_priority();
    assert_eq!(stack(&s), 0, "turning back to the front face does not");

    let mut s = five_color_setup(&["Howlpack Piper"]);
    s.game_mut().scenario_set_day_night(DayNight::Night);
    cast(&mut s, "Howlpack Piper");
    spend_colorless(&mut s);
    s.pass_priority();
    s.pass_priority();
    only(&s, 0, "Wildsong Howler");
    assert_eq!(stack(&s), 1, "entering as Wildsong Howler triggers");
}

/// Concealing Curtains transforms at sorcery speed into Revealing Eye, whose
/// trigger reveals the opponent's hand; choosing a nonland card discards it
/// and its owner draws, and declining does neither.
#[test]
fn revealing_eye_may_make_the_opponent_discard_and_draw() {
    for choose in [true, false] {
        let mut s = five_color_setup(&["Concealing Curtains", "Gray Ogre"]);
        let curtains = s.force_permanent_on_battlefield(0, "Concealing Curtains");
        let ogre = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
        force_new_card_in_hand(&mut s, 1, "Swamp");
        let library = s
            .game()
            .state
            .zones
            .zone_objects(ZoneType::Library, managym::state::game_object::PlayerId(1))
            .len();
        activate(&mut s, curtains, 0);
        spend_colorless(&mut s);
        s.pass_priority();
        s.pass_priority();
        assert_eq!(name(&s, curtains), "Revealing Eye");
        target_opponent(&mut s);
        pass_until(&mut s, ActionSpaceKind::Discard);
        let offered: Vec<_> = s.action_space().actions.clone();
        assert_eq!(
            offered
                .iter()
                .filter(|action| matches!(action, Action::SelectCard { .. }))
                .count(),
            1,
            "only the nonland card is offered"
        );
        assert!(offered
            .iter()
            .any(|action| matches!(action, Action::Decline { .. })));
        if choose {
            select_card(&mut s, ogre);
        }
        settle(&mut s);
        s.assert_zone_size(1, ZoneType::Graveyard, usize::from(choose));
        assert_eq!(hand(&s, 1).len(), 2);
        assert_eq!(
            s.game()
                .state
                .zones
                .zone_objects(ZoneType::Library, managym::state::game_object::PlayerId(1))
                .len(),
            library - usize::from(choose)
        );
    }
}

// ---------------------------------------------------------------------------
// Day and night (CR 726, 502.2, 702.145)
// ---------------------------------------------------------------------------

/// The game starts neither; a daybound permanent entering makes it day. A
/// turn whose active player casts no spells makes it night at the next untap
/// step and every daybound permanent turns over at once; a night turn with
/// two spells makes it day again.
#[test]
fn day_and_night_alternate_with_the_active_players_casts() {
    let mut s = five_color_setup(&[
        "Fearful Villager",
        "Weary Prisoner",
        "Hookhand Mariner",
        "Gray Ogre",
    ]);
    assert_eq!(day_night(&s), None);
    cast(&mut s, "Fearful Villager");
    settle(&mut s);
    assert_eq!(day_night(&s), Some(DayNight::Day));
    let villager = only(&s, 0, "Fearful Villager");
    let prisoner = s.force_permanent_on_battlefield(0, "Weary Prisoner");
    let mariner = s.force_permanent_on_battlefield(0, "Hookhand Mariner");

    // Player 0 cast a spell this turn: still day on player 1's turn.
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(day_night(&s), Some(DayNight::Day));
    // Player 1 cast none: night as player 0's turn begins.
    s.advance_to_active_step(0, StepKind::Upkeep);
    assert_eq!(day_night(&s), Some(DayNight::Night));
    let names = |s: &Scenario| [villager, prisoner, mariner].map(|id| name(s, id));
    assert_eq!(
        names(&s),
        [
            "Fearsome Werewolf",
            "Wrathful Jailbreaker",
            "Riphook Raider"
        ]
    );

    // Two spells on player 0's night turn: day as player 1's turn begins.
    s.advance_to_active_step(0, StepKind::Main);
    for _ in 0..2 {
        s.set_player_mana_pool(0, "RRR");
        cast(&mut s, "Gray Ogre");
        settle(&mut s);
    }
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(day_night(&s), Some(DayNight::Day));
    assert_eq!(
        names(&s),
        ["Fearful Villager", "Weary Prisoner", "Hookhand Mariner"]
    );
}

/// Daybound and nightbound permanents transform only as day and night
/// change (CR 702.145).
#[test]
fn a_daybound_permanent_transforms_no_other_way() {
    let mut s = five_color_setup(&["Fearful Villager"]);
    let villager = s.force_permanent_on_battlefield(0, "Fearful Villager");
    s.game_mut().transform_permanent(villager);
    assert_eq!(name(&s, villager), "Fearful Villager");
    s.game_mut().scenario_set_day_night(DayNight::Night);
    s.game_mut().transform_permanent(villager);
    assert_eq!(name(&s, villager), "Fearsome Werewolf");
}

/// A werewolf that lost its abilities stays as it is when night falls, and
/// turns over once it has daybound again.
#[test]
fn a_werewolf_without_daybound_turns_over_when_it_regains_it() {
    let mut s = five_color_setup(&["Fearful Villager"]);
    let villager = s.force_permanent_on_battlefield(0, "Fearful Villager");
    until_end_of_turn(&mut s, villager, Modification::LoseAllAbilities);
    s.game_mut().scenario_set_day_night(DayNight::Night);
    assert_eq!(name(&s, villager), "Fearful Villager");
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(name(&s, villager), "Fearsome Werewolf");
}
