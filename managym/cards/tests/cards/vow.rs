//! Innistrad: Crimson Vow card tests, including day/night and exploit interactions.

use crate::support::{
    game::{
        clear_summoning_sickness, five_color_setup, five_color_unfunded_setup, force_lands,
        force_new_card_in_hand, inject_ability, move_card, pin_top, plant_in_graveyard,
        set_counters, until_end_of_turn, Scenario,
    },
    inspect::{
        can_activate, card_of, counters, counters_of, hand, keywords, now, observed, offered_cards,
        offered_cards_with_aliases, offered_targets, permanent_of, zone_of,
    },
    play::{
        activate, attack_with, attack_with_group, bolt, cast, cast_card, castable, choose_mode,
        pass_until, resolve_top, select_card, settle, spend_colorless, target_opponent,
    },
};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    experience::PresentationKind,
    flow::{event::GameEvent, turn::StepKind, zones::TransformCause},
    state::{
        ability::{
            Ability, Actor, DayNight, Effect, ObjectSelector, TargetRequirement, TargetSpec,
            TriggerCondition,
        },
        card::{BlockRestriction, Keyword, Keywords, StaticAbility},
        effect::{EffectDuration, Modification},
        game_object::{ObjectId, PermanentId, PlayerId, Target},
        permanent::CounterKind,
        predicate::CardPredicate,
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
    let wolf = only(&s, 0, "Wolf Token");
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
        assert_eq!(
            s.battlefield_permanents_named(0, "Insect Token").len(),
            insects
        );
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

/// With its creature gone before Wolf Strike resolves, nothing bites: the
/// creature you don't control is dealt no damage (CR 608.2b).
#[test]
fn wolf_strike_without_its_creature_deals_no_damage() {
    let mut s = five_color_setup(&["Wolf Strike", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    cast(&mut s, "Wolf Strike");
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(giant)));
    let ogre_card = card_of(&s, ogre);
    move_card(&mut s, ogre_card, ZoneType::Hand);
    settle(&mut s);
    assert_eq!(s.game().state.permanents[giant].as_ref().unwrap().damage, 0);
    s.assert_zone_size(0, ZoneType::Graveyard, 1);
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

/// Academy's history tells the change: Into the Night says it became night.
#[test]
fn into_the_night_is_told_as_night_falling() {
    let mut s = five_color_setup(&["Into the Night"]);
    s.game_mut().enable_presentation();
    cast(&mut s, "Into the Night");
    settle(&mut s);
    let told: Vec<DayNight> = s
        .game()
        .presentation_facts(PlayerId(0))
        .into_iter()
        .flat_map(|fact| fact.lines)
        .filter_map(|line| match line.kind {
            PresentationKind::DayNight { to } => Some(to),
            _ => None,
        })
        .collect();
    assert_eq!(told, [DayNight::Night]);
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
    use managym::flow::event::GameEvent;

    let stack = |s: &Scenario| s.game().state.stack_objects.len();
    let mut s = five_color_setup(&[
        "Howlpack Piper",
        "Gray Ogre",
        "Fearful Villager",
        "Confiscate",
    ]);
    let piper = s.force_permanent_on_battlefield(1, "Howlpack Piper");
    let villager = s.force_permanent_on_battlefield(0, "Fearful Villager");
    cast(&mut s, "Confiscate");
    assert!(s.choose_target(Target::Permanent(piper)));
    settle(&mut s);
    s.game_mut().drain_events();
    s.game_mut().scenario_set_day_night(DayNight::Night);
    assert_eq!(
        s.game_mut().drain_events(),
        [
            GameEvent::DayNightChanged {
                from: Some(DayNight::Day),
                to: DayNight::Night
            },
            GameEvent::PermanentTransformed { permanent: piper },
            GameEvent::PermanentTransformed {
                permanent: villager
            },
        ]
    );
    assert_eq!(only(&s, 0, "Wildsong Howler"), piper);
    assert_eq!(only(&s, 0, "Fearsome Werewolf"), villager);
    s.pass_priority();
    assert_eq!(stack(&s), 1, "turning to Wildsong Howler triggers");
    let ogre = pin_top(&mut s, &["Gray Ogre"])[0];
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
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

/// Resolve the stack, targeting the opponent with each damage trigger and
/// paying generic costs with colorless; returns how many targets were chosen.
fn settle_counting_opponent_targets(s: &mut Scenario) -> usize {
    let mut targets = 0;
    for _ in 0..40 {
        match s.action_space().kind {
            ActionSpaceKind::ChooseTarget => {
                target_opponent(s);
                targets += 1;
            }
            ActionSpaceKind::Priority if s.game().state.stack_objects.is_empty() => {
                return targets;
            }
            ActionSpaceKind::Priority => s.pass_priority(),
            ActionSpaceKind::OrderTriggers => s.step_action(0),
            _ => spend_colorless(s),
        }
    }
    panic!("stack did not settle");
}

/// Ill-Tempered Loner blocked by two Gray Ogres is dealt 4 damage in one
/// event: it triggers once for 4 (CR 510.2), and the trigger still deals
/// that damage after the Loner dies to it.
#[test]
fn ill_tempered_loner_triggers_once_for_simultaneous_damage() {
    let mut s = five_color_setup(&["Ill-Tempered Loner", "Gray Ogre"]);
    let loner = s.force_permanent_on_battlefield(0, "Ill-Tempered Loner");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, loner);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, loner);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    s.declare_block();
    while s.action_space().kind != ActionSpaceKind::ChooseTarget {
        if s.action_space().kind == ActionSpaceKind::Priority {
            s.pass_priority();
        } else {
            s.step_action(0);
        }
    }
    assert_eq!(settle_counting_opponent_targets(&mut s), 1);
    s.assert_life(1, 16);
    assert!(s.game().state.permanents[loner].is_none());
}

/// Prevented damage is not dealt (CR 615.1), so Ill-Tempered Loner whose
/// combat damage is prevented does not trigger.
#[test]
fn ill_tempered_loner_does_not_trigger_on_prevented_damage() {
    let mut s = five_color_setup(&["Ill-Tempered Loner", "Gray Ogre"]);
    let loner = s.force_permanent_on_battlefield(0, "Ill-Tempered Loner");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, loner);
    until_end_of_turn(&mut s, loner, Modification::PreventCombatDamage);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, loner);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    while s.game().state.turn.current_step_kind() != StepKind::EndOfCombat {
        assert_ne!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
        if s.action_space().kind == ActionSpaceKind::Priority {
            s.pass_priority();
        } else {
            s.step_action(0);
        }
    }
    assert_eq!(s.game().state.permanents[loner].as_ref().unwrap().damage, 0);
}

/// Howlpack Avenger triggers once for each permanent you control dealt
/// damage, each for that permanent's damage; its pump works on both faces.
#[test]
fn howlpack_avenger_triggers_for_each_damaged_permanent() {
    let mut s = five_color_setup(&["Ill-Tempered Loner", "Gray Ogre", "Pyroclasm"]);
    let loner = s.force_permanent_on_battlefield(0, "Ill-Tempered Loner");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    activate(&mut s, loner, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.game().characteristics(loner).pt(), (5, 3));
    s.game_mut().scenario_set_day_night(DayNight::Night);
    assert_eq!(name(&s, loner), "Howlpack Avenger");
    assert_eq!(s.game().characteristics(loner).pt(), (6, 4));

    cast(&mut s, "Pyroclasm");
    spend_colorless(&mut s);
    assert_eq!(settle_counting_opponent_targets(&mut s), 2);
    s.assert_life(1, 16);
}

/// Ballista Watcher taps to ping; Ballista Wielder pings without tapping,
/// and a creature it damages can't block this turn. A player it pings
/// leaves no restriction behind.
#[test]
fn ballista_wielder_keeps_a_damaged_creature_from_blocking() {
    let mut s = five_color_setup(&["Ballista Watcher", "Hill Giant"]);
    let ballista = s.force_permanent_on_battlefield(0, "Ballista Watcher");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    clear_summoning_sickness(&mut s, ballista);
    activate(&mut s, ballista, 0);
    spend_colorless(&mut s);
    assert_eq!(settle_counting_opponent_targets(&mut s), 1);
    s.assert_life(1, 19);
    assert!(s.game().state.permanents[ballista].as_ref().unwrap().tapped);

    s.game_mut().scenario_set_day_night(DayNight::Night);
    assert_eq!(name(&s, ballista), "Ballista Wielder");
    s.set_player_mana_pool(0, "RRRRRR");
    activate(&mut s, ballista, 0);
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    assert_eq!(s.game().state.permanents[giant].as_ref().unwrap().damage, 1);
    assert!(s.game().cant_block(giant));

    activate(&mut s, ballista, 0);
    assert_eq!(settle_counting_opponent_targets(&mut s), 1);
    s.assert_life(1, 18);
}

/// Volatile Arsonist deals its damage to its creature and player targets
/// at once (CR 608.2c): with lifelink its controller gains 2 life in one
/// event, so a "whenever you gain life" trigger fires once.
#[test]
fn volatile_arsonist_deals_its_damage_as_one_batch() {
    let mut s = five_color_setup(&["Volatile Arsonist", "Hill Giant"]);
    let arsonist = s.force_permanent_on_battlefield(0, "Volatile Arsonist");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    clear_summoning_sickness(&mut s, arsonist);
    until_end_of_turn(
        &mut s,
        arsonist,
        Modification::AddKeywords(Keywords::of(&[Keyword::Lifelink])),
    );
    let arsonist_object = s.game().state.permanents[arsonist].as_ref().unwrap().object;
    inject_ability(
        &mut s,
        arsonist_object,
        Ability::when_you_gain_life(Effect::put_counters(
            ObjectSelector::This,
            CounterKind::PlusOnePlusOne,
            1,
        )),
    );
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, arsonist);
    for _ in 0..20 {
        match s.action_space().kind {
            ActionSpaceKind::ChooseTarget => {
                if !s.choose_target(Target::Permanent(giant)) {
                    target_opponent(&mut s);
                }
            }
            _ if s.game().state.stack_objects.is_empty() => break,
            _ => s.pass_priority(),
        }
    }
    s.assert_life(1, 19);
    s.assert_life(0, 22);
    assert_eq!(s.game().state.permanents[giant].as_ref().unwrap().damage, 1);
    assert_eq!(counters(&s, arsonist), 1);
}

/// Kessig Wolfrider's ability needs three cards in its controller's
/// graveyard. The three are chosen one at a time, interchangeable copies
/// folded into one offer, reserved while the mana is paid, then exiled
/// together; it makes a 3/2 red Wolf.
#[test]
fn kessig_wolfrider_exiles_three_graveyard_cards_for_a_wolf() {
    let mut s = five_color_setup(&["Kessig Wolfrider", "Gray Ogre", "Hill Giant"]);
    let wolfrider = s.force_permanent_on_battlefield(0, "Kessig Wolfrider");
    clear_summoning_sickness(&mut s, wolfrider);
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, wolfrider), "two cards are not enough");

    let giant = plant_in_graveyard(&mut s, 0, "Hill Giant");
    // An unrestricted trigger distinguishes one batch from three separate exiles.
    let object = s.game().permanent_object(wolfrider).unwrap();
    inject_ability(
        &mut s,
        object,
        Ability::Triggered {
            intervening_if: None,
            condition: TriggerCondition::CardsLeaveYourGraveyard,
            effects: vec![Effect::gain_life(1)],
        },
    );
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_activate(&s, wolfrider));
    activate(&mut s, wolfrider, 0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    assert_eq!(offered_cards(&s).len(), 2, "the two Gray Ogres fold");
    assert_eq!(offered_cards_with_aliases(&s).len(), 3);
    select_card(&mut s, giant);
    assert!(
        !offered_cards_with_aliases(&s).contains(&giant),
        "a reserved card is not offered again"
    );
    while s.action_space().kind == ActionSpaceKind::LookAndSelect {
        let card = offered_cards(&s)[0];
        select_card(&mut s, card);
    }
    s.assert_zone_size(0, ZoneType::Graveyard, 3);
    spend_colorless(&mut s);
    s.assert_zone_size(0, ZoneType::Graveyard, 0);
    s.assert_zone_size(0, ZoneType::Exile, 3);
    settle(&mut s);
    s.assert_life(0, 21);
    let wolf = only(&s, 0, "Wolf Token");
    let wolf = s.game().characteristics(wolf);
    assert_eq!((wolf.power, wolf.toughness), (3, 2));
    assert!(
        s.game().state.permanents[wolfrider]
            .as_ref()
            .unwrap()
            .tapped
    );
}

/// Resolve Voltaic Visionary's ability with `top` on top of the library and
/// return the exiled card.
fn visionary_exiles(s: &mut Scenario, visionary: PermanentId, top: &str) -> ObjectId {
    let card = pin_top(s, &[top])[0];
    activate(s, visionary, 0);
    settle(s);
    s.assert_life(0, 18);
    let exiled = now(s, card);
    assert_eq!(s.game().state.zones.zone_of(exiled), Some(ZoneType::Exile));
    exiled
}

fn play_exiled_land(s: &mut Scenario, land: ObjectId) {
    s.game_mut().scenario_refresh_priority().unwrap();
    let index = s
        .action_space()
        .actions
        .iter()
        .position(|action| matches!(action, Action::PlayLand { object, .. } if *object == land))
        .expect("the exiled land is playable");
    s.step_action(index);
}

/// Playing a land Voltaic Visionary exiled transforms it into Volt-Charged
/// Berserker, which can't block; casting an exiled spell transforms it on
/// cast, while the spell is still on the stack.
#[test]
fn voltaic_visionary_transforms_when_its_exiled_card_is_played() {
    let mut s = five_color_setup(&["Voltaic Visionary", "Mountain"]);
    let visionary = s.force_permanent_on_battlefield(0, "Voltaic Visionary");
    clear_summoning_sickness(&mut s, visionary);
    let mountain = visionary_exiles(&mut s, visionary, "Mountain");
    assert_eq!(name(&s, visionary), "Voltaic Visionary");
    play_exiled_land(&mut s, mountain);
    settle(&mut s);
    assert_eq!(name(&s, visionary), "Volt-Charged Berserker");
    assert!(s
        .game()
        .characteristics(visionary)
        .static_abilities
        .iter()
        .any(|ability| matches!(
            ability,
            StaticAbility::BlockRestriction(BlockRestriction::CantBlock(_))
        )));

    let mut s = five_color_setup(&["Voltaic Visionary", "Gray Ogre"]);
    let visionary = s.force_permanent_on_battlefield(0, "Voltaic Visionary");
    clear_summoning_sickness(&mut s, visionary);
    let ogre = visionary_exiles(&mut s, visionary, "Gray Ogre");
    cast_card(&mut s, ogre);
    spend_colorless(&mut s);
    assert_eq!(
        s.game().state.stack_objects.len(),
        2,
        "the trigger is above the spell"
    );
    s.pass_priority();
    s.pass_priority();
    assert_eq!(name(&s, visionary), "Volt-Charged Berserker");
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "the Ogre is still a spell"
    );
}

/// A card exiled by an earlier incarnation of Voltaic Visionary is linked to
/// that object only (CR 400.7, 607.2a): after a flicker, playing it
/// transforms nothing.
#[test]
fn voltaic_visionary_after_a_flicker_is_not_linked_to_its_exiled_card() {
    let mut s = five_color_setup(&["Voltaic Visionary", "Mountain"]);
    let visionary = s.force_permanent_on_battlefield(0, "Voltaic Visionary");
    clear_summoning_sickness(&mut s, visionary);
    let mountain = visionary_exiles(&mut s, visionary, "Mountain");
    let card = s.game().state.permanents[visionary]
        .as_ref()
        .unwrap()
        .object;
    let exiled = move_card(&mut s, card, ZoneType::Exile);
    let returned = move_card(&mut s, exiled, ZoneType::Battlefield);
    let returned = s.game().state.permanent_of(returned).unwrap();
    play_exiled_land(&mut s, mountain);
    settle(&mut s);
    assert_eq!(name(&s, returned), "Voltaic Visionary");
    assert!(s.game().state.stack_objects.is_empty());
}

/// Koh, the Face Stealer acquires Voltaic Visionary's two linked abilities
/// together (CR 607.5): the land its acquired exile ability exiled is linked
/// to its acquired trigger, so playing it triggers.
#[test]
fn koh_acquiring_voltaic_visionary_keeps_its_linked_pair() {
    let mut s = five_color_setup(&["Koh, the Face Stealer", "Voltaic Visionary", "Mountain"]);
    let victim = s.force_permanent_on_battlefield(1, "Voltaic Visionary");
    let object = cast(&mut s, "Koh, the Face Stealer");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(victim)));
    settle(&mut s);
    let koh = permanent_of(&s, object).unwrap();
    activate(&mut s, koh, 0);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    settle(&mut s);
    clear_summoning_sickness(&mut s, koh);

    let card = pin_top(&mut s, &["Mountain"])[0];
    activate(&mut s, koh, 1);
    settle(&mut s);
    let mountain = now(&s, card);
    assert_eq!(
        s.game().state.zones.zone_of(mountain),
        Some(ZoneType::Exile)
    );
    play_exiled_land(&mut s, mountain);
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "the acquired trigger pairs with the acquired exile"
    );
}

// ---------------------------------------------------------------------------
// Wolves and transforming humans
// ---------------------------------------------------------------------------

/// Into the Night's discard counts toward the turn's discards: Ragged
/// Recluse transforms at your end step only after one. Odious Witch drains 1
/// when it attacks.
#[test]
fn ragged_recluse_transforms_after_a_discard_into_an_attacking_witch() {
    for discard in [false, true] {
        let mut s = five_color_setup(&["Ragged Recluse", "Into the Night", "Gray Ogre"]);
        let recluse = s.force_permanent_on_battlefield(0, "Ragged Recluse");
        let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        cast(&mut s, "Into the Night");
        spend_colorless(&mut s);
        s.pass_priority();
        s.pass_priority();
        if discard {
            select_card(&mut s, ogre);
        }
        settle(&mut s);
        assert_eq!(
            s.game().state.turn.history[0].cards_discarded,
            u32::from(discard)
        );
        s.advance_to_active_step(0, StepKind::End);
        settle(&mut s);
        let expected = if discard {
            "Odious Witch"
        } else {
            "Ragged Recluse"
        };
        assert_eq!(name(&s, recluse), expected);
    }

    let mut s = five_color_setup(&["Ragged Recluse"]);
    let recluse = s.force_permanent_on_battlefield(0, "Ragged Recluse");
    s.game_mut()
        .transform_permanent(recluse, TransformCause::Instruction);
    clear_summoning_sickness(&mut s, recluse);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, recluse);
    settle(&mut s);
    s.assert_life(1, 19);
    s.assert_life(0, 21);
}

/// "Another Wolf or Werewolf" never counts the source: a lone Hungry
/// Ridgewolf stays 2/2, and two Ridgewolves pump each other. Packsong Pup
/// grows at combat only beside another one, and its death gains life equal
/// to its last power, counter included.
#[test]
fn hungry_ridgewolf_and_packsong_pup_need_another_wolf() {
    let mut s = five_color_setup(&["Hungry Ridgewolf", "Packsong Pup", "Pyroclasm"]);
    let ridgewolf = s.force_permanent_on_battlefield(0, "Hungry Ridgewolf");
    assert_eq!(s.game().characteristics(ridgewolf).pt(), (2, 2));
    assert!(!keywords(&s, ridgewolf).has(Keyword::Trample));
    let second = s.force_permanent_on_battlefield(0, "Hungry Ridgewolf");
    for id in [ridgewolf, second] {
        assert_eq!(s.game().characteristics(id).pt(), (3, 2));
        assert!(keywords(&s, id).has(Keyword::Trample));
    }

    for with_wolf in [false, true] {
        let mut s = five_color_setup(&["Packsong Pup", "Hungry Ridgewolf", "Pyroclasm"]);
        let pup = s.force_permanent_on_battlefield(0, "Packsong Pup");
        if with_wolf {
            s.force_permanent_on_battlefield(0, "Hungry Ridgewolf");
        }
        s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        settle(&mut s);
        assert_eq!(counters(&s, pup), i32::from(with_wolf));
        s.advance_to_active_step(0, StepKind::PostcombatMain);
        s.set_player_mana_pool(0, "RR");
        cast(&mut s, "Pyroclasm");
        settle(&mut s);
        assert!(s.game().state.permanents[pup].is_none());
        s.assert_life(0, 20 + 1 + i32::from(with_wolf));
    }
}

/// Lightning Wolf gains first strike only at sorcery speed; Snarling Wolf
/// pumps once each turn; Sporeback Wolf has +0/+2 only during your turn.
#[test]
fn lightning_snarling_and_sporeback_wolves() {
    let mut s = five_color_setup(&["Lightning Wolf", "Snarling Wolf", "Sporeback Wolf"]);
    let lightning = s.force_permanent_on_battlefield(0, "Lightning Wolf");
    let snarling = s.force_permanent_on_battlefield(0, "Snarling Wolf");
    let sporeback = s.force_permanent_on_battlefield(0, "Sporeback Wolf");
    assert_eq!(s.game().characteristics(sporeback).pt(), (2, 4));

    activate(&mut s, lightning, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(keywords(&s, lightning).has(Keyword::FirstStrike));

    activate(&mut s, snarling, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.game().characteristics(snarling).pt(), (3, 3));
    assert!(!can_activate(&s, snarling), "only once each turn");

    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(s.game().characteristics(sporeback).pt(), (2, 2));
    s.set_player_mana_pool(0, "RRRR");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, lightning), "sorcery speed");
}

/// Runebound Wolf deals damage equal to the Wolves and Werewolves you
/// control, itself included.
#[test]
fn runebound_wolf_counts_wolves_and_werewolves() {
    let mut s = five_color_setup(&["Runebound Wolf", "Snarling Wolf", "Fearful Villager"]);
    let runebound = s.force_permanent_on_battlefield(0, "Runebound Wolf");
    s.force_permanent_on_battlefield(0, "Snarling Wolf");
    s.force_permanent_on_battlefield(0, "Fearful Villager");
    clear_summoning_sickness(&mut s, runebound);
    activate(&mut s, runebound, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    s.assert_life(1, 17);
}

/// Ascendant Packleader enters with a counter only beside a permanent of
/// mana value 4 or greater, and grows when you cast such a spell.
#[test]
fn ascendant_packleader_grows_with_big_permanents_and_spells() {
    for big in [false, true] {
        let mut s = five_color_setup(&["Ascendant Packleader", "Lightning Wolf", "Gray Ogre"]);
        s.force_permanent_on_battlefield(0, if big { "Lightning Wolf" } else { "Gray Ogre" });
        cast(&mut s, "Ascendant Packleader");
        settle(&mut s);
        let packleader = only(&s, 0, "Ascendant Packleader");
        assert_eq!(counters(&s, packleader), i32::from(big));
        cast(&mut s, "Gray Ogre");
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(counters(&s, packleader), i32::from(big));
        cast(&mut s, "Lightning Wolf");
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(counters(&s, packleader), i32::from(big) + 1);
    }
}

/// Flourishing Hunter gains life equal to the greatest toughness among the
/// other creatures you control: none alone, never its own 6.
#[test]
fn flourishing_hunter_gains_the_greatest_other_toughness() {
    for others in [false, true] {
        let mut s = five_color_setup(&["Flourishing Hunter", "Gray Ogre", "Hill Giant"]);
        if others {
            s.force_permanent_on_battlefield(0, "Gray Ogre");
            s.force_permanent_on_battlefield(0, "Hill Giant");
            s.force_permanent_on_battlefield(1, "Hill Giant");
        }
        cast(&mut s, "Flourishing Hunter");
        spend_colorless(&mut s);
        settle(&mut s);
        s.assert_life(0, if others { 23 } else { 20 });
    }
}

/// Howling Moon pumps a Wolf or Werewolf you control at your combat, and
/// makes a 2/2 Wolf when an opponent casts their second spell in a turn.
#[test]
fn howling_moon_pumps_a_wolf_and_answers_a_second_spell() {
    let mut s = five_color_setup(&["Howling Moon", "Snarling Wolf", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Howling Moon");
    let wolf = s.force_permanent_on_battlefield(0, "Snarling Wolf");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    settle(&mut s);
    assert_eq!(s.game().characteristics(wolf).pt(), (3, 3));

    s.advance_to_active_step(1, StepKind::Main);
    for spells in 1..=2 {
        s.set_player_mana_pool(1, "RRR");
        let ogre = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, ogre);
        settle(&mut s);
        let tokens = s.battlefield_permanents_named(0, "Wolf Token").len();
        assert_eq!(tokens, usize::from(spells == 2));
    }
}

/// Two other creatures dying together trigger Desperate Farmer twice, but it
/// transforms only once (CR 701.27f).
#[test]
fn desperate_farmer_transforms_once_for_simultaneous_deaths() {
    let mut s = five_color_setup(&["Desperate Farmer", "Gray Ogre", "Pyroclasm"]);
    let farmer = s.force_permanent_on_battlefield(0, "Desperate Farmer");
    until_end_of_turn(&mut s, farmer, Modification::pump(0, 5));
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Pyroclasm");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(name(&s, farmer), "Depraved Harvester");
    assert!(keywords(&s, farmer).has(Keyword::Lifelink));
}

/// Panicked Bystander gains 1 life for each creature you control that dies,
/// and transforms at your end step after 3 or more life gained this turn.
#[test]
fn panicked_bystander_transforms_after_three_life() {
    for deaths in [2usize, 3] {
        let mut s = five_color_setup(&["Panicked Bystander", "Gray Ogre", "Pyroclasm"]);
        let bystander = s.force_permanent_on_battlefield(0, "Panicked Bystander");
        until_end_of_turn(&mut s, bystander, Modification::pump(0, 5));
        for _ in 0..deaths {
            s.force_permanent_on_battlefield(0, "Gray Ogre");
        }
        cast(&mut s, "Pyroclasm");
        spend_colorless(&mut s);
        settle(&mut s);
        s.assert_life(0, 20 + deaths as i32);
        s.advance_to_active_step(0, StepKind::End);
        settle(&mut s);
        let expected = if deaths == 3 {
            "Cackling Culprit"
        } else {
            "Panicked Bystander"
        };
        assert_eq!(name(&s, bystander), expected);
    }
}

/// Ulvenwald Oddity transforms for {5}{G}{G} into Ulvenwald Behemoth, whose
/// other creatures get +1/+1, trample and haste.
#[test]
fn ulvenwald_oddity_becomes_a_behemoth_leading_the_pack() {
    let mut s = five_color_setup(&["Ulvenwald Oddity", "Gray Ogre"]);
    let oddity = s.force_permanent_on_battlefield(0, "Ulvenwald Oddity");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    activate(&mut s, oddity, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(name(&s, oddity), "Ulvenwald Behemoth");
    assert_eq!(s.game().characteristics(oddity).pt(), (8, 8));
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 3));
    assert!(keywords(&s, ogre).has(Keyword::Trample));
    assert!(keywords(&s, ogre).has(Keyword::Haste));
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
    s.game_mut()
        .transform_permanent(villager, TransformCause::Instruction);
    assert_eq!(name(&s, villager), "Fearful Villager");
    s.game_mut().scenario_set_day_night(DayNight::Night);
    s.game_mut()
        .transform_permanent(villager, TransformCause::Instruction);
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

/// A card entering transformed has not transformed (CR 712.11a): its count
/// stays zero, so "transforms" abilities and CR 701.27f do not see it.
#[test]
fn entering_transformed_at_night_is_not_a_transform() {
    let mut s = five_color_setup(&["Fearful Villager"]);
    s.game_mut().scenario_set_day_night(DayNight::Night);
    cast(&mut s, "Fearful Villager");
    settle(&mut s);
    let werewolf = only(&s, 0, "Fearsome Werewolf");
    assert_eq!(
        s.game().state.permanents[werewolf]
            .as_ref()
            .unwrap()
            .transforms,
        0
    );
    s.game_mut().scenario_set_day_night(DayNight::Day);
    assert_eq!(
        s.game().state.permanents[werewolf]
            .as_ref()
            .unwrap()
            .transforms,
        1
    );
}

/// A daybound permanent turned face up while it is neither makes it day
/// (CR 702.145), as any change to its abilities is reconciled.
#[test]
fn a_werewolf_turned_face_up_while_it_is_neither_makes_it_day() {
    let mut s = five_color_setup(&["Fearful Villager"]);
    let cards = pin_top(&mut s, &["Fearful Villager"]);
    s.game_mut().manifest(cards[0], PlayerId(0));
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(day_night(&s), None);
    s.set_player_mana_pool(0, "RRR");
    s.game_mut().scenario_refresh_priority().unwrap();
    let turn = s
        .action_space()
        .actions
        .iter()
        .position(|a| matches!(a, Action::TurnFaceUp { .. }))
        .expect("turn face up");
    s.step_action(turn);
    while s.action_space().kind == ActionSpaceKind::PayOrNot {
        let pay = s
            .action_space()
            .actions
            .iter()
            .position(|a| matches!(a, Action::PayCost { .. }))
            .expect("a payment");
        s.step_action(pay);
    }
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(day_night(&s), Some(DayNight::Day));
    only(&s, 0, "Fearful Villager");
}

/// At night a daybound card is proposed with its back face, so entry
/// replacements read the face that enters: the non-Human Fearsome Werewolf
/// ignores "Humans your opponents control enter tapped".
#[test]
fn entry_replacements_see_the_face_a_werewolf_enters_with_at_night() {
    let mut s = five_color_setup(&["Fearful Villager", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    s.game_mut().state[ogre_card]
        .statics
        .push(StaticAbility::OpponentsEnterTapped(CardPredicate::subtype(
            "Human",
        )));
    s.game_mut().scenario_set_day_night(DayNight::Night);
    cast(&mut s, "Fearful Villager");
    settle(&mut s);
    let werewolf = only(&s, 0, "Fearsome Werewolf");
    let permanent = s.game().state.permanents[werewolf].as_ref().unwrap();
    assert!(!permanent.tapped);
    assert_eq!(permanent.transforms, 0);
}

/// A front-face daybound permanent phasing in at night transforms before
/// the untap step's day/night check, and back again as two spells make it
/// day; the night face's transform trigger waits for upkeep.
#[test]
fn a_werewolf_phasing_in_is_reconciled_before_the_day_night_check() {
    let mut s = five_color_setup(&["Howlpack Piper", "Gray Ogre"]);
    let piper = s.force_permanent_on_battlefield(1, "Howlpack Piper");
    let affected = s.game().affected_permanent(piper).unwrap();
    s.game_mut().apply_continuous(
        None,
        PlayerId(1),
        [affected],
        Modification::PhasedOut,
        EffectDuration::UntilYourNextTurn,
    );
    s.game_mut().scenario_set_day_night(DayNight::Night);
    assert_eq!(name(&s, piper), "Howlpack Piper");
    for _ in 0..2 {
        s.set_player_mana_pool(0, "RRR");
        cast(&mut s, "Gray Ogre");
        settle(&mut s);
    }
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(day_night(&s), Some(DayNight::Day));
    assert_eq!(name(&s, piper), "Howlpack Piper");
    assert_eq!(
        s.game().state.permanents[piper]
            .as_ref()
            .unwrap()
            .transforms,
        2
    );
    assert_eq!(s.game().state.stack_objects.len(), 1, "Howler trigger");
}

/// A token copy of a daybound permanent is no double-faced card, so at
/// night it enters front face up and then transforms (CR 702.145).
#[test]
fn a_token_copy_made_at_night_enters_front_face_up_then_transforms() {
    let mut s = five_color_setup(&["Fearful Villager", "Electroduplicate"]);
    let villager = s.force_permanent_on_battlefield(0, "Fearful Villager");
    until_end_of_turn(&mut s, villager, Modification::LoseAllAbilities);
    s.game_mut().scenario_set_day_night(DayNight::Night);
    assert_eq!(name(&s, villager), "Fearful Villager");
    cast(&mut s, "Electroduplicate");
    assert!(s.choose_target(Target::Permanent(villager)));
    settle(&mut s);
    let token = only(&s, 0, "Fearsome Werewolf");
    assert_eq!(
        s.game().state.permanents[token]
            .as_ref()
            .unwrap()
            .transforms,
        1
    );
}

/// A copy of a spell is not cast (CR 707.10), so a night turn with one cast
/// spell and its copy stays night.
#[test]
fn a_copied_spell_does_not_count_toward_day() {
    let mut s = five_color_setup(&["Gray Ogre", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let giant_card = card_of(&s, giant);
    inject_ability(
        &mut s,
        giant_card,
        Ability::Triggered {
            intervening_if: None,
            condition: TriggerCondition::casts(Actor::You, CardPredicate::default()),
            effects: vec![Effect::CopyTriggeringObject],
        },
    );
    s.game_mut().scenario_set_day_night(DayNight::Night);
    s.set_player_mana_pool(0, "RRR");
    cast(&mut s, "Gray Ogre");
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 2);
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(day_night(&s), Some(DayNight::Night));
}

/// Gives `id`'s object a "whenever you cast a spell" ability with `effects`;
/// casting Hill Giant then puts it above the Giant.
fn on_cast(s: &mut Scenario, id: PermanentId, effects: Vec<Effect>) {
    let object = s.game().state.permanents[id].as_ref().unwrap().object;
    inject_ability(
        s,
        object,
        Ability::Triggered {
            intervening_if: None,
            condition: TriggerCondition::casts(Actor::You, CardPredicate::default()),
            effects,
        },
    );
}

/// The day/night check reads the previous turn's casts even when it was
/// neither day nor night as that turn ended (CR 732.2): a werewolf whose
/// abilities return in the cleanup step makes it day, and the one spell
/// its controller cast that turn keeps it day.
#[test]
fn the_previous_turn_casts_count_when_day_begins_at_its_end() {
    let mut s = five_color_setup(&["Fearful Villager", "Hill Giant"]);
    let villager = s.force_permanent_on_battlefield(0, "Fearful Villager");
    until_end_of_turn(&mut s, villager, Modification::LoseAllAbilities);
    s.set_player_mana_pool(0, "RRRR");
    cast(&mut s, "Hill Giant");
    settle(&mut s);
    assert_eq!(day_night(&s), None);
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(day_night(&s), Some(DayNight::Day));
    assert_eq!(name(&s, villager), "Fearful Villager");
}

/// The first turn has no previous turn (CR 732.2): day made before the game
/// begins is still day in the first upkeep.
#[test]
fn day_before_the_first_turn_is_still_day_in_the_first_upkeep() {
    let deck: std::collections::BTreeMap<String, usize> = [("Forest".to_string(), 40)].into();
    let mut s = Scenario::opening(deck.clone(), deck, 161);
    s.game_mut().scenario_set_day_night(DayNight::Day);
    while s.game().state.opening().is_some() {
        let decline = s
            .action_space()
            .actions
            .iter()
            .position(|a| matches!(a, Action::Decline { .. }))
            .unwrap_or(0);
        s.step_action(decline);
    }
    assert_eq!(s.game().state.turn.turn_number, 1);
    assert_eq!(day_night(&s), Some(DayNight::Day));
}

/// A bite names only what it damaged "this way": with its victim gone, an
/// earlier instruction's damaged creature is not named.
#[test]
fn a_bite_names_only_the_creature_it_damaged_this_way() {
    let mut s = five_color_setup(&["Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    on_cast(
        &mut s,
        ogre,
        vec![
            Effect::TargetClause {
                requirement: TargetRequirement::one(TargetSpec::CreatureYouControl),
                effects: vec![],
            },
            Effect::TargetClause {
                requirement: TargetRequirement::one(TargetSpec::CreatureOpponentControls),
                effects: vec![],
            },
            Effect::deal_damage(
                1,
                ObjectSelector::each_you_control(CardPredicate::creature()),
            ),
            Effect::TargetCreaturesDealPowerDamageToLastTarget,
            Effect::until_end_of_turn(ObjectSelector::DamagedThisWay, Modification::CantBlock),
        ],
    );
    s.set_player_mana_pool(0, "RRR");
    cast(&mut s, "Gray Ogre");
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(giant)));
    let giant_card = card_of(&s, giant);
    move_card(&mut s, giant_card, ZoneType::Hand);
    resolve_top(&mut s);
    assert_eq!(s.game().state.permanents[ogre].as_ref().unwrap().damage, 1);
    assert!(!s.game().cant_block(ogre));
}

// ---------------------------------------------------------------------------
// Synergies across the cohort
// ---------------------------------------------------------------------------

/// A full day and night cycle. Day starts when Fearful Villager enters; a
/// turn without spells makes it night at the next untap, turning every
/// werewolf over together, and Wildsong Howler triggers in the upkeep. Wolf
/// Strike bites with the night bonus. The opponent's second spell gets a
/// Wolf from Howling Moon and makes it day again, and turning back to Howlpack
/// Piper triggers nothing.
#[test]
fn werewolves_turn_over_through_a_day_night_day_cycle() {
    let mut s = five_color_setup(&[
        "Fearful Villager",
        "Howlpack Piper",
        "Avabruck Caretaker",
        "Howling Moon",
        "Wolf Strike",
        "Gray Ogre",
        "Flourishing Hunter",
    ]);
    cast(&mut s, "Fearful Villager");
    settle(&mut s);
    assert_eq!(day_night(&s), Some(DayNight::Day));
    let villager = only(&s, 0, "Fearful Villager");

    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(day_night(&s), Some(DayNight::Day));
    let piper = s.force_permanent_on_battlefield(0, "Howlpack Piper");
    let caretaker = s.force_permanent_on_battlefield(0, "Avabruck Caretaker");
    s.force_permanent_on_battlefield(0, "Howling Moon");
    let hunter = s.force_permanent_on_battlefield(1, "Flourishing Hunter");
    let ogre = pin_top(&mut s, &["Gray Ogre"])[0];

    s.advance_to_active_step(0, StepKind::Upkeep);
    assert_eq!(day_night(&s), Some(DayNight::Night));
    let names = |s: &Scenario| [villager, piper, caretaker].map(|id| name(s, id));
    assert_eq!(
        names(&s),
        [
            "Fearsome Werewolf",
            "Wildsong Howler",
            "Hollowhenge Huntmaster"
        ]
    );
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "night turning Piper over triggers Wildsong Howler"
    );
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, ogre);
    settle(&mut s);

    // Fearsome Werewolf is a 4/3; at night Wolf Strike's +2/+0 makes its
    // bite lethal to a 6/6.
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "GGG");
    cast(&mut s, "Wolf Strike");
    assert!(s.choose_target(Target::Permanent(villager)));
    assert!(s.choose_target(Target::Permanent(hunter)));
    settle(&mut s);
    assert!(s.game().state.permanents[hunter].is_none());

    // One spell on a night turn keeps it night.
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(day_night(&s), Some(DayNight::Night));
    let wolves = s.battlefield_permanents_named(0, "Wolf Token").len();
    for spells in 1..=2 {
        s.set_player_mana_pool(1, "RRR");
        let spell = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, spell);
        settle(&mut s);
        let made = s.battlefield_permanents_named(0, "Wolf Token").len() - wolves;
        assert_eq!(made, usize::from(spells == 2));
    }

    s.advance_to_active_step(0, StepKind::Upkeep);
    assert_eq!(day_night(&s), Some(DayNight::Day));
    assert_eq!(
        names(&s),
        ["Fearful Villager", "Howlpack Piper", "Avabruck Caretaker"]
    );
    assert!(
        s.game().state.stack_objects.is_empty(),
        "turning back into Howlpack Piper triggers nothing"
    );
}

/// Into the Night makes it night as it resolves, turning a werewolf over
/// before its discard is chosen; discarding two draws three, and the
/// discards transform Ragged Recluse at the end step.
#[test]
fn into_the_night_turns_the_pack_and_its_discards_transform_ragged_recluse() {
    let mut s = five_color_setup(&[
        "Into the Night",
        "Ragged Recluse",
        "Fearful Villager",
        "Gray Ogre",
        "Hill Giant",
    ]);
    let villager = s.force_permanent_on_battlefield(0, "Fearful Villager");
    let second_villager = s.force_permanent_on_battlefield(1, "Fearful Villager");
    let recluse = s.force_permanent_on_battlefield(0, "Ragged Recluse");
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let giant = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    cast(&mut s, "Into the Night");
    spend_colorless(&mut s);
    s.pass_priority();
    crate::support::play::command(&mut s, |action| {
        matches!(action, Action::PassPriority { .. })
    });
    assert_eq!(day_night(&s), Some(DayNight::Night));
    assert_eq!(name(&s, villager), "Fearsome Werewolf");
    assert_eq!(name(&s, second_villager), "Fearsome Werewolf");
    assert_eq!(name(&s, recluse), "Ragged Recluse", "not a werewolf");
    select_card(&mut s, ogre);
    select_card(&mut s, giant);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 3);
    assert_eq!(s.game().state.turn.history[0].cards_discarded, 2);

    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(name(&s, recluse), "Odious Witch");
    assert_eq!(day_night(&s), Some(DayNight::Night));
}

/// At night Dire-Strain Anarchist attacks and deals 2 to Howlpack Avenger
/// and 2 to the opponent at once; Avenger answers its 2 damage at the
/// opponent, and Ballista Wielder then pings the would-be blocker so it
/// can't block.
#[test]
fn anarchist_damage_feeds_howlpack_avenger_and_ballista_wielder_clears_a_blocker() {
    let mut s = five_color_setup(&[
        "Volatile Arsonist",
        "Ill-Tempered Loner",
        "Ballista Watcher",
        "Gray Ogre",
    ]);
    let arsonist = s.force_permanent_on_battlefield(0, "Volatile Arsonist");
    let loner = s.force_permanent_on_battlefield(0, "Ill-Tempered Loner");
    let ballista = s.force_permanent_on_battlefield(0, "Ballista Watcher");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut().scenario_set_day_night(DayNight::Night);
    assert_eq!(
        [arsonist, loner, ballista].map(|id| name(&s, id)),
        [
            "Dire-Strain Anarchist",
            "Howlpack Avenger",
            "Ballista Wielder"
        ]
    );

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, arsonist);
    let mut hit_avenger = false;
    for _ in 0..30 {
        match s.action_space().kind {
            ActionSpaceKind::ChooseTarget => {
                if !hit_avenger && s.choose_target(Target::Permanent(loner)) {
                    hit_avenger = true;
                } else {
                    target_opponent(&mut s);
                }
            }
            ActionSpaceKind::OrderTriggers => s.step_action(0),
            _ if s.game().state.stack_objects.is_empty() => break,
            _ => s.pass_priority(),
        }
    }
    assert!(hit_avenger);
    assert_eq!(s.game().state.permanents[loner].as_ref().unwrap().damage, 2);
    s.assert_life(1, 16);

    s.set_player_mana_pool(0, "RRR");
    activate(&mut s, ballista, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().state.permanents[ogre].as_ref().unwrap().damage, 1);
    assert!(s.game().cant_block(ogre));
    s.assert_life(1, 16);
}

/// Howlpack Piper puts Flourishing Hunter, a Wolf, onto the battlefield and
/// untaps; Desperate Farmer leaves it tapped. Hunter gains the greatest other
/// toughness. Putting it onto the battlefield is not casting it, so Ascendant
/// Packleader grows only on a cast spell of mana value 4, and Packsong Pup
/// grows at combat beside the pack.
#[test]
fn howlpack_piper_brings_in_the_pack_and_packleader_grows_on_casts() {
    for (card, wolf) in [("Flourishing Hunter", true), ("Desperate Farmer", false)] {
        let mut s = five_color_setup(&[
            "Howlpack Piper",
            "Ascendant Packleader",
            "Packsong Pup",
            "Flourishing Hunter",
            "Desperate Farmer",
            "Hill Giant",
        ]);
        let piper = s.force_permanent_on_battlefield(0, "Howlpack Piper");
        clear_summoning_sickness(&mut s, piper);
        let packleader = s.force_permanent_on_battlefield(0, "Ascendant Packleader");
        let pup = s.force_permanent_on_battlefield(0, "Packsong Pup");
        let creature = force_new_card_in_hand(&mut s, 0, card);
        activate(&mut s, piper, 0);
        spend_colorless(&mut s);
        s.pass_priority();
        s.pass_priority();
        select_card(&mut s, creature);
        settle(&mut s);
        only(&s, 0, card);
        assert_eq!(
            s.game().state.permanents[piper].as_ref().unwrap().tapped,
            !wolf
        );
        s.assert_life(0, if wolf { 22 } else { 20 });
        assert_eq!(counters(&s, packleader), 0, "not cast");

        s.set_player_mana_pool(0, "RRRR");
        cast(&mut s, "Hill Giant");
        settle(&mut s);
        assert_eq!(counters(&s, packleader), 1);

        s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        settle(&mut s);
        assert_eq!(counters(&s, pup), 1);
    }
}

/// Cast player 0's copy of `name`, paying generic pips with colorless mana.
fn cast_paid(s: &mut Scenario, name: &str) -> ObjectId {
    let card = cast(s, name);
    spend_colorless(s);
    card
}

/// Resolve the creature spell, then its exploit trigger, sacrificing `fodder`.
fn exploit(s: &mut Scenario, fodder: PermanentId) {
    let fodder = s.game().permanent_object(fodder).unwrap();
    pass_until(s, ActionSpaceKind::LookAndSelect);
    select_card(s, fodder);
}

fn tokens_named(s: &Scenario, player: usize, name: &str) -> usize {
    s.battlefield_permanents_named(player, name)
        .into_iter()
        .filter(|&id| observed(s, id).is_token)
        .count()
}

/// CR 702.110b: the exploiter's "when this exploits" and a watcher's
/// "whenever a creature you control exploits a nontoken creature" both
/// trigger on one exploit; a token sacrifice satisfies only the former.
#[test]
fn exploit_triggers_the_exploiter_and_a_nontoken_watcher() {
    let mut s = five_color_setup(&[
        "Skull Skaab",
        "Diver Skaab",
        "Stitched Assistant",
        "Gray Ogre",
        "Hill Giant",
    ]);
    s.force_permanent_on_battlefield(0, "Skull Skaab");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let giant_card = s.game().permanent_object(giant).unwrap();

    cast_paid(&mut s, "Diver Skaab");
    exploit(&mut s, ogre);
    for _ in 0..10 {
        match s.action_space().kind {
            ActionSpaceKind::ChooseTarget => assert!(s.choose_target(Target::Permanent(giant))),
            ActionSpaceKind::OrderTriggers => s.step_action(0),
            _ => break,
        }
    }
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_none());
    assert_eq!(zone_of(&s, now(&s, giant_card)), Some(ZoneType::Library));
    assert_eq!(
        tokens_named(&s, 0, "Zombie Token"),
        1,
        "Skull Skaab saw a nontoken exploit"
    );

    // Exploiting the Zombie token still triggers Stitched Assistant, but
    // Skull Skaab ignores the token.
    let token = s
        .battlefield_permanents_named(0, "Zombie Token")
        .into_iter()
        .find(|&id| observed(&s, id).is_token)
        .unwrap();
    let hand_before = hand(&s, 0).len();
    cast_paid(&mut s, "Stitched Assistant");
    exploit(&mut s, token);
    settle(&mut s);
    assert_eq!(tokens_named(&s, 0, "Zombie Token"), 0);
    assert_eq!(
        hand(&s, 0).len(),
        hand_before + 1,
        "scry 1, then draw a card"
    );
}

/// Exploit rulings: an exploiter that left the battlefield before its exploit
/// ability resolves still lets its controller sacrifice, but it exploits
/// nothing, so neither it nor a watcher triggers.
#[test]
fn an_exploiter_gone_before_resolution_exploits_nothing() {
    let mut s = five_color_setup(&[
        "Skull Skaab",
        "Stitched Assistant",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "Skull Skaab");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast_paid(&mut s, "Stitched Assistant");
    resolve_top(&mut s);
    let assistant = s.battlefield_permanents_named(0, "Stitched Assistant")[0];
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "exploit waits on the stack"
    );
    bolt(&mut s, assistant);
    assert!(s.game().state.permanents[assistant].is_none());

    let hand_before = hand(&s, 0).len();
    exploit(&mut s, ogre);
    settle(&mut s);
    assert!(
        s.game().state.permanents[ogre].is_none(),
        "the sacrifice still happens"
    );
    assert_eq!(hand(&s, 0).len(), hand_before, "no exploit payoff");
    assert_eq!(tokens_named(&s, 0, "Zombie Token"), 0, "no watcher payoff");
}

/// A creature can exploit itself; its payoff looks back to it (CR 603.10a).
#[test]
fn fell_stinger_exploits_itself() {
    let mut s = five_color_setup(&["Fell Stinger"]);
    cast_paid(&mut s, "Fell Stinger");
    resolve_top(&mut s);
    let stinger = s.battlefield_permanents_named(0, "Fell Stinger")[0];
    exploit(&mut s, stinger);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    let (hand_before, life_before) = (hand(&s, 1).len(), s.life(1));
    settle(&mut s);
    assert!(s.game().state.permanents[stinger].is_none());
    assert_eq!(hand(&s, 1).len(), hand_before + 2);
    assert_eq!(s.life(1), life_before - 2);
}

/// Overcharged Amalgam's payoff targets any spell or stack ability: it
/// counters a spell into its owner's graveyard and an ability off the stack.
#[test]
fn overcharged_amalgam_counters_a_spell_or_a_triggered_ability() {
    let mut s = five_color_setup(&[
        "Overcharged Amalgam",
        "Fell Stinger",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast_paid(&mut s, "Fell Stinger");
    resolve_top(&mut s);
    let exploit_trigger = s.game().state.stack_objects[0].id();
    let bolt_card = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    cast_card(&mut s, bolt_card);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    let bolt_spell = now(&s, bolt_card);
    cast_paid(&mut s, "Overcharged Amalgam");
    resolve_top(&mut s);
    exploit(&mut s, ogre);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let offered = crate::support::inspect::offered_targets(&s);
    assert!(
        offered.contains(&Target::StackSpell(bolt_spell)),
        "{offered:?}"
    );
    assert!(
        offered.contains(&Target::StackAbility(exploit_trigger)),
        "{offered:?}"
    );

    let mut ability = s.clone();
    assert!(ability.choose_target(Target::StackAbility(exploit_trigger)));
    ability.drain_events();
    resolve_top(&mut ability);
    assert!(ability.drain_events().iter().any(|event| matches!(
        event,
        GameEvent::AbilityCountered { ability, .. } if *ability == exploit_trigger
    )));
    assert!(ability
        .game()
        .state
        .stack_objects
        .iter()
        .all(|object| object.id() != exploit_trigger));

    assert!(s.choose_target(Target::StackSpell(bolt_spell)));
    let life = s.life(1);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, now(&s, bolt_card)), Some(ZoneType::Graveyard));
    settle(&mut s);
    assert_eq!(s.life(1), life, "the countered Bolt dealt no damage");
}

/// Mindleech Ghoul: each opponent chooses and exiles a card from their hand;
/// Rot-Tide Gargantua: each opponent sacrifices a creature of their choice.
#[test]
fn exploit_payoffs_make_each_opponent_choose() {
    let mut s = five_color_setup(&[
        "Mindleech Ghoul",
        "Rot-Tide Gargantua",
        "Gray Ogre",
        "Hill Giant",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let held = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    cast_paid(&mut s, "Mindleech Ghoul");
    exploit(&mut s, ogre);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, held)), Some(ZoneType::Exile));

    cast_paid(&mut s, "Rot-Tide Gargantua");
    let ghoul = s.battlefield_permanents_named(0, "Mindleech Ghoul")[0];
    exploit(&mut s, ghoul);
    settle(&mut s);
    assert!(s.game().state.permanents[giant].is_none());
}

/// Declining exploit sacrifices nothing and triggers no payoff.
#[test]
fn declining_exploit_has_no_payoff() {
    let mut s = five_color_setup(&["Repository Skaab", "Gray Ogre", "Lightning Bolt"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    crate::support::game::move_from_library(&mut s, 0, "Lightning Bolt", ZoneType::Graveyard);
    cast_paid(&mut s, "Repository Skaab");
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert!(s
        .action_space()
        .actions
        .iter()
        .any(|action| matches!(action, Action::Decline { .. })));
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_some());
    assert!(hand(&s, 0).is_empty());
}

// ---------------------------------------------------------------------------
// Training (CR 702.149)
// ---------------------------------------------------------------------------

/// Declare `attackers` for player 0 from its precombat main phase.
fn attack(s: &mut Scenario, attackers: &[PermanentId]) {
    for &attacker in attackers {
        clear_summoning_sickness(s, attacker);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(s, attackers);
}

fn stack_len(s: &Scenario) -> usize {
    s.game().state.stack_objects.len()
}

/// CR 702.149a: training compares power as attackers are declared. Equal
/// power does not train; a greater co-attacker removed in response does not
/// stop the counter. CR 702.149c: the creature trains only when the counter
/// lands, so Savior of Ollenbock's payoff waits for it.
#[test]
fn training_compares_power_at_declaration_and_trains_when_the_counter_lands() {
    // Equal power: no training trigger.
    let mut s = five_color_setup(&["Savior of Ollenbock", "Hopeful Initiate"]);
    let savior = s.force_permanent_on_battlefield(0, "Savior of Ollenbock");
    let initiate = s.force_permanent_on_battlefield(0, "Hopeful Initiate");
    attack(&mut s, &[savior, initiate]);
    assert_eq!(stack_len(&s), 0, "1/2 beside 1/2 does not train");

    // A greater co-attacker destroyed in response: the counter still lands.
    let mut s = five_color_setup(&[
        "Savior of Ollenbock",
        "Gray Ogre",
        "Hill Giant",
        "Lightning Bolt",
    ]);
    let savior = s.force_permanent_on_battlefield(0, "Savior of Ollenbock");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let giant_card = s.game().permanent_object(giant).unwrap();
    attack(&mut s, &[savior, ogre]);
    assert_eq!(stack_len(&s), 1, "only Savior has training");
    bolt(&mut s, ogre);
    assert!(s.game().state.permanents[ogre].is_none());
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert_eq!(counters(&s, savior), 1, "trained");
    assert!(
        !offered_targets(&s).contains(&Target::Permanent(savior)),
        "\"other target creature\" excludes Savior"
    );
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, giant_card)), Some(ZoneType::Exile));

    // Savior leaves: the exiled creature returns under its owner's control.
    bolt(&mut s, savior);
    settle(&mut s);
    assert!(s.game().state.permanents[savior].is_none());
    assert_eq!(s.battlefield_permanents_named(1, "Hill Giant").len(), 1);
}

/// Savior of Ollenbock's one clause also reaches creature cards in any
/// graveyard; a creature that dies before its training resolves gets no
/// counter and so does not train (CR 702.149c).
#[test]
fn savior_exiles_a_graveyard_creature_and_does_not_train_once_gone() {
    let mut s = five_color_setup(&["Savior of Ollenbock", "Hill Giant", "Gray Ogre"]);
    let savior = s.force_permanent_on_battlefield(0, "Savior of Ollenbock");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let buried = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    attack(&mut s, &[savior, giant]);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(offered_targets(&s).contains(&Target::GraveyardCard(buried)));
    assert!(s.choose_target(Target::GraveyardCard(buried)));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, buried)), Some(ZoneType::Exile));

    let mut s = five_color_setup(&["Savior of Ollenbock", "Hill Giant", "Lightning Bolt"]);
    let savior = s.force_permanent_on_battlefield(0, "Savior of Ollenbock");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    attack(&mut s, &[savior, giant]);
    bolt(&mut s, savior);
    settle(&mut s);
    assert!(s.game().state.permanents[savior].is_none());
    assert_eq!(stack_len(&s), 0, "no trains trigger without the counter");
}

/// CR 702.149b: each training instance triggers separately.
#[test]
fn two_instances_of_training_trigger_separately() {
    let mut s = five_color_setup(&["Gryff Rider", "Hill Giant"]);
    let rider = s.force_permanent_on_battlefield(0, "Gryff Rider");
    let rider_card = s.game().permanent_object(rider).unwrap();
    inject_ability(&mut s, rider_card, Ability::training());
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    attack(&mut s, &[rider, giant]);
    settle(&mut s);
    assert_eq!(counters(&s, rider), 2);
}

/// Hopeful Initiate removes its two +1/+1 counters from among creatures you
/// control: one from each of two creatures, or both from one, never counting
/// another kind; with fewer than two it cannot be activated.
#[test]
fn hopeful_initiate_removes_two_counters_from_among_creatures() {
    let setup = || {
        let mut s = five_color_setup(&["Hopeful Initiate", "Gray Ogre", "Hill Giant", "Sol Ring"]);
        let initiate = s.force_permanent_on_battlefield(0, "Hopeful Initiate");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        let thopter = s.force_permanent_on_battlefield(1, "Sol Ring");
        s.set_player_mana_pool(0, "WWW");
        (s, initiate, ogre, giant, thopter)
    };
    let pay =
        |s: &mut Scenario, initiate: PermanentId, thopter: PermanentId, picks: &[PermanentId]| {
            activate(s, initiate, 0);
            let mut picks = picks.iter();
            for _ in 0..20 {
                match s.action_space().kind {
                    ActionSpaceKind::ChooseTarget => {
                        assert!(s.choose_target(Target::Permanent(thopter)))
                    }
                    ActionSpaceKind::LookAndSelect => {
                        let pick = *picks.next().expect("another counter to remove");
                        let object = s.game().permanent_object(pick).unwrap();
                        select_card(s, object);
                    }
                    ActionSpaceKind::Priority if stack_len(s) > 0 => break,
                    _ => s.step_action(0),
                }
            }
            assert!(picks.next().is_none(), "every planned removal was offered");
        };

    // One counter on each of two creatures.
    let (mut s, initiate, ogre, giant, thopter) = setup();
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    set_counters(&mut s, giant, CounterKind::PlusOnePlusOne, 1);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_activate(&s, initiate));
    pay(&mut s, initiate, thopter, &[ogre, giant]);
    settle(&mut s);
    assert_eq!((counters(&s, ogre), counters(&s, giant)), (0, 0));
    assert!(s.game().state.permanents[thopter].is_none());

    // Both from one creature; a stun counter elsewhere is not offered.
    let (mut s, initiate, ogre, giant, thopter) = setup();
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 2);
    set_counters(&mut s, giant, CounterKind::Stun, 1);
    pay(&mut s, initiate, thopter, &[ogre, ogre]);
    settle(&mut s);
    assert_eq!(counters(&s, ogre), 0);
    assert_eq!(counters_of(&s, giant, CounterKind::Stun), 1);
    assert!(s.game().state.permanents[thopter].is_none());

    // One +1/+1 counter in all: not activatable.
    let (mut s, initiate, ogre, giant, _) = setup();
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    set_counters(&mut s, giant, CounterKind::Stun, 3);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, initiate));
}

/// Parish-Blade Trainee puts every counter it last had, of each kind, on
/// target creature you control (CR 603.10a).
#[test]
fn parish_blade_trainee_passes_on_all_its_counters() {
    let mut s = five_color_setup(&["Parish-Blade Trainee", "Gray Ogre", "Lightning Bolt"]);
    let trainee = s.force_permanent_on_battlefield(0, "Parish-Blade Trainee");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, trainee, CounterKind::PlusOnePlusOne, 1);
    set_counters(&mut s, trainee, CounterKind::Stun, 1);
    bolt(&mut s, trainee);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(counters(&s, ogre), 1);
    assert_eq!(counters_of(&s, ogre, CounterKind::Stun), 1);
}

/// Torens makes a Human Soldier with training for each creature spell; Rural
/// Recruit's Boar then trains the token, Torens and the Recruit together,
/// and Cloaked Cadet draws once for all those Humans' counters this turn.
#[test]
fn torens_tokens_train_beside_rural_recruits_boar_and_cloaked_cadet_draws_once() {
    let mut s = five_color_setup(&[
        "Torens, Fist of the Angels",
        "Rural Recruit",
        "Cloaked Cadet",
    ]);
    let torens = s.force_permanent_on_battlefield(0, "Torens, Fist of the Angels");
    s.force_permanent_on_battlefield(0, "Cloaked Cadet");
    cast_paid(&mut s, "Rural Recruit");
    settle(&mut s);
    let soldier = s.battlefield_permanents_named(0, "Human Soldier Token")[0];
    let recruit = only(&s, 0, "Rural Recruit");
    let boar = s.battlefield_permanents_named(0, "Boar Token")[0];
    assert!(observed(&s, soldier).is_token);
    let hand_before = hand(&s, 0).len();
    attack(&mut s, &[torens, soldier, recruit, boar]);
    settle(&mut s);
    assert_eq!(
        (
            counters(&s, torens),
            counters(&s, soldier),
            counters(&s, recruit)
        ),
        (1, 1, 1)
    );
    assert_eq!(hand(&s, 0).len(), hand_before + 1, "once each turn");
}

/// Gryffwing Cavalry's paid attack trigger gives an attacking creature
/// without flying flying until end of turn.
#[test]
fn gryffwing_cavalry_pays_to_give_an_attacker_flying() {
    let mut s = five_color_setup(&["Gryffwing Cavalry", "Gray Ogre"]);
    let cavalry = s.force_permanent_on_battlefield(0, "Gryffwing Cavalry");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    attack(&mut s, &[cavalry, ogre]);
    s.set_player_mana_pool(0, "WW");
    for _ in 0..20 {
        match s.action_space().kind {
            ActionSpaceKind::ChooseTarget => {
                assert!(
                    !offered_targets(&s).contains(&Target::Permanent(cavalry)),
                    "it has flying"
                );
                assert!(s.choose_target(Target::Permanent(ogre)));
            }
            ActionSpaceKind::Priority if stack_len(&s) == 0 => break,
            ActionSpaceKind::Priority => s.pass_priority(),
            _ => {
                let pay = s
                    .action_space()
                    .actions
                    .iter()
                    .position(|a| !matches!(a, Action::Decline { .. }))
                    .unwrap();
                s.step_action(pay);
            }
        }
    }
    assert!(keywords(&s, ogre).has(Keyword::Flying));
}

// ---------------------------------------------------------------------------
// Magma Pummeler, Patchwork Crawler, Geralf, Visionary Stitcher
// ---------------------------------------------------------------------------

/// Answer each target choice with `target`, take the first non-declining
/// offer for any other choice, and pass until the stack is empty.
fn drive(s: &mut Scenario, target: Target) {
    for _ in 0..40 {
        match s.action_space().kind {
            ActionSpaceKind::ChooseTarget => assert!(s.choose_target(target)),
            ActionSpaceKind::Priority if stack_len(s) == 0 => return,
            ActionSpaceKind::Priority => s.pass_priority(),
            ActionSpaceKind::OrderTriggers => s.step_action(0),
            _ => {
                let pay = s
                    .action_space()
                    .actions
                    .iter()
                    .position(|a| !matches!(a, Action::Decline { .. }))
                    .unwrap();
                s.step_action(pay);
            }
        }
    }
    panic!("the stack did not settle");
}

fn pummeler(s: &mut Scenario, player: usize, plus_ones: i32) -> PermanentId {
    let pummeler = s.force_permanent_on_battlefield(player, "Magma Pummeler");
    set_counters(s, pummeler, CounterKind::PlusOnePlusOne, plus_ones);
    pummeler
}

/// CR 615.1a: all of the damage is prevented even beyond its counters; it
/// removes only the counters it has, then deals that many.
#[test]
fn magma_pummeler_prevents_all_damage_and_deals_the_counters_it_lost() {
    let mut s = five_color_setup(&["Magma Pummeler", "Lightning Bolt"]);
    let pummeler = pummeler(&mut s, 0, 2);
    bolt(&mut s, pummeler);
    drive(&mut s, Target::Player(PlayerId(1)));
    assert!(
        s.game().state.permanents[pummeler].is_none(),
        "a 0/0 once its counters are gone"
    );
    assert_eq!(s.life(1), 18, "it deals 2, not 3");
}

/// The prevention applies only while it has a +1/+1 counter.
#[test]
fn magma_pummeler_without_counters_takes_damage() {
    let mut s = five_color_setup(&["Magma Pummeler", "Lightning Bolt"]);
    let pummeler = pummeler(&mut s, 0, 0);
    until_end_of_turn(&mut s, pummeler, Modification::pump(0, 5));
    bolt(&mut s, pummeler);
    drive(&mut s, Target::Player(PlayerId(1)));
    assert_eq!(
        s.game().state.permanents[pummeler].as_ref().unwrap().damage,
        3
    );
    assert_eq!(s.life(1), 20);
}

/// Combat damage from two blockers is one simultaneous event (CR 510.2):
/// both are prevented, three counters come off and one trigger deals 3.
#[test]
fn magma_pummeler_double_blocked_removes_counters_once() {
    let mut s = five_color_setup(&["Magma Pummeler", "Gray Ogre"]);
    let pummeler = pummeler(&mut s, 0, 3);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    attack(&mut s, &[pummeler]);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    s.declare_block();
    s.declare_block();
    // Pass into combat damage, assigning the attacker's damage as offered.
    for _ in 0..10 {
        match s.action_space().kind {
            ActionSpaceKind::ChooseTarget => break,
            ActionSpaceKind::Priority => s.pass_priority(),
            _ => s.step_action(0),
        }
    }
    drive(&mut s, Target::Player(PlayerId(1)));
    assert!(s.game().state.permanents[pummeler].is_none());
    assert_eq!(s.life(1), 17, "one trigger for three counters");
}

/// The affected player orders the prevention with a damage doubler
/// (CR 616.1): doubling first removes four counters, preventing first three.
#[test]
fn magma_pummeler_orders_its_prevention_with_a_doubler() {
    for double_first in [true, false] {
        let mut s = five_color_setup(&["Magma Pummeler", "Twinflame Tyrant", "Lightning Bolt"]);
        let pummeler = pummeler(&mut s, 1, 4);
        s.force_permanent_on_battlefield(0, "Twinflame Tyrant");
        s.set_player_mana_pool(0, "R");
        let card = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
        cast_card(&mut s, card);
        assert!(s.choose_target(Target::Permanent(pummeler)));
        pass_until(&mut s, ActionSpaceKind::Modal);
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        let labels = crate::support::inspect::offer_labels(&s);
        let double = labels
            .iter()
            .position(|label| label.starts_with("Twinflame Tyrant"))
            .expect("the doubler is offered");
        choose_mode(&mut s, if double_first { double } else { 1 - double });
        drive(&mut s, Target::Player(PlayerId(0)));
        if double_first {
            assert!(s.game().state.permanents[pummeler].is_none());
            assert_eq!(s.life(0), 16);
        } else {
            assert_eq!(counters(&s, pummeler), 1);
            assert_eq!(s.life(0), 17);
        }
    }
}

/// CR 607.2a: Patchwork Crawler has the activated abilities, mana
/// abilities included, of the creature cards its own ability exiled, and
/// they refer to the Crawler. Losing all abilities later removes them
/// (CR 613.1f); a new object has no link (CR 400.7).
#[test]
fn patchwork_crawler_has_the_abilities_of_creature_cards_it_exiled() {
    let mut s = five_color_setup(&["Patchwork Crawler", "Llanowar Elves", "Shivan Dragon"]);
    let crawler = s.force_permanent_on_battlefield(0, "Patchwork Crawler");
    let elves = plant_in_graveyard(&mut s, 0, "Llanowar Elves");
    let dragon = plant_in_graveyard(&mut s, 0, "Shivan Dragon");
    let own = s.game().characteristics(crawler).activated_abilities.len();
    for card in [elves, dragon] {
        activate(&mut s, crawler, 0);
        drive(&mut s, Target::GraveyardCard(card));
        assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Exile));
    }
    assert_eq!(counters(&s, crawler), 2);
    let view = s.game().characteristics(crawler);
    assert_eq!(
        view.activated_abilities.len(),
        own + 1,
        "Shivan Dragon's pump"
    );
    assert_eq!(
        view.mana_abilities.len(),
        1,
        "Llanowar Elves' {{T}}: Add {{G}}"
    );
    assert_eq!(view.power, 3);

    // Shivan Dragon's "{R}: This creature gets +1/+0" pumps the Crawler.
    s.set_player_mana_pool(0, "R");
    activate(&mut s, crawler, own);
    drive(&mut s, Target::Player(PlayerId(1)));
    assert_eq!(s.game().characteristics(crawler).power, 4);

    until_end_of_turn(&mut s, crawler, Modification::LoseAllAbilities);
    let view = s.game().characteristics(crawler);
    assert!(view.activated_abilities.is_empty() && view.mana_abilities.is_empty());

    // A creature card exiled by something else grants nothing.
    let mut s = five_color_setup(&["Patchwork Crawler", "Shivan Dragon"]);
    let crawler = s.force_permanent_on_battlefield(0, "Patchwork Crawler");
    let dragon = plant_in_graveyard(&mut s, 0, "Shivan Dragon");
    move_card(&mut s, dragon, ZoneType::Exile);
    assert_eq!(
        s.game().characteristics(crawler).activated_abilities.len(),
        own
    );
}

/// Geralf's token is X/X for the sacrificed creature's last toughness
/// (CR 608.2h), including a pump; that size is its copiable value (CR 707.2).
/// Zombies Geralf's controller controls have flying.
#[test]
fn geralf_makes_a_copiable_x_x_zombie_from_the_sacrificed_toughness() {
    let mut s = five_color_setup(&["Geralf, Visionary Stitcher", "Hill Giant"]);
    let geralf = s.force_permanent_on_battlefield(0, "Geralf, Visionary Stitcher");
    clear_summoning_sickness(&mut s, geralf);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    until_end_of_turn(&mut s, giant, Modification::pump(0, 4));
    activate(&mut s, geralf, 0);
    drive(&mut s, Target::Permanent(giant));
    assert!(s.game().state.permanents[giant].is_none());
    let zombie = only(&s, 0, "Zombie Token");
    let view = s.game().characteristics(zombie);
    assert_eq!((view.power, view.toughness), (7, 7));
    assert!(view.keywords.has(Keyword::Flying));
    assert_eq!(counters(&s, zombie), 0);
    assert!(observed(&s, zombie).is_token);

    let object = s.game().permanent_object(zombie).unwrap();
    let copiable = s.game().state[object].copiable_definition();
    assert_eq!((copiable.power, copiable.toughness), (Some(7), Some(7)));
}
