//! Innistrad: Crimson Vow card behavior and shared rules interactions.

use crate::support::{
    cards::{walk_attack_declaration, walk_block_declaration},
    game::{
        clear_summoning_sickness, five_color_setup, five_color_unfunded_setup, force_lands,
        force_new_card_in_hand, inject_ability, move_card, move_from_library, pin_top,
        plant_in_graveyard, player_effect, set_counters, until_end_of_turn, Scenario,
    },
    inspect::{
        can_activate, can_activate_card, card_of, counters, counters_of, current_object, hand,
        keywords, now, offer_labels, offered_cards, offered_cards_with_aliases, permanent,
        permanent_of, top_spell, zone_of,
    },
    play::{
        activate, activate_card, attack_with, attack_with_group, cast, cast_card, castable,
        choose_mode, pass_until, resolve_top, select_card, settle, spend_colorless,
        target_opponent,
    },
};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    experience::PresentationKind,
    flow::{turn::StepKind, zones::TransformCause},
    state::{
        ability::{
            Ability, Actor, DayNight, Effect, ObjectSelector, TargetRequirement, TargetSpec,
            TriggerCondition,
        },
        card::{BlockRestriction, Keyword, Keywords, SpellProfile, StaticAbility},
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

fn refresh(s: &mut Scenario) {
    s.game_mut().scenario_refresh_priority().unwrap();
}

/// The `(profile, route)` of every offer that casts `object`. A face with
/// one permitting route leaves its route unnamed.
fn casts(
    s: &Scenario,
    object: ObjectId,
) -> Vec<(
    SpellProfile,
    Option<managym::flow::cast_permission::PlayRoute>,
)> {
    let object = now(s, object);
    s.action_space()
        .actions
        .iter()
        .filter_map(|action| match *action {
            Action::CastSpell {
                object: cast,
                profile,
                route,
                ..
            } if cast == object => Some((profile, route)),
            _ => None,
        })
        .collect()
}

fn has_subtype(s: &Scenario, permanent: PermanentId, subtype: &str) -> bool {
    s.game()
        .characteristics(permanent)
        .subtypes
        .iter()
        .any(|t| t == subtype)
}

/// Put player 0's copy of `card` into their graveyard and cast it with
/// disturb onto `host`, leaving the Aura spell on the stack.
fn disturb_onto(s: &mut Scenario, card: &str, host: PermanentId) -> ObjectId {
    let card = move_from_library(s, 0, card, ZoneType::Graveyard);
    refresh(s);
    assert_eq!(casts(s, card), [(SpellProfile::BackFace, None)]);
    cast_card(s, card);
    assert!(s.choose_target(Target::Permanent(host)));
    spend_colorless(s);
    card
}

// Disturb (CR 702.146) -----------------------------------------------------

/// CR 702.146a-b, 712.8e, 712.11: disturb casts the back face from the
/// graveyard for the disturb cost, as an Aura with the front face's mana
/// value. Only disturb casts that face, and only from the graveyard; a
/// "spells only from hand" prohibition stops it.
#[test]
fn drogskol_infantry_disturbs_its_back_face_from_the_graveyard_only() {
    let mut s = five_color_setup(&["Drogskol Infantry", "Gray Ogre", "Drannith Magistrate"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = move_from_library(&mut s, 0, "Drogskol Infantry", ZoneType::Hand);
    refresh(&mut s);
    assert_eq!(casts(&s, card), [(SpellProfile::Front, None)]);

    move_card(&mut s, card, ZoneType::Graveyard);
    let magistrate = s.force_permanent_on_battlefield(1, "Drannith Magistrate");
    refresh(&mut s);
    assert!(casts(&s, card).is_empty());
    let magistrate = card_of(&s, magistrate);
    move_card(&mut s, magistrate, ZoneType::Graveyard);
    refresh(&mut s);
    assert_eq!(casts(&s, card), [(SpellProfile::BackFace, None)]);
    assert!(offer_labels(&s)
        .iter()
        .any(|label| label.contains("Drogskol Armaments") && label.contains("disturb for {3}{W}")));

    cast_card(&mut s, card);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    let spell = top_spell(&s);
    assert_eq!(spell.spent.mana().len(), 4);
    let stacked = &s.game().state[spell.object];
    assert_eq!(stacked.name, "Drogskol Armaments");
    assert!(stacked.has_subtype("Aura"));
    assert_eq!(stacked.mana_value_with_x(0), 2);

    settle(&mut s);
    let aura = permanent_of(&s, card).expect("the Aura resolves onto the battlefield");
    let object = current_object(&s, card);
    assert_eq!(object.name, "Drogskol Armaments");
    assert!(object.is_transformed());
    assert_eq!(object.mana_value_with_x(0), 2);
    assert_eq!(
        permanent(&s, aura).attached_object(),
        Some(card_of(&s, ogre))
    );
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 4));
}

/// The back face's own replacement exiles it when it would go to a
/// graveyard from the stack or the battlefield (CR 702.146b), front face up.
#[test]
fn disturbed_auras_are_exiled_when_countered_or_left_unattached() {
    let mut s = five_color_setup(&["Drogskol Infantry", "Gray Ogre", "Cancel"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = disturb_onto(&mut s, "Drogskol Infantry", ogre);
    let cancel = move_from_library(&mut s, 0, "Cancel", ZoneType::Hand);
    let spell = top_spell(&s).object;
    cast_card(&mut s, cancel);
    assert!(s.choose_target(Target::StackSpell(spell)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert_eq!(current_object(&s, card).name, "Drogskol Infantry");

    // A second copy resolves; its host leaves, and the unattached Aura is
    // exiled by the state-based action instead of going to the graveyard.
    let card = disturb_onto(&mut s, "Drogskol Infantry", ogre);
    settle(&mut s);
    assert!(permanent_of(&s, card).is_some());
    let host = card_of(&s, ogre);
    move_card(&mut s, host, ZoneType::Graveyard);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert_eq!(current_object(&s, card).name, "Drogskol Infantry");
}

/// Leaving for a zone other than a graveyard is not replaced: a bounced
/// disturbed Aura returns to hand as the front face, castable only as such.
#[test]
fn a_bounced_disturbed_aura_returns_to_hand_front_face_up() {
    let mut s = five_color_setup(&["Lantern Bearer", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = disturb_onto(&mut s, "Lantern Bearer", ogre);
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 3));
    assert!(s
        .game()
        .characteristics(ogre)
        .keywords
        .has(managym::state::card::Keyword::Flying));
    move_card(&mut s, card, ZoneType::Hand);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
    assert_eq!(current_object(&s, card).name, "Lantern Bearer");
    refresh(&mut s);
    assert_eq!(casts(&s, card), [(SpellProfile::Front, None)]);
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
}

/// Mirrorhall Mimic enters as a copy that is also a Spirit, returns to the
/// graveyard as itself and disturbs into Ghastly Mimicry, which copies its
/// host as a Spirit token in its controller's upkeep.
#[test]
fn mirrorhall_mimic_copies_as_a_spirit_then_disturbs_into_ghastly_mimicry() {
    let mut s = five_color_setup(&["Mirrorhall Mimic", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let mimic = cast(&mut s, "Mirrorhall Mimic");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let copy = permanent_of(&s, mimic).expect("the copy enters");
    assert_eq!(current_object(&s, mimic).name, "Gray Ogre");
    assert!(has_subtype(&s, copy, "Spirit"));

    move_card(&mut s, mimic, ZoneType::Graveyard);
    assert_eq!(current_object(&s, mimic).name, "Mirrorhall Mimic");
    let card = disturb_onto(&mut s, "Mirrorhall Mimic", ogre);
    settle(&mut s);
    assert_eq!(current_object(&s, card).name, "Ghastly Mimicry");

    s.advance_to_active_step(0, StepKind::Upkeep);
    settle(&mut s);
    let ogres = s.battlefield_permanents_named(0, "Gray Ogre");
    assert_eq!(ogres.len(), 2);
    let token = *ogres.iter().find(|&&p| p != ogre).unwrap();
    assert!(has_subtype(&s, token, "Spirit"));
    assert!(!has_subtype(&s, ogre, "Spirit"));
}

/// Dorothea is sacrificed at end of combat after attacking. Disturbed as
/// Dorothea's Retribution, its host's attacks make a 4/4 flying Spirit
/// token tapped and attacking, sacrificed at end of combat.
#[test]
fn dorothea_sacrifices_after_combat_and_her_retribution_makes_attacking_spirits() {
    let mut s = five_color_setup(&["Dorothea, Vengeful Victim", "Gray Ogre"]);
    let dorothea = s.force_permanent_on_battlefield(0, "Dorothea, Vengeful Victim");
    let card = card_of(&s, dorothea);
    clear_summoning_sickness(&mut s, dorothea);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, dorothea);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));

    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "20WWUU");
    refresh(&mut s);
    assert_eq!(casts(&s, card), [(SpellProfile::BackFace, None)]);
    cast_card(&mut s, card);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(current_object(&s, card).name, "Dorothea's Retribution");

    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    settle(&mut s);
    let spirits = s.battlefield_permanents_named(0, "Spirit Token");
    assert_eq!(spirits.len(), 1);
    let spirit = spirits[0];
    assert_eq!(s.game().characteristics(spirit).pt(), (4, 4));
    assert!(permanent(&s, spirit).tapped && permanent(&s, spirit).attacking);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert!(s.battlefield_permanents_named(0, "Spirit Token").is_empty());
    assert!(permanent_of(&s, card).is_some());
}

/// Each static disturbed Aura changes only its host.
#[test]
fn disturbed_auras_grant_their_printed_bonuses() {
    use managym::state::card::{Keyword, Keywords};
    for (card, pt, keywords) in [
        (
            "Kindly Ancestor",
            (2, 2),
            Keywords::of(&[Keyword::Lifelink]),
        ),
        (
            "Twinblade Geist",
            (2, 2),
            Keywords::of(&[Keyword::DoubleStrike]),
        ),
        ("Binding Geist", (0, 2), Keywords::default()),
    ] {
        let mut s = five_color_setup(&[card, "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let other = s.force_permanent_on_battlefield(1, "Gray Ogre");
        disturb_onto(&mut s, card, ogre);
        settle(&mut s);
        let host = s.game().characteristics(ogre);
        assert_eq!((host.pt(), host.keywords), (pt, keywords), "{card}");
        assert_eq!(s.game().characteristics(other).pt(), (2, 2), "{card}");
    }
}

/// Distracting Geist taps a creature the defending player controls when it
/// attacks, and Clever Distraction gives its host the same trigger.
#[test]
fn distracting_geist_and_clever_distraction_tap_a_defending_creature() {
    let mut s = five_color_setup(&["Distracting Geist", "Gray Ogre"]);
    let geist = s.force_permanent_on_battlefield(0, "Distracting Geist");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    disturb_onto(&mut s, "Distracting Geist", ogre);
    settle(&mut s);
    clear_summoning_sickness(&mut s, geist);
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    settle(&mut s);
    assert!(permanent(&s, blocker).tapped);
}

/// Binding Geist's attack gives an opposing creature -2/-0 this turn.
#[test]
fn binding_geist_weakens_an_opposing_creature_when_it_attacks() {
    let mut s = five_color_setup(&["Binding Geist", "Gray Ogre"]);
    let geist = s.force_permanent_on_battlefield(0, "Binding Geist");
    let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, geist);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, geist);
    settle(&mut s);
    assert_eq!(s.game().characteristics(enemy).pt(), (0, 2));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(enemy).pt(), (2, 2));
}

/// Catlike Curiosity's host draws when it deals combat damage to a player.
#[test]
fn catlike_curiosity_draws_on_combat_damage_to_a_player() {
    let mut s = five_color_setup(&["Mischievous Catgeist", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    disturb_onto(&mut s, "Mischievous Catgeist", ogre);
    settle(&mut s);
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    let hand = s.zone_size(0, ZoneType::Hand);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(s.life(1), 18);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
}

// Enchant player Curses and omen counters ------------------------------------

/// Pass priority once so state-based actions and pending triggers from a
/// direct move are checked (CR 117.5), then resolve what they put on the stack.
fn pass_and_settle(s: &mut Scenario) {
    s.pass_priority();
    settle(s);
}

/// Faithbound Judge gains a judgment counter each upkeep only while it has
/// two or fewer (an intervening "if", CR 603.4), and with three it attacks
/// despite defender.
#[test]
fn faithbound_judge_counts_to_three_judgments_then_attacks() {
    let mut s = five_color_setup(&["Faithbound Judge", "Gray Ogre"]);
    let judge = s.force_permanent_on_battlefield(0, "Faithbound Judge");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, judge);
    clear_summoning_sickness(&mut s, ogre);
    for expected in [1, 2, 3, 3] {
        s.advance_to_active_step(1, StepKind::Upkeep);
        s.advance_to_active_step(0, StepKind::Upkeep);
        settle(&mut s);
        assert_eq!(counters_of(&s, judge, CounterKind::Judgment), expected);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        let asked: Vec<_> = walk_attack_declaration(&mut s, &[])
            .into_iter()
            .map(|(creature, _)| creature)
            .collect();
        assert!(asked.contains(&ogre));
        assert_eq!(asked.contains(&judge), expected >= 3, "{expected}");
    }
}

/// Disturbed from the graveyard, Sinner's Judgment enchants a player (CR
/// 303.4, 702.5d) and makes them lose the game at its third judgment
/// counter.
#[test]
fn sinners_judgment_enchants_a_player_who_loses_at_three_judgments() {
    let mut s = five_color_setup(&["Faithbound Judge"]);
    let card = move_from_library(&mut s, 0, "Faithbound Judge", ZoneType::Graveyard);
    s.set_player_mana_pool(0, "55WW");
    refresh(&mut s);
    assert_eq!(casts(&s, card), [(SpellProfile::BackFace, None)]);
    cast_card(&mut s, card);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    spend_colorless(&mut s);
    settle(&mut s);
    let curse = permanent_of(&s, card).expect("the Curse resolves");
    assert_eq!(current_object(&s, card).name, "Sinner's Judgment");
    assert_eq!(permanent(&s, curse).attached_player(), Some(PlayerId(1)));

    for expected in [1, 2] {
        s.advance_to_active_step(0, StepKind::Upkeep);
        settle(&mut s);
        assert_eq!(counters_of(&s, curse, CounterKind::Judgment), expected);
        assert!(!s.game().is_game_over());
        s.advance_to_active_step(1, StepKind::Upkeep);
    }
    s.advance_to_active_step(0, StepKind::Upkeep);
    settle(&mut s);
    assert!(s.game().is_game_over());
    assert!(s.game().state.loss(1).is_some());
    assert!(s.game().state.loss(0).is_none());
}

/// A player with protection from everything can't be enchanted (CR
/// 702.16j); the state-based action (CR 704.5m) moves the Curse, and its
/// disturb replacement exiles it.
#[test]
fn sinners_judgment_falls_off_a_player_with_protection_from_everything() {
    let mut s = five_color_setup(&["Faithbound Judge"]);
    let card = move_from_library(&mut s, 0, "Faithbound Judge", ZoneType::Graveyard);
    s.set_player_mana_pool(0, "55WW");
    refresh(&mut s);
    cast_card(&mut s, card);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(permanent_of(&s, card).is_some());
    player_effect(
        &mut s,
        1,
        Modification::ProtectionFromEverything,
        EffectDuration::EndOfTurn,
    );
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert_eq!(current_object(&s, card).name, "Faithbound Judge");
}

/// Radiant Grace pumps its creature; when that creature dies it returns
/// transformed as Radiant Restraints enchanting the opponent, whose
/// creatures then enter tapped while its controller's do not.
#[test]
fn radiant_grace_returns_as_restraints_on_the_opponent() {
    let mut s = five_color_setup(&["Radiant Grace", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let grace = cast(&mut s, "Radiant Grace");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 2));
    assert!(keywords(&s, ogre).has(Keyword::Vigilance));

    let host = card_of(&s, ogre);
    move_card(&mut s, host, ZoneType::Graveyard);
    // Passing priority checks state-based actions (CR 704.3): the Aura
    // falls off, and its trigger returns it.
    pass_and_settle(&mut s);
    let restraints = permanent_of(&s, grace).expect("Radiant Grace returns");
    assert_eq!(current_object(&s, grace).name, "Radiant Restraints");
    assert!(current_object(&s, grace).is_transformed());
    assert_eq!(
        permanent(&s, restraints).attached_player(),
        Some(PlayerId(1))
    );
    assert_eq!(permanent(&s, restraints).controller, PlayerId(0));

    let theirs = move_from_library(&mut s, 1, "Gray Ogre", ZoneType::Battlefield);
    let mine = move_from_library(&mut s, 0, "Gray Ogre", ZoneType::Battlefield);
    settle(&mut s);
    assert!(permanent(&s, permanent_of(&s, theirs).unwrap()).tapped);
    assert!(!permanent(&s, permanent_of(&s, mine).unwrap()).tapped);
}

/// Radiant Grace stays in the graveyard when it is exiled before its
/// return resolves, and the trigger does nothing.
#[test]
fn radiant_grace_does_not_return_once_it_left_the_graveyard() {
    let mut s = five_color_setup(&["Radiant Grace", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let grace = cast(&mut s, "Radiant Grace");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    let host = card_of(&s, ogre);
    move_card(&mut s, host, ZoneType::Graveyard);
    // The state-based action puts the Aura into the graveyard before the
    // trigger resolves; exile it there.
    s.pass_priority();
    assert_eq!(zone_of(&s, grace), Some(ZoneType::Graveyard));
    move_card(&mut s, grace, ZoneType::Exile);
    settle(&mut s);
    assert_eq!(zone_of(&s, grace), Some(ZoneType::Exile));
    assert!(s
        .battlefield_permanents_named(0, "Radiant Restraints")
        .is_empty());
}

/// Soulcipher Board enters with three omen counters, digs two deep, and
/// loses an omen counter for each creature card put into its controller's
/// graveyard from anywhere, transforming into Cipherbound Spirit at none.
#[test]
fn soulcipher_board_counts_creature_cards_down_to_cipherbound_spirit() {
    let mut s = five_color_setup(&["Soulcipher Board", "Gray Ogre", "Opt"]);
    let board_card = cast(&mut s, "Soulcipher Board");
    spend_colorless(&mut s);
    settle(&mut s);
    let board = permanent_of(&s, board_card).expect("the Board resolves");
    assert_eq!(counters_of(&s, board, CounterKind::Omen), 3);

    // Look at the top two, mill the chosen one; the other stays on top.
    let top = pin_top(&mut s, &["Opt", "Gray Ogre"]);
    s.set_player_mana_pool(0, "1U");
    activate(&mut s, board, 0);
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, top[1]);
    settle(&mut s);
    assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Library));
    assert_eq!(counters_of(&s, board, CounterKind::Omen), 2);

    // A noncreature card and an opponent's creature card don't count.
    move_from_library(&mut s, 0, "Opt", ZoneType::Graveyard);
    move_from_library(&mut s, 1, "Gray Ogre", ZoneType::Graveyard);
    pass_and_settle(&mut s);
    assert_eq!(counters_of(&s, board, CounterKind::Omen), 2);

    // A creature dying counts like any other creature card.
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre = card_of(&s, ogre);
    move_card(&mut s, ogre, ZoneType::Graveyard);
    pass_and_settle(&mut s);
    assert_eq!(counters_of(&s, board, CounterKind::Omen), 1);
    move_from_library(&mut s, 0, "Gray Ogre", ZoneType::Graveyard);
    pass_and_settle(&mut s);
    let spirit = permanent_of(&s, board_card).expect("the Board transforms in place");
    assert_eq!(name(&s, spirit), "Cipherbound Spirit");
    assert_eq!(s.game().characteristics(spirit).pt(), (3, 2));
    assert!(keywords(&s, spirit).has(Keyword::Flying));
}

// Protection from Vampires and becoming the target ---------------------------

/// Katilda's power and toughness count the permanents its controller
/// controls that are Spirits and/or enchantments: a Spirit enchantment
/// counts once.
#[test]
fn katilda_counts_spirits_and_enchantments_once_each() {
    let mut s = five_color_setup(&["Katilda, Dawnhart Martyr", "Drogskol Infantry", "Gray Ogre"]);
    let katilda = s.force_permanent_on_battlefield(0, "Katilda, Dawnhart Martyr");
    assert_eq!(s.game().characteristics(katilda).pt(), (1, 1));
    s.force_permanent_on_battlefield(0, "Drogskol Infantry");
    s.force_permanent_on_battlefield(1, "Drogskol Infantry");
    assert_eq!(s.game().characteristics(katilda).pt(), (2, 2));

    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = disturb_onto(&mut s, "Drogskol Infantry", ogre);
    settle(&mut s);
    assert_eq!(s.game().characteristics(katilda).pt(), (3, 3));
    let aura = permanent_of(&s, card).expect("the Aura resolves");
    until_end_of_turn(
        &mut s,
        aura,
        Modification::AddSubtypes(vec!["Spirit".into()]),
    );
    assert_eq!(s.game().characteristics(katilda).pt(), (3, 3));
}

/// Protection from Vampires (CR 702.16): no Vampire, changeling included,
/// blocks Katilda, and a Vampire's ability can't target it, while other
/// creatures block and are targeted normally.
#[test]
fn katilda_cant_be_blocked_or_targeted_by_vampires() {
    let mut s = five_color_setup(&[
        "Katilda, Dawnhart Martyr",
        "Vampire Spawn",
        "Taurean Mauler",
        "Gray Ogre",
        "Olivia Voldaren",
    ]);
    let katilda = s.force_permanent_on_battlefield(0, "Katilda, Dawnhart Martyr");
    let olivia = s.force_permanent_on_battlefield(0, "Olivia Voldaren");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let spawn = s.force_permanent_on_battlefield(1, "Vampire Spawn");
    let mauler = s.force_permanent_on_battlefield(1, "Taurean Mauler");
    clear_summoning_sickness(&mut s, olivia);

    activate(&mut s, olivia, 0);
    assert!(!s.choose_target(Target::Permanent(katilda)));
    assert!(s.choose_target(Target::Permanent(mauler)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(permanent(&s, mauler).damage, 1);

    // Katilda flies; give the blockers flying so only protection decides.
    for blocker in [ogre, spawn, mauler] {
        until_end_of_turn(
            &mut s,
            blocker,
            Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
        );
    }
    clear_summoning_sickness(&mut s, katilda);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, katilda);
    let asked = walk_block_declaration(&mut s);
    let offered = |blocker| {
        asked
            .iter()
            .any(|(asked, attackers)| *asked == blocker && attackers.contains(&katilda))
    };
    assert!(offered(ogre));
    assert!(!offered(spawn));
    assert!(!offered(mauler));
}

/// Damage from a Vampire source is prevented (CR 702.16e): a blocked
/// Vampire Spawn deals Katilda none.
#[test]
fn katilda_takes_no_damage_from_a_vampire() {
    let mut s = five_color_setup(&["Katilda, Dawnhart Martyr", "Vampire Spawn"]);
    let katilda = s.force_permanent_on_battlefield(0, "Katilda, Dawnhart Martyr");
    let spawn = s.force_permanent_on_battlefield(1, "Vampire Spawn");
    clear_summoning_sickness(&mut s, spawn);
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    attack_with(&mut s, spawn);
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::DeclareBlocker,
        "blockers".into(),
    );
    let block = s
        .action_space()
        .actions
        .iter()
        .position(|action| {
            matches!(action, Action::DeclareBlocker { blocker, attacker: Some(attacker), .. }
                if *blocker == katilda && *attacker == spawn)
        })
        .expect("Katilda may block a Vampire");
    s.step_action(block);
    s.advance_to_active_step(1, StepKind::PostcombatMain);
    assert!(s.game().state.permanents[katilda].is_some());
    assert_eq!(permanent(&s, katilda).damage, 0);
    assert_eq!(permanent(&s, spawn).damage, 1);
}

/// Disturbed as Katilda's Rising Dawn, the Aura grants flying, lifelink,
/// protection from Vampires and +X/+X, counting itself as an enchantment.
#[test]
fn katildas_rising_dawn_grants_protection_from_vampires() {
    let mut s = five_color_setup(&["Katilda, Dawnhart Martyr", "Gray Ogre", "Olivia Voldaren"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let other = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = move_from_library(&mut s, 0, "Katilda, Dawnhart Martyr", ZoneType::Graveyard);
    s.set_player_mana_pool(0, "333WW");
    refresh(&mut s);
    assert_eq!(casts(&s, card), [(SpellProfile::BackFace, None)]);
    cast_card(&mut s, card);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(current_object(&s, card).name, "Katilda's Rising Dawn");
    let host = s.game().characteristics(ogre);
    assert_eq!(host.pt(), (3, 3));
    assert!(host.keywords.has(Keyword::Flying) && host.keywords.has(Keyword::Lifelink));

    let olivia = s.force_permanent_on_battlefield(1, "Olivia Voldaren");
    clear_summoning_sickness(&mut s, olivia);
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "1R");
    activate(&mut s, olivia, 0);
    assert!(!s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(other)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(permanent(&s, other).damage, 1);
    assert_eq!(permanent(&s, ogre).damage, 0);
}

fn spirit_tokens(s: &Scenario) -> usize {
    s.battlefield_permanents_named(0, "Spirit Token").len()
}

/// Brine Comber makes a flying Spirit as it enters and whenever an Aura
/// spell targets it, a disturbed Aura included, but not for other spells
/// (CR 603.2, 115.7).
#[test]
fn brine_comber_makes_spirits_on_entering_and_aura_targets() {
    let mut s = five_color_setup(&[
        "Brine Comber",
        "Radiant Grace",
        "Drogskol Infantry",
        "Giant Growth",
    ]);
    let comber = cast(&mut s, "Brine Comber");
    spend_colorless(&mut s);
    settle(&mut s);
    let comber = permanent_of(&s, comber).expect("Brine Comber resolves");
    assert_eq!(spirit_tokens(&s), 1);
    let spirit = s.battlefield_permanents_named(0, "Spirit Token")[0];
    assert_eq!(s.game().characteristics(spirit).pt(), (1, 1));
    assert!(keywords(&s, spirit).has(Keyword::Flying));

    cast(&mut s, "Giant Growth");
    assert!(s.choose_target(Target::Permanent(comber)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(spirit_tokens(&s), 1);

    cast(&mut s, "Radiant Grace");
    assert!(s.choose_target(Target::Permanent(comber)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(spirit_tokens(&s), 2);

    disturb_onto(&mut s, "Drogskol Infantry", comber);
    settle(&mut s);
    assert_eq!(spirit_tokens(&s), 3);
}

/// Disturbed as Brinebound Gift, the Aura makes a Spirit as it enters and
/// whenever an Aura spell targets its creature, not another creature.
#[test]
fn brinebound_gift_makes_spirits_for_its_creature() {
    let mut s = five_color_setup(&["Brine Comber", "Gray Ogre", "Drogskol Infantry"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let other = s.force_permanent_on_battlefield(0, "Gray Ogre");
    disturb_onto(&mut s, "Brine Comber", ogre);
    settle(&mut s);
    assert_eq!(spirit_tokens(&s), 1);

    disturb_onto(&mut s, "Drogskol Infantry", other);
    settle(&mut s);
    assert_eq!(spirit_tokens(&s), 1);
    disturb_onto(&mut s, "Drogskol Infantry", ogre);
    settle(&mut s);
    assert_eq!(spirit_tokens(&s), 2);
}

/// Stormchaser Drake draws when a spell its controller controls targets it,
/// not for an opponent's spell or its controller's ability.
#[test]
fn stormchaser_drake_draws_for_its_controllers_spells_only() {
    let mut s = five_color_setup(&["Stormchaser Drake", "Giant Growth", "Olivia Voldaren"]);
    let drake = s.force_permanent_on_battlefield(0, "Stormchaser Drake");
    let olivia = s.force_permanent_on_battlefield(0, "Olivia Voldaren");
    clear_summoning_sickness(&mut s, olivia);

    let hand = s.zone_size(0, ZoneType::Hand);
    cast(&mut s, "Giant Growth");
    assert!(s.choose_target(Target::Permanent(drake)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);

    activate(&mut s, olivia, 0);
    assert!(s.choose_target(Target::Permanent(drake)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);

    s.advance_to_active_step(1, StepKind::Main);
    let growth = move_from_library(&mut s, 1, "Giant Growth", ZoneType::Hand);
    s.set_player_mana_pool(1, "G");
    cast_card(&mut s, growth);
    assert!(s.choose_target(Target::Permanent(drake)));
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
}

// Attacking alone, untap-step freezes and graveyard-exile costs -------------

/// The creatures declared as attackers this combat.
fn declared_attackers(s: &Scenario) -> Vec<PermanentId> {
    let mut attackers: Vec<_> = s
        .game()
        .state
        .combat
        .as_ref()
        .map(|combat| {
            combat
                .attackers()
                .filter(|&id| s.game().state.permanents[id].is_some())
                .collect()
        })
        .unwrap_or_default();
    attackers.sort();
    attackers
}

/// Declare attacks wanting exactly `wanted`, then report who attacked.
fn attack_wanting(s: &mut Scenario, wanted: &[PermanentId]) -> Vec<PermanentId> {
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    walk_attack_declaration(s, wanted);
    declared_attackers(s)
}

/// Militia Rallier can't attack alone (CR 508.1c, 506.5): alone it is
/// never asked, and with a partner every declaration either sends both or
/// neither of a lone Rallier and its last possible partner.
#[test]
fn militia_rallier_never_attacks_alone() {
    let mut s = five_color_setup(&["Militia Rallier", "Gray Ogre"]);
    let rallier = s.force_permanent_on_battlefield(0, "Militia Rallier");
    clear_summoning_sickness(&mut s, rallier);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    let asked = walk_attack_declaration(&mut s, &[rallier]);
    assert!(
        asked.iter().all(|(_, offered)| !offered.contains(&true)),
        "{asked:?}"
    );
    assert!(declared_attackers(&s).is_empty());

    for partner_name in ["Gray Ogre", "Militia Rallier"] {
        for wanted in [vec![0], vec![1], vec![0, 1], vec![]] {
            let mut s = five_color_setup(&["Militia Rallier", "Gray Ogre"]);
            let rallier = s.force_permanent_on_battlefield(0, "Militia Rallier");
            let partner = s.force_permanent_on_battlefield(0, partner_name);
            clear_summoning_sickness(&mut s, rallier);
            clear_summoning_sickness(&mut s, partner);
            let pair = [rallier, partner];
            let wanted: Vec<_> = wanted.iter().map(|&i| pair[i]).collect();
            let attacked = attack_wanting(&mut s, &wanted);
            assert_ne!(attacked, vec![rallier], "{partner_name} {wanted:?}");
            if partner_name == "Militia Rallier" {
                assert!(attacked.len() != 1, "{wanted:?}");
            }
            if wanted.len() == 2 {
                assert_eq!(attacked.len(), 2, "{partner_name}");
            }
        }
    }
}

/// Whenever Militia Rallier attacks, it untaps a creature, which may be the
/// partner its attack just tapped.
#[test]
fn militia_rallier_untaps_its_attacking_partner() {
    let mut s = five_color_setup(&["Militia Rallier", "Gray Ogre"]);
    let rallier = s.force_permanent_on_battlefield(0, "Militia Rallier");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, rallier);
    clear_summoning_sickness(&mut s, ogre);
    assert_eq!(attack_wanting(&mut s, &[rallier, ogre]).len(), 2);
    assert!(permanent(&s, ogre).tapped);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(!permanent(&s, ogre).tapped);
    assert!(permanent(&s, rallier).tapped);
}

/// The blockers offered `attacker` in the defending player's declaration.
fn can_be_blocked(s: &mut Scenario, attacker: PermanentId) -> bool {
    walk_block_declaration(s)
        .into_iter()
        .any(|(_, attackers)| attackers.contains(&attacker))
}

/// Gutter Skulker can't be blocked while it attacks alone, can be with a
/// partner, and is attacking alone again once that partner leaves combat
/// before blockers (CR 506.5).
#[test]
fn gutter_skulker_is_unblockable_only_while_attacking_alone() {
    for partner in [None, Some(false), Some(true)] {
        let mut s = five_color_setup(&["Gutter Skulker", "Gray Ogre"]);
        let skulker = s.force_permanent_on_battlefield(0, "Gutter Skulker");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        clear_summoning_sickness(&mut s, skulker);
        clear_summoning_sickness(&mut s, ogre);
        let attackers = if partner.is_some() {
            vec![skulker, ogre]
        } else {
            vec![skulker]
        };
        assert_eq!(attack_wanting(&mut s, &attackers).len(), attackers.len());
        if partner == Some(true) {
            let object = s.game().permanent_object(ogre).unwrap();
            move_card(&mut s, object, ZoneType::Hand);
            pass_and_settle(&mut s);
            assert_eq!(declared_attackers(&s), vec![skulker]);
        }
        assert_eq!(
            can_be_blocked(&mut s, skulker),
            partner == Some(false),
            "{partner:?}"
        );
    }
}

/// Gutter Shortcut gives its host the same evasion.
#[test]
fn gutter_shortcut_makes_its_lone_attacking_host_unblockable() {
    for alone in [true, false] {
        let mut s = five_color_setup(&["Gutter Skulker", "Gray Ogre", "Hill Giant"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        disturb_onto(&mut s, "Gutter Skulker", ogre);
        settle(&mut s);
        clear_summoning_sickness(&mut s, ogre);
        clear_summoning_sickness(&mut s, giant);
        let attackers = if alone { vec![ogre] } else { vec![ogre, giant] };
        assert_eq!(attack_wanting(&mut s, &attackers).len(), attackers.len());
        assert_eq!(can_be_blocked(&mut s, ogre), !alone, "{alone}");
    }
}

/// Resolve Dreamshackle Geist's beginning-of-combat trigger choosing `mode`
/// (`None` for no mode) targeting `target`.
fn dreamshackle(s: &mut Scenario, mode: Option<usize>, target: PermanentId) {
    s.advance_to_active_step(0, StepKind::Main);
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::Modal,
        "Dreamshackle Geist's trigger asks for a mode".into(),
    );
    match mode {
        Some(mode) => {
            choose_mode(s, mode);
            assert!(s.choose_target(Target::Permanent(target)));
        }
        None => s.step_action(
            s.action_space()
                .actions
                .iter()
                .position(|action| !matches!(action, Action::ChooseMode { .. }))
                .expect("choosing no mode"),
        ),
    }
    settle(s);
}

fn frozen(s: &Scenario) -> usize {
    s.game()
        .state
        .effects
        .iter()
        .filter(|effect| effect.duration == EffectDuration::UntilControllersNextUntap)
        .count()
}

/// Dreamshackle Geist chooses up to one mode: none, tap, or keep a creature
/// tapped through its controller's next untap step (CR 611.2a). A stun
/// counter stays on a frozen creature, since it never tried to untap
/// (CR 122.1d).
#[test]
fn dreamshackle_geist_taps_or_freezes_through_one_untap_step() {
    for mode in [None, Some(0)] {
        let mut s = five_color_setup(&["Dreamshackle Geist", "Gray Ogre"]);
        s.force_permanent_on_battlefield(0, "Dreamshackle Geist");
        let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");
        dreamshackle(&mut s, mode, enemy);
        assert_eq!(permanent(&s, enemy).tapped, mode.is_some(), "{mode:?}");
        assert_eq!(frozen(&s), 0);
    }

    for stun in [0, 1] {
        let mut s = five_color_setup(&["Dreamshackle Geist", "Gray Ogre"]);
        s.force_permanent_on_battlefield(0, "Dreamshackle Geist");
        let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");
        s.game_mut().state.permanents[enemy]
            .as_mut()
            .unwrap()
            .tapped = true;
        set_counters(&mut s, enemy, CounterKind::Stun, stun);
        dreamshackle(&mut s, Some(1), enemy);
        assert_eq!(frozen(&s), 1);
        s.advance_to_active_step(1, StepKind::Upkeep);
        assert!(
            permanent(&s, enemy).tapped,
            "frozen through the first untap"
        );
        assert_eq!(counters_of(&s, enemy, CounterKind::Stun), stun);
        assert_eq!(frozen(&s), 0, "ends after its controller's untap step");
        s.advance_to_active_step(0, StepKind::Upkeep);
        s.advance_to_active_step(1, StepKind::Upkeep);
        assert_eq!(permanent(&s, enemy).tapped, stun == 1, "{stun}");
        assert_eq!(counters_of(&s, enemy, CounterKind::Stun), 0);
    }
}

/// An untapped creature's freeze still ends after its controller's untap
/// step, and a freeze on your own creature waits through the opponent's
/// untap step for yours.
#[test]
fn dreamshackle_freeze_ends_at_the_affected_controllers_untap_step() {
    let mut s = five_color_setup(&["Dreamshackle Geist", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Dreamshackle Geist");
    let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");
    dreamshackle(&mut s, Some(1), enemy);
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(frozen(&s), 0);
    s.game_mut().state.permanents[enemy]
        .as_mut()
        .unwrap()
        .tapped = true;
    s.advance_to_active_step(0, StepKind::Upkeep);
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(!permanent(&s, enemy).tapped);

    let mut s = five_color_setup(&["Dreamshackle Geist", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Dreamshackle Geist");
    let own = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().state.permanents[own].as_mut().unwrap().tapped = true;
    dreamshackle(&mut s, Some(1), own);
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(
        frozen(&s),
        1,
        "the opponent's untap step is not its controller's"
    );
    s.advance_to_active_step(0, StepKind::Upkeep);
    assert!(permanent(&s, own).tapped);
    assert_eq!(frozen(&s), 0);
}

/// Fleeting Spirit exiles three graveyard cards for first strike, and
/// discards a card to blink out until the next end step, returning as a new
/// object.
#[test]
fn fleeting_spirit_exiles_three_for_first_strike_and_blinks_until_end_step() {
    let mut s = five_color_setup(&["Fleeting Spirit", "Gray Ogre", "Hill Giant"]);
    let spirit = s.force_permanent_on_battlefield(0, "Fleeting Spirit");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!offers_first_strike(&s, spirit), "two cards are not enough");
    plant_in_graveyard(&mut s, 0, "Hill Giant");
    activate(&mut s, spirit, 0);
    while s.action_space().kind == ActionSpaceKind::LookAndSelect {
        let card = offered_cards(&s)[0];
        select_card(&mut s, card);
    }
    spend_colorless(&mut s);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Exile, 3);
    assert!(keywords(&s, spirit).has(Keyword::FirstStrike));

    let card = card_of(&s, spirit);
    force_new_card_in_hand(&mut s, 0, "Hill Giant");
    activate(&mut s, spirit, 1);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
    let back = permanent_of(&s, card).unwrap();
    assert!(
        !keywords(&s, back).has(Keyword::FirstStrike),
        "a new object"
    );
}

fn offers_first_strike(s: &Scenario, spirit: PermanentId) -> bool {
    s.action_space().actions.iter().any(|action| {
            matches!(action, Action::ActivateAbility { permanent, ability_index: 0, .. } if *permanent == spirit)
        })
}

// White and blue Spirits, Auras and enchantments ----------------------------

fn spirit_clerics(s: &Scenario) -> Vec<PermanentId> {
    s.battlefield_permanents_named(0, "Spirit Cleric Token")
}

/// Enchantment spells, a disturbed Aura included, gain life from Dawnhart
/// Geist (which grows Voice of the Blessed) and make Hallowed Haunting's
/// Spirit Clerics, whose power and toughness count the Spirits you control
/// as they come and go (CR 604.3). Nurturing Presence makes a flying Spirit
/// and its creature grows when that Spirit enters.
#[test]
fn enchantment_casts_gain_life_grow_voice_and_make_spirit_clerics() {
    let mut s = five_color_setup(&[
        "Dawnhart Geist",
        "Voice of the Blessed",
        "Hallowed Haunting",
        "Drogskol Infantry",
        "Nurturing Presence",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Dawnhart Geist");
    let voice = s.force_permanent_on_battlefield(0, "Voice of the Blessed");
    s.force_permanent_on_battlefield(0, "Hallowed Haunting");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");

    disturb_onto(&mut s, "Drogskol Infantry", ogre);
    settle(&mut s);
    s.assert_life(0, 22);
    assert_eq!(counters_of(&s, voice, CounterKind::PlusOnePlusOne), 1);
    let clerics = spirit_clerics(&s);
    assert_eq!(clerics.len(), 1);
    assert_eq!(s.game().characteristics(clerics[0]).pt(), (3, 3));

    cast(&mut s, "Nurturing Presence");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    s.assert_life(0, 24);
    assert_eq!(counters_of(&s, voice, CounterKind::PlusOnePlusOne), 2);
    assert_eq!(spirit_tokens(&s), 1);
    let clerics = spirit_clerics(&s);
    assert_eq!(clerics.len(), 2);
    for cleric in &clerics {
        assert_eq!(s.game().characteristics(*cleric).pt(), (5, 5));
    }
    assert_eq!(
        s.game().characteristics(ogre).pt(),
        (5, 5),
        "Armaments' +2/+2 and one entering Spirit"
    );

    let voice = card_of(&s, voice);
    move_card(&mut s, voice, ZoneType::Graveyard);
    assert_eq!(s.game().characteristics(clerics[0]).pt(), (4, 4));
}

/// Voice of the Blessed has flying and vigilance from four +1/+1 counters
/// and indestructible from ten.
#[test]
fn voice_of_the_blessed_gains_keywords_at_four_and_ten_counters() {
    let mut s = five_color_setup(&["Voice of the Blessed"]);
    let voice = s.force_permanent_on_battlefield(0, "Voice of the Blessed");
    for (count, flying, indestructible) in [
        (3, false, false),
        (4, true, false),
        (9, true, false),
        (10, true, true),
    ] {
        set_counters(&mut s, voice, CounterKind::PlusOnePlusOne, count);
        let held = keywords(&s, voice);
        assert_eq!(held.has(Keyword::Flying), flying, "{count}");
        assert_eq!(held.has(Keyword::Vigilance), flying, "{count}");
        assert_eq!(held.has(Keyword::Indestructible), indestructible, "{count}");
    }
}

/// Hallowed Haunting gives your creatures flying and vigilance only while
/// you control seven or more enchantments.
#[test]
fn hallowed_haunting_grants_flying_and_vigilance_at_seven_enchantments() {
    let mut s = five_color_setup(&["Hallowed Haunting", "Howling Moon", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");
    for _ in 0..4 {
        s.force_permanent_on_battlefield(0, "Hallowed Haunting");
    }
    for _ in 0..2 {
        s.force_permanent_on_battlefield(0, "Howling Moon");
    }
    assert!(!keywords(&s, ogre).has(Keyword::Flying), "six enchantments");
    s.force_permanent_on_battlefield(0, "Howling Moon");
    let held = keywords(&s, ogre);
    assert!(held.has(Keyword::Flying) && held.has(Keyword::Vigilance));
    assert!(!keywords(&s, enemy).has(Keyword::Flying));
}

/// Whispering Wizard makes one flying Spirit for the turn's first
/// noncreature spell; a creature spell and a second noncreature spell make
/// none.
#[test]
fn whispering_wizard_makes_a_spirit_once_each_turn() {
    let mut s = five_color_setup(&["Whispering Wizard", "Gray Ogre", "Giant Growth"]);
    let wizard = s.force_permanent_on_battlefield(0, "Whispering Wizard");
    cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(spirit_tokens(&s), 0);
    for _ in 0..2 {
        cast(&mut s, "Giant Growth");
        assert!(s.choose_target(Target::Permanent(wizard)));
        settle(&mut s);
    }
    assert_eq!(spirit_tokens(&s), 1);
}

/// Supernatural Rescue has flash only while you control a Spirit, and
/// casting it taps up to two creatures you don't control.
#[test]
fn supernatural_rescue_flashes_with_a_spirit_and_taps_two_creatures() {
    for spirit in [false, true] {
        let mut s = five_color_setup(&[
            "Supernatural Rescue",
            "Dawnhart Geist",
            "Gray Ogre",
            "Giant Growth",
        ]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        if spirit {
            s.force_permanent_on_battlefield(0, "Dawnhart Geist");
        }
        let rescue = force_new_card_in_hand(&mut s, 0, "Supernatural Rescue");
        cast(&mut s, "Giant Growth");
        assert!(s.choose_target(Target::Permanent(ogre)));
        assert_eq!(castable(&mut s, rescue), spirit, "{spirit}");
    }

    let mut s = five_color_setup(&["Supernatural Rescue", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let enemies = [
        s.force_permanent_on_battlefield(1, "Gray Ogre"),
        s.force_permanent_on_battlefield(1, "Gray Ogre"),
    ];
    cast(&mut s, "Supernatural Rescue");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    for enemy in enemies {
        assert!(s.choose_target(Target::Permanent(enemy)));
    }
    settle(&mut s);
    assert!(enemies.iter().all(|&enemy| permanent(&s, enemy).tapped));
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 4));
}

/// Cradle of Safety gives its creature +1/+1 and hexproof until end of
/// turn.
#[test]
fn cradle_of_safety_grants_hexproof_until_end_of_turn() {
    let mut s = five_color_setup(&["Cradle of Safety", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Cradle of Safety");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(keywords(&s, ogre).has(Keyword::Hexproof));
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 3));
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(!keywords(&s, ogre).has(Keyword::Hexproof));
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 3));
}

/// Fear of Death mills two as it enters, and its creature's power falls by
/// the number of cards in the Aura controller's graveyard as that changes.
#[test]
fn fear_of_death_mills_two_and_shrinks_by_your_graveyard() {
    let mut s = five_color_setup(&["Fear of Death", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    cast(&mut s, "Fear of Death");
    assert!(s.choose_target(Target::Permanent(giant)));
    spend_colorless(&mut s);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Graveyard, 2);
    assert_eq!(s.game().characteristics(giant).pt(), (1, 3));
    plant_in_graveyard(&mut s, 0, "Hill Giant");
    plant_in_graveyard(&mut s, 0, "Hill Giant");
    assert_eq!(s.game().characteristics(giant).pt(), (-1, 3));
    plant_in_graveyard(&mut s, 1, "Hill Giant");
    assert_eq!(s.game().characteristics(giant).pt(), (-1, 3));
}

/// Geistlight Snare costs {1} less for a Spirit and {1} less again for an
/// enchantment.
#[test]
fn geistlight_snare_costs_less_for_a_spirit_and_an_enchantment() {
    for (spirit, enchantment, islands, castable_with) in [
        (false, false, 2, false),
        (true, false, 2, true),
        (false, true, 2, true),
        (true, false, 1, false),
        (true, true, 1, true),
    ] {
        let mut s = five_color_unfunded_setup(&[
            "Geistlight Snare",
            "Dawnhart Geist",
            "Howling Moon",
            "Gray Ogre",
            "Giant Growth",
        ]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        if spirit {
            s.force_permanent_on_battlefield(0, "Dawnhart Geist");
        }
        if enchantment {
            s.force_permanent_on_battlefield(0, "Howling Moon");
        }
        s.set_player_mana_pool(0, "G");
        cast(&mut s, "Giant Growth");
        assert!(s.choose_target(Target::Permanent(ogre)));
        force_lands(&mut s, 0, "Island", islands);
        s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
        let snare = force_new_card_in_hand(&mut s, 0, "Geistlight Snare");
        assert_eq!(
            castable(&mut s, snare),
            castable_with,
            "{spirit} {enchantment} {islands}"
        );
    }
}

/// Steelclad Spirit attacks despite defender only on a turn an enchantment
/// you control entered.
#[test]
fn steelclad_spirit_attacks_the_turn_an_enchantment_enters() {
    let mut s = five_color_setup(&["Steelclad Spirit", "Howling Moon", "Gray Ogre"]);
    let steelclad = s.force_permanent_on_battlefield(0, "Steelclad Spirit");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, steelclad);
    clear_summoning_sickness(&mut s, ogre);
    let asked_steelclad = |s: &mut Scenario| {
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        walk_attack_declaration(s, &[])
            .into_iter()
            .any(|(creature, _)| creature == steelclad)
    };
    assert!(!asked_steelclad(&mut s));

    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "20GGGG");
    cast(&mut s, "Howling Moon");
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(asked_steelclad(&mut s));

    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(!asked_steelclad(&mut s), "only this turn");
}

/// Wanderlight Spirit can block only creatures with flying.
#[test]
fn wanderlight_spirit_blocks_only_fliers() {
    let mut s = five_color_setup(&["Wanderlight Spirit", "Lantern Bearer", "Gray Ogre"]);
    let wanderlight = s.force_permanent_on_battlefield(1, "Wanderlight Spirit");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let bearer = s.force_permanent_on_battlefield(0, "Lantern Bearer");
    clear_summoning_sickness(&mut s, ogre);
    clear_summoning_sickness(&mut s, bearer);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[ogre, bearer]);
    assert_eq!(
        walk_block_declaration(&mut s),
        [(wanderlight, vec![bearer])]
    );
}

/// Heron-Blessed Geist exiles itself from the graveyard for two flying
/// Spirits, only while you control an enchantment.
#[test]
fn heron_blessed_geist_makes_two_spirits_from_the_graveyard_with_an_enchantment() {
    let mut s = five_color_setup(&["Heron-Blessed Geist", "Howling Moon"]);
    let heron = move_from_library(&mut s, 0, "Heron-Blessed Geist", ZoneType::Graveyard);
    refresh(&mut s);
    assert!(!can_activate_card(&s, heron), "no enchantment");
    s.force_permanent_on_battlefield(0, "Howling Moon");
    refresh(&mut s);
    assert!(can_activate_card(&s, heron));
    activate_card(&mut s, heron, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, heron), Some(ZoneType::Exile));
    assert_eq!(spirit_tokens(&s), 2);
}

/// Nebelgast Beguiler taps a creature for {W} and itself.
#[test]
fn nebelgast_beguiler_taps_target_creature() {
    let mut s = five_color_setup(&["Nebelgast Beguiler", "Gray Ogre"]);
    let beguiler = s.force_permanent_on_battlefield(0, "Nebelgast Beguiler");
    let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, beguiler);
    activate(&mut s, beguiler, 0);
    assert!(s.choose_target(Target::Permanent(enemy)));
    settle(&mut s);
    assert!(permanent(&s, enemy).tapped && permanent(&s, beguiler).tapped);
}

/// Sigarda's Imprisonment stops its creature attacking, then exiles it for
/// {4}{W} and makes a Blood token, which loots for {1}, {T}, a discard and
/// itself.
#[test]
fn sigardas_imprisonment_holds_then_exiles_and_its_blood_loots() {
    let mut s = five_color_setup(&["Sigarda's Imprisonment", "Gray Ogre", "Hill Giant"]);
    let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let other = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, enemy);
    clear_summoning_sickness(&mut s, other);
    let enemy_card = card_of(&s, enemy);
    let imprisonment = cast(&mut s, "Sigarda's Imprisonment");
    assert!(s.choose_target(Target::Permanent(enemy)));
    spend_colorless(&mut s);
    settle(&mut s);
    let imprisonment = permanent_of(&s, imprisonment).expect("the Aura resolves");

    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    let asked: Vec<_> = walk_attack_declaration(&mut s, &[])
        .into_iter()
        .map(|(creature, _)| creature)
        .collect();
    assert_eq!(asked, [other]);

    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "20WWWW");
    activate(&mut s, imprisonment, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, enemy_card), Some(ZoneType::Exile));
    let blood = only(&s, 0, "Blood Token");

    let giant = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    let hand = s.zone_size(0, ZoneType::Hand);
    activate(&mut s, blood, 0);
    select_card(&mut s, giant);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, giant), Some(ZoneType::Graveyard));
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand);
    assert!(s.battlefield_permanents_named(0, "Blood Token").is_empty());
}
