//! Innistrad: Crimson Vow card behavior and shared rules interactions.

use crate::support::{
    cards::{
        blink_with_ascension, blocks_against, cant_block_sources, walk_attack_declaration,
        walk_block_declaration,
    },
    game::{
        self, clear_summoning_sickness, controlled_permanents_named, five_color_setup,
        five_color_unfunded_setup, force_lands, force_new_card_in_hand, inject_ability, move_card,
        move_from_library, pin_top, plant_in_graveyard, player_effect, protection,
        response_priority_setup, set_counters, until_end_of_turn, Scenario,
    },
    inspect::{
        self, can_activate, can_activate_card, card_of, counters, counters_of, current_object,
        hand, keywords, library_top, now, observed, offer_labels, offered_cards,
        offered_cards_with_aliases, offered_targets, permanent, permanent_of, top_spell, zone_of,
    },
    play::{
        self, activate, activate_card, activate_named, attack_with, attack_with_group, bolt, cast,
        cast_card, cast_profiles, castable, choose, choose_mode, pass_until, resolve_top,
        select_card, settle, spend_colorless, target_opponent,
    },
};
use managym::state::ability::DamageKind;
use managym::state::ability::Program;
use managym::state::card::SourceQuality;
use managym::state::card::TextSwap;
use managym::state::card::{DamageRecipient, DamageSource, DamageTransform};
use managym::{
    agent::action::{Action, ActionSpaceKind, ActionType},
    experience::PresentationKind,
    flow::{
        combat::AttackTarget, decision::Decision, event::GameEvent, trigger::PendingTrigger,
        turn::StepKind, zones::TransformCause,
    },
    state::{
        ability::{
            Ability, Actor, DayNight, Effect, EffectValue, ObjectSelector, PlayerSelector,
            TargetRequirement, TargetSpec, TriggerCondition, TurnStep,
        },
        card::{
            CardType, EntryCopyScope, EntryScope, Keyword, Keywords, ReplacementEffect,
            Restriction, SpellProfile, StaticAbility, StaticScope,
        },
        effect::{EffectDuration, Modification},
        game_object::{AttachmentTarget, ObjectId, PermanentId, PlayerId, Target},
        mana::Color,
        payment::How,
        permanent::CounterKind,
        permission::PlayKeyword,
        predicate::CardPredicate,
        stack_object::StackObject,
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

fn bolt_self(s: &mut Scenario) {
    cast(s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    settle(s);
}

/// Wolfkin Outcast costs {2} less while you control a Wolf or Werewolf.
#[test]
fn wolfkin_outcast_costs_two_less_with_a_werewolf() {
    for day_night in [DayNight::Day, DayNight::Night] {
        for with_werewolf in [false, true] {
            let mut s = five_color_unfunded_setup(&["Wolfkin Outcast", "Fearful Villager"]);
            force_lands(&mut s, 0, "Forest", 4);
            if with_werewolf {
                s.force_permanent_on_battlefield(0, "Fearful Villager");
            }
            s.game_mut().scenario_set_day_night(day_night);
            s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
            let outcast = force_new_card_in_hand(&mut s, 0, "Wolfkin Outcast");
            assert_eq!(castable(&mut s, outcast), with_werewolf, "{day_night:?}");
        }
    }
}

#[test]
fn oakshade_stalker_can_pay_its_flash_surcharge_at_night() {
    let mut s = five_color_setup(&["Oakshade Stalker"]);
    let stalker = force_new_card_in_hand(&mut s, 0, "Oakshade Stalker");
    s.advance_to_active_step(1, StepKind::Main);
    s.game_mut().scenario_set_day_night(DayNight::Night);
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(0)));

    s.set_player_mana_pool(0, "3G");
    assert!(!castable(&mut s, stalker), "one short of the flash cost");
    s.set_player_mana_pool(0, "4G");
    assert!(castable(&mut s, stalker));
    cast_card(&mut s, stalker);
    spend_colorless(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    assert_eq!(
        s.game().state[top_spell(&s).object].name,
        "Oakshade Stalker"
    );
    settle(&mut s);
    assert_eq!(
        name(&s, permanent_of(&s, stalker).unwrap()),
        "Moonlit Ambusher"
    );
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
// Release notes: vow/transforming-dfc #7 (CR 712.10)
#[test]
fn infestation_expert_enters_transformed_at_night_and_makes_two_insects() {
    for (night, insects) in [(false, 1), (true, 2)] {
        let mut s = five_color_setup(&["Infestation Expert"]);
        s.game_mut().scenario_set_day_night(if night {
            DayNight::Night
        } else {
            DayNight::Day
        });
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

/// Weaver of Blossoms taps for one mana of any color by day; at night it
/// enters as Blossom-Clad Werewolf and taps for two mana of one color.
#[test]
fn weaver_of_blossoms_taps_for_two_mana_at_night() {
    for (night, face, mana) in [
        (false, "Weaver of Blossoms", 1),
        (true, "Blossom-Clad Werewolf", 2),
    ] {
        let mut s = five_color_setup(&["Weaver of Blossoms"]);
        s.allow_priority_floats();
        if night {
            s.game_mut().scenario_set_day_night(DayNight::Night);
        }
        cast(&mut s, "Weaver of Blossoms");
        settle(&mut s);
        let weaver = only(&s, 0, face);
        clear_summoning_sickness(&mut s, weaver);
        s.set_player_mana_pool(0, "0");
        activate(&mut s, weaver, 0);
        choose_mode(&mut s, 1);
        assert!(inspect::tapped(&s, weaver));
        assert_eq!(s.game().state.players[0].mana_pool.total(), mana);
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
        if !night {
            assert_eq!(permanent(&s, giant).damage, 2);
        }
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

#[test]
fn halana_and_alena_at_negative_power_leave_existing_counters_and_grant_haste() {
    let mut s = five_color_setup(&["Halana and Alena, Partners", "Gray Ogre"]);
    let partners = s.force_permanent_on_battlefield(0, "Halana and Alena, Partners");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    let mut unchanged = s.clone();
    settle(&mut unchanged);
    assert_eq!(counters(&unchanged, ogre), 3);

    until_end_of_turn(&mut s, partners, Modification::pump(-3, 0));
    assert_eq!(s.game().characteristics(partners).pt(), (-1, 3));
    settle(&mut s);
    assert_eq!(counters(&s, ogre), 1);
    assert_eq!(counters_of(&s, ogre, CounterKind::MinusOneMinusOne), 0);
    assert!(keywords(&s, ogre).has(Keyword::Haste));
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

    let mut s = five_color_setup(&["Howlpack Piper", "Gray Ogre"]);
    let ogre = pin_top(&mut s, &["Gray Ogre"])[0];
    s.game_mut().scenario_set_day_night(DayNight::Night);
    cast(&mut s, "Howlpack Piper");
    spend_colorless(&mut s);
    s.pass_priority();
    s.pass_priority();
    only(&s, 0, "Wildsong Howler");
    assert_eq!(stack(&s), 1, "entering as Wildsong Howler triggers");
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, ogre);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Hand));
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

#[test]
fn ill_tempered_loner_on_either_face_deals_damage_with_its_last_keywords() {
    for night in [false, true] {
        let mut s = five_color_setup(&["Ill-Tempered Loner", "Lightning Bolt", "Hill Giant"]);
        let loner = s.force_permanent_on_battlefield(0, "Ill-Tempered Loner");
        if night {
            s.game_mut().scenario_set_day_night(DayNight::Night);
            assert_eq!(name(&s, loner), "Howlpack Avenger");
            until_end_of_turn(&mut s, loner, Modification::pump(0, -1));
        }
        until_end_of_turn(
            &mut s,
            loner,
            Modification::AddKeywords(Keywords::of(&[Keyword::Deathtouch, Keyword::Lifelink])),
        );
        let source = card_of(&s, loner);
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        let target = card_of(&s, giant);
        until_end_of_turn(&mut s, giant, Modification::pump(0, 2));
        bolt(&mut s, loner);
        assert_eq!(zone_of(&s, source), Some(ZoneType::Graveyard));
        assert!(s.choose_target(Target::Permanent(giant)));
        s.assert_life(0, 20);
        settle(&mut s);
        assert_eq!(zone_of(&s, target), Some(ZoneType::Graveyard));
        s.assert_life(0, 23);
    }
}

/// Prevented damage is not dealt (CR 615.1), so Ill-Tempered Loner whose
/// combat damage is prevented does not trigger.
#[test]
fn ill_tempered_loner_does_not_trigger_on_prevented_damage() {
    let mut s = five_color_setup(&["Ill-Tempered Loner", "Gray Ogre"]);
    let loner = s.force_permanent_on_battlefield(0, "Ill-Tempered Loner");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, loner);
    until_end_of_turn(
        &mut s,
        loner,
        Modification::replacement(ReplacementEffect::ModifyDamage {
            source: DamageSource::any(),
            recipient: DamageRecipient::This,
            kind: DamageKind::Combat,
            transform: DamageTransform::PreventAll,
        }),
    );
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
    assert_eq!(cant_block_sources(&s, giant), [None]);

    activate(&mut s, ballista, 0);
    assert_eq!(settle_counting_opponent_targets(&mut s), 1);
    s.assert_life(1, 18);
}

#[test]
fn ballista_faces_keep_their_own_blocking_effects() {
    let mut s = five_color_setup(&["Ballista Watcher", "Hill Giant", "Gray Ogre"]);
    s.game_mut().scenario_set_day_night(DayNight::Day);
    let ballista = s.force_permanent_on_battlefield(0, "Ballista Watcher");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    clear_summoning_sickness(&mut s, ballista);
    activate(&mut s, ballista, 0);
    assert!(s.choose_target(Target::Permanent(giant)));
    spend_colorless(&mut s);

    s.game_mut().scenario_set_day_night(DayNight::Night);
    assert_eq!(name(&s, ballista), "Ballista Wielder");
    settle(&mut s);
    assert_eq!(permanent(&s, giant).damage, 1);
    assert!(cant_block_sources(&s, giant).is_empty());

    activate(&mut s, ballista, 0);
    assert!(s.choose_target(Target::Permanent(giant)));
    spend_colorless(&mut s);
    settle(&mut s);
    s.game_mut().scenario_set_day_night(DayNight::Day);
    assert_eq!(name(&s, ballista), "Ballista Watcher");
    assert_eq!(permanent(&s, giant).damage, 2);
    attack(&mut s, &[ogre]);
    assert!(!can_be_blocked(&mut s, ogre));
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

#[test]
fn volatile_arsonist_chooses_each_optional_target_independently() {
    for all_targets in [true, false] {
        let mut s = response_priority_setup(&[
            "Volatile Arsonist",
            "Runeclaw Bear",
            "Ajani, Caller of the Pride",
        ]);
        let arsonist = s.force_permanent_on_battlefield(0, "Volatile Arsonist");
        let bear = s.force_permanent_on_battlefield(1, "Runeclaw Bear");
        let walker = game::put_onto_battlefield(&mut s, 1, "Ajani, Caller of the Pride");
        let loyalty = counters_of(&s, walker, CounterKind::Loyalty);
        assert!(loyalty > 0);
        clear_summoning_sickness(&mut s, arsonist);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        choose(&mut s, |action| {
            matches!(
                action,
                Action::DeclareAttacker { permanent, attack: Some(AttackTarget::Player(PlayerId(1))), .. }
                    if *permanent == arsonist
            )
        });
        for target in [
            Target::Permanent(bear),
            Target::Player(PlayerId(1)),
            Target::Permanent(walker),
        ] {
            if all_targets || matches!(target, Target::Player(_)) {
                assert!(s.choose_target(target));
            } else {
                choose(&mut s, |action| matches!(action, Action::Decline { .. }));
            }
        }
        settle(&mut s);
        s.assert_life(1, 19);
        assert_eq!(permanent(&s, bear).damage, i32::from(all_targets));
        assert_eq!(
            counters_of(&s, walker, CounterKind::Loyalty),
            loyalty - i32::from(all_targets)
        );
    }
}

/// Kessig Wolfrider's ability needs three cards in its controller's
/// graveyard. Once the mana is paid, the three are chosen one at a time,
/// interchangeable copies folded into one offer, then exiled together; it
/// makes a 3/2 red Wolf.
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
            condition: TriggerCondition::LeavesGraveyard {
                whose: Actor::You,
                predicate: CardPredicate::default(),
                per: managym::state::ability::Per::Batch,
            },
            program: vec![Effect::gain_life(1)].into(),
        },
    );
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_activate(&s, wolfrider));
    activate(&mut s, wolfrider, 0);
    spend_colorless(&mut s);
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

/// Mana abilities come before the graveyard exile (CR 601.2g-h): a Clone
/// copying a Sculpture Treasure is a card, so sacrificing it for the {R}
/// puts the third card into the graveyard. Priority offers the ability on
/// two lands, the Clone and two graveyard cards, and the Clone pays twice.
#[test]
fn kessig_wolfrider_exiles_the_clone_it_sacrificed_for_mana() {
    let mut s = five_color_setup(&["Kessig Wolfrider", "Clone", "Gray Ogre"]);
    let wolfrider = s.force_permanent_on_battlefield(0, "Kessig Wolfrider");
    clear_summoning_sickness(&mut s, wolfrider);
    let sculpture = s
        .game_mut()
        .create_token("token.sculpture_treasure", PlayerId(1))
        .unwrap();
    let clone = cast(&mut s, "Clone");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(sculpture)));
    settle(&mut s);
    let clone = permanent_of(&s, clone).unwrap();
    clear_summoning_sickness(&mut s, clone);
    s.set_player_mana_pool(0, "");
    force_lands(&mut s, 0, "Swamp", 2);
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        can_activate(&s, wolfrider),
        "the Clone's mana ability supplies the third card"
    );

    let mut two_treasures = s.clone();
    let token = two_treasures
        .game_mut()
        .create_token("token.sculpture_treasure", PlayerId(0))
        .unwrap();
    clear_summoning_sickness(&mut two_treasures, token);
    let mut redirected = two_treasures.clone();
    until_end_of_turn(
        &mut redirected,
        clone,
        Modification::replacement(ReplacementEffect::exile_this_instead_of_dying()),
    );
    redirected.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        !can_activate(&redirected, wolfrider),
        "both Treasures can make red, but neither supplies a graveyard card"
    );

    // Either Treasure can supply the red. The first one can still make any color.
    activate(&mut two_treasures, wolfrider, 0);
    activate(&mut two_treasures, token, 0);
    let modes: Vec<_> = two_treasures
        .action_space()
        .actions
        .iter()
        .map(|action| {
            let Action::ChooseMode { mode, .. } = action else {
                panic!("expected a mana color")
            };
            *mode
        })
        .collect();
    assert_eq!(modes, [0, 1, 2, 3, 4]);

    s.assert_exact_restore(|s| {
        activate(s, wolfrider, 0);
        let clone_card = s.game().state.card_of(card_of(s, clone)).unwrap();
        activate(s, clone, 0);
        while s.action_space().kind == ActionSpaceKind::Modal {
            choose_mode(s, 3);
        }
        while s.action_space().kind != ActionSpaceKind::LookAndSelect {
            let pay = s
                .action_space()
                .actions
                .iter()
                .position(|action| matches!(action, Action::PayCost { .. }))
                .unwrap_or_else(|| panic!("pay the rest: {:?}", s.action_space()));
            s.step_action(pay);
        }
        let clone_object = s.game().state.object_of(clone_card);
        assert_eq!(
            s.game().state.zones.zone_of(clone_object),
            Some(ZoneType::Graveyard)
        );
        assert!(offered_cards_with_aliases(s).contains(&clone_object));
        let mut chosen = Vec::new();
        while s.action_space().kind == ActionSpaceKind::LookAndSelect {
            s.assert_zone_size(0, ZoneType::Graveyard, 3);
            let card = offered_cards(s)[0];
            chosen.push(card);
            select_card(s, card);
        }
        let receipt = &inspect::top_activation(s).paid;
        assert_eq!(receipt.mana().len(), 3);
        assert_eq!(receipt.paid_as(How::Exiled).collect::<Vec<_>>(), chosen);
        s.assert_zone_size(0, ZoneType::Graveyard, 0);
        s.assert_zone_size(0, ZoneType::Exile, 3);
        settle(s);
        only(s, 0, "Wolf Token");
    });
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

fn exiled_land_offer(s: &mut Scenario, land: ObjectId) -> Option<usize> {
    s.game_mut().scenario_refresh_priority().unwrap();
    let land = now(s, land);
    s.action_space()
        .actions
        .iter()
        .position(|action| matches!(action, Action::PlayLand { object, .. } if *object == land))
}

fn play_exiled_land(s: &mut Scenario, land: ObjectId) {
    let index = exiled_land_offer(s, land).expect("the exiled land is playable");
    s.step_action(index);
}

/// Check each restriction in CR 305.2 separately, while the grant is live.
fn assert_exiled_land_uses_normal_timing(s: &mut Scenario, land: ObjectId) {
    assert!(exiled_land_offer(s, land).is_some());

    s.set_player_mana_pool(0, "R");
    cast(s, "Lightning Bolt");
    target_opponent(s);
    assert_eq!(stack_len(s), 1);
    assert!(
        exiled_land_offer(s, land).is_none(),
        "the stack isn't empty"
    );
    settle(s);
    assert!(exiled_land_offer(s, land).is_some());

    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(exiled_land_offer(s, land).is_none(), "not a main phase");
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert!(exiled_land_offer(s, land).is_some());

    play::play_land(s, "Island");
    assert!(
        exiled_land_offer(s, land).is_none(),
        "already played a land"
    );
    assert_eq!(zone_of(s, land), Some(ZoneType::Exile));
}

#[test]
fn voltaic_visionary_exiled_land_uses_normal_timing() {
    let mut s = five_color_setup(&["Voltaic Visionary", "Lightning Bolt"]);
    let visionary = s.force_permanent_on_battlefield(0, "Voltaic Visionary");
    clear_summoning_sickness(&mut s, visionary);
    let land = visionary_exiles(&mut s, visionary, "Mountain");
    assert_exiled_land_uses_normal_timing(&mut s, land);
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
    assert_eq!(cant_block_sources(&s, visionary), [None]);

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

#[test]
fn voltaic_visionary_transforms_when_its_exiled_modal_creature_is_cast() {
    let mut s = response_priority_setup(&["Voltaic Visionary", "Glasspool Mimic", "Runeclaw Bear"]);
    let visionary = s.force_permanent_on_battlefield(0, "Voltaic Visionary");
    let bear = s.force_permanent_on_battlefield(0, "Runeclaw Bear");
    clear_summoning_sickness(&mut s, visionary);
    let mimic = visionary_exiles(&mut s, visionary, "Glasspool Mimic");
    assert!(inspect::has_action(&s, |action| matches!(
        action,
        Action::PlayLand { object, .. } if *object == mimic
    )));
    cast_card(&mut s, mimic);
    assert_eq!(top_spell(&s).profile, SpellProfile::Front);
    assert_eq!(top_spell(&s).cast_from, Some(ZoneType::Exile));
    resolve_top(&mut s);
    assert_eq!(name(&s, visionary), "Volt-Charged Berserker");
    assert_eq!(stack_len(&s), 1, "Glasspool Mimic is still on the stack");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(bear)));
    settle(&mut s);
    let mimic = permanent_of(&s, mimic).expect("the modal creature resolves");
    assert_eq!(name(&s, mimic), "Runeclaw Bear");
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

#[test]
fn voltaic_visionary_remains_blocking_after_it_transforms() {
    let mut s = five_color_setup(&["Voltaic Visionary", "Gray Ogre"]);
    let visionary = s.force_permanent_on_battlefield(1, "Voltaic Visionary");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    choose(&mut s, |action| {
        matches!(action, Action::DeclareBlocker { blocker, attacker: Some(attacker), .. }
            if *blocker == visionary && *attacker == ogre)
    });
    assert_eq!(s.current_step(), StepKind::DeclareBlockers);
    s.game_mut()
        .transform_permanent(visionary, TransformCause::Instruction);
    assert_eq!(name(&s, visionary), "Volt-Charged Berserker");
    assert_eq!(cant_block_sources(&s, visionary), [None]);

    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 20);
    assert_eq!(
        zone_of(&s, card_of(&s, visionary)),
        Some(ZoneType::Battlefield)
    );
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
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
    while s.action_space().kind != ActionSpaceKind::Modal {
        let pass = s
            .action_space()
            .actions
            .iter()
            .position(|action| matches!(action, Action::PassPriority { .. }));
        s.step_action(pass.unwrap_or(0));
    }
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
            u16::from(discard)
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
    let mut s = five_color_setup(&["Hungry Ridgewolf", "Fearful Villager"]);
    let ridgewolf = s.force_permanent_on_battlefield(0, "Hungry Ridgewolf");
    assert_eq!(s.game().characteristics(ridgewolf).pt(), (2, 2));
    assert!(!keywords(&s, ridgewolf).has(Keyword::Trample));
    let second = s.force_permanent_on_battlefield(0, "Hungry Ridgewolf");
    for id in [ridgewolf, second] {
        assert_eq!(s.game().characteristics(id).pt(), (3, 2));
        assert!(keywords(&s, id).has(Keyword::Trample));
    }
    let werewolf = s.force_permanent_on_battlefield(0, "Fearful Villager");
    assert!(has_subtype(&s, werewolf, "Werewolf"));
    assert_eq!(s.game().characteristics(ridgewolf).pt(), (3, 2));

    for wolves in [0, 1, 2] {
        let mut s = five_color_setup(&["Packsong Pup", "Hungry Ridgewolf", "Pyroclasm"]);
        let pup = s.force_permanent_on_battlefield(0, "Packsong Pup");
        for _ in 0..wolves {
            s.force_permanent_on_battlefield(0, "Hungry Ridgewolf");
        }
        let grown = i32::from(wolves > 0);
        s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        settle(&mut s);
        assert_eq!(counters(&s, pup), grown);
        s.advance_to_active_step(0, StepKind::PostcombatMain);
        s.set_player_mana_pool(0, "RR");
        cast(&mut s, "Pyroclasm");
        settle(&mut s);
        assert!(s.game().state.permanents[pup].is_none());
        s.assert_life(0, 21 + grown);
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
    let mut s = five_color_setup(&[
        "Runebound Wolf",
        "Taurean Mauler",
        "Fearful Villager",
        "Lightning Bolt",
    ]);
    let runebound = s.force_permanent_on_battlefield(0, "Runebound Wolf");
    let mauler = s.force_permanent_on_battlefield(0, "Taurean Mauler");
    s.force_permanent_on_battlefield(0, "Fearful Villager");
    let view = s.game().characteristics(mauler);
    assert!(view.has_subtype("Wolf") && view.has_subtype("Werewolf"));
    clear_summoning_sickness(&mut s, runebound);
    activate(&mut s, runebound, 0);
    target_opponent(&mut s);
    spend_colorless(&mut s);

    let mut unchanged = s.clone();
    settle(&mut unchanged);
    unchanged.assert_life(1, 17);

    bolt(&mut s, mauler);
    assert!(s.game().state.permanents[mauler].is_none());
    assert_eq!(stack_len(&s), 1, "the Wolf's activation is still waiting");
    settle(&mut s);
    s.assert_life(1, 18);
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

#[test]
fn ascendant_packleader_does_not_count_a_permanent_entering_with_it() {
    for already_there in [false, true] {
        let mut s = five_color_setup(&[
            "Ascendant Packleader",
            "Hill Giant",
            "Rise of the Dark Realms",
        ]);
        let packleader = plant_in_graveyard(&mut s, 0, "Ascendant Packleader");
        let giant = if already_there {
            let id = s.force_permanent_on_battlefield(0, "Hill Giant");
            card_of(&s, id)
        } else {
            plant_in_graveyard(&mut s, 0, "Hill Giant")
        };
        cast_paid(&mut s, "Rise of the Dark Realms");
        settle(&mut s);
        assert_eq!(zone_of(&s, giant), Some(ZoneType::Battlefield));
        assert_eq!(
            counters(&s, permanent_of(&s, packleader).unwrap()),
            i32::from(already_there)
        );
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
        let mut s = five_color_setup(&[
            "Panicked Bystander",
            "Gray Ogre",
            "Pyroclasm",
            "Lightning Bolt",
        ]);
        let bystander = s.force_permanent_on_battlefield(0, "Panicked Bystander");
        until_end_of_turn(&mut s, bystander, Modification::pump(0, 5));
        for _ in 0..deaths {
            s.force_permanent_on_battlefield(0, "Gray Ogre");
        }
        cast(&mut s, "Pyroclasm");
        spend_colorless(&mut s);
        settle(&mut s);
        s.assert_life(0, 20 + deaths as i32);
        bolt_self(&mut s);
        s.assert_life(0, 17 + deaths as i32);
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
// Release notes: vow/daybound-nightbound #1 (CR 502.2)
// Release notes: vow/daybound-nightbound #2 (CR 732.2a)
// Release notes: vow/daybound-nightbound #3 (CR 732.2b)
// Release notes: vow/daybound-nightbound #10 (CR 732.1)
#[test]
fn day_and_night_alternate_with_the_active_players_casts() {
    let mut s = five_color_setup(&[
        "Fearful Villager",
        "Weary Prisoner",
        "Hookhand Mariner",
        "Gray Ogre",
    ]);
    let land = s.force_permanent_on_battlefield(0, "Mountain");
    s.game_mut().state.permanents[land].as_mut().unwrap().tap();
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
    s.game_mut().drain_events();
    s.advance_to_active_step(0, StepKind::Upkeep);
    assert_eq!(day_night(&s), Some(DayNight::Night));
    let events = s.game_mut().drain_events();
    let night = events
        .iter()
        .position(|event| {
            matches!(
                event,
                GameEvent::DayNightChanged {
                    to: DayNight::Night,
                    ..
                }
            )
        })
        .unwrap();
    let untap = events
        .iter()
        .position(|event| matches!(event, GameEvent::PermanentUntapped { permanent } if *permanent == land))
        .unwrap();
    assert!(night < untap);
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
// Release notes: vow/daybound-nightbound #9 (CR 702.145b)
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
// Release notes: vow/daybound-nightbound #7 (CR 702.145b)
// Release notes: vow/transforming-dfc #2 (CR 712.6b)
#[test]
fn entering_transformed_at_night_is_not_a_transform() {
    let mut s = five_color_setup(&["Fearful Villager"]);
    s.game_mut().scenario_set_day_night(DayNight::Night);
    cast_paid(&mut s, "Fearful Villager");
    let spell = top_spell(&s);
    assert_eq!(s.game().state[spell.object].name, "Fearful Villager");
    assert!(!s.game().state[spell.object].is_transformed());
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
    s.game_mut().state[ogre_card].replacement_effects.push(
        managym::state::card::ReplacementEffect::EntersTapped {
            on: managym::state::card::EntryScope::opponents_control(CardPredicate::subtype(
                "Human",
            )),
        },
    );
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
    s.game_mut().phase_out([piper]);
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

// Release notes: vow/daybound-nightbound #12 (CR 702.145g)
#[test]
fn daybound_takes_precedence_when_both_faces_phase_in_to_neither() {
    let mut s = five_color_setup(&["Fearful Villager", "Gray Ogre"]);
    let daybound = s.force_permanent_on_battlefield(1, "Fearful Villager");
    s.game_mut().phase_out([daybound]);
    let nightbound = s.force_permanent_on_battlefield(1, "Fearful Villager");
    s.game_mut().scenario_set_day_night(DayNight::Night);
    assert_eq!(name(&s, daybound), "Fearful Villager");
    assert_eq!(name(&s, nightbound), "Fearsome Werewolf");
    s.game_mut().phase_out([nightbound]);
    // Seed the unusual pre-untap state with neither face on the live board.
    s.game_mut().state.turn.day_night = None;
    // Keep the subsequent untap-step spell-count check from changing it back.
    cast_paid(&mut s, "Gray Ogre");
    settle(&mut s);
    assert_eq!(day_night(&s), None);
    s.game_mut().drain_events();
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(day_night(&s), Some(DayNight::Day));
    assert_eq!(name(&s, daybound), "Fearful Villager");
    assert_eq!(name(&s, nightbound), "Fearful Villager");
    let designations: Vec<_> = s
        .game_mut()
        .drain_events()
        .into_iter()
        .filter_map(|event| match event {
            GameEvent::DayNightChanged { from, to } => Some((from, to)),
            _ => None,
        })
        .collect();
    assert_eq!(designations, [(None, DayNight::Day)]);
}

/// A token copy of a daybound permanent is no double-faced card, so at
/// night it enters front face up and then transforms (CR 702.145).
// Release notes: vow/transforming-dfc #8 (CR 701.27a)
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

fn transforms(s: &Scenario, id: PermanentId) -> u32 {
    s.game().state.permanents[id].as_ref().unwrap().transforms as u32
}

/// A board-wide static over creatures, as if printed on a Forest that
/// player 1 controls.
fn creature_static(s: &mut Scenario, modification: Modification<EffectValue>) {
    let forest = s.force_permanent_on_battlefield(1, "Forest");
    let card = card_of(s, forest);
    s.game_mut().state[card]
        .statics
        .push(StaticAbility::continuous(
            StaticScope::all(CardPredicate::creature()),
            None,
            vec![modification],
        ));
}

/// Fearful Villager given Clone's copy replacement, resolving at night with
/// a Gray Ogre to copy: suspended at the copy choice.
fn villager_copying_at_night() -> (Scenario, PermanentId) {
    let mut s = five_color_setup(&["Fearful Villager", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut().scenario_set_day_night(DayNight::Night);
    let villager = cast(&mut s, "Fearful Villager");
    s.game_mut().state[villager]
        .replacement_effects
        .push(ReplacementEffect::EntersAsCopy {
            tapped: false,
            on: EntryCopyScope::This(managym_state::ability::ObjectClause::creature()),
            exceptions: vec![],
            additional_counters: None,
            copied_counters: false,
            then: Vec::new(),
        });
    while s.action_space().kind == ActionSpaceKind::Modal {
        s.step_action(0); // spend the pool's mana for the generic part
    }
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    (s, ogre)
}

fn decline(s: &mut Scenario) {
    let i = s
        .action_space()
        .actions
        .iter()
        .position(|a| matches!(a, Action::Decline { .. }))
        .expect("decline the copy");
    s.step_action(i);
}

/// The copy replacement applies before the entering face is chosen
/// (CR 616.1c-d): the front face's copy ability is offered at night, and a
/// copy of a creature without daybound enters as that creature.
#[test]
fn a_daybound_copy_entrant_chooses_ogre_at_night_and_enters_front_face_up() {
    let (mut s, ogre) = villager_copying_at_night();
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let copy = only(&s, 0, "Gray Ogre");
    assert_eq!(transforms(&s, copy), 0);
    assert!(s
        .battlefield_permanents_named(0, "Fearsome Werewolf")
        .is_empty());
}

/// Declining the copy leaves a daybound card, which then enters
/// transformed at night without having transformed (CR 616.1d, 712.11a).
#[test]
fn a_daybound_copy_entrant_declining_enters_fearsome_werewolf_untransformed() {
    let (mut s, _) = villager_copying_at_night();
    decline(&mut s);
    settle(&mut s);
    let werewolf = only(&s, 0, "Fearsome Werewolf");
    assert_eq!(transforms(&s, werewolf), 0);
}

/// A native restore at the copy choice plays out both answers alike.
#[test]
fn a_daybound_copy_entrant_restores_at_the_copy_choice() {
    let (s, ogre) = villager_copying_at_night();
    let snapshot = s.snapshot();
    let outcome = |s: &Scenario| {
        let names = |player| -> Vec<String> {
            s.game()
                .state
                .permanents
                .iter()
                .enumerate()
                .filter(|(_, p)| p.as_ref().is_some_and(|p| p.controller.0 == player))
                .map(|(id, _)| s.game().characteristics(PermanentId(id)).name.clone())
                .collect()
        };
        (names(0), names(1), s.game().state.turn.day_night)
    };
    for choose_ogre in [true, false] {
        let mut live = s.clone();
        let mut restored = s.clone();
        restored.restore(&snapshot);
        assert_eq!(live.action_space(), restored.action_space());
        for game in [&mut live, &mut restored] {
            if choose_ogre {
                assert!(game.choose_target(Target::Permanent(ogre)));
            } else {
                decline(game);
            }
            settle(game);
        }
        assert_eq!(outcome(&live), outcome(&restored));
    }
}

/// Whether a card enters with daybound is read with the abilities it would
/// have on the battlefield (CR 614.12): under a static removing creatures'
/// abilities, Fearful Villager enters front face up at night.
#[test]
fn an_ability_removal_static_makes_fearful_villager_enter_front_face_up_at_night() {
    let mut s = five_color_setup(&["Fearful Villager", "Forest"]);
    creature_static(&mut s, Modification::LoseAllAbilities);
    s.game_mut().scenario_set_day_night(DayNight::Night);
    cast(&mut s, "Fearful Villager");
    settle(&mut s);
    let villager = only(&s, 0, "Fearful Villager");
    assert_eq!(transforms(&s, villager), 0);
}

/// Ability changes apply in timestamp order (CR 613.7): daybound granted
/// after the loss of all abilities survives it, so the Villager still
/// enters transformed at night.
#[test]
fn daybound_granted_after_an_ability_loss_still_enters_transformed() {
    let mut s = five_color_setup(&["Fearful Villager", "Forest"]);
    creature_static(&mut s, Modification::LoseAllAbilities);
    creature_static(
        &mut s,
        Modification::AddKeywords(Keywords::of(&[Keyword::Daybound])),
    );
    s.game_mut().scenario_set_day_night(DayNight::Night);
    cast(&mut s, "Fearful Villager");
    settle(&mut s);
    let werewolf = only(&s, 0, "Fearsome Werewolf");
    assert_eq!(transforms(&s, werewolf), 0);
}

/// CR 616.1d is asked again after each applied replacement, reading the
/// entrant with the counters it will enter with (CR 614.12): under a loss
/// of all abilities, daybound granted to creatures with a +1/+1 counter
/// reaches Fearful Villager only once another permanent's replacement gives
/// it one, and then it enters transformed at night.
#[test]
fn an_entry_counter_that_grants_daybound_enters_transformed_at_night() {
    let mut s = five_color_setup(&["Fearful Villager", "Forest"]);
    creature_static(&mut s, Modification::LoseAllAbilities);
    let granted = s.force_permanent_on_battlefield(1, "Forest");
    let granted = card_of(&s, granted);
    s.game_mut().state[granted]
        .statics
        .push(StaticAbility::continuous(
            StaticScope::all(CardPredicate {
                with_counter: Some(CounterKind::PlusOnePlusOne),
                ..CardPredicate::creature()
            }),
            None,
            vec![Modification::AddKeywords(Keywords::of(&[
                Keyword::Daybound,
            ]))],
        ));
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    let forest = card_of(&s, forest);
    s.game_mut().state[forest]
        .replacement_effects
        .push(ReplacementEffect::EntersWithCounters {
            tapped_if: None,
            on: EntryScope::other_you_control(CardPredicate::creature()),
            kind: CounterKind::PlusOnePlusOne,
            count: 1.into(),
            condition: None,
        });
    s.game_mut().scenario_set_day_night(DayNight::Night);
    cast(&mut s, "Fearful Villager");
    settle(&mut s);
    let werewolf = only(&s, 0, "Fearsome Werewolf");
    assert_eq!(transforms(&s, werewolf), 0);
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
            program: vec![Effect::CopyTriggeringObject].into(),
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
            program: effects.into(),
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
                requirement: Box::new(TargetRequirement::one(TargetSpec::creature_you_control())),
                effects: vec![],
            },
            Effect::TargetClause {
                requirement: Box::new(TargetRequirement::one(
                    TargetSpec::creature_opponent_controls(),
                )),
                effects: vec![],
            },
            Effect::deal_damage(
                1,
                ObjectSelector::each_you_control(CardPredicate::creature()),
            ),
            Effect::DealDamage {
                amount: ObjectSelector::Affected.property(
                    managym::state::ability::ObjectProperty::Power,
                    managym::state::ability::Aggregate::Sum,
                ),
                what: ObjectSelector::ClauseTarget(1),
                by: Some(ObjectSelector::ClauseTarget(0)),
                excess_to_controller: false,
            },
            Effect::until_end_of_turn(
                ObjectSelector::DamagedThisWay,
                Modification::Restriction(Restriction::CantBlock),
            ),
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
    assert!(cant_block_sources(&s, ogre).is_empty());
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
// Release notes: vow/daybound-nightbound #6 (CR 702.145c)
// Release notes: vow/daybound-nightbound #11 (CR 732.1)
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
    assert_eq!(cant_block_sources(&s, ogre), [None]);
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
// Release notes: vow/exploit #1 (CR 702.110b)
// Release notes: vow/exploit #2 (CR 608.2d)
// Release notes: vow/exploit #5 (CR 702.110a)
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
    let spare = s.force_permanent_on_battlefield(0, "Stitched Assistant");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let giant_card = s.game().permanent_object(giant).unwrap();

    cast_paid(&mut s, "Diver Skaab");
    resolve_top(&mut s);
    assert_eq!(stack_len(&s), 1, "exploit is on the stack, no choice yet");
    assert!(s.game().state.permanents[ogre].is_some());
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
    assert!(
        s.game().state.permanents[spare].is_some(),
        "only one sacrifice"
    );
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
// Release notes: vow/exploit #4 (CR 603.2)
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
// Release notes: vow/exploit #3 (CR 702.110a)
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

#[test]
fn overcharged_amalgam_can_target_stacked_activations_but_not_mana_or_entry_replacements() {
    let mut s = five_color_setup(&[
        "Overcharged Amalgam",
        "Shivan Dragon",
        "Heartbeat of Spring",
        "Mossborn Hydra",
    ]);
    let dragon = s.force_permanent_on_battlefield(0, "Shivan Dragon");
    s.force_permanent_on_battlefield(0, "Heartbeat of Spring");
    let island = s.force_permanent_on_battlefield(0, "Island");
    let hydra = cast_paid(&mut s, "Mossborn Hydra");
    settle(&mut s);
    assert_eq!(counters(&s, permanent_of(&s, hydra).unwrap()), 1);
    assert_eq!(
        stack_len(&s),
        0,
        "the entry replacement did not use the stack"
    );
    s.set_player_mana_pool(0, "2R");
    activate(&mut s, dragon, 0);
    let [StackObject::ActivatedAbility(pump)] = s.game().state.stack_objects.as_slice() else {
        panic!("the Dragon's pump uses the stack");
    };
    let target = Target::StackAbility(pump.id);

    s.allow_priority_floats();
    let blue = |s: &Scenario| {
        s.game().state.players[0].mana_pool.unrestricted_colors()[Color::Blue as usize]
    };
    let before = blue(&s);
    play::tap_for_mana(&mut s, island);
    assert_eq!(
        blue(&s),
        before + 2,
        "both mana abilities resolved immediately"
    );
    assert_eq!(stack_len(&s), 1);

    let amalgam = cast_paid(&mut s, "Overcharged Amalgam");
    resolve_top(&mut s);
    let amalgam = permanent_of(&s, amalgam).unwrap();
    exploit(&mut s, amalgam);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert_eq!(offered_targets(&s), [target]);
    assert!(s.choose_target(target));
    settle(&mut s);
    assert_eq!(stack_len(&s), 0);
    assert_eq!(
        s.game().characteristics(dragon).power,
        5,
        "the pump was countered"
    );
}

#[test]
fn overcharged_amalgam_countered_next_end_step_trigger_does_not_retry() {
    let mut s = five_color_setup(&["Overcharged Amalgam", "Fleeting Spirit", "Gray Ogre"]);
    let spirit = s.force_permanent_on_battlefield(0, "Fleeting Spirit");
    let card = card_of(&s, spirit);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    activate(&mut s, spirit, 1);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    s.advance_to_active_step(0, StepKind::End);
    let [StackObject::TriggeredAbility(_)] = s.game().state.stack_objects.as_slice() else {
        panic!("the Spirit's delayed return is on the stack");
    };
    let target = Target::StackAbility(s.game().state.stack_objects[0].id());
    s.set_player_mana_pool(0, "2UU");
    cast_paid(&mut s, "Overcharged Amalgam");
    resolve_top(&mut s);
    exploit(&mut s, ogre);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(target));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));

    s.advance_to_active_step(1, StepKind::End);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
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

/// Graf Reaver exploits a creature and destroys an opposing planeswalker.
#[test]
fn graf_reaver_exploits_to_destroy_a_planeswalker() {
    let mut s = five_color_setup(&["Graf Reaver", "Gray Ogre", "Ajani Resolute"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let walker = s.force_permanent_on_battlefield(1, "Ajani Resolute");
    cast_paid(&mut s, "Graf Reaver");
    exploit(&mut s, ogre);
    // The only planeswalker is the forced target.
    settle(&mut s);
    assert!(s.game().state.permanents[walker].is_none());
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
// Release notes: vow/training #2 (CR 702.149a)
#[test]
fn training_compares_power_at_declaration_and_trains_when_the_counter_lands() {
    // Equal power: no training trigger.
    let mut s = five_color_setup(&["Savior of Ollenbock", "Hopeful Initiate"]);
    let savior = s.force_permanent_on_battlefield(0, "Savior of Ollenbock");
    let initiate = s.force_permanent_on_battlefield(0, "Hopeful Initiate");
    attack(&mut s, &[savior, initiate]);
    assert_eq!(stack_len(&s), 0, "1/2 beside 1/2 does not train");
    plus_one(&mut s, initiate, 1);
    settle(&mut s);
    assert_eq!(
        counters(&s, savior),
        0,
        "a boost after declaration does not train"
    );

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
    let mut reduced = s.clone();
    until_end_of_turn(
        &mut reduced,
        ogre,
        Modification::ModifyPt {
            power: -1,
            toughness: 0,
        },
    );
    resolve_top(&mut reduced);
    assert_eq!(
        counters(&reduced, savior),
        1,
        "reducing power does not undo training"
    );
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

/// Apprentice Sharpshooter trains attacking beside a greater-power creature.
#[test]
fn apprentice_sharpshooter_trains_beside_a_bigger_attacker() {
    let mut s = five_color_setup(&["Apprentice Sharpshooter", "Hill Giant"]);
    let sharpshooter = s.force_permanent_on_battlefield(0, "Apprentice Sharpshooter");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    attack(&mut s, &[sharpshooter, giant]);
    assert_eq!(stack_len(&s), 1);
    resolve_top(&mut s);
    assert_eq!(counters(&s, sharpshooter), 1);
}

// Release notes: vow/training #1 (CR 702.149a)
#[test]
fn training_uses_layered_power_and_only_declared_attackers() {
    let mut s = five_color_setup(&[
        "Hopeful Initiate",
        "Parish-Blade Trainee",
        "Savior of Ollenbock",
    ]);
    let initiate = s.force_permanent_on_battlefield(0, "Hopeful Initiate");
    let trainee = s.force_permanent_on_battlefield(0, "Parish-Blade Trainee");
    let savior = s.force_permanent_on_battlefield(0, "Savior of Ollenbock");
    set_counters(&mut s, initiate, CounterKind::PlusOnePlusOne, 1);
    attack(&mut s, &[initiate, trainee]);
    assert_eq!(
        stack_len(&s),
        1,
        "only Trainee attacked with a stronger creature"
    );
    until_end_of_turn(
        &mut s,
        trainee,
        Modification::ModifyPt {
            power: 2,
            toughness: 0,
        },
    );
    settle(&mut s);
    assert_eq!(
        counters(&s, trainee),
        1,
        "a counter made the Initiate stronger"
    );
    assert_eq!(
        counters(&s, initiate),
        1,
        "a co-attacker getting stronger after declaration did not train the Initiate"
    );
    assert_eq!(counters(&s, savior), 0, "Savior stayed home");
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

#[test]
fn savior_exiles_its_coattacker_or_a_graveyard_card_and_returns_it_to_its_owner() {
    for (from, owner) in [
        (ZoneType::Battlefield, 0),
        (ZoneType::Graveyard, 0),
        (ZoneType::Graveyard, 1),
    ] {
        let mut s = response_priority_setup(&[
            "Savior of Ollenbock",
            "Glory Seeker",
            "Runeclaw Bear",
            "Hero's Downfall",
        ]);
        let savior = s.force_permanent_on_battlefield(0, "Savior of Ollenbock");
        let seeker = s.force_permanent_on_battlefield(0, "Glory Seeker");
        let (target, card) = if from == ZoneType::Battlefield {
            (Target::Permanent(seeker), card_of(&s, seeker))
        } else {
            let bear = plant_in_graveyard(&mut s, owner, "Runeclaw Bear");
            (Target::GraveyardCard(bear), bear)
        };
        attack(&mut s, &[savior, seeker]);
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(target));
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));

        s.advance_to_active_step(0, StepKind::PostcombatMain);
        s.set_player_mana_pool(0, "1BB");
        let removal = cast(&mut s, "Hero's Downfall");
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::Permanent(savior)));
        }
        settle(&mut s);
        assert!(s.game().state.permanents[savior].is_none());
        assert_eq!(zone_of(&s, removal), Some(ZoneType::Graveyard));
        let returned = permanent_of(&s, card).expect("Savior's exiled card returns");
        assert_eq!(permanent(&s, returned).controller, PlayerId(owner));
        if from == ZoneType::Graveyard {
            assert_eq!(only(&s, 0, "Glory Seeker"), seeker);
        }
    }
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

#[test]
fn parish_blade_trainees_minus_counters_can_kill_the_recipient() {
    let mut s = five_color_setup(&["Parish-Blade Trainee", "Llanowar Elves", "Lightning Bolt"]);
    let trainee = s.force_permanent_on_battlefield(0, "Parish-Blade Trainee");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let card = card_of(&s, elves);
    set_counters(&mut s, trainee, CounterKind::MinusOneMinusOne, 1);
    bolt(&mut s, trainee);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(elves)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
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

    let mut no_target = s.clone();
    let plains = [
        no_target.force_permanent_on_battlefield(0, "Plains"),
        no_target.force_permanent_on_battlefield(0, "Plains"),
    ];
    attack(&mut no_target, &[cavalry]);
    assert_eq!(no_target.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(stack_len(&no_target), 0, "no legal target, no payment");
    assert!(plains
        .iter()
        .all(|&land| !permanent(&no_target, land).tapped));

    attack(&mut s, &[cavalry, ogre]);
    s.set_player_mana_pool(0, "WW");
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert_eq!(offered_targets(&s), [Target::Permanent(ogre)]);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(stack_len(&s), 1);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 2);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    assert!(s.take_action_by_type(ActionType::PayCost));
    settle(&mut s);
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

fn cast_pummeler(s: &mut Scenario) -> PermanentId {
    let card = cast(s, "Magma Pummeler");
    choose_mode(s, 5);
    settle(s);
    let pummeler = permanent_of(s, card).expect("Magma Pummeler resolves");
    assert_eq!(counters(s, pummeler), 5);
    pummeler
}

#[test]
fn magma_pummeler_returns_only_the_counters_lost_to_noncombat_damage() {
    for (damage, left) in [(2, 3), (13, 0)] {
        let mut s = response_priority_setup(&["Magma Pummeler", "Lightning Bolt"]);
        let pummeler = cast_pummeler(&mut s);
        let card = card_of(&s, pummeler);
        let spell = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
        s.game_mut().state[spell].spell_effects = vec![Effect::deal_damage(
            damage,
            ObjectSelector::target(TargetSpec::any_target()),
        )]
        .into();
        cast_card(&mut s, spell);
        assert!(s.choose_target(Target::Permanent(pummeler)));
        resolve_top(&mut s);
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        settle(&mut s);

        s.assert_life(1, 20 - (5 - left));
        assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
        if left == 0 {
            assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
        } else {
            assert_eq!(counters(&s, pummeler), left);
            assert_eq!(permanent(&s, pummeler).damage, 0);
            assert_eq!(s.game().characteristics(pummeler).pt(), (left, left));
        }
    }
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

/// The reflexive trigger belongs to the prevented creature's controller,
/// read as its counters come off, even after the 0/0 dies (CR 603.12).
#[test]
fn magma_pummeler_reflexive_trigger_belongs_to_its_controller() {
    let mut s = five_color_setup(&["Magma Pummeler", "Lightning Bolt"]);
    let pummeler = pummeler(&mut s, 1, 2);
    bolt(&mut s, pummeler);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    drive(&mut s, Target::Player(PlayerId(0)));
    assert!(s.game().state.permanents[pummeler].is_none());
    assert_eq!(s.life(0), 18);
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
    for (blockers, left) in [
        (["Llanowar Elves", "Gray Ogre"], 2),
        (["Gray Ogre", "Shivan Dragon"], 0),
    ] {
        let mut s = response_priority_setup(&["Magma Pummeler", blockers[0], blockers[1]]);
        let pummeler = cast_pummeler(&mut s);
        let card = card_of(&s, pummeler);
        for blocker in blockers {
            s.force_permanent_on_battlefield(1, blocker);
        }
        attack(&mut s, &[pummeler]);
        pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
        s.declare_block();
        s.declare_block();
        // Advance through combat damage assignment to the reflexive trigger.
        for _ in 0..10 {
            match s.action_space().kind {
                ActionSpaceKind::ChooseTarget => break,
                ActionSpaceKind::Priority => s.pass_priority(),
                _ => s.step_action(0),
            }
        }
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        assert_eq!(stack_len(&s), 1, "one trigger for simultaneous damage");
        settle(&mut s);
        s.assert_life(1, 20 - (5 - left));
        if left == 0 {
            assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
        } else {
            assert_eq!(s.game().characteristics(pummeler).pt(), (left, left));
            assert_eq!(permanent(&s, pummeler).damage, 0);
        }
    }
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

#[test]
fn patchwork_crawler_gains_only_linked_front_face_activations_until_it_leaves() {
    let mut s = five_color_setup(&[
        "Patchwork Crawler",
        "Restless Bloodseeker",
        "Edgar, Charmed Groom",
        "Shivan Dragon",
        "Airbender Ascension",
    ]);
    let first = s.force_permanent_on_battlefield(0, "Patchwork Crawler");
    let second = s.force_permanent_on_battlefield(0, "Patchwork Crawler");
    let base = s.game().characteristics(first);
    let seeker = s.force_permanent_on_battlefield(0, "Restless Bloodseeker");
    let front = s.game().characteristics(seeker);
    assert_eq!(front.activated_abilities.len(), 1);
    assert!(!front.triggered_abilities.is_empty());
    let seeker = card_of(&s, seeker);
    move_card(&mut s, seeker, ZoneType::Graveyard);
    let edgar = plant_in_graveyard(&mut s, 0, "Edgar, Charmed Groom");
    let dragon = s.force_permanent_on_battlefield(0, "Shivan Dragon");
    let dragon_pump = s.game().characteristics(dragon).activated_abilities[0]
        .effects
        .clone();
    let dragon = card_of(&s, dragon);
    move_card(&mut s, dragon, ZoneType::Graveyard);

    for (crawler, card) in [(first, seeker), (second, dragon), (first, edgar)] {
        s.set_player_mana_pool(0, "2U");
        activate(&mut s, crawler, 0);
        let object = now(&s, card);
        drive(&mut s, Target::GraveyardCard(object));
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    }
    let first_view = s.game().characteristics(first);
    let own = base.activated_abilities.len();
    assert_eq!(first_view.activated_abilities.len(), own + 1);
    let inherited = &first_view.activated_abilities[own];
    assert_eq!(inherited.costs, front.activated_abilities[0].costs);
    assert_eq!(inherited.effects, [Effect::transform_this()]);
    assert_eq!(first_view.triggered_abilities, base.triggered_abilities);
    assert_eq!(first_view.static_abilities, base.static_abilities);
    let assert_dragon_pump_only = |s: &Scenario| {
        let second_view = s.game().characteristics(second);
        assert_eq!(second_view.activated_abilities.len(), own + 1);
        assert_eq!(second_view.activated_abilities[own].effects, dragon_pump);
    };
    assert_dragon_pump_only(&s);

    let first_card = card_of(&s, first);
    blink_with_ascension(&mut s, first);
    let returned = permanent_of(&s, first_card).unwrap();
    assert_ne!(card_of(&s, returned), first_card);
    assert_eq!(
        s.game().characteristics(returned).activated_abilities,
        base.activated_abilities
    );
    assert_eq!(zone_of(&s, seeker), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, edgar), Some(ZoneType::Exile));
    assert_dragon_pump_only(&s);
}

/// Geralf's token is X/X for the sacrificed creature's last toughness
/// (CR 608.2h), including a pump; that size is its copiable value (CR 707.2).
/// Zombies Geralf's controller controls have flying.
#[test]
fn geralf_makes_a_copiable_x_x_zombie_from_the_sacrificed_toughness() {
    let mut s = five_color_setup(&["Geralf, Visionary Stitcher", "Hill Giant"]);
    let zombie = geralf_token(&mut s);
    let view = s.game().characteristics(zombie);
    assert_eq!((view.power, view.toughness), (7, 7));
    assert!(view.keywords.has(Keyword::Flying));
    assert_eq!(counters(&s, zombie), 0);
    assert!(observed(&s, zombie).is_token);

    let object = s.game().permanent_object(zombie).unwrap();
    let copiable = s.game().state[object].copiable_definition();
    assert_eq!((copiable.power, copiable.toughness), (Some(7), Some(7)));
}

#[test]
fn geralf_cannot_sacrifice_his_copy_before_the_legend_rule() {
    let mut s = five_color_setup(&["Geralf, Visionary Stitcher", "Mirrorhall Mimic"]);
    let geralf = s.force_permanent_on_battlefield(0, "Geralf, Visionary Stitcher");
    let original = card_of(&s, geralf);
    clear_summoning_sickness(&mut s, geralf);
    let copy = choose_mirrorhall_copy(&mut s, geralf);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LegendRule);
    assert_eq!(zone_of(&s, copy), Some(ZoneType::Battlefield));
    select_card(&mut s, original);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(zone_of(&s, copy), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, original), Some(ZoneType::Battlefield));
    assert!(!inspect::tapped(&s, geralf));
    assert!(!can_activate(&s, geralf));
    assert_eq!(tokens_named(&s, 0, "Zombie Token"), 0);
}

fn geralf_token(s: &mut Scenario) -> PermanentId {
    let geralf = s.force_permanent_on_battlefield(0, "Geralf, Visionary Stitcher");
    clear_summoning_sickness(s, geralf);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let giant_card = card_of(s, giant);
    until_end_of_turn(s, giant, Modification::pump(0, 4));
    activate(s, geralf, 0);
    drive(s, Target::Permanent(giant));
    assert_eq!(zone_of(s, giant_card), Some(ZoneType::Graveyard));
    only(s, 0, "Zombie Token")
}

fn blood(s: &mut Scenario, player: usize) -> PermanentId {
    s.game_mut()
        .create_token("token.blood", PlayerId(player))
        .expect("Blood token")
}

/// The sacrifices a pending payment still owes, as the decision's instruction
/// and pending line. The count is its own payment fact on the announcement
/// frame: the frame has no announced mode, so none is reported as chosen.
fn sacrifices_owed(s: &Scenario) -> (String, String) {
    let frames = s.game().continuation_frames(PlayerId(0));
    let frame = frames
        .iter()
        .find(|frame| frame.kind == 4)
        .expect("announcement frame");
    assert_eq!(frame.mode, None, "the remainder is not a mode");
    assert!(
        !frame.effect_execution.is_empty(),
        "the remainder is a retained fact"
    );
    let context = s.game().decision_context(PlayerId(0)).unwrap();
    assert_eq!(context.chosen_mode.0, None);
    let line = context
        .pending
        .iter()
        .find(|line| line.contains("to sacrifice"))
        .cloned()
        .unwrap_or_default();
    (context.instruction, line)
}

#[test]
fn blood_token_discards_then_draws_and_needs_a_card_in_hand() {
    let mut s = five_color_setup(&["Llanowar Elves"]);
    let token = blood(&mut s, 0);
    game::clear_hand(&mut s, 0);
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

// Release notes: vow/blood #2 (CR 118.10)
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
    let tokens = [inspect::card_of(&s, first), inspect::card_of(&s, second)];
    // Interchangeable Blood tokens share one offer.
    let [chosen] = offered_cards(&s)[..] else {
        panic!("one offer for two identical Blood tokens")
    };
    assert!(tokens.contains(&chosen));
    let (instruction, line) = sacrifices_owed(&s);
    assert!(instruction.contains("2 still owed"), "{instruction}");
    assert_eq!(line, "2 still to sacrifice.");
    let two = s.game().continuation_frames(PlayerId(0));
    select_card(&mut s, chosen);
    // A restored copy of the second choice shows the same progress.
    let restored = s.clone();
    for s in [&s, &restored] {
        let (instruction, line) = sacrifices_owed(s);
        assert!(instruction.contains("1 still owed"), "{instruction}");
        assert_eq!(line, "1 still to sacrifice.");
        let one = s.game().continuation_frames(PlayerId(0));
        assert_ne!(
            one.iter()
                .find(|frame| frame.kind == 4)
                .unwrap()
                .effect_execution,
            two.iter()
                .find(|frame| frame.kind == 4)
                .unwrap()
                .effect_execution,
            "the fact carries the count"
        );
    }
    let [other] = offered_cards(&s)[..] else {
        panic!("the other Blood token is offered next")
    };
    assert!(
        tokens.contains(&other) && other != chosen,
        "never the same token twice"
    );
    select_card(&mut s, other);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Blood Token").is_empty());
    let forebear = permanent_of(&s, forebear).expect("Forebear returned");
    assert!(!s.game().state.permanents[forebear].as_ref().unwrap().tapped);
}

#[test]
fn falkenrath_forebear_offers_every_pair_of_distinct_blood_in_either_order() {
    use crate::support::{game::set_counters, inspect::top_activation};
    use managym::state::payment::How;

    let mut s = five_color_setup(&["Falkenrath Forebear"]);
    let forebear = move_from_library(&mut s, 0, "Falkenrath Forebear", ZoneType::Graveyard);
    s.set_player_mana_pool(0, "B");
    // Different counter counts keep all three Blood individually selectable.
    let tokens = [0, 1, 2].map(|count| {
        let token = blood(&mut s, 0);
        set_counters(&mut s, token, CounterKind::Charge, count);
        inspect::card_of(&s, token)
    });
    activate_card(&mut s, forebear, 0);
    assert_eq!(offered_cards(&s), tokens);
    for first in tokens {
        let mut pending = s.clone();
        select_card(&mut pending, first);
        let remaining: Vec<_> = tokens.into_iter().filter(|&id| id != first).collect();
        assert_eq!(offered_cards(&pending), remaining);
        for second in remaining {
            let mut paid = pending.clone();
            select_card(&mut paid, second);
            assert_eq!(
                top_activation(&paid)
                    .paid
                    .paid_as(How::Sacrificed)
                    .collect::<Vec<_>>(),
                [first, second]
            );
        }
    }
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
        ability::{Effect, PaymentCost},
        card::ActivatedAbilityDefinition,
        effect::Modification,
        mana::Mana,
        payment::How,
    };
    let mut s = five_color_setup(&["Falkenrath Forebear"]);
    let forebear = move_from_library(&mut s, 0, "Falkenrath Forebear", ZoneType::Graveyard);
    s.set_player_mana_pool(0, "");
    let source = blood(&mut s, 0);
    until_end_of_turn(
        &mut s,
        source,
        Modification::GrantActivated(Box::new(ActivatedAbilityDefinition {
            costs: vec![
                PaymentCost::source(How::Tapped),
                PaymentCost::source(How::Sacrificed),
            ],
            effects: vec![Effect::add_mana(Mana::parse("B"))],
            ..Default::default()
        })),
    );
    blood(&mut s, 0);
    game::clear_hand(&mut s, 0);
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
    let source = inspect::card_of(&paying, source);
    assert!(
        !offered_cards(&paying).contains(&source),
        "sacrificing the mana source leaves {{B}} unpaid"
    );
    let first = offered_cards(&paying)[0];
    select_card(&mut paying, first);
    assert!(!offered_cards(&paying).contains(&source));
    let second = offered_cards(&paying)[0];
    select_card(&mut paying, second);
    settle(&mut paying);
    assert!(permanent_of(&paying, forebear).is_some());
    assert!(
        paying
            .battlefield_permanents_named(0, "Blood Token")
            .is_empty(),
        "two sacrificed for the cost, the third for its mana"
    );
}

#[test]
fn falkenrath_forebear_creates_blood_on_combat_damage_to_a_player() {
    use crate::support::play::attack_with;
    let mut s = five_color_setup(&["Falkenrath Forebear"]);
    play::enter_and_settle(&mut s, "Falkenrath Forebear");
    game::ready(&mut s, "Falkenrath Forebear");
    let forebear = inspect::permanent_named(&s, "Falkenrath Forebear");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, forebear);
    s.advance_to_step(StepKind::CombatDamage);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Blood Token").len(), 1);
    s.assert_life(1, 17);
}

#[test]
fn restless_bloodseeker_bleeds_after_life_gain_and_transforms_for_two_blood() {
    let mut s = five_color_setup(&["Restless Bloodseeker"]);
    play::enter_and_settle(&mut s, "Restless Bloodseeker");
    let seeker = inspect::permanent_named(&s, "Restless Bloodseeker");

    // No life gained: the end step makes no Blood.
    let mut quiet = s.clone();
    quiet.advance_to_step(StepKind::End);
    settle(&mut quiet);
    assert!(quiet
        .battlefield_permanents_named(0, "Blood Token")
        .is_empty());

    // A Food's life gain makes the end step create Blood.
    s.game_mut().create_token("token.food", PlayerId(0));
    activate_named(&mut s, "Food Token", 0);
    settle(&mut s);
    s.assert_life(0, 23);
    let mut fed = s.clone();
    fed.advance_to_step(StepKind::End);
    settle(&mut fed);
    assert_eq!(fed.battlefield_permanents_named(0, "Blood Token").len(), 1);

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
    assert!(s.battlefield_permanents_named(0, "Blood Token").is_empty());
    let reveler = inspect::permanent_named(&s, "Bloodsoaked Reveler");
    let view = s.game().characteristics(reveler);
    assert_eq!((view.power, view.toughness), (3, 3));
    activate(&mut s, reveler, 0);
    settle(&mut s);
    s.assert_life(0, 25);
    s.assert_life(1, 18);
}

#[test]
fn bloodseeker_and_reveler_check_gross_life_gain_as_end_step_begins() {
    let mut s = five_color_setup(&["Restless Bloodseeker", "Lightning Bolt"]);
    let seeker = s.force_permanent_on_battlefield(0, "Restless Bloodseeker");
    let reveler = s.force_permanent_on_battlefield(0, "Restless Bloodseeker");
    s.game_mut()
        .transform_permanent(reveler, TransformCause::Instruction);
    assert_ne!(seeker, reveler);
    assert_eq!(name(&s, seeker), "Restless Bloodseeker");
    assert_eq!(name(&s, reveler), "Bloodsoaked Reveler");
    s.game_mut().create_token("token.food", PlayerId(0));
    bolt_self(&mut s);
    s.assert_life(0, 17);

    let mut early = s.clone();
    activate_named(&mut early, "Food Token", 0);
    settle(&mut early);
    early.assert_life(0, 20);
    early.advance_to_active_step(0, StepKind::End);
    settle(&mut early);
    assert_eq!(tokens_named(&early, 0, "Blood Token"), 2);

    s.advance_to_active_step(0, StepKind::End);
    assert!(s.game().state.stack_objects.is_empty());
    s.set_player_mana_pool(0, "CC");
    activate_named(&mut s, "Food Token", 0);
    settle(&mut s);
    s.assert_life(0, 20);
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(tokens_named(&s, 0, "Blood Token"), 0);
}

#[test]
fn observations_share_the_printed_text_of_the_face_they_show() {
    use managym::agent::observation::Observation;
    use std::sync::Arc;

    let mut s = five_color_setup(&["Restless Bloodseeker"]);
    s.force_card_in_hand(0, "Restless Bloodseeker");
    let hand = Observation::for_player(s.game(), PlayerId(0));
    let front = hand
        .agent_cards
        .iter()
        .find(|c| c.name == "Restless Bloodseeker")
        .unwrap();
    let permanent = s.force_permanent_on_battlefield(0, "Restless Bloodseeker");
    let id = inspect::card_of(&s, permanent);
    assert!(Arc::ptr_eq(&front.text_box, &s.game().state[id].text_box));

    s.game_mut()
        .transform_permanent(permanent, TransformCause::Instruction);
    let battlefield = Observation::for_player(s.game(), PlayerId(1));
    let back = battlefield
        .opponent_permanents
        .iter()
        .find(|p| p.characteristics.name == "Bloodsoaked Reveler")
        .unwrap();
    assert!(Arc::ptr_eq(&back.text_box, &s.game().state[id].text_box));
    assert!(back.text_box.contains("Each opponent loses 2 life"));
    assert!(front
        .text_box
        .contains("Sacrifice two Blood tokens: Transform"));
}

#[test]
fn restless_bloodseeker_transforms_only_at_sorcery_speed() {
    let mut s = five_color_setup(&["Restless Bloodseeker"]);
    play::enter_and_settle(&mut s, "Restless Bloodseeker");
    let seeker = inspect::permanent_named(&s, "Restless Bloodseeker");
    blood(&mut s, 0);
    blood(&mut s, 0);
    s.advance_to_active_step(0, StepKind::Upkeep);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, seeker));
}

/// Player 0 declares these attackers and resolves their attack triggers.
fn attack_and_settle(s: &mut Scenario, attackers: &[PermanentId]) {
    for attacker in attackers {
        clear_summoning_sickness(s, *attacker);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    play::attack_with_group(s, attackers);
    settle(s);
}

fn attack_target(s: &Scenario, permanent: PermanentId) -> Option<AttackTarget> {
    s.game()
        .state
        .combat
        .as_ref()?
        .attack_targets
        .iter()
        .find(|(attacker, _)| *attacker == permanent)
        .and_then(|(_, target)| *target)
}

fn reanimate_with_olivia(s: &mut Scenario, creature: &str) -> (PermanentId, ObjectId) {
    let olivia = s.force_permanent_on_battlefield(0, "Olivia, Crimson Bride");
    let card = plant_in_graveyard(s, 0, creature);
    attack_and_settle(s, &[olivia]);
    (olivia, card)
}

fn trigger_to_order(s: &Scenario, source: ObjectId) -> &PendingTrigger {
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    s.game()
        .state
        .trigger_placement
        .as_ref()
        .unwrap()
        .remaining
        .iter()
        .find(|trigger| trigger.source_ref() == Some(source))
        .expect("trigger from this source")
}

#[test]
fn olivia_returns_a_creature_tapped_and_attacking_that_leaves_with_the_last_legendary_vampire() {
    let mut s = five_color_setup(&["Olivia, Crimson Bride", "Gray Ogre", "High-Society Hunter"]);
    let (olivia, ogre) = reanimate_with_olivia(&mut s, "Gray Ogre");
    let returned = permanent_of(&s, ogre).expect("Ogre returned");
    let entered = &s.game().state.permanents[returned].as_ref().unwrap();
    assert!(entered.tapped && entered.attacking);
    assert_eq!(
        attack_target(&s, returned),
        Some(AttackTarget::Player(PlayerId(1))),
        "the sole defender is chosen for it"
    );
    s.advance_to_step(StepKind::CombatDamage);
    settle(&mut s);
    s.assert_life(1, 20 - 3 - 2);

    // While Olivia stays, the granted state trigger never fires.
    s.advance_to_step(StepKind::PostcombatMain);
    settle(&mut s);
    assert!(permanent_of(&s, ogre).is_some());

    // The Hunter also sees Olivia die, so the player orders the two triggers.
    s.force_permanent_on_battlefield(0, "High-Society Hunter");
    let ogre_now = inspect::card_of(&s, returned);
    let view = s.game().characteristics(returned);
    let [grant] = view.triggered_abilities.as_slice() else {
        panic!("Olivia's grant")
    };
    assert!(grant.acquired.is_some() && grant.program);
    let rule = grant.ability.trigger_rule();
    let olivia = inspect::card_of(&s, olivia);
    move_card(&mut s, olivia, ZoneType::Graveyard);
    s.pass_priority();
    let waiting = trigger_to_order(&s, ogre_now).clone();
    let lki = waiting.source_lki.as_ref().unwrap();
    assert_eq!(lki.object, ogre_now);
    assert_eq!(lki.granted_abilities.as_ref(), std::slice::from_ref(grant));
    assert_eq!(waiting.acquired, grant.acquired.map(|grant| grant.key));
    assert_eq!(waiting.ability_index, grant.slot);
    assert_eq!(waiting.program, grant.program);
    assert_eq!(waiting.inline.as_ref().unwrap().body, rule.shown(None));

    let mut bounced = s.clone();
    for line in [&mut s, &mut bounced] {
        choose(
            line,
            |a| matches!(a, Action::ChooseTrigger { trigger_id, .. } if *trigger_id == waiting.id),
        );
        let [StackObject::TriggeredAbility(exile), StackObject::TriggeredAbility(_)] =
            &line.game().state.stack_objects[..]
        else {
            panic!("both occurrences on the stack")
        };
        assert_eq!(exile.source_identity, waiting.source_identity);
        assert_eq!(exile.source_lki, waiting.source_lki);
        assert_eq!(exile.acquired, waiting.acquired);
        assert_eq!(exile.ability_index, waiting.ability_index);
        assert_eq!(exile.program, waiting.program);
        assert_eq!(exile.inline, waiting.inline);
    }
    // Only the original appearance can be exiled (CR 400.7).
    move_card(&mut bounced, ogre_now, ZoneType::Hand);
    settle(&mut bounced);
    assert_eq!(zone_of(&bounced, ogre), Some(ZoneType::Hand));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Exile));
}

// Release notes: vow/daybound-nightbound #8 (CR 702.145b)
#[test]
fn olivia_returns_a_daybound_creature_transformed_and_attacking_at_night() {
    let mut s = five_color_setup(&["Olivia, Crimson Bride", "Infestation Expert"]);
    s.game_mut().scenario_set_day_night(DayNight::Night);
    let (_, expert) = reanimate_with_olivia(&mut s, "Infestation Expert");

    let returned = permanent_of(&s, expert).expect("werewolf returned");
    assert_eq!(name(&s, returned), "Infested Werewolf");
    let entered = s.game().state.permanents[returned].as_ref().unwrap();
    assert!(entered.tapped && entered.attacking);
    assert_eq!(
        attack_target(&s, returned),
        Some(AttackTarget::Player(PlayerId(1)))
    );
    assert_eq!(s.battlefield_permanents_named(0, "Insect Token").len(), 2);
}

/// Olivia has returned a Gray Ogre and left; the Ogre's granted exile
/// trigger is on the stack.
fn olivia_exile_on_the_stack() -> (Scenario, ObjectId) {
    let mut s = five_color_setup(&["Olivia, Crimson Bride", "Gray Ogre"]);
    let (olivia, ogre) = reanimate_with_olivia(&mut s, "Gray Ogre");
    s.advance_to_step(StepKind::PostcombatMain);
    settle(&mut s);
    let olivia = inspect::card_of(&s, olivia);
    move_card(&mut s, olivia, ZoneType::Graveyard);
    s.pass_priority();
    assert_eq!(s.game().state.stack_objects.len(), 1);
    (s, ogre)
}

#[test]
fn olivias_exile_names_its_state_and_stays_with_the_returned_appearance() {
    let (s, ogre) = olivia_exile_on_the_stack();
    let observation = managym::agent::observation::Observation::for_player(s.game(), PlayerId(0));
    let text = observation.stack_objects[0].description.as_deref().unwrap();
    assert!(
        text.contains("When not (you control a Legendary Vampire"),
        "{text}"
    );
    assert!(!text.contains("delayed"), "{text}");

    // The Ogre dies in response: the trigger no longer finds it.
    let mut died = s.clone();
    let ogre_now = now(&died, ogre);
    move_card(&mut died, ogre_now, ZoneType::Graveyard);
    settle(&mut died);
    assert_eq!(zone_of(&died, ogre), Some(ZoneType::Graveyard));

    // Countered while its condition still holds, it triggers again (CR 603.8).
    let mut countered = s;
    countered.game_mut().state.stack_objects.clear();
    countered.pass_priority();
    assert_eq!(countered.game().state.stack_objects.len(), 1);
    settle(&mut countered);
    assert_eq!(zone_of(&countered, ogre), Some(ZoneType::Exile));
}

#[test]
fn olivias_granted_state_trigger_waits_until_suspended_resolution_finishes() {
    let (mut s, ogre) = olivia_exile_on_the_stack();
    let source = now(&s, ogre);
    let [StackObject::TriggeredAbility(trigger)] = s.game_mut().state.stack_objects.as_mut_slice()
    else {
        panic!("one granted occurrence");
    };
    let id = trigger.id;
    let grant = trigger.acquired.expect("Olivia's grant");
    // Replace only the instructions. The state event and grant still identify
    // the same ability while the new instruction leaves its source in play.
    trigger.inline.as_mut().unwrap().body.program = vec![Effect::Scry { count: 1 }].into();
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Scry);
    s.assert_exact_restore(|line| {
        let [StackObject::TriggeredAbility(trigger)] = line.game().state.stack_objects.as_slice()
        else {
            panic!("the granted occurrence stays on the stack");
        };
        assert_eq!(trigger.id, id);
        assert_eq!(trigger.acquired, Some(grant));
        assert!(line.game().state.pending_triggers.is_empty());

        choose(line, |action| {
            matches!(
                action,
                Action::ScryCard {
                    to_bottom: false,
                    ..
                }
            )
        });
        let [StackObject::TriggeredAbility(next)] = line.game().state.stack_objects.as_slice()
        else {
            panic!("one new occurrence before priority");
        };
        assert_ne!(next.id, id);
        assert_eq!(next.acquired, Some(grant));
        assert_eq!(next.source_ref(), Some(source));
        assert!(line.game().state.pending_triggers.is_empty());
        resolve_top(line);
        assert_eq!(zone_of(line, ogre), Some(ZoneType::Exile));
    });
}

#[test]
fn olivia_keeps_the_returned_creature_while_another_legendary_vampire_stays() {
    let mut s = five_color_setup(&["Olivia, Crimson Bride", "Gray Ogre", "Runo Stromkirk"]);
    let olivia = s.force_permanent_on_battlefield(0, "Olivia, Crimson Bride");
    s.force_permanent_on_battlefield(0, "Runo Stromkirk");
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    attack_and_settle(&mut s, &[olivia]);
    let olivia = inspect::card_of(&s, olivia);
    move_card(&mut s, olivia, ZoneType::Graveyard);
    s.pass_priority();
    settle(&mut s);
    assert!(
        permanent_of(&s, ogre).is_some(),
        "Runo is a legendary Vampire"
    );
}

#[test]
fn olivia_blink_captures_the_exile_trigger_before_she_returns() {
    let mut s = five_color_setup(&["Olivia, Crimson Bride", "Gray Ogre", "Airbender Ascension"]);
    let (olivia, ogre) = reanimate_with_olivia(&mut s, "Gray Ogre");
    let olivia_card = card_of(&s, olivia);
    blink_with_ascension(&mut s, olivia);
    assert_ne!(
        permanent_of(&s, olivia_card).expect("Olivia returned"),
        olivia
    );
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Battlefield));

    // Olivia's return also makes Ascension trigger for a quest counter.
    // Put that trigger on top and resolve it before checking the Ogre's.
    let ogre_object = now(&s, ogre);
    let exile_id = trigger_to_order(&s, ogre_object).id;
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTrigger { trigger_id, .. } if *trigger_id == exile_id),
    );
    resolve_top(&mut s);
    assert!(matches!(
        &s.game().state.stack_objects[..],
        [StackObject::TriggeredAbility(trigger)] if trigger.source_ref() == Some(ogre_object)
    ));
    assert!(s.game().state.pending_triggers.is_empty());

    // If Olivia leaves again in response, the condition holds at the start
    // of the granted trigger's own resolution.
    let mut olivia_leaves = s.clone();
    move_card(&mut olivia_leaves, olivia_card, ZoneType::Graveyard);
    for line in [&mut s, &mut olivia_leaves] {
        resolve_top(line);
        assert_eq!(zone_of(line, ogre), Some(ZoneType::Exile));
        assert!(line.game().state.stack_objects.is_empty());
        assert!(line.game().state.pending_triggers.is_empty());
    }
}

#[test]
fn olivias_distinct_grants_survive_a_choice_restore_and_ability_loss() {
    let mut s = five_color_setup(&["Olivia, Crimson Bride", "Gray Ogre", "Day of Judgment"]);
    let (olivia, ogre) = reanimate_with_olivia(&mut s, "Gray Ogre");
    let olivia_card = card_of(&s, olivia);
    s.advance_to_step(StepKind::PostcombatMain);
    let returned = permanent_of(&s, ogre).expect("Ogre returned");
    let ogre_ref = card_of(&s, returned);
    let view = s.game().characteristics(returned);
    let [grant] = view.triggered_abilities.as_slice() else {
        panic!("one grant from Olivia")
    };
    let acquired = grant.acquired.map(|grant| grant.key);
    let ability = grant.ability.clone();
    let spell = game::move_to_hand(&mut s, "Day of Judgment");
    s.game_mut().state[spell].spell_effects = vec![
        Effect::exile(controlled_permanents_named("Olivia, Crimson Bride")),
        Effect::indefinitely(
            controlled_permanents_named("Gray Ogre"),
            Modification::GrantTriggered(Box::new(ability)),
        ),
        Effect::Scry { count: 1 },
        Effect::until_end_of_turn(
            controlled_permanents_named("Gray Ogre"),
            Modification::LoseAllAbilities,
        ),
    ]
    .into();
    s.set_player_mana_pool(0, "2WW");
    cast_card(&mut s, spell);
    spend_colorless(&mut s);
    resolve_top(&mut s);

    assert_eq!(s.action_space().kind, ActionSpaceKind::Scry);
    assert_eq!(zone_of(&s, olivia_card), Some(ZoneType::Exile));
    let [first, second] = s.game().state.pending_triggers.as_slice() else {
        panic!("one occurrence from each acquiring effect")
    };
    assert_eq!(first.source_ref(), Some(ogre_ref));
    assert_eq!(second.source_ref(), Some(ogre_ref));
    assert_eq!(first.acquired, acquired);
    assert!(second.acquired.is_some());
    assert_ne!(first.acquired, second.acquired);
    assert_eq!(first.inline, second.inline);
    let ids = [first.id, second.id];

    s.assert_exact_restore(|line| {
        assert!(line.take_action_by_type(ActionType::ScryBottom));
        assert_eq!(line.action_space().kind, ActionSpaceKind::OrderTriggers);
        assert!(line
            .game()
            .characteristics(returned)
            .triggered_abilities
            .is_empty());
        let remaining = &line
            .game()
            .state
            .trigger_placement
            .as_ref()
            .unwrap()
            .remaining;
        assert_eq!(
            remaining
                .iter()
                .map(|trigger| trigger.id)
                .collect::<Vec<_>>(),
            ids
        );
        settle(line);
        assert_eq!(zone_of(line, ogre), Some(ZoneType::Exile));
    });
}

/// With an opposing planeswalker the returned creature's controller chooses
/// what it attacks as it enters (CR 508.4).
#[test]
fn olivia_asks_which_defender_the_returned_creature_attacks() {
    let mut s = five_color_setup(&[
        "Olivia, Crimson Bride",
        "Gray Ogre",
        "Ajani, Caller of the Pride",
    ]);
    let olivia = s.force_permanent_on_battlefield(0, "Olivia, Crimson Bride");
    let walker = s.force_permanent_on_battlefield(1, "Ajani, Caller of the Pride");
    game::set_counters(&mut s, walker, CounterKind::Loyalty, 4);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    // The Ogre can attack only once it has left the graveyard. Checking its
    // arrival while counting the old card would suppress the defender choice.
    use managym::state::{
        ability::Condition,
        card::{CardType, StaticAbility, StaticContinuous, StaticScope},
        effect::Modification,
        predicate::CardPredicate,
    };
    s.game_mut().state[ogre]
        .statics
        .push(StaticAbility::Continuous(StaticContinuous {
            scope: StaticScope::This,
            condition: Some(Condition::at_least(
                ObjectSelector::graveyard(
                    Actor::You,
                    CardPredicate {
                        named: Some("Gray Ogre".into()),
                        ..Default::default()
                    },
                )
                .count(),
                1,
            )),
            modifications: vec![Modification::SetTypes {
                types: vec![CardType::Artifact],
                subtypes: Vec::new(),
            }],
            characteristic_defining: false,
        }));
    clear_summoning_sickness(&mut s, olivia);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    choose(
        &mut s,
        |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(AttackTarget::Player(_)), .. } if *permanent == olivia),
    );
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        s.decline_attack();
    }
    for _ in 0..20 {
        if s.action_space().kind == ActionSpaceKind::ChooseTarget
            && s.action_space().actions.len() == 2
        {
            break;
        }
        s.step_action(0);
    }
    let walker_object = inspect::card_of(&s, walker);
    let offered: Vec<Target> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::ChooseTarget { target, .. } => Some(*target),
            _ => None,
        })
        .collect();
    assert_eq!(offered.len(), 2, "the player and the planeswalker");
    assert!(s.choose_target(Target::Permanent(walker)));
    settle(&mut s);
    let returned = permanent_of(&s, ogre).expect("Ogre returned");
    assert_eq!(
        attack_target(&s, returned),
        Some(AttackTarget::Permanent(walker_object))
    );
}

/// Outside its controller's combat, the card simply enters tapped.
#[test]
fn returning_attacking_outside_combat_just_enters() {
    use managym::state::ability::{Effect, ObjectSelector, TargetRequirement, TargetSpec};
    let mut s = five_color_setup(&["Gray Ogre", "Llanowar Elves"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let spec =
        TargetSpec::graveyard_card_you_own(managym::state::predicate::CardPredicate::creature());
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let elves = inspect::card_of(&s, elves);
    game::inject_ability(
        &mut s,
        elves,
        managym::state::ability::Ability::Triggered {
            condition: managym::state::ability::TriggerCondition::beginning_of(
                managym::state::ability::TurnStep::End,
                managym::state::ability::Actor::You,
            ),
            intervening_if: None,
            program: vec![Effect::TargetClause {
                requirement: Box::new(TargetRequirement::one(spec.clone())),
                effects: vec![Effect::Move {
                    unrevealed: false,
                    face_down: false,
                    library_end: None,
                    what: ObjectSelector::target(spec),
                    to: ZoneType::Battlefield,
                    tapped: true,
                    transformed: false,
                    attacking: true,
                    under: None,
                    with_counters: Vec::new(),
                    entry_modifications: Vec::new(),
                    linked: None,
                    optional: false,
                    attacking_player: None,
                    attach_to: None,
                }],
            }]
            .into(),
        },
    );
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    let returned = permanent_of(&s, ogre).expect("Ogre returned");
    let entered = s.game().state.permanents[returned].as_ref().unwrap();
    assert!(entered.tapped && !entered.attacking);
}

#[test]
fn runo_stromkirk_puts_a_creature_card_on_top_and_may_decline() {
    let mut s = five_color_setup(&["Runo Stromkirk", "Craw Wurm"]);
    let wurm = plant_in_graveyard(&mut s, 0, "Craw Wurm");
    play::enter_until_target(&mut s, "Runo Stromkirk");
    assert!(s.choose_target(Target::GraveyardCard(wurm)));
    settle(&mut s);
    assert_eq!(library_top(&s, 0), now(&s, wurm));

    let mut declined = five_color_setup(&["Runo Stromkirk", "Craw Wurm"]);
    let wurm = plant_in_graveyard(&mut declined, 0, "Craw Wurm");
    play::enter_until_target(&mut declined, "Runo Stromkirk");
    choose(&mut declined, |a| matches!(a, Action::Decline { .. }));
    settle(&mut declined);
    assert_eq!(zone_of(&declined, wurm), Some(ZoneType::Graveyard));
}

/// Advance to player 0's next upkeep, where Runo's look waits.
fn runo_upkeep(names: &[&str], top: &str) -> (Scenario, ObjectId) {
    let mut s = five_color_setup(names);
    s.force_permanent_on_battlefield(0, "Runo Stromkirk");
    let [top] = pin_top(&mut s, &[top])[..] else {
        unreachable!()
    };
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Upkeep);
    for _ in 0..10 {
        if offered_cards(&s).contains(&top) {
            break;
        }
        s.pass_priority();
    }
    assert!(
        offered_cards(&s).contains(&top),
        "Runo looks at the top card"
    );
    (s, top)
}

#[test]
fn runo_stromkirk_transforms_on_revealing_a_big_creature() {
    let (mut s, wurm) = runo_upkeep(&["Runo Stromkirk", "Craw Wurm"], "Craw Wurm");
    select_card(&mut s, wurm);
    settle(&mut s);
    let krothuss = inspect::permanent_named(&s, "Krothuss, Lord of the Deep");
    assert_eq!(s.game().characteristics(krothuss).pt(), (3, 5));
    // The revealed card is public and stays on top.
    let definition = s.game().state[wurm].definition_id;
    let known = &s.game().state.players[0].known_library;
    assert_eq!(known.public.get(&0), Some(&definition));
}

#[test]
fn runo_stromkirk_keeps_a_declined_look_private() {
    let (mut s, wurm) = runo_upkeep(&["Runo Stromkirk", "Craw Wurm"], "Craw Wurm");
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Runo Stromkirk").len() == 1);
    let definition = s.game().state[wurm].definition_id;
    let known = &s.game().state.players[0].known_library;
    assert_eq!(
        known.own.get(&0),
        Some(&definition),
        "Runo's controller saw it"
    );
    assert!(known.public.is_empty(), "the opponent did not");
}

/// Runo's look-then-reveal over the top two cards: revealing the second
/// shows what it is, never which of the two it was (CR 701.20a). With
/// `nested`, a second optional selection of the one chosen card asks before
/// the reveal; its one-card pool says nothing about where that card is.
fn reveal_one_of_two_looked_at(nested: bool) -> (Scenario, ObjectId) {
    use managym::state::{
        ability::{
            Ability, Actor, Effect, EffectValue, ObjectSelector, TriggerCondition, TurnStep,
        },
        predicate::CardPredicate,
    };
    let select = |from: ObjectSelector, effects: Vec<Effect>| Effect::SelectObjects {
        distinct_names: false,
        random: false,
        may: false,
        from,
        predicate: Box::new(CardPredicate::default()),
        max_total_mana_value: None,
        exact_mana_value: None,
        slots: Vec::new(),
        max_mana_value: None,
        min: 0,
        max: EffectValue::Fixed(1),
        effects,
        if_declined: Vec::new(),
        slot_per_color: false,
    };
    let reveal = vec![Effect::Reveal {
        what: ObjectSelector::Selected,
    }];
    let inner = if nested {
        vec![select(ObjectSelector::Selected, reveal)]
    } else {
        reveal
    };
    let mut s = five_color_setup(&["Gray Ogre", "Wind Drake", "Craw Wurm"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre = inspect::card_of(&s, ogre);
    game::inject_ability(
        &mut s,
        ogre,
        Ability::Triggered {
            condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
            intervening_if: None,
            program: vec![select(
                ObjectSelector::LibraryTop(Box::new(EffectValue::Fixed(2))),
                inner,
            )]
            .into(),
        },
    );
    let [_, wurm] = pin_top(&mut s, &["Wind Drake", "Craw Wurm"])[..] else {
        unreachable!()
    };
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Upkeep);
    for _ in 0..10 {
        if offered_cards(&s).contains(&wurm) {
            break;
        }
        s.pass_priority();
    }
    select_card(&mut s, wurm);
    if nested {
        assert_eq!(offered_cards(&s), [wurm], "the inner selection's one card");
    }
    (s, wurm)
}

fn assert_offset_private(s: &Scenario) {
    let known = &s.game().state.players[0].known_library;
    assert_eq!(known.own.len(), 2, "its owner looked at both");
    assert!(known.public.is_empty(), "{:?}", known.public);
    let opponent = managym::agent::observation::Observation::for_player(s.game(), PlayerId(1));
    assert!(opponent.opponent.known_library.is_empty());
}

#[test]
fn revealing_one_of_two_looked_at_cards_keeps_its_position_private() {
    let (mut s, _) = reveal_one_of_two_looked_at(false);
    settle(&mut s);
    assert_offset_private(&s);
}

#[test]
fn a_nested_one_card_selection_keeps_a_looked_at_position_private() {
    let (s, wurm) = reveal_one_of_two_looked_at(true);
    let mut revealed = play::fork_selecting(&s, wurm);
    settle(&mut revealed);
    assert_offset_private(&revealed);
    let mut declined = s.clone();
    choose(&mut declined, |a| matches!(a, Action::Decline { .. }));
    settle(&mut declined);
    assert_offset_private(&declined);
}

#[test]
fn runo_stromkirk_stays_after_revealing_a_small_creature() {
    let (mut s, ogre) = runo_upkeep(&["Runo Stromkirk", "Gray Ogre"], "Gray Ogre");
    select_card(&mut s, ogre);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Runo Stromkirk").len(), 1);
    let known = &s.game().state.players[0].known_library;
    assert_eq!(
        known.public.get(&0),
        Some(&s.game().state[ogre].definition_id),
        "revealed anyway"
    );
}

fn krothuss(s: &mut Scenario) -> PermanentId {
    let runo = s.force_permanent_on_battlefield(0, "Runo Stromkirk");
    s.game_mut()
        .transform_permanent(runo, TransformCause::Instruction);
    runo
}

#[test]
fn krothuss_copies_another_attacker_tapped_and_attacking() {
    let mut s = five_color_setup(&["Runo Stromkirk", "Gray Ogre"]);
    let krothuss = krothuss(&mut s);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    attack_and_settle(&mut s, &[krothuss, ogre]);
    let ogres = s.battlefield_permanents_named(0, "Gray Ogre");
    assert_eq!(ogres.len(), 2, "one copy of a non-sea creature");
    let copy = *ogres.iter().find(|id| **id != ogre).unwrap();
    let entered = s.game().state.permanents[copy].as_ref().unwrap();
    assert!(entered.tapped && entered.attacking);
    assert_eq!(
        attack_target(&s, copy),
        Some(AttackTarget::Player(PlayerId(1)))
    );
    s.advance_to_step(StepKind::CombatDamage);
    settle(&mut s);
    s.assert_life(1, 20 - 3 - 2 - 2);
}

#[test]
fn krothuss_copies_a_token_or_a_copy_using_copiable_values() {
    for copy_mimic in [false, true] {
        let mut s = five_color_setup(&[
            "Runo Stromkirk",
            "Mirrorhall Mimic",
            "Geralf, Visionary Stitcher",
            "Hill Giant",
        ]);
        let zombie = geralf_token(&mut s);
        let krothuss = krothuss(&mut s);
        let source = if copy_mimic {
            let mimic = choose_mirrorhall_copy(&mut s, zombie);
            settle(&mut s);
            permanent_of(&s, mimic).unwrap()
        } else {
            zombie
        };
        set_counters(&mut s, source, CounterKind::PlusOnePlusOne, 1);
        until_end_of_turn(&mut s, source, Modification::pump(2, 0));
        assert_eq!(s.game().characteristics(source).pt(), (10, 8));
        attack_and_settle(&mut s, &[krothuss, source]);
        let copies: Vec<_> = s
            .battlefield_permanents_named(0, "Zombie Token")
            .into_iter()
            .filter(|&id| id != zombie && id != source)
            .collect();
        let [copy] = copies[..] else {
            panic!("expected exactly one Krothuss token")
        };
        assert!(observed(&s, copy).is_token);
        assert_eq!(s.game().characteristics(copy).pt(), (7, 7));
        assert_eq!(counters(&s, copy), 0);
        assert_eq!(
            s.game().characteristics(copy).has_subtype("Spirit"),
            copy_mimic
        );
        assert!(permanent(&s, copy).attacking);
    }
}

#[test]
fn krothuss_attacking_token_does_not_train() {
    let mut s = five_color_setup(&["Runo Stromkirk", "Gryff Rider"]);
    let krothuss = krothuss(&mut s);
    let rider = s.force_permanent_on_battlefield(0, "Gryff Rider");
    attack_and_settle(&mut s, &[krothuss, rider]);
    let riders = s.battlefield_permanents_named(0, "Gryff Rider");
    assert_eq!(riders.len(), 2);
    let token = *riders.iter().find(|&&id| id != rider).unwrap();
    assert!(permanent(&s, token).attacking);
    assert_eq!(counters(&s, rider), 1, "the declared Rider trained");
    assert_eq!(counters(&s, token), 0, "the arriving Rider did not");
}

#[test]
fn krothuss_copy_of_a_hydra_enters_with_x_zero() {
    let mut s = five_color_setup(&["Runo Stromkirk", "Wildwood Scourge", "Wilt-Leaf Liege"]);
    let krothuss = krothuss(&mut s);
    let hydra = cast_scourge_for_three(&mut s);
    attack_and_settle(&mut s, &[krothuss, hydra]);
    let hydras = s.battlefield_permanents_named(0, "Wildwood Scourge");
    assert_eq!(hydras.len(), 2);
    let token = *hydras.iter().find(|&&id| id != hydra).unwrap();
    assert_eq!(counters(&s, token), 0);
    assert_eq!(s.game().characteristics(token).pt(), (1, 1));
    assert!(permanent(&s, token).attacking);
}

#[test]
fn krothuss_copy_runs_the_copied_entry_abilities() {
    let mut s = five_color_setup(&[
        "Runo Stromkirk",
        "Adaptive Automaton",
        "Hamlet Vanguard",
        "Undead Butler",
        "Gryff Rider",
    ]);
    s.force_permanent_on_battlefield(0, "Gryff Rider");
    let krothuss = krothuss(&mut s);
    let automaton = cast_paid(&mut s, "Adaptive Automaton");
    resolve_top(&mut s);
    play::choose_entry_value(&mut s, "Elf");
    settle(&mut s);
    let automaton = permanent_of(&s, automaton).unwrap();
    clear_summoning_sickness(&mut s, krothuss);
    clear_summoning_sickness(&mut s, automaton);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[krothuss, automaton]);
    assert!(s.choose_target(Target::Permanent(automaton)));
    resolve_top(&mut s);
    play::choose_entry_value(&mut s, "Atog");
    settle(&mut s);
    let automatons = s.battlefield_permanents_named(0, "Adaptive Automaton");
    assert_eq!(automatons.len(), 2);
    let token = *automatons.iter().find(|&&id| id != automaton).unwrap();
    assert!(s.game().characteristics(automaton).has_subtype("Elf"));
    assert!(s.game().characteristics(token).has_subtype("Atog"));
    assert!(!s.game().characteristics(token).has_subtype("Elf"));

    s.advance_to_active_step(0, StepKind::Main);
    let vanguard = s.force_permanent_on_battlefield(0, "Hamlet Vanguard");
    attack_and_settle(&mut s, &[krothuss, vanguard]);
    let vanguards = s.battlefield_permanents_named(0, "Hamlet Vanguard");
    assert_eq!(vanguards.len(), 2);
    let token = *vanguards.iter().find(|&&id| id != vanguard).unwrap();
    assert_eq!(counters(&s, vanguard), 0, "the fixture skipped its entry");
    assert_eq!(counters(&s, token), 4, "counts the two nontoken Humans");

    s.advance_to_active_step(0, StepKind::Main);
    let butler = s.force_permanent_on_battlefield(0, "Undead Butler");
    let top = pin_top(&mut s, &["Island", "Swamp", "Forest"]);
    attack_and_settle(&mut s, &[krothuss, butler]);
    assert_eq!(tokens_named(&s, 0, "Undead Butler"), 1);
    for card in top {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    }
}

fn animated_equipped_statuette(s: &mut Scenario) -> PermanentId {
    let statuette = s.force_permanent_on_battlefield(0, "Sanguine Statuette");
    for modification in [
        Modification::BecomeCreature,
        Modification::SetBasePt {
            power: Some(3),
            toughness: Some(3),
        },
    ] {
        until_end_of_turn(s, statuette, modification);
    }
    let hammer = s.force_permanent_on_battlefield(0, "Colossus Hammer");
    play::equip_hammer(s, hammer, statuette);
    set_counters(s, statuette, CounterKind::PlusOnePlusOne, 1);
    assert_eq!(s.game().characteristics(statuette).pt(), (14, 14));
    statuette
}

/// Krothuss attacks beside an animated Statuette, optionally with an opposing planeswalker.
fn krothuss_copies_an_animated_statuette(walker: bool) -> (Scenario, PermanentId, PermanentId) {
    let mut s = five_color_setup(&[
        "Runo Stromkirk",
        "Sanguine Statuette",
        "Ajani, Caller of the Pride",
        "Colossus Hammer",
    ]);
    let krothuss = krothuss(&mut s);
    let statuette = animated_equipped_statuette(&mut s);
    if walker {
        let ajani = s.force_permanent_on_battlefield(1, "Ajani, Caller of the Pride");
        game::set_counters(&mut s, ajani, CounterKind::Loyalty, 4);
    }
    clear_summoning_sickness(&mut s, krothuss);
    clear_summoning_sickness(&mut s, statuette);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    play::attack_with_group(&mut s, &[krothuss, statuette]);
    for _ in 0..40 {
        if s.action_space().kind == ActionSpaceKind::Priority
            && s.game().state.stack_objects.is_empty()
        {
            break;
        }
        assert!(
            !inspect::offered_targets(&s)
                .iter()
                .any(|target| matches!(target, Target::Permanent(id) if s.game().state.permanents[*id].as_ref().is_some_and(|p| p.controller == PlayerId(1)))),
            "a noncreature copy is never asked what it attacks"
        );
        let pass = s
            .action_space()
            .actions
            .iter()
            .position(|a| matches!(a, Action::PassPriority { .. }))
            .unwrap_or(0);
        s.step_action(pass);
    }
    let copy = *s
        .battlefield_permanents_named(0, "Sanguine Statuette")
        .iter()
        .find(|id| **id != statuette)
        .expect("a token copy");
    (s, statuette, copy)
}

#[test]
fn krothuss_copy_of_an_animated_artifact_stays_out_of_combat() {
    for walker in [false, true] {
        let (s, statuette, copy) = krothuss_copies_an_animated_statuette(walker);
        let entered = s.game().state.permanents[copy].as_ref().unwrap();
        assert!(!s.game().characteristics(copy).types.is_creature());
        assert!(entered.tapped, "still created tapped");
        assert!(!entered.attacking);
        assert_eq!(counters(&s, copy), 0);
        assert_eq!(
            permanent(&s, only(&s, 0, "Colossus Hammer")).attached_object(),
            Some(card_of(&s, statuette))
        );
        assert_eq!(attack_target(&s, copy), None);
    }
}

/// A copy that its own static ability animates on entry (CR 614.12):
/// Krothuss copies a crewed Phoenix Fleet Airship beside seven others, so
/// the eighth Airship enters as a creature and attacks, asking which
/// defender when a planeswalker is one.
#[test]
fn krothuss_copy_animated_by_a_static_ability_enters_attacking() {
    use managym::state::effect::Modification;
    for walker in [false, true] {
        let deck = game::deck(&[
            ("Swamp", 40),
            ("Runo Stromkirk", 1),
            ("Ajani, Caller of the Pride", 1),
            ("Phoenix Fleet Airship", 8),
        ]);
        let mut s = Scenario::new(deck.clone(), deck, 161);
        s.advance_to_active_step(0, StepKind::Main);
        s.game_mut().scenario_clear_hand(PlayerId(0));
        s.game_mut().scenario_clear_hand(PlayerId(1));
        let krothuss = krothuss(&mut s);
        let airships: Vec<_> = (0..7)
            .map(|_| s.force_permanent_on_battlefield(0, "Phoenix Fleet Airship"))
            .collect();
        let crewed = airships[0];
        game::until_end_of_turn(&mut s, crewed, Modification::BecomeCreature);
        let ajani = walker.then(|| {
            let ajani = s.force_permanent_on_battlefield(1, "Ajani, Caller of the Pride");
            game::set_counters(&mut s, ajani, CounterKind::Loyalty, 4);
            ajani
        });
        clear_summoning_sickness(&mut s, krothuss);
        clear_summoning_sickness(&mut s, crewed);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        play::attack_with_group(&mut s, &[krothuss, crewed]);
        let mut asked = false;
        for _ in 0..40 {
            let kind = s.action_space().kind;
            if kind == ActionSpaceKind::Priority && s.game().state.stack_objects.is_empty() {
                break;
            }
            if let Some(ajani) = ajani.filter(|_| kind == ActionSpaceKind::ChooseTarget) {
                if s.choose_target(Target::Permanent(ajani)) {
                    asked = true;
                    continue;
                }
            }
            let pass = s
                .action_space()
                .actions
                .iter()
                .position(|a| matches!(a, Action::PassPriority { .. }))
                .unwrap_or(0);
            s.step_action(pass);
        }
        let ships = s.battlefield_permanents_named(0, "Phoenix Fleet Airship");
        assert_eq!(ships.len(), 8);
        let copy = *ships.iter().find(|id| !airships.contains(id)).unwrap();
        assert!(s.game().characteristics(copy).types.is_creature());
        let entered = s.game().state.permanents[copy].as_ref().unwrap();
        assert!(entered.tapped && entered.attacking);
        let expected = match ajani {
            Some(ajani) => AttackTarget::Permanent(inspect::card_of(&s, ajani)),
            None => AttackTarget::Player(PlayerId(1)),
        };
        assert_eq!(
            asked, walker,
            "the defender question comes only with a choice"
        );
        assert_eq!(attack_target(&s, copy), Some(expected));
    }
}

#[test]
fn krothuss_copies_an_octopus_twice() {
    let mut s = five_color_setup(&["Runo Stromkirk", "Cephalid Inkmage"]);
    let krothuss = krothuss(&mut s);
    let inkmage = s.force_permanent_on_battlefield(0, "Cephalid Inkmage");
    attack_and_settle(&mut s, &[krothuss, inkmage]);
    let inkmages = s.battlefield_permanents_named(0, "Cephalid Inkmage");
    assert_eq!(inkmages.len(), 3);
    assert!(inkmages.iter().all(|id| {
        let permanent = s.game().state.permanents[*id].as_ref().unwrap();
        permanent.attacking
    }));
}

#[test]
fn krothuss_alone_has_no_other_attacker_to_copy() {
    let mut s = five_color_setup(&["Runo Stromkirk"]);
    let krothuss = krothuss(&mut s);
    attack_and_settle(&mut s, &[krothuss]);
    assert!(s.game().state.stack_objects.is_empty());
    assert!(s
        .game()
        .state
        .permanents
        .iter()
        .flatten()
        .all(|permanent| s.game().state[permanent.object].is_card()));
}

fn pool_red(s: &Scenario, player: usize) -> u8 {
    s.game().state.players[player]
        .mana_pool
        .unrestricted_colors()[3]
}

/// Alluring Suitor beside a Gray Ogre and a Hill Giant, all ready to attack.
fn suitor_board() -> (Scenario, [PermanentId; 3]) {
    let mut s = five_color_setup(&["Alluring Suitor", "Gray Ogre", "Hill Giant"]);
    let suitor = s.force_permanent_on_battlefield(0, "Alluring Suitor");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    (s, [suitor, ogre, giant])
}

#[test]
fn alluring_suitor_transforms_only_when_exactly_two_creatures_attack() {
    let (s, [suitor, ogre, giant]) = suitor_board();
    for attackers in [vec![ogre], vec![suitor, ogre, giant]] {
        let mut attack = s.clone();
        attack_and_settle(&mut attack, &attackers);
        assert_eq!(
            attack.game().characteristics(suitor).name,
            "Alluring Suitor",
            "{} attackers",
            attackers.len()
        );
    }

    // Suitor itself need not attack.
    let mut s = s;
    attack_and_settle(&mut s, &[ogre, giant]);
    let dancer = s.game().characteristics(suitor);
    assert_eq!(dancer.name, "Deadly Dancer");
    assert_eq!((dancer.power, dancer.toughness), (3, 3));
    assert_eq!(
        pool_red(&s, 0),
        2,
        "transforming into Deadly Dancer adds {{R}}{{R}}"
    );

    // The mana outlasts its step and phase, then empties at cleanup.
    s.advance_to_step(StepKind::PostcombatMain);
    assert_eq!(pool_red(&s, 0), 2);
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(pool_red(&s, 0), 0);
}

#[test]
fn alluring_suitor_counts_declarations_not_creatures_that_enter_attacking() {
    for declare_second in [false, true] {
        let mut s = five_color_setup(&[
            "Alluring Suitor",
            "Olivia, Crimson Bride",
            "Gray Ogre",
            "Hill Giant",
        ]);
        let suitor = s.force_permanent_on_battlefield(0, "Alluring Suitor");
        let olivia = s.force_permanent_on_battlefield(0, "Olivia, Crimson Bride");
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
        let attackers = [olivia, giant];
        attack_and_settle(&mut s, &attackers[..1 + usize::from(declare_second)]);
        let returned = permanent_of(&s, ogre).expect("Olivia returned the Ogre");
        assert_eq!(
            attack_target(&s, returned),
            Some(AttackTarget::Player(PlayerId(1)))
        );
        assert_eq!(
            name(&s, suitor),
            if declare_second {
                "Deadly Dancer"
            } else {
                "Alluring Suitor"
            }
        );
    }
}

#[test]
fn deadly_dancer_pumps_itself_and_another_target_creature() {
    let (mut s, [suitor, ogre, giant]) = suitor_board();
    attack_and_settle(&mut s, &[ogre, giant]);
    s.advance_to_step(StepKind::PostcombatMain);
    s.set_player_mana_pool(0, "");
    s.game_mut().state.players[0]
        .mana_pool
        .add(&managym::state::mana::Mana::parse("RR"), None);
    s.game_mut().scenario_refresh_priority().unwrap();

    activate(&mut s, suitor, 0);
    assert!(!inspect::offered_targets(&s).contains(&Target::Permanent(suitor)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    let pending = s.clone();
    settle(&mut s);
    assert_eq!(s.game().characteristics(suitor).power, 4);
    assert_eq!(s.game().characteristics(ogre).power, 3);
    assert_eq!(s.game().characteristics(giant).power, 3);

    // With its only target gone, the ability does nothing (CR 608.2b).
    let mut s = pending;
    let card = inspect::card_of(&s, ogre);
    move_card(&mut s, card, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    settle(&mut s);
    assert_eq!(s.game().characteristics(suitor).power, 3);
}

#[test]
fn vampire_slayer_destroys_a_vampire_it_damages_in_combat() {
    let mut s = five_color_setup(&["Vampire Slayer", "Olivia, Crimson Bride"]);
    let slayer = s.force_permanent_on_battlefield(0, "Vampire Slayer");
    let olivia = s.force_permanent_on_battlefield(1, "Olivia, Crimson Bride");
    let olivia_card = inspect::card_of(&s, olivia);
    clear_summoning_sickness(&mut s, slayer);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    play::attack_with(&mut s, slayer);
    s.advance_to_step(StepKind::DeclareBlockers);
    s.declare_block();
    s.advance_to_step(StepKind::CombatDamage);
    settle(&mut s);
    assert_eq!(
        zone_of(&s, olivia_card),
        Some(ZoneType::Graveyard),
        "two damage to a 3/4 Vampire, then destroyed"
    );
}

/// Vampire Slayer, under player 0, bites player 1's `victim`.
fn slayer_bites(victim: &str) -> (Scenario, ObjectId) {
    let mut s = five_color_setup(&["Vampire Slayer", "Bite Down", victim]);
    s.force_permanent_on_battlefield(0, "Vampire Slayer");
    let victim_permanent = s.force_permanent_on_battlefield(1, victim);
    let victim_card = inspect::card_of(&s, victim_permanent);
    let spell = game::force_new_card_in_hand(&mut s, 0, "Bite Down");
    play::cast_card(&mut s, spell);
    s.choose_target_named("Vampire Slayer");
    s.choose_target_named(victim);
    settle(&mut s);
    (s, victim_card)
}

#[test]
fn vampire_slayer_destroys_a_vampire_it_damages_outside_combat() {
    let (s, vampire) = slayer_bites("Dominating Vampire");
    assert_eq!(zone_of(&s, vampire), Some(ZoneType::Graveyard));

    let (s, giant) = slayer_bites("Hill Giant");
    let giant = permanent_of(&s, giant).expect("a damaged non-Vampire survives");
    assert_eq!(s.game().state.permanents[giant].as_ref().unwrap().damage, 2);
}

/// Dominating Vampire entering beside `vampires` other Restless Bloodseekers,
/// stopped at its target choice; player 1 controls Llanowar Elves and Gray Ogre.
fn dominating_vampire_enters(vampires: usize) -> (Scenario, PermanentId, PermanentId) {
    let mut s = five_color_setup(&[
        "Dominating Vampire",
        "Restless Bloodseeker",
        "Llanowar Elves",
        "Gray Ogre",
    ]);
    for _ in 0..vampires {
        s.force_permanent_on_battlefield(0, "Restless Bloodseeker");
    }
    let elves = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    play::enter_until_target(&mut s, "Dominating Vampire");
    (s, elves, ogre)
}

#[test]
fn dominating_vampire_steals_a_creature_within_its_vampire_count() {
    let (s, elves, ogre) = dominating_vampire_enters(0);
    let offered = inspect::offered_targets(&s);
    assert!(offered.contains(&Target::Permanent(elves)));
    assert!(
        !offered.contains(&Target::Permanent(ogre)),
        "mana value 3 > one Vampire"
    );

    let (mut s, _, ogre) = dominating_vampire_enters(2);
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let stolen = s.game().state.permanents[ogre].as_ref().unwrap();
    assert_eq!(stolen.controller, PlayerId(0));
    assert!(!stolen.tapped);
    assert!(inspect::keywords(&s, ogre).has(managym::state::card::Keyword::Haste));

    let seeker = s.battlefield_permanents_named(0, "Restless Bloodseeker")[0];
    let card = card_of(&s, seeker);
    move_card(&mut s, card, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(
        permanent(&s, ogre).controller,
        PlayerId(0),
        "a smaller Vampire count doesn't end control after resolution"
    );

    s.advance_to_active_step(1, StepKind::Upkeep);
    let returned = s.game().state.permanents[ogre].as_ref().unwrap();
    assert_eq!(returned.controller, PlayerId(1));
}

#[test]
fn dominating_vampire_offers_each_legal_creature_including_folded_copies() {
    let (s, elves, ogre) = dominating_vampire_enters(2);
    let seekers = s.battlefield_permanents_named(0, "Restless Bloodseeker");
    let source = s.battlefield_permanents_named(0, "Dominating Vampire")[0];
    let representatives = [seekers[0], source, elves, ogre].map(Target::Permanent);
    assert_eq!(inspect::offered_targets(&s), representatives);
    assert_eq!(
        s.game().action_aliases(),
        &[(0, inspect::card_of(&s, seekers[1]))]
    );
}

#[test]
fn dominating_vampire_loses_a_target_whose_mana_value_outgrows_its_vampires() {
    let (mut s, _, ogre) = dominating_vampire_enters(2);
    assert!(s.choose_target(Target::Permanent(ogre)));
    let seeker = s.battlefield_permanents_named(0, "Restless Bloodseeker")[0];
    let card = inspect::card_of(&s, seeker);
    move_card(&mut s, card, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    settle(&mut s);
    let ogre = s.game().state.permanents[ogre].as_ref().unwrap();
    assert_eq!(
        ogre.controller,
        PlayerId(1),
        "two Vampires no longer reach mana value 3"
    );
}

/// Gift of Fangs attached to player 0's `creature`.
fn fanged(creature: &str) -> (Scenario, PermanentId) {
    let mut s = five_color_setup(&["Gift of Fangs", creature, "Hill Giant"]);
    let wearer = s.force_permanent_on_battlefield(0, creature);
    let aura = s.force_permanent_on_battlefield(0, "Gift of Fangs");
    let card = inspect::card_of(&s, wearer);
    s.game_mut().state.permanents[aura]
        .as_mut()
        .unwrap()
        .attached_to = Some(AttachmentTarget::Permanent(card));
    s.game_mut().scenario_refresh_priority().unwrap();
    (s, wearer)
}

#[test]
fn gift_of_fangs_pumps_a_vampire_and_shrinks_anything_else() {
    let (s, seeker) = fanged("Restless Bloodseeker");
    assert_eq!(s.game().characteristics(seeker).pt(), (3, 5));

    let (mut s, giant) = fanged("Hill Giant");
    assert_eq!(s.game().characteristics(giant).pt(), (1, 1));
    // Becoming a Vampire in layer 4 flips the layer 7c effect (CR 613.8).
    game::until_end_of_turn(
        &mut s,
        giant,
        managym::state::effect::Modification::AddSubtypes(vec!["Vampire".into()]),
    );
    assert_eq!(s.game().characteristics(giant).pt(), (5, 5));
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(s.game().characteristics(giant).pt(), (1, 1));
}

#[test]
fn gift_of_fangs_kills_a_two_toughness_non_vampire() {
    let mut s = five_color_setup(&["Gift of Fangs", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = inspect::card_of(&s, ogre);
    play::cast(&mut s, "Gift of Fangs");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

/// Circle of Confinement exiling player 1's `exiled`, then player 1's main
/// phase with exactly one color of mana, `pool`, and `cast` in hand.
fn confined(exiled: &str, cast: &str, pool: &str) -> (Scenario, ObjectId, ObjectId) {
    let mut s = five_color_setup(&["Circle of Confinement", exiled, cast, "Hill Giant"]);
    let victim = s.force_permanent_on_battlefield(1, exiled);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let victim_card = inspect::card_of(&s, victim);
    let circle = play::enter_until_target(&mut s, "Circle of Confinement");
    let offered = inspect::offered_targets(&s);
    assert!(
        !offered.contains(&Target::Permanent(giant)),
        "mana value 4 is too high"
    );
    assert!(s.choose_target(Target::Permanent(victim)));
    settle(&mut s);
    assert_eq!(zone_of(&s, victim_card), Some(ZoneType::Exile));
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, pool);
    let spell = game::force_new_card_in_hand(&mut s, 1, cast);
    let circle = now(&s, circle);
    (s, circle, spell)
}

#[test]
fn circle_of_confinement_gains_life_when_the_exiled_vampires_namesake_is_cast() {
    let (mut s, _, spell) = confined("Dominating Vampire", "Dominating Vampire", "RRR");
    play::cast_card(&mut s, spell);
    assert_eq!(
        s.game().state.stack_objects.len(),
        2,
        "the spell and Circle's trigger"
    );
    play::resolve_top(&mut s);
    s.assert_life(0, 22);
}

#[test]
fn circle_of_confinement_ignores_other_names_and_non_vampires() {
    let (mut s, _, spell) = confined("Dominating Vampire", "Restless Bloodseeker", "BB");
    play::cast_card(&mut s, spell);
    assert_eq!(s.game().state.stack_objects.len(), 1, "a different name");

    let (mut s, circle, spell) = confined("Gray Ogre", "Gray Ogre", "RRR");
    play::cast_card(&mut s, spell);
    assert_eq!(s.game().state.stack_objects.len(), 1, "not a Vampire");
    settle(&mut s);

    // Leaving the battlefield returns the exiled card.
    let exiled = inspect::find_owned_card_off_battlefield(&s, 1, "Gray Ogre");
    assert_eq!(zone_of(&s, exiled), Some(ZoneType::Exile));
    play::move_and_settle(&mut s, circle, ZoneType::Graveyard);
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 2);
}

#[test]
fn circle_of_confinement_returns_a_fresh_object_without_counters_or_attachments() {
    let mut s = five_color_setup(&[
        "Circle of Confinement",
        "Gray Ogre",
        "Pacifism",
        "Bramble Armor",
        "Disenchant",
    ]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let old = card_of(&s, ogre);
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    let aura = cast(&mut s, "Pacifism");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(
        permanent(&s, permanent_of(&s, aura).unwrap()).attached_to,
        Some(AttachmentTarget::Permanent(old))
    );
    let equipment = s.force_permanent_on_battlefield(1, "Bramble Armor");
    let armor = card_of(&s, equipment);
    s.game_mut().state.permanents[equipment]
        .as_mut()
        .unwrap()
        .attached_to = Some(AttachmentTarget::Permanent(old));

    let circle = play::enter_until_target(&mut s, "Circle of Confinement");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, old), Some(ZoneType::Exile));
    let exiled = now(&s, old);
    assert_ne!(old, exiled);
    assert_eq!(zone_of(&s, aura), Some(ZoneType::Graveyard));
    assert_eq!(permanent(&s, equipment).attached_to, None);

    let circle = permanent_of(&s, circle).unwrap();
    cast(&mut s, "Disenchant");
    assert!(s.choose_target(Target::Permanent(circle)));
    spend_colorless(&mut s);
    settle(&mut s);

    let returned = now(&s, old);
    assert_ne!(returned, old);
    assert_ne!(returned, exiled);
    let returned = only(&s, 1, "Gray Ogre");
    assert_eq!(counters(&s, returned), 0);
    assert_eq!(s.game().characteristics(returned).pt(), (2, 2));
    assert_eq!(card_of(&s, equipment), armor);
    assert_eq!(permanent(&s, equipment).attached_to, None);
}

#[test]
fn circle_of_confinement_does_not_exile_when_destroyed_in_response() {
    let mut s = five_color_setup(&["Circle of Confinement", "Gray Ogre", "Disenchant"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let victim = card_of(&s, ogre);
    let circle = play::enter_until_target(&mut s, "Circle of Confinement");
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert_eq!(s.game().state.stack_objects.len(), 1);
    let circle_id = permanent_of(&s, circle).unwrap();
    s.pass_priority(); // the trigger was placed while player 1 held priority
    cast(&mut s, "Disenchant");
    assert!(s.choose_target(Target::Permanent(circle_id)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, circle), Some(ZoneType::Graveyard));
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);
    assert_eq!(now(&s, victim), victim, "the creature never changed zones");
    assert_eq!(zone_of(&s, victim), Some(ZoneType::Battlefield));
}

#[test]
fn circle_of_confinement_exiles_a_token_but_cannot_return_it() {
    let mut s = five_color_setup(&[
        "Circle of Confinement",
        "Resolute Reinforcements",
        "Disenchant",
    ]);
    move_from_library(&mut s, 1, "Resolute Reinforcements", ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    settle(&mut s);
    let soldier = only(&s, 1, "Soldier Token");
    let token = card_of(&s, soldier);
    assert!(observed(&s, soldier).is_token);

    let circle = play::enter_until_target(&mut s, "Circle of Confinement");
    assert!(s.choose_target(Target::Permanent(soldier)));
    resolve_top(&mut s);
    assert_eq!(s.zone_size(1, ZoneType::Exile), 0);
    assert!(s.game().state.permanents[soldier].is_none());
    assert!(s.drain_events().iter().any(|event| matches!(
        event,
        GameEvent::CardMoved {
            departed: Some(departed),
            from: Some(ZoneType::Battlefield),
            to: ZoneType::Exile,
            ..
        } if *departed == token
    )));

    let circle_id = permanent_of(&s, circle).unwrap();
    cast(&mut s, "Disenchant");
    assert!(s.choose_target(Target::Permanent(circle_id)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, circle), Some(ZoneType::Graveyard));
    assert!(s
        .battlefield_permanents_named(1, "Soldier Token")
        .is_empty());
}

/// Each Circle answers only for the card it exiled (CR 607.2a).
#[test]
fn two_circles_each_watch_their_own_exiled_vampire() {
    let mut s = five_color_setup(&[
        "Circle of Confinement",
        "Dominating Vampire",
        "Restless Bloodseeker",
    ]);
    for victim in ["Dominating Vampire", "Restless Bloodseeker"] {
        let victim = s.force_permanent_on_battlefield(1, victim);
        play::enter_until_target(&mut s, "Circle of Confinement");
        assert!(s.choose_target(Target::Permanent(victim)));
        settle(&mut s);
    }
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "RRR");
    let spell = game::force_new_card_in_hand(&mut s, 1, "Dominating Vampire");
    play::cast_card(&mut s, spell);
    assert_eq!(
        s.game().state.stack_objects.len(),
        2,
        "the spell and one Circle's trigger"
    );
    settle(&mut s);
    s.assert_life(0, 22);
}

fn blood_count(s: &Scenario, player: usize) -> usize {
    s.battlefield_permanents_named(player, "Blood Token").len()
}

#[test]
fn odric_counts_each_listed_keyword_once_among_your_creatures() {
    use managym::state::{
        card::{Keyword, Keywords},
        effect::Modification,
    };
    let mut s = five_color_setup(&[
        "Odric, Blood-Cursed",
        "Falkenrath Forebear",
        "Olivia, Crimson Bride",
        "Halana and Alena, Partners",
        "Llanowar Elves",
    ]);
    // Flying (twice), haste, reach and first strike.
    s.force_permanent_on_battlefield(0, "Falkenrath Forebear");
    s.force_permanent_on_battlefield(0, "Olivia, Crimson Bride");
    s.force_permanent_on_battlefield(0, "Halana and Alena, Partners");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    // An opponent's keyword and an unlisted keyword count for nothing.
    let theirs = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    game::until_end_of_turn(
        &mut s,
        theirs,
        Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
    );
    game::until_end_of_turn(
        &mut s,
        elves,
        Modification::AddKeywords(Keywords::of(&[Keyword::Vigilance, Keyword::Defender])),
    );
    play::enter_and_settle(&mut s, "Odric, Blood-Cursed");
    assert_eq!(
        blood_count(&s, 0),
        5,
        "flying, first strike, haste, reach, vigilance"
    );
}

#[test]
fn odric_counts_hexproof_from_a_quality_as_hexproof_once() {
    let odric_beside = |knights: &[&str]| {
        let mut s =
            five_color_setup(&["Odric, Blood-Cursed", "Knight of Grace", "Knight of Malice"]);
        for knight in knights {
            s.force_permanent_on_battlefield(0, knight);
        }
        play::enter_and_settle(&mut s, "Odric, Blood-Cursed");
        blood_count(&s, 0)
    };
    assert_eq!(
        odric_beside(&["Knight of Grace"]),
        2,
        "first strike, hexproof"
    );
    assert_eq!(
        odric_beside(&["Knight of Grace", "Knight of Malice"]),
        2,
        "two qualities are one hexproof"
    );
}

/// Player 0's upkeep after the next turn, its triggers resolved.
fn next_upkeep(s: &mut Scenario) {
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Upkeep);
    settle(s);
}

#[test]
fn edgar_pumps_other_vampires_and_returns_as_his_coffin() {
    let mut s = five_color_setup(&["Edgar, Charmed Groom", "Restless Bloodseeker"]);
    let edgar = s.force_permanent_on_battlefield(0, "Edgar, Charmed Groom");
    let seeker = s.force_permanent_on_battlefield(0, "Restless Bloodseeker");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(s.game().characteristics(edgar).pt(), (4, 4));
    assert_eq!(s.game().characteristics(seeker).pt(), (2, 4));

    let card = inspect::card_of(&s, edgar);
    play::move_and_settle(&mut s, card, ZoneType::Graveyard);
    let coffin = s.battlefield_permanents_named(0, "Edgar Markov's Coffin");
    assert_eq!(coffin.len(), 1, "returned transformed");
    assert_eq!(s.game().characteristics(seeker).pt(), (1, 3));
}

#[test]
fn edgars_death_trigger_cannot_return_a_single_faced_copy() {
    let mut s = five_color_setup(&["Edgar, Charmed Groom", "Clone"]);
    let edgar = s.force_permanent_on_battlefield(1, "Edgar, Charmed Groom");
    let clone = play::cast_clone_as(&mut s, edgar);
    let copy = permanent_of(&s, clone).unwrap();
    assert_eq!(name(&s, copy), "Edgar, Charmed Groom");
    let copy = card_of(&s, copy);
    move_card(&mut s, copy, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [StackObject::TriggeredAbility(_)]
    ));
    settle(&mut s);
    assert_eq!(zone_of(&s, copy), Some(ZoneType::Graveyard));
    assert_eq!(current_object(&s, copy).name, "Clone");
}

/// "Under its owner's control": Edgar stolen by Involuntary Employment and
/// dying on the thief's side returns to the player who owns it.
#[test]
fn edgar_returns_to_its_owner_after_dying_under_an_opponents_control() {
    let mut s = five_color_setup(&["Edgar, Charmed Groom", "Involuntary Employment"]);
    let edgar = s.force_permanent_on_battlefield(0, "Edgar, Charmed Groom");
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "RRRR");
    let spell = game::force_new_card_in_hand(&mut s, 1, "Involuntary Employment");
    play::cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(edgar)));
    settle(&mut s);
    assert_eq!(
        s.game().state.permanents[edgar]
            .as_ref()
            .unwrap()
            .controller,
        PlayerId(1),
        "stolen"
    );

    let card = inspect::card_of(&s, edgar);
    play::move_and_settle(&mut s, card, ZoneType::Graveyard);
    assert_eq!(
        s.battlefield_permanents_named(0, "Edgar Markov's Coffin")
            .len(),
        1,
        "returned under its owner's control"
    );
    assert!(s
        .battlefield_permanents_named(1, "Edgar Markov's Coffin")
        .is_empty());
}

#[test]
fn edgar_markovs_coffin_makes_vampires_and_transforms_on_the_third_counter() {
    let mut s = five_color_setup(&["Edgar, Charmed Groom"]);
    let edgar = s.force_permanent_on_battlefield(0, "Edgar, Charmed Groom");
    let card = inspect::card_of(&s, edgar);
    play::move_and_settle(&mut s, card, ZoneType::Graveyard);
    let coffin = s.battlefield_permanents_named(0, "Edgar Markov's Coffin")[0];
    game::set_counters(&mut s, coffin, CounterKind::Charge, 1);

    for upkeep in 1..=2 {
        next_upkeep(&mut s);
        let counters = inspect::counters_of(&s, coffin, CounterKind::Bloodline);
        assert_eq!(counters, upkeep);
        assert_eq!(
            s.battlefield_permanents_named(0, "Vampire Token").len(),
            upkeep as usize
        );
    }
    let token = s.battlefield_permanents_named(0, "Vampire Token")[0];
    let view = s.game().characteristics(token);
    assert_eq!(view.pt(), (1, 1));
    assert!(view.keywords.has(managym::state::card::Keyword::Lifelink));

    next_upkeep(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Vampire Token").len(), 3);
    assert_eq!(
        s.game().characteristics(coffin).name,
        "Edgar, Charmed Groom"
    );
    assert_eq!(inspect::counters_of(&s, coffin, CounterKind::Bloodline), 0);
    assert_eq!(
        inspect::counters_of(&s, coffin, CounterKind::Charge),
        1,
        "only the bloodline counters are removed"
    );
}

// ---------------------------------------------------------------------------
// Blood makers and sacrifice payoffs
// ---------------------------------------------------------------------------

/// Resolve the stack, choosing `target` whenever it is offered.
fn settle_targeting(s: &mut Scenario, target: Target) {
    for _ in 0..50 {
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(target), "{target:?} offered");
        } else if s.action_space().kind == ActionSpaceKind::Priority
            && s.game().state.stack_objects.is_empty()
            && s.game().state.suspended_decision.is_none()
        {
            return;
        } else {
            let index = s
                .action_space()
                .actions
                .iter()
                .position(|a| matches!(a, Action::PassPriority { .. } | Action::Decline { .. }))
                .unwrap_or(0);
            s.step_action(index);
        }
    }
    panic!("resolution did not settle")
}

/// Player 0 sacrifices `token` through its own ability, discarding a fresh
/// Llanowar Elves, and leaves the triggers waiting.
fn sacrifice_blood(s: &mut Scenario, token: PermanentId) {
    let discard = game::force_new_card_in_hand(s, 0, "Llanowar Elves");
    s.set_player_mana_pool(0, "C");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(s, token, 0);
    select_card(s, discard);
}

#[test]
fn syphon_essence_counters_a_creature_spell_but_not_an_instant() {
    let mut s = five_color_setup(&["Syphon Essence", "Gray Ogre", "Lightning Bolt"]);
    s.set_player_mana_pool(0, "RRR");
    let ogre = play::cast(&mut s, "Gray Ogre");
    s.set_player_mana_pool(0, "R");
    play::cast(&mut s, "Lightning Bolt");
    play::target_opponent(&mut s);
    s.set_player_mana_pool(0, "UUU");
    play::cast(&mut s, "Syphon Essence");
    assert_eq!(
        inspect::offered_targets(&s).len(),
        1,
        "the creature spell, never the instant"
    );
    s.step_action(0);
    resolve_top_and_settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
    assert_eq!(blood_count(&s, 0), 1);
    s.assert_life(1, 17);
}

// Release notes: vow/blood #4 (CR 608.2b)
#[test]
fn blood_from_a_targeted_spell_requires_at_least_one_legal_target() {
    let mut s = five_color_setup(&["Grisly Ritual", "Gray Ogre", "Sol Ring"]);
    let ritual = force_new_card_in_hand(&mut s, 0, "Grisly Ritual");
    assert!(!castable(&mut s, ritual), "a required target is missing");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    assert!(castable(&mut s, ritual));
    let victim = card_of(&s, ogre);

    let mut single = s.clone();
    cast_card(&mut single, ritual);
    assert!(single.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut single);
    move_card(&mut single, victim, ZoneType::Hand);
    settle(&mut single);
    assert_eq!(zone_of(&single, ritual), Some(ZoneType::Graveyard));
    assert_eq!(blood_count(&single, 0), 0);

    // VOW has no Blood-making spell with two required targets. Add a second
    // clause so this cast can exercise partial resolution with the same effect.
    let effects = s.game_mut().state[ritual]
        .spell_effects
        .effects_mut()
        .unwrap();
    effects[0] = Effect::TargetClause {
        requirement: Box::new(TargetRequirement::one(TargetSpec::permanent(
            CardPredicate::creature_or_planeswalker(),
        ))),
        effects: vec![Effect::destroy(ObjectSelector::ClauseTarget(0))],
    };
    effects.push(Effect::TargetClause {
        requirement: Box::new(TargetRequirement::one(TargetSpec::permanent(
            CardPredicate::card_type(CardType::Artifact),
        ))),
        effects: vec![Effect::tap(ObjectSelector::ClauseTarget(1))],
    });
    assert!(!castable(&mut s, ritual), "one of two targets is missing");
    let ring = s.force_permanent_on_battlefield(1, "Sol Ring");
    cast_card(&mut s, ritual);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(ring)));
    spend_colorless(&mut s);
    move_card(&mut s, victim, ZoneType::Hand);
    settle(&mut s);
    assert_eq!(zone_of(&s, victim), Some(ZoneType::Hand));
    assert!(inspect::tapped(&s, ring));
    assert_eq!(
        blood_count(&s, 0),
        2,
        "one legal target lets the spell resolve"
    );
}

fn resolve_top_and_settle(s: &mut Scenario) {
    play::resolve_top(s);
    settle(s);
}

/// Each sacrificed Blood token feeds Gluttonous Guest; Blood Hypnotist's
/// "one or more" trigger fires only for the turn's first.
#[test]
fn gluttonous_guest_gains_per_blood_and_blood_hypnotist_once_a_turn() {
    let mut s = five_color_setup(&[
        "Gluttonous Guest",
        "Blood Hypnotist",
        "Anje, Maid of Dishonor",
        "Gray Ogre",
        "Hill Giant",
        "Llanowar Elves",
    ]);
    play::enter_and_settle(&mut s, "Gluttonous Guest");
    s.force_permanent_on_battlefield(0, "Blood Hypnotist");
    let anje = s.force_permanent_on_battlefield(0, "Anje, Maid of Dishonor");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let first = inspect::permanent_named(&s, "Blood Token");
    let second = blood(&mut s, 0);
    settle(&mut s);

    sacrifice_blood(&mut s, first);
    settle_targeting(&mut s, Target::Permanent(ogre));
    s.assert_life(0, 21);
    assert_eq!(cant_block_sources(&s, ogre), [None]);

    s.set_player_mana_pool(0, "CC");
    let second = card_of(&s, second);
    activate(&mut s, anje, 0);
    select_card(&mut s, second);
    assert_eq!(
        s.action_space().kind,
        ActionSpaceKind::Priority,
        "no second Hypnotist target"
    );
    settle(&mut s);
    s.assert_life(0, 24);
    s.assert_life(1, 18);
    assert!(cant_block_sources(&s, giant).is_empty());
}

#[test]
fn sanguine_statuette_may_become_a_hasty_vampire_when_blood_is_sacrificed() {
    let mut s = five_color_setup(&["Sanguine Statuette", "Llanowar Elves"]);
    play::enter_and_settle(&mut s, "Sanguine Statuette");
    let statuette = inspect::permanent_named(&s, "Sanguine Statuette");
    let token = inspect::permanent_named(&s, "Blood Token");
    sacrifice_blood(&mut s, token);
    play::pass_until(&mut s, ActionSpaceKind::Modal);

    let mut declined = play::fork_stepping(&s, 1);
    settle(&mut declined);
    assert!(!declined.game().characteristics(statuette).is_creature());

    play::choose_mode(&mut s, 0);
    settle(&mut s);
    let view = s.game().characteristics(statuette);
    assert_eq!((view.power, view.toughness), (3, 3));
    assert!(view.has_subtype("Vampire"));
    assert!(inspect::keywords(&s, statuette).has(managym::state::card::Keyword::Haste));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(
        !s.game().characteristics(statuette).is_creature(),
        "only until end of turn"
    );
}

#[test]
fn sanguine_statuette_repeated_animation_resets_base_size_but_not_modifiers() {
    let mut s = five_color_setup(&["Sanguine Statuette", "Llanowar Elves"]);
    let statuette = s.force_permanent_on_battlefield(0, "Sanguine Statuette");
    let first = blood(&mut s, 0);
    let second = blood(&mut s, 0);
    sacrifice_blood(&mut s, first);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(s.game().characteristics(statuette).pt(), (3, 3));

    until_end_of_turn(&mut s, statuette, Modification::pump(-2, -2));
    assert_eq!(s.game().characteristics(statuette).pt(), (1, 1));
    until_end_of_turn(
        &mut s,
        statuette,
        Modification::SetBasePt {
            power: Some(5),
            toughness: Some(5),
        },
    );
    assert_eq!(s.game().characteristics(statuette).pt(), (3, 3));

    sacrifice_blood(&mut s, second);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(s.game().characteristics(statuette).pt(), (1, 1));
}

#[test]
fn sanguine_statuette_replaces_a_prior_creature_type_with_vampire() {
    let mut s = five_color_unfunded_setup(&[
        "Sanguine Statuette",
        "Relm's Sketching",
        "The Mechanist, Aerial Artisan",
        "Llanowar Elves",
    ]);
    let original = s.force_permanent_on_battlefield(1, "Sanguine Statuette");
    let mechanist = s.force_permanent_on_battlefield(0, "The Mechanist, Aerial Artisan");
    clear_summoning_sickness(&mut s, mechanist);

    s.set_player_mana_pool(0, "CCUU");
    cast(&mut s, "Relm's Sketching");
    assert!(s.choose_target(Target::Permanent(original)));
    settle(&mut s);
    let statuette = inspect::permanent_named(&s, "Sanguine Statuette");
    let blood = inspect::permanent_named(&s, "Blood Token");

    activate(&mut s, mechanist, 0);
    assert!(s.choose_target(Target::Permanent(statuette)));
    settle(&mut s);
    assert!(s.game().characteristics(statuette).has_subtype("Construct"));

    sacrifice_blood(&mut s, blood);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    settle(&mut s);
    let view = s.game().characteristics(statuette);
    assert!(view.types.is_artifact() && view.types.is_creature());
    assert_eq!(view.pt(), (3, 3));
    assert!(view.keywords.has(Keyword::Haste));
    assert!(view.has_subtype("Vampire") && !view.has_subtype("Construct"));
}

#[test]
fn bloodcrazed_socialite_grows_by_sacrificing_blood_as_it_attacks() {
    let mut s = five_color_setup(&["Bloodcrazed Socialite"]);
    play::enter_and_settle(&mut s, "Bloodcrazed Socialite");
    let socialite = inspect::permanent_named(&s, "Bloodcrazed Socialite");

    let mut kept = s.clone();
    attack_and_settle(&mut kept, &[socialite]);
    let declined = kept.game().characteristics(socialite);
    assert_eq!(blood_count(&kept, 0), 1, "the sacrifice is optional");
    assert_eq!((declined.power, declined.toughness), (3, 3));

    clear_summoning_sickness(&mut s, socialite);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    play::attack_with(&mut s, socialite);
    play::resolve_top(&mut s);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    settle(&mut s);
    assert_eq!(blood_count(&s, 0), 0);
    let view = s.game().characteristics(socialite);
    assert_eq!((view.power, view.toughness), (5, 5));
}

#[test]
fn bloodvial_purveyor_feeds_casters_and_feasts_on_their_blood() {
    let mut s = five_color_setup(&[
        "Bloodvial Purveyor",
        "Gray Ogre",
        "Ajani, Caller of the Pride",
    ]);
    let purveyor = s.force_permanent_on_battlefield(0, "Bloodvial Purveyor");
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "RRR");
    let spell = game::force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    play::cast_card(&mut s, spell);
    settle(&mut s);
    assert_eq!(blood_count(&s, 1), 1, "that player creates the Blood");
    assert_eq!(blood_count(&s, 0), 0);

    blood(&mut s, 1);
    blood(&mut s, 0);
    s.advance_to_active_step(0, StepKind::Main);
    let walker = s.force_permanent_on_battlefield(1, "Ajani, Caller of the Pride");
    set_counters(&mut s, walker, CounterKind::Loyalty, 4);
    clear_summoning_sickness(&mut s, purveyor);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    for defender in [
        AttackTarget::Player(PlayerId(1)),
        AttackTarget::Permanent(card_of(&s, walker)),
    ] {
        let mut branch = s.clone();
        choose(&mut branch, |action| {
            matches!(action, Action::DeclareAttacker { permanent, attack: Some(target), .. }
                if *permanent == purveyor && *target == defender)
        });
        settle(&mut branch);
        assert_eq!(attack_target(&branch, purveyor), Some(defender));
        assert_eq!(branch.game().characteristics(purveyor).pt(), (7, 6));
    }
}

/// Bloodcaster bleeds for nontoken deaths, and creating the fifth Blood
/// token flips it once even when two tokens arrive together.
#[test]
fn voldaren_bloodcaster_bleeds_for_nontoken_deaths_and_flips_at_five_blood() {
    let mut s = five_color_setup(&[
        "Voldaren Bloodcaster",
        "Gray Ogre",
        "Vampire's Kiss",
        "Lightning Bolt",
    ]);
    let caster = s.force_permanent_on_battlefield(0, "Voldaren Bloodcaster");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    play::bolt(&mut s, ogre);
    settle(&mut s);
    assert_eq!(blood_count(&s, 0), 1, "a nontoken creature died");

    let token = s
        .game_mut()
        .create_token("token.vampire_1_1_wb_lifelink", PlayerId(0))
        .unwrap();
    settle(&mut s);
    play::bolt(&mut s, token);
    settle(&mut s);
    assert_eq!(blood_count(&s, 0), 1, "a token creature died");

    for _ in 0..3 {
        blood(&mut s, 0);
        settle(&mut s);
    }
    assert_eq!(blood_count(&s, 0), 4);
    assert_eq!(
        s.game().characteristics(caster).name,
        "Voldaren Bloodcaster"
    );
    s.set_player_mana_pool(0, "BB");
    play::cast(&mut s, "Vampire's Kiss");
    play::target_opponent(&mut s);
    resolve_top_and_settle(&mut s);
    assert_eq!(blood_count(&s, 0), 6);
    assert_eq!(
        s.game().characteristics(caster).name,
        "Bloodbat Summoner",
        "two triggers flip it once (CR 701.27f)"
    );
}

#[test]
fn voldaren_bloodcaster_checks_five_blood_at_trigger_and_resolution() {
    let mut s = five_color_setup(&["Voldaren Bloodcaster", "Voldaren Epicure"]);
    let caster = s.force_permanent_on_battlefield(0, "Voldaren Bloodcaster");
    let blood_to_spend = blood(&mut s, 0);
    blood(&mut s, 0);
    blood(&mut s, 0);
    for count in [4, 5] {
        cast_paid(&mut s, "Voldaren Epicure");
        resolve_top(&mut s);
        resolve_top(&mut s);
        assert_eq!(blood_count(&s, 0), count);
        assert_eq!(stack_len(&s), usize::from(count == 5));
        assert_eq!(name(&s, caster), "Voldaren Bloodcaster");
    }
    // Pay for a Blood activation while the transform trigger is waiting.
    let discard = force_new_card_in_hand(&mut s, 0, "Island");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, blood_to_spend, 0);
    select_card(&mut s, discard);
    spend_colorless(&mut s);
    assert_eq!(zone_of(&s, discard), Some(ZoneType::Graveyard));
    assert_eq!(blood_count(&s, 0), 4);
    assert_eq!(stack_len(&s), 2);
    settle(&mut s);
    assert_eq!(name(&s, caster), "Voldaren Bloodcaster");
}

/// A copied permanent spell that resolves as a Blood token was not created
/// (CR 111.12, 608.3f), so it leaves Bloodcaster alone; a Blood that Vampire's
/// Kiss creates then flips it. The probe gives Fire Lord Azula's copy of
/// Invasion Reinforcements the Blood subtype, as a copied Clone copying an
/// animated Blood would have.
#[test]
fn voldaren_bloodcaster_ignores_a_spell_copy_that_becomes_a_blood_token() {
    use managym::state::{card::CardType, effect::CopyException, game_object::ObjectKind};
    let mut s = five_color_setup(&[
        "Voldaren Bloodcaster",
        "Fire Lord Azula",
        "Invasion Reinforcements",
        "Vampire's Kiss",
    ]);
    let caster = s.force_permanent_on_battlefield(0, "Voldaren Bloodcaster");
    let azula = s.force_permanent_on_battlefield(0, "Fire Lord Azula");
    clear_summoning_sickness(&mut s, azula);
    for _ in 0..4 {
        blood(&mut s, 0);
        settle(&mut s);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    play::attack_with(&mut s, azula);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.set_player_mana_pool(0, "1W");
    play::cast(&mut s, "Invasion Reinforcements");
    play::spend_colorless(&mut s);
    play::resolve_top(&mut s);
    let Some(StackObject::Spell(copy)) = s.game().state.stack_objects.last().cloned() else {
        panic!("Azula's copy is on top of the stack");
    };
    s.game_mut().state[copy.object].apply_copy_exceptions(&[
        CopyException::AddTypes(vec![CardType::Artifact]),
        CopyException::AddSubtypes(vec!["Blood".into()]),
    ]);
    play::resolve_top(&mut s);
    settle(&mut s);
    let copies = s.battlefield_permanents_named(0, "Invasion Reinforcements");
    let card_of = inspect::card_of;
    let token_copy = copies
        .iter()
        .copied()
        .find(|&id| s.game().state[card_of(&s, id)].kind() == ObjectKind::Token)
        .expect("the copy entered as a token");
    assert!(s.game().characteristics(token_copy).has_subtype("Blood"));
    assert_eq!(blood_count(&s, 0), 4, "five Blood tokens with the copy");
    assert_eq!(
        s.game().characteristics(caster).name,
        "Voldaren Bloodcaster",
        "a resolving spell copy is not a creation"
    );

    play::resolve_everything(&mut s);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "BB");
    play::cast(&mut s, "Vampire's Kiss");
    play::target_opponent(&mut s);
    resolve_top_and_settle(&mut s);
    assert_eq!(
        s.game().characteristics(caster).name,
        "Bloodbat Summoner",
        "a created Blood flips it"
    );
}

#[test]
fn bloodbat_summoner_turns_a_blood_token_into_a_lasting_bat() {
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Voldaren Bloodcaster", "Llanowar Elves"]);
    let summoner = s.force_permanent_on_battlefield(0, "Voldaren Bloodcaster");
    s.game_mut()
        .transform_permanent(summoner, TransformCause::Instruction);
    let token = blood(&mut s, 0);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    settle_targeting(&mut s, Target::Permanent(token));
    let view = s.game().characteristics(token);
    assert_eq!((view.power, view.toughness), (2, 2));
    assert!(view.has_subtype("Bat"));
    assert!(view.has_subtype("Blood"));
    assert!(view.types.is_artifact());
    let keywords = inspect::keywords(&s, token);
    assert!(keywords.has(Keyword::Flying) && keywords.has(Keyword::Haste));

    s.advance_to_active_step(1, StepKind::Main);
    assert!(
        s.game().characteristics(token).is_creature(),
        "no duration: it stays a Bat"
    );
    s.advance_to_active_step(0, StepKind::Main);
    let held = hand(&s, 0).len();
    sacrifice_blood(&mut s, token);
    settle(&mut s);
    assert!(s.game().state.permanents[token].is_none());
    assert_eq!(
        hand(&s, 0).len(),
        held + 1,
        "discard the added card, then draw"
    );
}

#[test]
fn lacerate_flesh_makes_blood_from_excess_damage() {
    for (victim, damage, expected) in [
        ("Gray Ogre", 0, 2),
        ("Craw Wurm", 0, 0),
        ("Hill Giant", 2, 3),
    ] {
        let mut s = five_color_setup(&["Lacerate Flesh", victim]);
        let creature = s.force_permanent_on_battlefield(1, victim);
        s.game_mut().state.permanents[creature]
            .as_mut()
            .unwrap()
            .damage = damage;
        s.set_player_mana_pool(0, "RRRRR");
        play::cast(&mut s, "Lacerate Flesh");
        assert!(s.choose_target(Target::Permanent(creature)));
        resolve_top_and_settle(&mut s);
        assert_eq!(
            blood_count(&s, 0),
            expected,
            "{victim} with {damage} damage"
        );
    }
}

#[test]
fn olivias_attendants_bleed_for_each_point_of_damage() {
    let mut s = five_color_setup(&["Olivia's Attendants"]);
    let attendants = s.force_permanent_on_battlefield(0, "Olivia's Attendants");
    s.set_player_mana_pool(0, "RRR");
    activate(&mut s, attendants, 0);
    play::target_opponent(&mut s);
    resolve_top_and_settle(&mut s);
    assert_eq!(blood_count(&s, 0), 1);

    attack_and_settle(&mut s, &[attendants]);
    s.advance_to_step(StepKind::CombatDamage);
    settle(&mut s);
    s.assert_life(1, 13);
    assert_eq!(blood_count(&s, 0), 7);
}

#[test]
fn blood_petal_celebrant_strikes_first_only_while_attacking() {
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Blood Petal Celebrant", "Lightning Bolt"]);
    let celebrant = s.force_permanent_on_battlefield(0, "Blood Petal Celebrant");
    assert!(!inspect::keywords(&s, celebrant).has(Keyword::FirstStrike));
    let mut attacking = s.clone();
    attack_and_settle(&mut attacking, &[celebrant]);
    assert!(inspect::keywords(&attacking, celebrant).has(Keyword::FirstStrike));

    play::bolt(&mut s, celebrant);
    settle(&mut s);
    assert_eq!(blood_count(&s, 0), 1);
}

#[test]
fn blood_fountain_returns_up_to_two_creature_cards() {
    let mut s = five_color_setup(&[
        "Blood Fountain",
        "Gray Ogre",
        "Hill Giant",
        "Lightning Bolt",
    ]);
    play::enter_and_settle(&mut s, "Blood Fountain");
    assert_eq!(blood_count(&s, 0), 1);
    let fountain = inspect::permanent_named(&s, "Blood Fountain");
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let giant = plant_in_graveyard(&mut s, 0, "Hill Giant");
    let bolt = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "BBBB");
    activate(&mut s, fountain, 0);
    let offered = inspect::offered_targets(&s);
    assert!(!offered.contains(&Target::GraveyardCard(bolt)));
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    assert!(s.choose_target(Target::GraveyardCard(giant)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, giant), Some(ZoneType::Hand));
    assert!(s
        .battlefield_permanents_named(0, "Blood Fountain")
        .is_empty());
}

#[test]
fn vampires_vengeance_spares_vampires() {
    let mut s = five_color_setup(&["Vampires' Vengeance", "Gray Ogre", "Restless Bloodseeker"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = inspect::card_of(&s, ogre);
    let seeker = s.force_permanent_on_battlefield(1, "Restless Bloodseeker");
    s.set_player_mana_pool(0, "RRR");
    play::cast(&mut s, "Vampires' Vengeance");
    resolve_top_and_settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Graveyard));
    assert_eq!(
        s.game().state.permanents[seeker].as_ref().unwrap().damage,
        0
    );
    assert_eq!(blood_count(&s, 0), 1);
}

#[test]
fn pointed_discussion_and_vampires_kiss_trade_life_for_cards_and_blood() {
    let mut s = five_color_setup(&["Pointed Discussion", "Vampire's Kiss"]);
    let library = s.zone_size(0, ZoneType::Library);
    s.set_player_mana_pool(0, "BBB");
    play::cast(&mut s, "Pointed Discussion");
    resolve_top_and_settle(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, 2);
    assert_eq!(s.zone_size(0, ZoneType::Library), library - 3);
    s.assert_life(0, 18);
    assert_eq!(blood_count(&s, 0), 1);

    s.set_player_mana_pool(0, "BB");
    play::cast(&mut s, "Vampire's Kiss");
    play::target_opponent(&mut s);
    resolve_top_and_settle(&mut s);
    s.assert_life(0, 20);
    s.assert_life(1, 18);
    assert_eq!(blood_count(&s, 0), 3);
}

#[test]
fn vampires_kiss_neither_gains_life_nor_makes_blood_with_an_illegal_target() {
    let mut s = five_color_setup(&["Vampire's Kiss"]);
    let kiss = cast(&mut s, "Vampire's Kiss");
    target_opponent(&mut s);
    spend_colorless(&mut s);
    player_effect(&mut s, 1, Modification::Hexproof, EffectDuration::EndOfTurn);
    settle(&mut s);
    assert_eq!(zone_of(&s, kiss), Some(ZoneType::Graveyard));
    s.assert_life(0, 20);
    s.assert_life(1, 20);
    assert_eq!(blood_count(&s, 0), 0);
}

// ---------------------------------------------------------------------------
// Vampire payoffs and double-faced cards
// ---------------------------------------------------------------------------

#[test]
fn voldaren_epicure_pings_each_opponent_and_bleeds() {
    let mut s = five_color_setup(&["Voldaren Epicure"]);
    play::enter_and_settle(&mut s, "Voldaren Epicure");
    s.assert_life(1, 19);
    s.assert_life(0, 20);
    assert_eq!(blood_count(&s, 0), 1);
}

/// Anje bleeds once a turn for entering Vampires, herself included, and
/// drains by sacrificing another creature or a Blood token.
#[test]
fn anje_bleeds_once_a_turn_and_drains_by_sacrificing_another() {
    let mut s = five_color_setup(&["Anje, Maid of Dishonor", "Voldaren Epicure", "Gray Ogre"]);
    play::enter_and_settle(&mut s, "Anje, Maid of Dishonor");
    assert_eq!(blood_count(&s, 0), 1, "Anje's own entry");
    play::enter_and_settle(&mut s, "Voldaren Epicure");
    assert_eq!(
        blood_count(&s, 0),
        2,
        "Epicure's Blood, not a second Anje trigger"
    );

    let anje = inspect::permanent_named(&s, "Anje, Maid of Dishonor");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, anje, 0);
    let offers = offered_cards(&s);
    assert!(
        !offers.contains(&inspect::card_of(&s, anje)),
        "another creature"
    );
    assert!(offers.contains(&inspect::card_of(&s, ogre)));
    assert!(offers.len() >= 3, "creatures and Blood: {offers:?}");
    let ogre_object = inspect::card_of(&s, ogre);
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object: o, .. } if *o == ogre_object),
    );
    settle(&mut s);
    s.assert_life(1, 19 - 2);
    s.assert_life(0, 22);
    assert!(s.game().state.permanents[ogre].is_none());
}

#[test]
fn anje_makes_one_blood_when_she_enters_with_other_vampires() {
    let mut s = five_color_setup(&[
        "Anje, Maid of Dishonor",
        "Falkenrath Forebear",
        "Vampire Interloper",
        "Rise of the Dark Realms",
    ]);
    let vampires = [
        plant_in_graveyard(&mut s, 0, "Anje, Maid of Dishonor"),
        plant_in_graveyard(&mut s, 0, "Falkenrath Forebear"),
        plant_in_graveyard(&mut s, 1, "Vampire Interloper"),
    ];
    cast_paid(&mut s, "Rise of the Dark Realms");
    resolve_top(&mut s);
    for vampire in vampires {
        let id = permanent_of(&s, vampire).expect("entered in the same batch");
        assert_eq!(permanent(&s, id).controller, PlayerId(0));
    }
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [StackObject::TriggeredAbility(trigger)] if trigger.source_ref() == Some(now(&s, vampires[0]))
    ));
    assert_eq!(blood_count(&s, 0), 0);
    settle(&mut s);
    assert_eq!(blood_count(&s, 0), 1);
}

#[test]
fn bloodtithe_harvester_shrinks_by_twice_your_blood_at_sorcery_speed() {
    let mut s = five_color_setup(&["Bloodtithe Harvester", "Hill Giant"]);
    play::enter_and_settle(&mut s, "Bloodtithe Harvester");
    blood(&mut s, 0);
    let harvester = inspect::permanent_named(&s, "Bloodtithe Harvester");
    clear_summoning_sickness(&mut s, harvester);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");

    s.advance_to_active_step(0, StepKind::Upkeep);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, harvester), "only as a sorcery");

    s.advance_to_active_step(0, StepKind::Main);
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, harvester, 0);
    assert!(s.choose_target(Target::Permanent(giant)));
    play::resolve_top(&mut s);
    assert!(s.game().state.permanents[harvester].is_none());
    assert!(
        s.game().state.permanents[giant].is_none(),
        "-4/-4 for two Blood"
    );
}

/// Only artifact tokens with the Blood subtype count, and X locks on resolution.
#[test]
fn bloodtithe_harvester_counts_blood_tokens_once_on_resolution() {
    let mut s = response_priority_setup(&[
        "Bloodtithe Harvester",
        "Blood Fountain",
        "Hill Giant",
        "Gray Ogre",
        "Llanowar Elves",
    ]);
    let harvester = s.force_permanent_on_battlefield(0, "Bloodtithe Harvester");
    clear_summoning_sickness(&mut s, harvester);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let normal = blood(&mut s, 0);
    let clue = s
        .game_mut()
        .create_token("token.clue", PlayerId(0))
        .unwrap();
    let fountain = s.force_permanent_on_battlefield(0, "Blood Fountain");
    for artifact in [clue, fountain] {
        until_end_of_turn(
            &mut s,
            artifact,
            Modification::AddSubtypes(vec!["Blood".into()]),
        );
    }
    assert!(has_subtype(&s, clue, "Clue") && has_subtype(&s, clue, "Blood"));
    assert!(has_subtype(&s, fountain, "Blood"));

    activate(&mut s, harvester, 0);
    assert!(s.choose_target(Target::Permanent(giant)));
    assert_eq!(stack_len(&s), 1);
    force_new_card_in_hand(&mut s, 0, "Plains");
    sacrifice_blood(&mut s, normal);
    assert_eq!(stack_len(&s), 2);
    resolve_top(&mut s);
    resolve_top(&mut s);
    assert!(has_subtype(&s, clue, "Blood"));
    assert_eq!(s.game().characteristics(giant).pt(), (1, 1));
    blood(&mut s, 0);
    assert_eq!(s.game().characteristics(giant).pt(), (1, 1));
}

/// Old Rutstein enters with `top` on top of its library and mills it.
fn rutstein_mills(top: &str) -> Scenario {
    let mut s = five_color_setup(&[
        "Old Rutstein",
        "Dryad Arbor",
        "Llanowar Elves",
        "Lightning Bolt",
    ]);
    let milled = pin_top(&mut s, &[top])[0];
    play::enter_and_settle(&mut s, "Old Rutstein");
    s.assert_zone_size(0, ZoneType::Graveyard, 1);
    assert_eq!(zone_of(&s, milled), Some(ZoneType::Graveyard));
    s
}

#[test]
fn old_rutstein_makes_a_token_for_each_kind_of_milled_card() {
    for (card, treasure, insect, blood) in [
        ("Forest", 1, 0, 0),
        ("Llanowar Elves", 0, 1, 0),
        ("Lightning Bolt", 0, 0, 1),
        ("Dryad Arbor", 1, 1, 0),
    ] {
        let s = rutstein_mills(card);
        let insects = s.battlefield_permanents_named(0, "Insect Token");
        assert_eq!(
            s.battlefield_permanents_named(0, "Treasure Token").len(),
            treasure,
            "{card}"
        );
        assert_eq!(insects.len(), insect, "{card}");
        assert_eq!(blood_count(&s, 0), blood, "{card}");
        for id in insects {
            assert_eq!(s.game().characteristics(id).pt(), (1, 1));
        }
    }
}

#[test]
fn old_rutstein_mills_again_each_upkeep() {
    let mut s = rutstein_mills("Forest");
    pin_top(&mut s, &["Lightning Bolt"]);
    next_upkeep(&mut s);
    assert_eq!(blood_count(&s, 0), 1);
}

#[test]
fn blood_servitor_bleeds_on_entry() {
    let mut s = five_color_setup(&["Blood Servitor"]);
    play::enter_and_settle(&mut s, "Blood Servitor");
    assert_eq!(blood_count(&s, 0), 1);
}

#[test]
fn ceremonial_knife_pumps_and_bleeds_on_combat_damage() {
    let mut s = five_color_setup(&["Ceremonial Knife", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let knife = s.force_permanent_on_battlefield(0, "Ceremonial Knife");
    activate(&mut s, knife, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 2));

    attack_and_settle(&mut s, &[ogre]);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    settle(&mut s);
    s.assert_life(1, 17);
    assert_eq!(blood_count(&s, 0), 1);
}

#[test]
fn voldaren_estate_costs_one_less_per_vampire() {
    let mut s = five_color_setup(&["Voldaren Estate", "Voldaren Epicure", "Gray Ogre"]);
    let estate = s.force_permanent_on_battlefield(0, "Voldaren Estate");
    s.force_permanent_on_battlefield(0, "Voldaren Epicure");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "CCC");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, estate), "{{5}} less one Vampire is {{4}}");
    s.set_player_mana_pool(0, "CCCC");
    activate(&mut s, estate, 1);
    settle(&mut s);
    assert_eq!(blood_count(&s, 0), 1);
}

#[test]
fn voldaren_estates_reprice_when_a_vampire_enters_changes_control_and_leaves() {
    use managym::state::effect::{EffectDuration, Modification};

    let mut s = five_color_setup(&[
        "Voldaren Estate",
        "Belligerent Guest",
        "Waterbending Scroll",
    ]);
    let estates = [0, 0, 1].map(|seat| s.force_permanent_on_battlefield(seat, "Voldaren Estate"));
    let scroll = s.force_permanent_on_battlefield(0, "Waterbending Scroll");
    s.force_permanent_on_battlefield(0, "Island");
    let prices = |s: &Scenario| {
        let price = |id, slot: usize| {
            s.game().characteristics(id).activated_abilities[slot]
                .mana_cost
                .mana_value
        };
        [
            price(estates[0], 1),
            price(scroll, 0),
            price(estates[1], 1),
            price(estates[2], 1),
        ]
    };
    assert_eq!(prices(&s), [5, 5, 5, 5]);
    let guest = s.force_permanent_on_battlefield(0, "Belligerent Guest");
    assert_eq!(prices(&s), [4, 5, 4, 5]);
    let affected = s.game().affected_permanent(guest).unwrap();
    s.game_mut().apply_continuous(
        None,
        PlayerId(1),
        [affected],
        Modification::Control,
        EffectDuration::Indefinite,
    );
    assert_eq!(prices(&s), [5, 5, 5, 4]);
    let guest = inspect::card_of(&s, guest);
    move_card(&mut s, guest, ZoneType::Graveyard);
    assert_eq!(prices(&s), [5, 5, 5, 5]);
}

#[test]
fn voldaren_estate_pays_life_for_mana_only_vampire_spells_spend() {
    let mut s = five_color_setup(&["Voldaren Estate", "Voldaren Epicure", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "Voldaren Estate");
    s.set_player_mana_pool(0, "");
    let bolt = game::force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    let epicure = game::force_new_card_in_hand(&mut s, 0, "Voldaren Epicure");
    assert!(!play::castable(&mut s, bolt), "not a Vampire spell");
    assert!(play::castable(&mut s, epicure));
}

/// The Estate's restricted mana casts a Vampire through manual and automatic
/// payment, each costing 1 life.
#[test]
fn voldaren_estate_casts_a_vampire_by_manual_and_auto_spends() {
    use managym::state::player::ManaPayment;
    for auto in [false, true] {
        let mut s = five_color_setup(&["Voldaren Estate", "Voldaren Epicure"]);
        let estate = s.force_permanent_on_battlefield(0, "Voldaren Estate");
        s.set_player_mana_pool(0, "");
        if auto {
            s.game_mut().mana_payment[0] = ManaPayment::Auto;
        }
        let epicure = game::force_new_card_in_hand(&mut s, 0, "Voldaren Epicure");
        play::cast_card(&mut s, epicure);
        if !auto {
            // The Estate's life ability is the one source; red is the only
            // color Epicure's {R} can use.
            assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
            choose(
                &mut s,
                |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == estate),
            );
            assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
            play::choose_mode(&mut s, 3);
        }
        assert_eq!(s.game().state.stack_objects.len(), 1, "auto={auto}");
        s.assert_life(0, 19);
        assert!(s.game().state.permanents[estate].as_ref().unwrap().tapped);
        settle(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(0, "Voldaren Epicure").len(),
            1,
            "auto={auto}"
        );
    }
}

#[test]
fn welcoming_vampire_draws_once_for_small_creatures_entering_together() {
    let mut s = five_color_setup(&[
        "Welcoming Vampire",
        "Savannah Lions",
        "Llanowar Elves",
        "Hill Giant",
        "Raise the Past",
    ]);
    s.force_permanent_on_battlefield(0, "Welcoming Vampire");
    let hand = s.zone_size(0, ZoneType::Hand);
    play::enter_and_settle(&mut s, "Hill Giant");
    s.assert_zone_size(0, ZoneType::Hand, hand);

    let lions = plant_in_graveyard(&mut s, 0, "Savannah Lions");
    let elves = plant_in_graveyard(&mut s, 0, "Llanowar Elves");
    cast_paid(&mut s, "Raise the Past");
    resolve_top(&mut s);
    for entrant in [lions, elves] {
        assert_eq!(zone_of(&s, entrant), Some(ZoneType::Battlefield));
    }
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [StackObject::TriggeredAbility(_)]
    ));
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, hand + 1);

    play::enter_and_settle(&mut s, "Savannah Lions");
    s.assert_zone_size(0, ZoneType::Hand, hand + 1);
}

#[test]
fn welcoming_vampire_sees_entry_counters_and_wedding_festivity() {
    for (wedding, counter) in [(false, false), (false, true), (true, false)] {
        let mut s = five_color_setup(&[
            "Welcoming Vampire",
            "Ascendant Packleader",
            "Wedding Announcement",
            "Hill Giant",
        ]);
        s.force_permanent_on_battlefield(0, "Welcoming Vampire");
        if wedding {
            let announcement = s.force_permanent_on_battlefield(0, "Wedding Announcement");
            s.game_mut()
                .transform_permanent(announcement, TransformCause::Instruction);
            assert_eq!(name(&s, announcement), "Wedding Festivity");
        }
        if counter {
            s.force_permanent_on_battlefield(0, "Hill Giant");
        }
        let card = cast_paid(&mut s, "Ascendant Packleader");
        resolve_top(&mut s);
        let wolf = permanent_of(&s, card).unwrap();
        assert_eq!(counters(&s, wolf), i32::from(counter));
        assert_eq!(
            s.game().characteristics(wolf).power,
            2 + i32::from(wedding || counter)
        );
        assert_eq!(stack_len(&s), usize::from(!wedding && !counter));
        settle(&mut s);
        s.assert_zone_size(0, ZoneType::Hand, usize::from(!wedding && !counter));
    }
}

#[test]
fn welcoming_vampire_only_checks_power_at_entry() {
    for small_at_entry in [false, true] {
        let mut s = five_color_setup(&["Welcoming Vampire", "Gray Ogre", "Hill Giant"]);
        s.force_permanent_on_battlefield(0, "Welcoming Vampire");
        let creature = cast_paid(
            &mut s,
            if small_at_entry {
                "Gray Ogre"
            } else {
                "Hill Giant"
            },
        );
        resolve_top(&mut s);
        assert_eq!(stack_len(&s), usize::from(small_at_entry));
        let id = permanent_of(&s, creature).unwrap();
        let delta = if small_at_entry { 1 } else { -1 };
        until_end_of_turn(&mut s, id, Modification::pump(delta, 0));
        assert_eq!(
            s.game().characteristics(id).power,
            if small_at_entry { 3 } else { 2 }
        );
        settle(&mut s);
        s.assert_zone_size(0, ZoneType::Hand, usize::from(small_at_entry));
    }
}

#[test]
fn bloodsworn_squire_transforms_once_its_discard_makes_four_creature_cards() {
    let mut s = five_color_setup(&["Bloodsworn Squire", "Gray Ogre", "Hill Giant"]);
    let squire = s.force_permanent_on_battlefield(0, "Bloodsworn Squire");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    plant_in_graveyard(&mut s, 0, "Hill Giant");
    game::clear_hand(&mut s, 0);

    let mut land = s.clone();
    let forest = game::force_new_card_in_hand(&mut land, 0, "Forest");
    activate(&mut land, squire, 0);
    select_card(&mut land, forest);
    settle(&mut land);
    assert_eq!(
        land.game().characteristics(squire).name,
        "Bloodsworn Squire"
    );
    assert!(inspect::tapped(&land, squire));
    assert!(inspect::keywords(&land, squire).has(managym::state::card::Keyword::Indestructible));

    let giant = game::force_new_card_in_hand(&mut s, 0, "Hill Giant");
    activate(&mut s, squire, 0);
    select_card(&mut s, giant);
    settle(&mut s);
    let knight = s.game().characteristics(squire);
    assert_eq!(knight.name, "Bloodsworn Knight");
    assert_eq!(knight.pt(), (4, 4));
    assert!(knight.keywords.has(Keyword::Indestructible));

    plant_in_graveyard(&mut s, 0, "Hill Giant");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(
        s.game().characteristics(squire).pt(),
        (5, 5),
        "counts as it changes"
    );
}

// Release notes: vow/transforming-dfc #1 (CR 712.6d)
// Release notes: vow/transforming-dfc #5 (CR 204.2)
// Release notes: vow/transforming-dfc #10 (CR 712.15)
// Release notes: vow/transforming-dfc #11 (CR 701.27c)
#[test]
fn bloodsworn_squire_keeps_attachments_counters_damage_and_targets_through_transform() {
    let mut s = five_color_setup(&[
        "Bloodsworn Squire",
        "Gray Ogre",
        "Lightning Bolt",
        "Bramble Armor",
        "Nature's Embrace",
    ]);
    let squire = s.force_permanent_on_battlefield(0, "Bloodsworn Squire");
    let object = card_of(&s, squire);
    let front = s.game().characteristics(squire);
    assert!(front.has_subtype("Soldier") && !front.has_subtype("Knight"));

    cast_paid(&mut s, "Bramble Armor");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(squire)));
    settle(&mut s);
    cast(&mut s, "Nature's Embrace");
    assert!(s.choose_target(Target::Permanent(squire)));
    spend_colorless(&mut s);
    settle(&mut s);
    let armor = only(&s, 0, "Bramble Armor");
    let embrace = only(&s, 0, "Nature's Embrace");
    plus_one(&mut s, squire, 1);
    bolt(&mut s, squire);

    for _ in 0..3 {
        plant_in_graveyard(&mut s, 0, "Gray Ogre");
    }
    let discard = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(squire)));
    activate(&mut s, squire, 0);
    select_card(&mut s, discard);
    spend_colorless(&mut s);
    resolve_top(&mut s);

    let back = s.game().characteristics(squire);
    assert_eq!(back.name, "Bloodsworn Knight");
    assert!(back.has_subtype("Knight") && !back.has_subtype("Soldier"));
    assert!(back.colors.contains(&Color::Black));
    assert!(current_object(&s, object).mana_cost.is_none());
    assert!(back.keywords.has(Keyword::Indestructible));
    assert_eq!((back.power, back.toughness), (9, 8));
    assert_eq!(card_of(&s, squire), object);
    for attachment in [armor, embrace] {
        assert_eq!(permanent(&s, attachment).attached_object(), Some(object));
    }
    assert_eq!(counters(&s, squire), 1);
    assert_eq!(permanent(&s, squire).damage, 3);
    settle(&mut s);
    assert_eq!(
        permanent(&s, squire).damage,
        6,
        "Bolt still targets the same creature"
    );
}

// Release notes: vow/transforming-dfc #9 (CR 701.27d)
#[test]
fn a_single_faced_copy_of_bloodsworn_squire_cannot_transform() {
    let mut s = five_color_setup(&["Clone", "Bloodsworn Squire", "Gray Ogre"]);
    let squire = s.force_permanent_on_battlefield(0, "Bloodsworn Squire");
    let clone = cast_paid(&mut s, "Clone");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(squire)));
    settle(&mut s);
    let copy = permanent_of(&s, clone).unwrap();
    assert_eq!(name(&s, copy), "Bloodsworn Squire");
    for _ in 0..3 {
        plant_in_graveyard(&mut s, 0, "Gray Ogre");
    }
    let discard = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    activate(&mut s, copy, 0);
    select_card(&mut s, discard);
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(
        keywords(&s, copy).has(Keyword::Indestructible),
        "copied ability resolved"
    );
    assert_eq!(name(&s, copy), "Bloodsworn Squire");
    assert!(!current_object(&s, clone).is_transformed());
}

/// Player 0's next beginning of combat with Henrika's trigger waiting on a
/// mode.
fn henrika_combat(s: &mut Scenario) {
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    play::pass_until(s, ActionSpaceKind::Modal);
}

#[test]
fn henrika_never_repeats_a_mode_and_transforms_into_the_seer() {
    let mut s = five_color_setup(&["Henrika Domnathi", "Gray Ogre", "Falkenrath Forebear"]);
    let henrika = s.force_permanent_on_battlefield(0, "Henrika Domnathi");
    henrika_combat(&mut s);
    assert_eq!(inspect::mode_labels(&s).len(), 3);
    let hand = s.zone_size(0, ZoneType::Hand);
    play::choose_mode(&mut s, 1);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, hand + 1);
    s.assert_life(0, 19);

    s.advance_to_active_step(1, StepKind::Main);
    henrika_combat(&mut s);
    let modes: Vec<usize> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::ChooseMode { mode, .. } => Some(*mode),
            _ => None,
        })
        .collect();
    assert_eq!(modes, vec![0, 2], "the draw mode was chosen");
    play::choose_mode(&mut s, 2);
    settle(&mut s);
    assert_eq!(
        s.game().characteristics(henrika).name,
        "Henrika, Infernal Seer"
    );

    let forebear = s.force_permanent_on_battlefield(0, "Falkenrath Forebear");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    s.set_player_mana_pool(0, "BBB");
    activate(&mut s, henrika, 0);
    settle(&mut s);
    assert_eq!(s.game().characteristics(henrika).pt(), (4, 4));
    assert_eq!(s.game().characteristics(forebear).pt(), (4, 1), "flying");
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
}

#[test]
fn henrika_makes_each_player_sacrifice_a_creature() {
    let mut s = five_color_setup(&["Henrika Domnathi", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Henrika Domnathi");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    henrika_combat(&mut s);
    play::choose_mode(&mut s, 0);
    settle(&mut s);
    assert!(s.game().state.permanents[theirs].is_none());
    assert!(s
        .battlefield_permanents_named(0, "Henrika Domnathi")
        .is_empty());
}

/// Innocent Traveler's upkeep with the opponent's `creatures` on the
/// battlefield, stopped where the opponent may sacrifice one.
fn traveler_upkeep(creatures: &[&str]) -> (Scenario, PermanentId) {
    let mut s = five_color_setup(&["Innocent Traveler", "Gray Ogre", "Hill Giant"]);
    let traveler = s.force_permanent_on_battlefield(0, "Innocent Traveler");
    for name in creatures {
        s.force_permanent_on_battlefield(1, name);
    }
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Upkeep);
    s.game_mut().scenario_refresh_priority().unwrap();
    (s, traveler)
}

#[test]
fn innocent_traveler_transforms_unless_an_opponent_sacrifices() {
    let (mut fed, traveler) = traveler_upkeep(&["Gray Ogre", "Hill Giant"]);
    pass_until(&mut fed, ActionSpaceKind::LookAndSelect);
    assert_eq!(fed.action_space().player, Some(PlayerId(1)));
    let ogre = card_of(&fed, only(&fed, 1, "Gray Ogre"));
    let giant = card_of(&fed, only(&fed, 1, "Hill Giant"));
    assert_eq!(offered_cards(&fed).len(), 2);
    assert!(offered_cards(&fed).contains(&ogre));
    assert!(offered_cards(&fed).contains(&giant));
    assert!(fed
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::Decline { .. })));
    select_card(&mut fed, giant);
    settle(&mut fed);
    assert_eq!(zone_of(&fed, ogre), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&fed, giant), Some(ZoneType::Graveyard));
    assert_eq!(
        fed.game().characteristics(traveler).name,
        "Innocent Traveler"
    );

    let (mut refused, traveler) = traveler_upkeep(&["Gray Ogre"]);
    settle(&mut refused);
    assert_eq!(
        refused.battlefield_permanents_named(1, "Gray Ogre").len(),
        1
    );
    assert_eq!(
        refused.game().characteristics(traveler).name,
        "Malicious Invader"
    );

    let (mut empty, traveler) = traveler_upkeep(&[]);
    settle(&mut empty);
    assert_eq!(
        empty.game().characteristics(traveler).name,
        "Malicious Invader"
    );
}

#[test]
fn malicious_invader_grows_while_an_opponent_controls_a_human() {
    let (mut s, traveler) = traveler_upkeep(&[]);
    settle(&mut s);
    assert_eq!(s.game().characteristics(traveler).pt(), (3, 3));
    s.force_permanent_on_battlefield(1, "Innocent Traveler");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(s.game().characteristics(traveler).pt(), (5, 3));
}

fn skulking_killer_enters(theirs: &[&str]) -> (Scenario, PermanentId) {
    let mut s = five_color_setup(&["Skulking Killer", "Gray Ogre", "Llanowar Elves"]);
    let target = s.force_permanent_on_battlefield(1, theirs[0]);
    for name in &theirs[1..] {
        s.force_permanent_on_battlefield(1, name);
    }
    play::enter_until_target(&mut s, "Skulking Killer");
    assert!(s.choose_target(Target::Permanent(target)));
    settle(&mut s);
    (s, target)
}

#[test]
fn skulking_killer_shrinks_only_an_opponents_lone_creature() {
    let (alone, ogre) = skulking_killer_enters(&["Gray Ogre"]);
    assert!(alone.game().state.permanents[ogre].is_none());

    let (company, ogre) = skulking_killer_enters(&["Gray Ogre", "Llanowar Elves"]);
    assert_eq!(company.game().characteristics(ogre).pt(), (2, 2));
}

/// Markov Retribution with `mode` chosen: Voldaren Epicure bites a Gray Ogre.
fn retribution(mode: usize) -> (Scenario, PermanentId, PermanentId) {
    let mut s = five_color_setup(&["Markov Retribution", "Voldaren Epicure", "Gray Ogre"]);
    let epicure = s.force_permanent_on_battlefield(0, "Voldaren Epicure");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    play::cast(&mut s, "Markov Retribution");
    play::choose_mode(&mut s, mode);
    assert!(s.choose_target(Target::Permanent(epicure)));
    assert!(
        !inspect::offered_targets(&s).contains(&Target::Permanent(epicure)),
        "another target creature"
    );
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    (s, epicure, ogre)
}

#[test]
fn markov_retribution_pumps_before_the_vampire_bites() {
    let (bite, _, ogre) = retribution(1);
    assert!(bite.game().state.permanents[ogre].is_some(), "1 damage");

    let (both, epicure, ogre) = retribution(2);
    assert!(both.game().state.permanents[ogre].is_none(), "2 damage");
    assert_eq!(both.game().characteristics(epicure).pt(), (2, 1));
}

/// The modes Markov Retribution offers with Voldaren Epicure beside
/// `theirs`; each offered mode, taken on its own fork, finishes resolving.
fn retribution_modes(theirs: &[&str]) -> Vec<usize> {
    let mut s = five_color_setup(&["Markov Retribution", "Voldaren Epicure", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Voldaren Epicure");
    for name in theirs {
        s.force_permanent_on_battlefield(1, name);
    }
    play::cast(&mut s, "Markov Retribution");
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    let modes: Vec<usize> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|action| match action {
            Action::ChooseMode { mode, .. } => Some(*mode),
            _ => None,
        })
        .collect();
    for index in 0..s.action_space().actions.len() {
        let mut fork = play::fork_stepping(&s, index);
        while fork.action_space().kind == ActionSpaceKind::ChooseTarget {
            fork.step_action(0);
        }
        settle(&mut fork);
        assert!(fork.game().state.stack_objects.is_empty());
    }
    modes
}

#[test]
fn markov_retribution_offers_only_modes_with_two_distinct_creatures() {
    assert_eq!(retribution_modes(&[]), vec![0], "no other creature to bite");
    assert_eq!(retribution_modes(&["Gray Ogre"]), vec![0, 1, 2]);
}

#[test]
fn markov_purifier_may_pay_to_draw_after_gaining_life() {
    let mut s = five_color_setup(&["Markov Purifier", "Lightning Bolt"]);
    let purifier = s.force_permanent_on_battlefield(0, "Markov Purifier");
    let hand = s.zone_size(0, ZoneType::Hand);
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, hand);

    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    attack_and_settle(&mut s, &[purifier]);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(0, 22);
    s.set_player_mana_pool(0, "R");
    bolt_self(&mut s);
    s.assert_life(0, 19);
    let hand = s.zone_size(0, ZoneType::Hand);
    s.advance_to_active_step(0, StepKind::End);
    s.set_player_mana_pool(0, "CC");
    play::resolve_top(&mut s);
    choose(&mut s, |a| {
        !matches!(a, Action::Decline { .. } | Action::PassPriority { .. })
    });
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, hand + 1);
}

#[test]
fn markov_purifiers_optional_payment_waits_for_resolution_even_if_it_dies() {
    use crate::support::game::force_new_card_in_hand;
    use crate::support::play::cast_card;

    let mut s = five_color_setup(&["Markov Purifier", "Lightning Bolt"]);
    let purifier = s.force_permanent_on_battlefield(0, "Markov Purifier");
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    attack_and_settle(&mut s, &[purifier]);
    s.set_player_mana_pool(0, "0");
    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(s.game().state.stack_objects.len(), 1);

    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    s.set_player_mana_pool(1, "R");
    s.pass_priority();
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(purifier)));
    play::resolve_top(&mut s);
    assert!(s.game().state.permanents[purifier].is_none());

    let hand = s.zone_size(0, ZoneType::Hand);
    s.set_player_mana_pool(0, "CC");
    play::resolve_top(&mut s);
    let mut decline = s.clone();
    choose(&mut decline, |a| matches!(a, Action::Decline { .. }));
    settle(&mut decline);
    decline.assert_zone_size(0, ZoneType::Hand, hand);
    choose(&mut s, |a| {
        !matches!(a, Action::Decline { .. } | Action::PassPriority { .. })
    });
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, hand + 1);
}

#[test]
fn markov_waltzer_pumps_up_to_two_of_your_creatures() {
    let mut s = five_color_setup(&["Markov Waltzer", "Gray Ogre", "Llanowar Elves"]);
    s.force_permanent_on_battlefield(0, "Markov Waltzer");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    play::pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(elves)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 2));
    assert_eq!(s.game().characteristics(elves).pt(), (2, 1));
}

#[test]
fn wedding_invitation_draws_then_frees_a_vampire_with_lifelink() {
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Wedding Invitation", "Voldaren Epicure", "Gray Ogre"]);
    let hand = s.zone_size(0, ZoneType::Hand);
    play::enter_and_settle(&mut s, "Wedding Invitation");
    s.assert_zone_size(0, ZoneType::Hand, hand + 1);
    let invitation = inspect::permanent_named(&s, "Wedding Invitation");
    let epicure = s.force_permanent_on_battlefield(0, "Voldaren Epicure");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");

    let mut human = s.clone();
    activate(&mut human, invitation, 0);
    assert!(human.choose_target(Target::Permanent(ogre)));
    settle(&mut human);
    assert!(human.game().cant_be_blocked(ogre));
    assert!(!inspect::keywords(&human, ogre).has(Keyword::Lifelink));

    activate(&mut s, invitation, 0);
    assert!(s.choose_target(Target::Permanent(epicure)));
    settle(&mut s);
    assert!(s.game().cant_be_blocked(epicure));
    assert!(inspect::keywords(&s, epicure).has(Keyword::Lifelink));
}

#[test]
fn wedding_invitation_does_not_undo_a_declared_block() {
    let mut s = five_color_setup(&["Wedding Invitation", "Gray Ogre", "Hill Giant"]);
    let invitation = s.force_permanent_on_battlefield(0, "Wedding Invitation");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");

    attack(&mut s, &[ogre]);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    s.declare_block();
    activate(&mut s, invitation, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(s.game().cant_be_blocked(ogre));

    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 20);
    assert_eq!(permanent(&s, giant).damage, 2);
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

/// CR 702.146a-b, 712.6b, 712.8a: disturb casts the back face from the
/// graveyard for the disturb cost, as an Aura with the front face's mana
/// value. Only disturb casts that face, and only from the graveyard; a
/// "spells only from hand" prohibition stops it.
// Release notes: vow/disturb #1 (CR 702.146a)
// Release notes: vow/disturb #2 (CR 702.146a)
// Release notes: vow/disturb #3 (CR 712.6b)
// Release notes: vow/disturb #5 (CR 702.146b)
// Release notes: vow/transforming-dfc #4 (CR 202.3b)
// Release notes: vow/transforming-dfc #6 (CR 712.8a)
#[test]
fn drogskol_infantry_disturbs_its_back_face_from_the_graveyard_only() {
    let mut s = five_color_setup(&["Drogskol Infantry", "Gray Ogre", "Drannith Magistrate"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = move_from_library(&mut s, 0, "Drogskol Infantry", ZoneType::Hand);
    let has_disturb = |object: &managym::state::game_object::Object| {
        object
            .play_permissions()
            .any(|play| play.keyword == Some(PlayKeyword::Disturb))
    };
    assert!(has_disturb(current_object(&s, card)));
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
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(matches!(
        s.game()
            .state
            .suspended_decision
            .as_ref()
            .map(|pending| &pending.decision),
        Some(Decision::ManaSpend { .. })
    ));
    spend_colorless(&mut s);
    let spell = top_spell(&s);
    assert_eq!(spell.spent.mana().len(), 4);
    let stacked = &s.game().state[spell.object];
    assert_eq!(stacked.name, "Drogskol Armaments");
    assert!(stacked.has_subtype("Aura"));
    assert!(!stacked.types.is_creature());
    assert!(!has_disturb(stacked));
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

/// Void Winnower checks the transforming front face's mana value at announcement.
#[test]
fn void_winnower_allows_odd_disturb_and_prohibits_even_disturb() {
    let mut s = five_color_setup(&[
        "Lantern Bearer",
        "Drogskol Infantry",
        "Gray Ogre",
        "Void Winnower",
    ]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let odd = move_from_library(&mut s, 0, "Lantern Bearer", ZoneType::Graveyard);
    let even = move_from_library(&mut s, 0, "Drogskol Infantry", ZoneType::Graveyard);
    refresh(&mut s);
    assert_eq!(casts(&s, odd), [(SpellProfile::BackFace, None)]);
    assert_eq!(casts(&s, even), [(SpellProfile::BackFace, None)]);

    s.force_permanent_on_battlefield(1, "Void Winnower");
    refresh(&mut s);
    assert_eq!(casts(&s, odd), [(SpellProfile::BackFace, None)]);
    assert!(casts(&s, even).is_empty());
}

/// The back face's own replacement exiles it when it would go to a
/// graveyard from the stack or the battlefield (CR 702.146b), front face up.
// Release notes: vow/disturb #7 (CR 614.1a)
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

    let card = disturb_onto(&mut s, "Drogskol Infantry", ogre);
    let mut illegal = s.clone();
    let host = card_of(&illegal, ogre);
    move_card(&mut illegal, host, ZoneType::Graveyard);
    settle(&mut illegal);
    assert_eq!(zone_of(&illegal, card), Some(ZoneType::Exile));

    // If the host leaves after resolution, the Aura also goes to exile.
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
// Release notes: vow/transforming-dfc #3 (CR 712.6a)
#[test]
fn a_bounced_disturbed_aura_returns_to_hand_front_face_up() {
    let mut s = five_color_setup(&["Lantern Bearer", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = disturb_onto(&mut s, "Lantern Bearer", ogre);
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 3));
    assert!(s.game().characteristics(ogre).keywords.has(Keyword::Flying));
    move_card(&mut s, card, ZoneType::Hand);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
    assert_eq!(current_object(&s, card).name, "Lantern Bearer");
    refresh(&mut s);
    assert_eq!(casts(&s, card), [(SpellProfile::Front, None)]);
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
}

fn choose_mirrorhall_copy(s: &mut Scenario, source: PermanentId) -> ObjectId {
    let mimic = cast_paid(s, "Mirrorhall Mimic");
    resolve_top(s);
    assert!(s.choose_target(Target::Permanent(source)));
    mimic
}

fn cast_scourge_for_three(s: &mut Scenario) -> PermanentId {
    s.force_permanent_on_battlefield(0, "Wilt-Leaf Liege");
    let hydra = cast(s, "Wildwood Scourge");
    choose_mode(s, 3);
    spend_colorless(s);
    settle(s);
    let hydra = permanent_of(s, hydra).unwrap();
    assert_eq!(counters(s, hydra), 3);
    hydra
}

/// Mirrorhall Mimic enters as a copy that is also a Spirit, returns to the
/// graveyard as itself and disturbs into Ghastly Mimicry, which copies its
/// host as a Spirit token in its controller's upkeep.
#[test]
fn mirrorhall_mimic_copies_as_a_spirit_then_disturbs_into_ghastly_mimicry() {
    let mut s = five_color_setup(&["Mirrorhall Mimic", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let mimic = choose_mirrorhall_copy(&mut s, ogre);
    settle(&mut s);
    let copy = permanent_of(&s, mimic).expect("the copy enters");
    assert_eq!(current_object(&s, mimic).name, "Gray Ogre");
    assert!(s.game().characteristics(copy).has_subtype("Spirit"));

    move_card(&mut s, mimic, ZoneType::Graveyard);
    assert_eq!(current_object(&s, mimic).name, "Mirrorhall Mimic");
    play::cast_profile(&mut s, mimic, SpellProfile::BackFace);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 0);
    assert_eq!(current_object(&s, mimic).name, "Ghastly Mimicry");

    s.advance_to_active_step(0, StepKind::Upkeep);
    settle(&mut s);
    let ogres = s.battlefield_permanents_named(0, "Gray Ogre");
    assert_eq!(ogres.len(), 2);
    let token = *ogres.iter().find(|&&p| p != ogre).unwrap();
    assert!(s.game().characteristics(token).has_subtype("Spirit"));
    assert!(!s.game().characteristics(ogre).has_subtype("Spirit"));
}

/// CR 608.2h, 707.2: Ghastly Mimicry's trigger still copies its host after
/// that creature has left.
#[test]
fn mirrorhall_mimicry_copies_a_departed_host() {
    let mut s = five_color_setup(&["Mirrorhall Mimic", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let mimic = plant_in_graveyard(&mut s, 0, "Mirrorhall Mimic");
    s.game_mut().scenario_refresh_priority().unwrap();
    play::cast_profile(&mut s, mimic, SpellProfile::BackFace);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);

    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Upkeep);
    assert!(!s.game().state.stack_objects.is_empty(), "trigger waiting");
    let card = card_of(&s, ogre);
    move_card(&mut s, card, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    settle(&mut s);
    let ogres = s.battlefield_permanents_named(0, "Gray Ogre");
    assert_eq!(ogres.len(), 1);
    assert!(s.game().characteristics(ogres[0]).has_subtype("Spirit"));
}

#[test]
fn mirrorhall_mimic_copies_a_token_then_another_mimics_copy() {
    let mut s = five_color_setup(&[
        "Mirrorhall Mimic",
        "Geralf, Visionary Stitcher",
        "Hill Giant",
    ]);
    let original = geralf_token(&mut s);
    let mut source = original;
    for _ in 0..2 {
        let mimic = choose_mirrorhall_copy(&mut s, source);
        settle(&mut s);
        source = permanent_of(&s, mimic).unwrap();
        let view = s.game().characteristics(source);
        assert_eq!(view.name, "Zombie Token");
        assert_eq!(view.pt(), (7, 7));
        assert!(view.has_subtype("Spirit") && view.has_subtype("Zombie"));
        assert!(!observed(&s, source).is_token);
    }
    assert!(observed(&s, original).is_token);
    assert!(!s.game().characteristics(original).has_subtype("Spirit"));
}

#[test]
fn mirrorhall_mimic_ignores_attachments_counters_and_animation() {
    let mut s = five_color_setup(&["Mirrorhall Mimic", "Sanguine Statuette", "Colossus Hammer"]);
    let statuette = animated_equipped_statuette(&mut s);
    let hammer = only(&s, 0, "Colossus Hammer");
    s.game_mut().state.permanents[statuette]
        .as_mut()
        .unwrap()
        .tap();
    s.set_player_mana_pool(0, "5U");
    let mimic = choose_mirrorhall_copy(&mut s, statuette);
    settle(&mut s);
    let copy = permanent_of(&s, mimic).unwrap();
    let view = s.game().characteristics(copy);
    assert_eq!(view.name, "Sanguine Statuette");
    assert!(view.types.is_artifact() && !view.types.is_creature());
    assert!(
        !view.has_subtype("Spirit"),
        "a noncreature artifact can't gain a creature type"
    );
    assert_eq!(counters(&s, copy), 0);
    assert!(!permanent(&s, copy).tapped);
    assert_eq!(
        permanent(&s, hammer).attached_object(),
        Some(card_of(&s, statuette))
    );
}

#[test]
fn mirrorhall_mimic_cannot_copy_a_creature_returning_in_the_same_batch() {
    let mut s = five_color_setup(&["Mirrorhall Mimic", "Gray Ogre", "Rise of the Dark Realms"]);
    let existing = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let simultaneous = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let mimic = plant_in_graveyard(&mut s, 0, "Mirrorhall Mimic");
    cast_paid(&mut s, "Rise of the Dark Realms");
    resolve_top(&mut s);
    assert_eq!(offered_targets(&s), [Target::Permanent(existing)]);
    assert_eq!(zone_of(&s, simultaneous), Some(ZoneType::Graveyard));
    assert!(s.choose_target(Target::Permanent(existing)));
    settle(&mut s);
    assert_eq!(zone_of(&s, simultaneous), Some(ZoneType::Battlefield));
    assert_ne!(permanent_of(&s, mimic), permanent_of(&s, simultaneous));
    assert!(s
        .game()
        .characteristics(permanent_of(&s, mimic).unwrap())
        .has_subtype("Spirit"));
}

#[test]
fn mirrorhall_mimic_runs_the_copied_entry_abilities() {
    let mut s = five_color_setup(&[
        "Mirrorhall Mimic",
        "Adaptive Automaton",
        "Hamlet Vanguard",
        "Undead Butler",
        "Gryff Rider",
    ]);
    s.force_permanent_on_battlefield(0, "Gryff Rider");
    let automaton = cast_paid(&mut s, "Adaptive Automaton");
    resolve_top(&mut s);
    play::choose_entry_value(&mut s, "Elf");
    settle(&mut s);
    let automaton = permanent_of(&s, automaton).unwrap();
    let mimic = choose_mirrorhall_copy(&mut s, automaton);
    play::choose_entry_value(&mut s, "Atog");
    settle(&mut s);
    let view = s.game().characteristics(permanent_of(&s, mimic).unwrap());
    assert!(view.has_subtype("Spirit") && view.has_subtype("Atog"));
    assert!(!view.has_subtype("Elf"));

    let vanguard = s.force_permanent_on_battlefield(1, "Hamlet Vanguard");
    let mimic = choose_mirrorhall_copy(&mut s, vanguard);
    settle(&mut s);
    assert_eq!(counters(&s, vanguard), 0);
    assert_eq!(counters(&s, permanent_of(&s, mimic).unwrap()), 2);

    let butler = s.force_permanent_on_battlefield(1, "Undead Butler");
    let top = pin_top(&mut s, &["Island", "Swamp", "Forest"]);
    s.set_player_mana_pool(0, "5U");
    let mimic = choose_mirrorhall_copy(&mut s, butler);
    settle(&mut s);
    assert_eq!(current_object(&s, mimic).name, "Undead Butler");
    for card in top {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    }
}

#[test]
fn mirrorhall_mimic_copy_of_a_hydra_enters_with_x_zero() {
    let mut s = five_color_setup(&["Mirrorhall Mimic", "Wildwood Scourge", "Wilt-Leaf Liege"]);
    let hydra = cast_scourge_for_three(&mut s);
    let mimic = choose_mirrorhall_copy(&mut s, hydra);
    settle(&mut s);
    let copy = permanent_of(&s, mimic).unwrap();
    assert_eq!(counters(&s, copy), 0);
    assert_eq!(s.game().characteristics(copy).pt(), (1, 1));
    assert!(s.game().characteristics(copy).has_subtype("Spirit"));
}

/// Dorothea is sacrificed at end of combat after attacking. Disturbed as
/// Dorothea's Retribution, its host's attacks make a 4/4 flying Spirit
/// token tapped and attacking, sacrificed at end of combat.
#[test]
fn dorothea_sacrifices_after_combat_and_her_retribution_makes_attacking_spirits() {
    let mut s = five_color_setup(&[
        "Dorothea, Vengeful Victim",
        "Gray Ogre",
        "Ajani, Caller of the Pride",
    ]);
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

    let ajani = s.force_permanent_on_battlefield(1, "Ajani, Caller of the Pride");
    set_counters(&mut s, ajani, CounterKind::Loyalty, 4);
    s.drain_events();
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    choose(&mut s, |a| {
        matches!(a, Action::DeclareAttacker {
        permanent, attack: Some(AttackTarget::Player(PlayerId(1))), ..
    } if *permanent == ogre)
    });
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        s.decline_attack();
    }
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let offered = offered_targets(&s);
    assert_eq!(offered.len(), 2);
    assert!(offered.contains(&Target::Player(PlayerId(1))));
    assert!(s.choose_target(Target::Permanent(ajani)));
    settle(&mut s);
    let spirits = s.battlefield_permanents_named(0, "Spirit Token");
    assert_eq!(spirits.len(), 1);
    let spirit = spirits[0];
    assert_eq!(s.game().characteristics(spirit).pt(), (4, 4));
    assert!(permanent(&s, spirit).tapped && permanent(&s, spirit).attacking);
    assert_eq!(
        attack_target(&s, ogre),
        Some(AttackTarget::Player(PlayerId(1)))
    );
    assert_eq!(
        attack_target(&s, spirit),
        Some(AttackTarget::Permanent(card_of(&s, ajani)))
    );
    let declarations: Vec<_> = s
        .drain_events()
        .into_iter()
        .filter_map(|event| match event {
            GameEvent::AttackersDeclared { attackers, .. } => Some(attackers),
            _ => None,
        })
        .collect();
    assert_eq!(declarations, [vec![ogre]]);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert!(s.battlefield_permanents_named(0, "Spirit Token").is_empty());
    assert!(permanent_of(&s, card).is_some());
}

/// Each static disturbed Aura changes only its host.
#[test]
fn disturbed_auras_grant_their_printed_bonuses() {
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
    for disturbed in [false, true] {
        let mut s = five_color_setup(&["Distracting Geist", "Gray Ogre", "Hill Giant"]);
        let ally = s.force_permanent_on_battlefield(0, "Hill Giant");
        let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let other_blocker = s.force_permanent_on_battlefield(1, "Hill Giant");
        let attacker = if disturbed {
            let host = s.force_permanent_on_battlefield(0, "Gray Ogre");
            disturb_onto(&mut s, "Distracting Geist", host);
            settle(&mut s);
            host
        } else {
            s.force_permanent_on_battlefield(0, "Distracting Geist")
        };
        for id in [attacker, ally] {
            clear_summoning_sickness(&mut s, id);
        }
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with_group(&mut s, &[attacker, ally]);
        assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
        let targets = inspect::offered_targets_with_aliases(&s);
        assert_eq!(targets.len(), 2);
        assert!(targets.contains(&Target::Permanent(blocker)));
        assert!(targets.contains(&Target::Permanent(other_blocker)));
        assert!(s.choose_target(Target::Permanent(blocker)));
        settle(&mut s);
        assert!(permanent(&s, blocker).tapped);
        assert!(!permanent(&s, other_blocker).tapped);
    }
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

#[test]
fn faithbound_judge_keeps_attacking_after_losing_judgment_counters() {
    let mut s = five_color_setup(&["Faithbound Judge"]);
    let judge = s.force_permanent_on_battlefield(0, "Faithbound Judge");
    set_counters(&mut s, judge, CounterKind::Judgment, 3);
    attack(&mut s, &[judge]);
    assert_eq!(declared_attackers(&s), [judge]);

    set_counters(&mut s, judge, CounterKind::Judgment, 0);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 16);
    assert_eq!(counters_of(&s, judge, CounterKind::Judgment), 0);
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
        protection(SourceQuality::Everything),
        EffectDuration::EndOfTurn,
    );
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert_eq!(current_object(&s, card).name, "Faithbound Judge");
}

/// Player 0 casts Curse of Hospitality on player 1 (CR 303.4).
fn hospitality_on_opponent(s: &mut Scenario) -> PermanentId {
    let card = cast(s, "Curse of Hospitality");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    spend_colorless(s);
    settle(s);
    let curse = permanent_of(s, card).expect("the Curse resolves");
    assert_eq!(permanent(s, curse).attached_player(), Some(PlayerId(1)));
    curse
}

/// Curse of Hospitality: only creatures attacking the enchanted player
/// itself have trample, not one attacking their planeswalker (CR 506.2).
/// Each creature that hits the player exiles a separate top card, which
/// its controller can play this turn using any color of mana (CR 609.4b).
#[test]
fn curse_of_hospitality_tramples_at_its_player_and_lends_their_top_card() {
    let mut s = five_color_unfunded_setup(&[
        "Curse of Hospitality",
        "Gray Ogre",
        "Runeclaw Bear",
        "Ajani, Caller of the Pride",
        "Cephalid Inkmage",
    ]);
    s.set_player_mana_pool(0, "2R");
    hospitality_on_opponent(&mut s);
    let at_player = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let also_at_player = s.force_permanent_on_battlefield(0, "Runeclaw Bear");
    let at_walker = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let walker = s.force_permanent_on_battlefield(1, "Ajani, Caller of the Pride");
    game::set_counters(&mut s, walker, CounterKind::Loyalty, 4);
    let walker_object = card_of(&s, walker);
    let top = game::pin_library_top(&mut s, 1, &["Cephalid Inkmage", "Island", "Plains"]);
    let library = s.game().state.zones.size(ZoneType::Library, PlayerId(1));

    for attacker in [at_player, also_at_player, at_walker] {
        clear_summoning_sickness(&mut s, attacker);
        assert!(!keywords(&s, attacker).has(Keyword::Trample));
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    let wanted = [
        (at_player, AttackTarget::Player(PlayerId(1))),
        (also_at_player, AttackTarget::Player(PlayerId(1))),
        (at_walker, AttackTarget::Permanent(walker_object)),
    ];
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        choose(&mut s, |action| {
            matches!(action, Action::DeclareAttacker { permanent, attack: Some(attack), .. }
                if wanted.contains(&(*permanent, *attack)))
        });
    }
    assert!(keywords(&s, at_player).has(Keyword::Trample));
    assert!(!keywords(&s, at_walker).has(Keyword::Trample));

    s.advance_to_active_step(0, StepKind::PostcombatMain);
    settle(&mut s);
    assert!(!keywords(&s, at_player).has(Keyword::Trample));
    assert_eq!(
        s.game().state.zones.size(ZoneType::Library, PlayerId(1)),
        library - 2,
        "one trigger per creature that hit the player, none for the planeswalker"
    );
    let exiled = now(&s, top[0]);
    assert_eq!(zone_of(&s, exiled), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, top[2]), Some(ZoneType::Library));
    // {2}{U} paid with three red; two red is short.
    s.set_player_mana_pool(0, "RR");
    assert!(!castable(&mut s, exiled));
    s.set_player_mana_pool(0, "RRR");
    assert!(castable(&mut s, exiled));
    cast_card(&mut s, exiled);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Cephalid Inkmage").len(),
        1
    );
}

/// The Curse falls off a player who gains protection from everything
/// (CR 702.16j, 704.5m) and goes to its owner's graveyard.
#[test]
fn curse_of_hospitality_falls_off_a_player_with_protection_from_everything() {
    let mut s = five_color_setup(&["Curse of Hospitality"]);
    let curse = hospitality_on_opponent(&mut s);
    let card = card_of(&s, curse);
    player_effect(
        &mut s,
        1,
        protection(SourceQuality::Everything),
        EffectDuration::EndOfTurn,
    );
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

/// Radiant Grace pumps its creature; when that creature dies it returns
/// transformed as Radiant Restraints enchanting the opponent, whose
/// creatures then enter tapped while its controller's do not.
#[test]
fn radiant_grace_returns_as_restraints_on_the_opponent() {
    for another_creature in [false, true] {
        let mut s = response_priority_setup(&[
            "Radiant Grace",
            "Gray Ogre",
            "Glory Seeker",
            "Hero's Downfall",
        ]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        if another_creature {
            s.force_permanent_on_battlefield(0, "Glory Seeker");
        }
        let grace = cast(&mut s, "Radiant Grace");
        if another_creature {
            assert!(s.choose_target(Target::Permanent(ogre)));
        }
        settle(&mut s);
        assert_eq!(s.game().characteristics(ogre).pt(), (3, 2));
        assert!(keywords(&s, ogre).has(Keyword::Vigilance));

        cast(&mut s, "Hero's Downfall");
        if another_creature {
            assert!(s.choose_target(Target::Permanent(ogre)));
        }
        settle(&mut s);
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
        // Only creatures: the enchanted player's land enters untapped.
        let land = move_from_library(&mut s, 1, "Mountain", ZoneType::Battlefield);
        settle(&mut s);
        assert!(!permanent(&s, permanent_of(&s, land).unwrap()).tapped);
    }
}

/// Radiant Restraints' entry replacement is one of its own abilities: once the
/// Aura loses them, the enchanted player's creatures enter untapped.
#[test]
fn radiant_restraints_stops_tapping_once_it_loses_its_abilities() {
    let mut s = response_priority_setup(&["Radiant Grace", "Gray Ogre", "Hero's Downfall"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let grace = cast(&mut s, "Radiant Grace");
    settle(&mut s);
    cast(&mut s, "Hero's Downfall");
    settle(&mut s);
    let restraints = permanent_of(&s, grace).expect("Radiant Grace returns");
    assert_eq!(current_object(&s, grace).name, "Radiant Restraints");
    let _ = ogre;

    let tapped = move_from_library(&mut s, 1, "Gray Ogre", ZoneType::Battlefield);
    settle(&mut s);
    assert!(permanent(&s, permanent_of(&s, tapped).unwrap()).tapped);

    until_end_of_turn(&mut s, restraints, Modification::LoseAllAbilities);
    let untapped = move_from_library(&mut s, 1, "Gray Ogre", ZoneType::Battlefield);
    settle(&mut s);
    assert!(!permanent(&s, permanent_of(&s, untapped).unwrap()).tapped);
}

/// CR 303.4f: an enchant-player Aura put onto the battlefield without a
/// stated attachment enters attached to a player its controller chooses.
/// Radiant Grace's return, stripped of "attached to target opponent", asks
/// which player Radiant Restraints enchants; either seat can be chosen, a
/// player with protection from everything can't, and the suspended choice
/// survives an exact restore.
#[test]
fn radiant_restraints_returned_without_an_attachment_chooses_a_player() {
    // (player chosen, whether player 0 has protection from everything)
    for (enchanted, protected) in [
        (PlayerId(0), false),
        (PlayerId(1), false),
        (PlayerId(1), true),
    ] {
        let mut s = five_color_setup(&["Radiant Grace", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let grace = cast(&mut s, "Radiant Grace");
        assert!(s.choose_target(Target::Permanent(ogre)));
        spend_colorless(&mut s);
        settle(&mut s);
        let aura = permanent_of(&s, grace).expect("Radiant Grace resolves");
        let object = permanent(&s, aura).object;
        for Ability::Triggered { program, .. } in &mut s.game_mut().state[object].abilities {
            let Program::Effects(effects) = program else {
                panic!("expected a non-modal trigger");
            };
            for effect in effects {
                if let Effect::Move { attach_to, .. } = effect {
                    *attach_to = None;
                }
            }
        }
        if protected {
            player_effect(
                &mut s,
                0,
                protection(SourceQuality::Everything),
                EffectDuration::EndOfTurn,
            );
        }

        let host = card_of(&s, ogre);
        move_card(&mut s, host, ZoneType::Graveyard);
        s.pass_priority();
        // With only one legal player, the return proceeds without a choice.
        if !protected {
            pass_until(&mut s, ActionSpaceKind::ChooseTarget);
            assert_eq!(
                inspect::offered_targets(&s),
                [Target::Player(PlayerId(0)), Target::Player(PlayerId(1))]
            );
            s.assert_exact_restore(|s| {
                assert!(s.choose_target(Target::Player(enchanted)));
            });
        }
        settle(&mut s);
        let restraints = permanent_of(&s, grace).expect("Radiant Grace returns");
        assert_eq!(current_object(&s, grace).name, "Radiant Restraints");
        assert_eq!(
            permanent(&s, restraints).attached_player(),
            Some(enchanted),
            "{enchanted:?} {protected}"
        );
    }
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

    // A creature token dies but is not a creature card.
    let token = s
        .game_mut()
        .create_token("token.flying_spirit", PlayerId(0))
        .unwrap();
    let token = card_of(&s, token);
    move_card(&mut s, token, ZoneType::Graveyard);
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

#[test]
fn soulcipher_board_uses_graveyard_card_types_not_battlefield_creature_types() {
    let mut s = five_color_setup(&["Soulcipher Board", "Gray Ogre"]);
    let card = play::enter_and_settle(&mut s, "Soulcipher Board");
    let board = permanent_of(&s, card).unwrap();
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    for modification in [
        Modification::BecomeCreature,
        Modification::SetBasePt {
            power: Some(2),
            toughness: Some(2),
        },
    ] {
        until_end_of_turn(&mut s, forest, modification);
    }
    assert!(s.game().characteristics(forest).is_creature());
    let land = card_of(&s, forest);
    move_card(&mut s, land, ZoneType::Graveyard);
    settle_triggers(&mut s);
    assert_eq!(zone_of(&s, land), Some(ZoneType::Graveyard));
    assert_eq!(counters_of(&s, board, CounterKind::Omen), 3);

    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::SetTypes {
            types: vec![CardType::Artifact],
            subtypes: Vec::new(),
        },
    );
    assert!(!s.game().characteristics(ogre).is_creature());
    let creature = card_of(&s, ogre);
    move_card(&mut s, creature, ZoneType::Graveyard);
    settle_triggers(&mut s);
    assert_eq!(zone_of(&s, creature), Some(ZoneType::Graveyard));
    assert_eq!(counters_of(&s, board, CounterKind::Omen), 2);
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
        "Lantern Bearer",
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
    let (power, toughness) = s.game().characteristics(comber).pt();

    let grace = cast(&mut s, "Radiant Grace");
    assert!(s.choose_target(Target::Permanent(comber)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(spirit_tokens(&s), 2);
    assert_eq!(
        permanent(&s, permanent_of(&s, grace).unwrap()).attached_object(),
        Some(card_of(&s, comber))
    );
    assert_eq!(
        s.game().characteristics(comber).pt(),
        (power + 1, toughness)
    );

    let lift = disturb_onto(&mut s, "Lantern Bearer", comber);
    settle(&mut s);
    assert_eq!(spirit_tokens(&s), 3);
    let lift = permanent_of(&s, lift).unwrap();
    assert_eq!(name(&s, lift), "Lanterns' Lift");
    assert_eq!(
        permanent(&s, lift).attached_object(),
        Some(card_of(&s, comber))
    );
    assert_eq!(
        s.game().characteristics(comber).pt(),
        (power + 2, toughness + 1)
    );
}

/// Disturbed as Brinebound Gift, the Aura makes a Spirit as it enters and
/// whenever an Aura spell targets its creature, not another creature.
#[test]
fn brinebound_gift_makes_spirits_for_its_creature() {
    let mut s = five_color_setup(&[
        "Brine Comber",
        "Gray Ogre",
        "Drogskol Infantry",
        "Radiant Grace",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let other = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let gift = disturb_onto(&mut s, "Brine Comber", ogre);
    settle(&mut s);
    assert_eq!(spirit_tokens(&s), 1);

    disturb_onto(&mut s, "Drogskol Infantry", other);
    settle(&mut s);
    assert_eq!(spirit_tokens(&s), 1);
    let grace = cast(&mut s, "Radiant Grace");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(spirit_tokens(&s), 2);
    for aura in [gift, grace] {
        assert_eq!(
            permanent(&s, permanent_of(&s, aura).unwrap()).attached_object(),
            Some(card_of(&s, ogre))
        );
    }
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 2));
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
    let rallier_id = permanent(&s, rallier).id.0;
    for viewer in [PlayerId(0), PlayerId(1)] {
        assert_eq!(
            s.game().permanent_details(viewer)[&rallier_id].restrictions,
            vec![managym::experience::RestrictionView {
                kind: managym::experience::PermanentRestriction::CantAttackAlone,
                source: None,
                amount: None,
            }]
        );
    }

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
    assert!(permanent(&s, ogre).attacking);
    assert!(permanent(&s, rallier).tapped);
}

#[test]
fn militia_rallier_targets_untapped_creatures_and_cannot_add_attackers() {
    let mut s = five_color_setup(&[
        "Militia Rallier",
        "Gray Ogre",
        "Hill Giant",
        "Llanowar Elves",
    ]);
    let rallier = s.force_permanent_on_battlefield(0, "Militia Rallier");
    let partner = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let tapped = s.force_permanent_on_battlefield(0, "Hill Giant");
    let untapped = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    clear_summoning_sickness(&mut s, tapped);
    s.game_mut().state.permanents[tapped]
        .as_mut()
        .unwrap()
        .tapped = true;

    attack(&mut s, &[rallier, partner]);
    assert_eq!(declared_attackers(&s), [rallier, partner]);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(!permanent(&s, untapped).tapped);
    let mut choose_untapped = s.clone();
    assert!(choose_untapped.choose_target(Target::Permanent(untapped)));
    settle(&mut choose_untapped);
    assert!(!permanent(&choose_untapped, untapped).tapped);

    assert!(s.choose_target(Target::Permanent(tapped)));
    settle(&mut s);
    assert!(!permanent(&s, tapped).tapped);
    assert_eq!(declared_attackers(&s), [rallier, partner]);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 15);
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

#[test]
fn gutter_skulker_and_shortcut_stay_blocked_when_their_partner_leaves() {
    for disturb in [false, true] {
        let mut s = five_color_setup(&[
            "Gutter Skulker",
            "Gray Ogre",
            "Hill Giant",
            "Lightning Bolt",
        ]);
        let attacker = if disturb {
            let host = s.force_permanent_on_battlefield(0, "Gray Ogre");
            disturb_onto(&mut s, "Gutter Skulker", host);
            settle(&mut s);
            host
        } else {
            s.force_permanent_on_battlefield(0, "Gutter Skulker")
        };
        let partner = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let blocker = s.force_permanent_on_battlefield(1, "Hill Giant");
        until_end_of_turn(&mut s, blocker, Modification::pump(0, 1));
        let partner_card = card_of(&s, partner);
        attack(&mut s, &[attacker, partner]);
        pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
        choose(&mut s, |action| {
            matches!(action, Action::DeclareBlocker { blocker: b, attacker: Some(a), .. }
                if *b == blocker && *a == attacker)
        });

        bolt(&mut s, partner);
        assert_eq!(zone_of(&s, partner_card), Some(ZoneType::Graveyard));
        assert_eq!(declared_attackers(&s), [attacker]);
        assert!(s.game().state.combat.as_ref().unwrap().is_blocked(attacker));

        s.advance_to_active_step(0, StepKind::PostcombatMain);
        s.assert_life(1, 20);
        assert_eq!(permanent(&s, blocker).damage, if disturb { 2 } else { 3 });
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
        .filter(|effect| effect.duration == EffectDuration::ControllersNextUntapStep)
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

#[test]
fn fleeting_spirit_stays_dead_if_destroyed_in_response() {
    let mut s = five_color_setup(&["Fleeting Spirit", "Hill Giant"]);
    let spirit = s.force_permanent_on_battlefield(0, "Fleeting Spirit");
    let card = card_of(&s, spirit);
    let discard = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    activate(&mut s, spirit, 1);
    select_card(&mut s, discard);
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [StackObject::ActivatedAbility(_)]
    ));

    move_card(&mut s, card, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

#[test]
fn fleeting_spirit_can_leave_between_first_strike_and_regular_damage() {
    let mut s = five_color_setup(&["Fleeting Spirit", "Hill Giant", "Gray Ogre", "Plains"]);
    let spirit = s.force_permanent_on_battlefield(0, "Fleeting Spirit");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let spirit_card = card_of(&s, spirit);
    for card in ["Plains", "Hill Giant", "Gray Ogre"] {
        plant_in_graveyard(&mut s, 0, card);
    }
    let discard = force_new_card_in_hand(&mut s, 0, "Plains");
    activate(&mut s, spirit, 0);
    while s.action_space().kind == ActionSpaceKind::LookAndSelect {
        let card = offered_cards(&s)[0];
        select_card(&mut s, card);
    }
    settle(&mut s);
    // Keep the blocker alive to deal regular combat damage if Spirit stays.
    until_end_of_turn(&mut s, giant, Modification::pump(0, 1));
    attack(&mut s, &[spirit, ogre]);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    choose(&mut s, |action| {
        matches!(action, Action::DeclareBlocker { blocker, attacker: Some(a), .. }
            if *blocker == giant && *a == spirit)
    });
    s.advance_until(
        |s| {
            s.action_space().kind == ActionSpaceKind::Priority
                && s.game()
                    .state
                    .combat
                    .as_ref()
                    .is_some_and(|combat| combat.in_first_strike_damage_step())
        },
        "priority after first strike damage".into(),
    );
    assert_eq!(permanent(&s, giant).damage, 3);
    s.assert_life(1, 20);

    let mut stays = s.clone();
    stays.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(zone_of(&stays, spirit_card), Some(ZoneType::Graveyard));

    activate(&mut s, spirit, 1);
    settle(&mut s);
    assert_eq!(zone_of(&s, discard), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, spirit_card), Some(ZoneType::Exile));
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 18);
    assert_eq!(zone_of(&s, spirit_card), Some(ZoneType::Exile));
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

/// Lethal combat damage is checked before Voice's life-gain trigger resolves.
#[test]
fn voice_of_the_blessed_dies_before_its_life_gain_trigger_resolves() {
    for (blocker, lethal) in [("Llanowar Elves", false), ("Runeclaw Bear", true)] {
        let mut s = five_color_setup(&["Voice of the Blessed", "Healer's Hawk", blocker]);
        let voice = s.force_permanent_on_battlefield(0, "Voice of the Blessed");
        let voice_card = card_of(&s, voice);
        let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk");
        s.force_permanent_on_battlefield(1, blocker);
        for attacker in [voice, hawk] {
            clear_summoning_sickness(&mut s, attacker);
        }
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with_group(&mut s, &[voice, hawk]);
        pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
        s.declare_block();
        s.advance_to_active_step(0, StepKind::CombatDamage);
        s.assert_life(0, 21);
        assert!(matches!(
            s.game().state.stack_objects.last(),
            Some(trigger @ StackObject::TriggeredAbility(_)) if trigger.source_object() == Some(voice_card)
        ));
        if lethal {
            assert_eq!(zone_of(&s, voice_card), Some(ZoneType::Graveyard));
        } else {
            assert_eq!(permanent(&s, voice).damage, 1);
            assert_eq!(counters(&s, voice), 0);
        }
        settle(&mut s);
        if lethal {
            assert_eq!(zone_of(&s, voice_card), Some(ZoneType::Graveyard));
        } else {
            assert_eq!(counters(&s, voice), 1);
        }
    }
}

#[test]
fn voice_of_the_blessed_gaining_flying_does_not_undo_a_block() {
    let mut s = five_color_setup(&["Voice of the Blessed", "Gray Ogre"]);
    let voice = s.force_permanent_on_battlefield(0, "Voice of the Blessed");
    let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let blocker_card = card_of(&s, blocker);
    s.game_mut().create_token("token.food", PlayerId(0));
    set_counters(&mut s, voice, CounterKind::PlusOnePlusOne, 3);
    assert!(!keywords(&s, voice).has(Keyword::Flying));
    clear_summoning_sickness(&mut s, voice);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, voice);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    s.declare_block();
    s.set_player_mana_pool(0, "CC");
    activate_named(&mut s, "Food Token", 0);
    settle(&mut s);
    assert_eq!(s.current_step(), StepKind::DeclareBlockers);
    assert!(keywords(&s, voice).has(Keyword::Flying));

    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 20);
    assert_eq!(permanent(&s, voice).damage, 2);
    assert_eq!(zone_of(&s, blocker_card), Some(ZoneType::Graveyard));
}

/// Hallowed Haunting gives your creatures flying and vigilance only while
/// you control seven or more enchantments.
#[test]
fn hallowed_haunting_grants_flying_and_vigilance_at_seven_enchantments() {
    let mut s = five_color_setup(&[
        "Hallowed Haunting",
        "Fervor",
        "Garruk's Uprising",
        "Gray Ogre",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Garruk's Uprising");
    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Fervor");
        s.force_permanent_on_battlefield(0, "Hallowed Haunting");
    }
    let six = keywords(&s, ogre);
    assert!(six.has(Keyword::Haste));
    assert!(!six.has(Keyword::Flying));

    // Only the seventh enchantment grants its keywords after the loss.
    until_end_of_turn(&mut s, ogre, Modification::LoseAllAbilities);
    // Between our Hauntings, the other controller asks the same question
    // with too few enchantments. Each grant must use its own seat's answer.
    s.force_permanent_on_battlefield(1, "Hallowed Haunting");
    let seventh = s.force_permanent_on_battlefield(0, "Hallowed Haunting");
    let held = keywords(&s, ogre);
    assert!(held.has(Keyword::Flying) && held.has(Keyword::Vigilance));
    assert!(!held.has(Keyword::Haste) && !held.has(Keyword::Trample));
    let opposing = keywords(&s, enemy);
    assert!(opposing.has(Keyword::Trample));
    assert!(!opposing.has(Keyword::Flying) && !opposing.has(Keyword::Haste));

    let entrant = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let fresh = keywords(&s, entrant);
    assert!(fresh.has(Keyword::Flying) && fresh.has(Keyword::Haste));

    let seventh = card_of(&s, seventh);
    move_card(&mut s, seventh, ZoneType::Graveyard);
    assert!(!keywords(&s, ogre).has(Keyword::Flying));
    assert!(!keywords(&s, entrant).has(Keyword::Vigilance));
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

#[test]
fn cradle_of_safety_grants_hexproof_to_its_last_attachment_after_leaving() {
    let mut s = five_color_setup(&["Cradle of Safety", "Gray Ogre", "Disenchant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let aura = cast(&mut s, "Cradle of Safety");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let cradle = permanent_of(&s, aura).unwrap();
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 3));
    assert!(!keywords(&s, ogre).has(Keyword::Hexproof));
    assert_eq!(s.game().state.stack_objects.len(), 1);

    cast(&mut s, "Disenchant");
    assert!(s.choose_target(Target::Permanent(cradle)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, aura), Some(ZoneType::Graveyard));
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
    assert!(!keywords(&s, ogre).has(Keyword::Hexproof));
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);
    assert!(keywords(&s, ogre).has(Keyword::Hexproof));
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(!keywords(&s, ogre).has(Keyword::Hexproof));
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
    for (spirit, enchantment, same_permanent, islands, castable_with) in [
        (false, false, false, 2, false),
        (true, false, false, 2, true),
        (false, true, false, 2, true),
        (true, false, false, 1, false),
        (true, true, false, 1, true),
        (true, true, true, 1, true),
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
            let geist = s.force_permanent_on_battlefield(0, "Dawnhart Geist");
            if same_permanent {
                until_end_of_turn(
                    &mut s,
                    geist,
                    Modification::AddTypes(vec![CardType::Enchantment]),
                );
            }
        }
        if enchantment && !same_permanent {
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
            "{spirit} {enchantment} {same_permanent} {islands}"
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
    // Restricting which attackers it blocks is not "can't block".
    assert!(cant_block_sources(&s, wanderlight).is_empty());
}

/// Falkenrath Forebear can't block: it is never asked to, and Academy shows
/// the restriction as its own.
#[test]
fn falkenrath_forebear_cant_block() {
    let mut s = five_color_setup(&["Falkenrath Forebear", "Gray Ogre"]);
    let forebear = s.force_permanent_on_battlefield(1, "Falkenrath Forebear");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert_eq!(cant_block_sources(&s, forebear), [None]);
    assert_eq!(blocks_against(&mut s, attacker), [(ogre, vec![attacker])]);
}

/// Blood Hypnotist can't block; a "can't block this turn" effect on it adds
/// no second restriction of its own.
#[test]
fn blood_hypnotist_cant_block_and_reports_itself_once() {
    let mut s = five_color_setup(&["Blood Hypnotist", "Gray Ogre"]);
    let hypnotist = s.force_permanent_on_battlefield(1, "Blood Hypnotist");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert_eq!(cant_block_sources(&s, hypnotist), [None]);
    until_end_of_turn(
        &mut s,
        hypnotist,
        Modification::Restriction(Restriction::CantBlock),
    );
    assert_eq!(cant_block_sources(&s, hypnotist), [None]);
    assert_eq!(blocks_against(&mut s, attacker), [(ogre, vec![attacker])]);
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
    s.advance_to_active_step(1, StepKind::PostcombatMain);
    s.set_player_mana_pool(1, "4W");
    refresh(&mut s);
    assert!(
        !can_activate(&s, imprisonment),
        "the enchanted creature's controller cannot activate the Aura"
    );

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

/// Rending Flame deals 5 to a creature and, only when it is a Spirit, 2 to
/// that creature's controller, though the 5 is already lethal: state-based
/// actions wait until the spell has resolved (CR 704.3).
#[test]
fn rending_flame_burns_a_spirits_controller_too() {
    for (target, life) in [("Wanderlight Spirit", 18), ("Gray Ogre", 20)] {
        let mut s = five_color_setup(&["Rending Flame", target]);
        let creature = s.force_permanent_on_battlefield(1, target);
        let card = card_of(&s, creature);
        cast(&mut s, "Rending Flame");
        assert!(s.choose_target(Target::Permanent(creature)));
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard), "{target}");
        s.assert_life(1, life);
        s.assert_life(0, 20);
    }
}

/// Nature's Embrace gives a creature +2/+2, gives a land "{T}: Add two mana
/// of any one color", and gives a land creature both.
#[test]
fn natures_embrace_pumps_creatures_and_doubles_lands() {
    for (host, pt, taps_for_two) in [
        ("Gray Ogre", Some((4, 4)), false),
        ("Forest", None, true),
        ("Dryad Arbor", Some((3, 3)), true),
    ] {
        let mut s = five_color_setup(&["Nature's Embrace", "Gray Ogre", "Dryad Arbor"]);
        s.allow_priority_floats();
        let enchanted = s.force_permanent_on_battlefield(0, host);
        clear_summoning_sickness(&mut s, enchanted);
        cast(&mut s, "Nature's Embrace");
        assert!(s.choose_target(Target::Permanent(enchanted)));
        spend_colorless(&mut s);
        settle(&mut s);
        if let Some(pt) = pt {
            assert_eq!(s.game().characteristics(enchanted).pt(), pt, "{host}");
        }
        let granted = s
            .game()
            .characteristics(enchanted)
            .activated_abilities
            .len();
        assert_eq!(granted == 1, taps_for_two, "{host}");
        if taps_for_two {
            s.set_player_mana_pool(0, "0");
            activate(&mut s, enchanted, 0);
            choose_mode(&mut s, 0);
            assert!(permanent(&s, enchanted).tapped, "{host}");
            assert_eq!(s.game().state.players[0].mana_pool.total(), 2, "{host}");
        }
    }
}

/// Heron of Hope adds one to each life gain: Dawnhart Geist's 2 becomes 3
/// when Sheltering Boughs is cast (which then draws and gives +1/+3), and
/// Traveling Minister's 1 becomes 2, each growing Voice of the Blessed once.
#[test]
fn heron_of_hope_adds_one_to_each_life_gain() {
    let mut s = five_color_setup(&[
        "Heron of Hope",
        "Dawnhart Geist",
        "Voice of the Blessed",
        "Traveling Minister",
        "Sheltering Boughs",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Heron of Hope");
    s.force_permanent_on_battlefield(0, "Dawnhart Geist");
    let voice = s.force_permanent_on_battlefield(0, "Voice of the Blessed");
    let minister = s.force_permanent_on_battlefield(0, "Traveling Minister");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, minister);

    let hand = s.zone_size(0, ZoneType::Hand);
    cast(&mut s, "Sheltering Boughs");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    s.assert_life(0, 23);
    s.assert_zone_size(0, ZoneType::Hand, hand + 1);
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 5));

    activate(&mut s, minister, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    s.assert_life(0, 25);
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 5));
    assert_eq!(counters_of(&s, voice, CounterKind::PlusOnePlusOne), 2);
}

/// A computed gain is one event, even when several Herons replace it.
#[test]
fn heron_of_hope_adds_one_per_heron_to_a_computed_gain() {
    for herons in 1..=3 {
        let mut s = five_color_setup(&[
            "Heron of Hope",
            "Voice of the Blessed",
            "Archway Angel",
            "Azorius Guildgate",
        ]);
        let voice = s.force_permanent_on_battlefield(0, "Voice of the Blessed");
        for _ in 0..herons {
            s.force_permanent_on_battlefield(0, "Heron of Hope");
        }
        force_lands(&mut s, 0, "Azorius Guildgate", 2);
        play::enter_and_settle(&mut s, "Archway Angel");
        s.assert_life(0, 24 + herons);
        assert_eq!(counters(&s, voice), 1);
    }
}

/// Two points of lifelink damage make one gain per source, not per recipient.
#[test]
fn heron_and_voice_count_one_life_gain_per_combat_damage_source() {
    let mut s = five_color_setup(&[
        "Heron of Hope",
        "Voice of the Blessed",
        "Markov Purifier",
        "Healer's Hawk",
        "Savannah Lions",
    ]);
    s.force_permanent_on_battlefield(0, "Heron of Hope");
    let voice = s.force_permanent_on_battlefield(0, "Voice of the Blessed");

    let mut split = s.clone();
    let purifier = split.force_permanent_on_battlefield(0, "Markov Purifier");
    let lions = split.force_permanent_on_battlefield(1, "Savannah Lions");
    let lions_card = card_of(&split, lions);
    clear_summoning_sickness(&mut split, purifier);
    until_end_of_turn(
        &mut split,
        purifier,
        Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
    );
    split.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut split, purifier);
    pass_until(&mut split, ActionSpaceKind::DeclareBlocker);
    split.declare_block();
    pass_until(&mut split, ActionSpaceKind::Modal);
    choose_mode(&mut split, 1);
    split.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(zone_of(&split, lions_card), Some(ZoneType::Graveyard));
    split.assert_life(1, 19);
    split.assert_life(0, 23);
    assert_eq!(counters(&split, voice), 1);

    let hawks = [(); 2].map(|_| s.force_permanent_on_battlefield(0, "Healer's Hawk"));
    for hawk in hawks {
        clear_summoning_sickness(&mut s, hawk);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &hawks);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 18);
    s.assert_life(0, 24);
    assert_eq!(counters(&s, voice), 2);
}

/// Heron of Hope buys lifelink until end of turn for {1}{W}.
#[test]
fn heron_of_hope_gains_lifelink_until_end_of_turn() {
    let mut s = five_color_setup(&["Heron of Hope"]);
    let heron = s.force_permanent_on_battlefield(0, "Heron of Hope");
    activate(&mut s, heron, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(keywords(&s, heron).has(Keyword::Lifelink));
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(!keywords(&s, heron).has(Keyword::Lifelink));
}

/// Traveling Minister activates only as a sorcery: not while a spell is on
/// the stack.
#[test]
fn traveling_minister_activates_only_as_a_sorcery() {
    let mut s = five_color_setup(&["Traveling Minister", "Gray Ogre"]);
    let minister = s.force_permanent_on_battlefield(0, "Traveling Minister");
    clear_summoning_sickness(&mut s, minister);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_activate(&s, minister));
    cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    assert!(!s.game().state.stack_objects.is_empty());
    assert!(!can_activate(&s, minister));
}

#[test]
fn traveling_minister_does_not_gain_life_if_its_target_leaves() {
    let mut s = five_color_setup(&["Traveling Minister", "Gray Ogre"]);
    let minister = s.force_permanent_on_battlefield(0, "Traveling Minister");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, minister);
    activate(&mut s, minister, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));

    let mut legal = s.clone();
    settle(&mut legal);
    legal.assert_life(0, 21);
    assert_eq!(legal.game().characteristics(ogre).pt(), (3, 2));

    let victim = card_of(&s, ogre);
    move_card(&mut s, victim, ZoneType::Hand);
    settle(&mut s);
    s.assert_life(0, 20);
}

/// Estwald Shieldbasher's attack trigger offers {1} for indestructible
/// until end of turn; declining leaves it destructible.
#[test]
fn estwald_shieldbasher_may_pay_one_for_indestructible() {
    for pay in [true, false] {
        let mut s = five_color_setup(&["Estwald Shieldbasher"]);
        let basher = s.force_permanent_on_battlefield(0, "Estwald Shieldbasher");
        clear_summoning_sickness(&mut s, basher);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with_group(&mut s, &[basher]);
        s.set_player_mana_pool(0, "C");
        resolve_top(&mut s);
        if pay {
            choose(&mut s, |a| {
                !matches!(a, Action::Decline { .. } | Action::PassPriority { .. })
            });
        }
        settle(&mut s);
        assert_eq!(keywords(&s, basher).has(Keyword::Indestructible), pay);
        s.advance_to_active_step(1, StepKind::Upkeep);
        assert!(!keywords(&s, basher).has(Keyword::Indestructible));
    }
}

/// Cruel Witness surveils 1 for each noncreature spell its controller
/// casts, not for creature spells.
#[test]
fn cruel_witness_surveils_on_noncreature_spells() {
    let surveils = |s: &mut Scenario| {
        s.drain_events()
            .iter()
            .filter(|event| matches!(event, GameEvent::Surveilled { .. }))
            .count()
    };
    let mut s = five_color_setup(&["Cruel Witness", "Sheltering Boughs", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Cruel Witness");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.drain_events();
    cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(surveils(&mut s), 0);
    cast(&mut s, "Sheltering Boughs");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(surveils(&mut s), 1);
}

#[test]
fn cruel_witness_can_leave_the_surveilled_card_on_top() {
    use managym::experience::LookAction;

    for put_in_graveyard in [false, true] {
        let mut s = five_color_setup(&["Cruel Witness", "Lightning Bolt"]);
        s.force_permanent_on_battlefield(0, "Cruel Witness");
        let top = pin_top(&mut s, &["Forest", "Island"]);
        s.game_mut().enable_presentation();
        cast(&mut s, "Lightning Bolt");
        target_opponent(&mut s);
        resolve_top(&mut s);
        assert!(offered_cards(&s).contains(&top[0]));
        if put_in_graveyard {
            select_card(&mut s, top[0]);
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        if put_in_graveyard {
            assert_eq!(zone_of(&s, now(&s, top[0])), Some(ZoneType::Graveyard));
            assert_eq!(library_top(&s, 0), top[1]);
        } else {
            assert_eq!(library_top(&s, 0), top[0]);
        }
        let facts = s.game().presentation_facts(PlayerId(0));
        let lines = || facts.iter().flat_map(|fact| &fact.lines);
        assert!(lines().any(|line| matches!(
            line.kind,
            PresentationKind::Looked {
                action: LookAction::Surveil,
                ..
            }
        )));
        assert!(!lines().any(|line| matches!(line.kind, PresentationKind::Milled { .. })));
    }
}

#[test]
fn sheltering_boughs_does_not_enter_or_draw_if_its_target_dies_in_response() {
    for target_dies in [false, true] {
        let mut s = five_color_setup(&["Sheltering Boughs", "Gray Ogre", "Lightning Bolt"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let top = pin_top(&mut s, &["Forest"])[0];
        let aura = cast(&mut s, "Sheltering Boughs");
        assert!(s.choose_target(Target::Permanent(ogre)));
        spend_colorless(&mut s);
        s.drain_events();
        if target_dies {
            bolt(&mut s, ogre);
            assert!(s.game().state.permanents[ogre].is_none());
            assert_eq!(zone_of(&s, aura), Some(ZoneType::Stack));
        }
        settle(&mut s);
        if target_dies {
            assert_eq!(zone_of(&s, aura), Some(ZoneType::Graveyard));
            assert_eq!(library_top(&s, 0), top);
            assert!(!s.drain_events().iter().any(|event| matches!(
                event,
                GameEvent::CardMoved {
                    to: ZoneType::Battlefield,
                    ..
                }
            )));
        } else {
            assert_eq!(zone_of(&s, aura), Some(ZoneType::Battlefield));
            assert_eq!(zone_of(&s, top), Some(ZoneType::Hand));
        }
    }
}

/// Resistance Squad draws only with another Human, checked as it enters
/// and again on resolution (CR 603.4): a Human leaving in response stops
/// the draw.
#[test]
fn resistance_squad_draws_with_another_human_at_both_checks() {
    for (human, leaves) in [(false, false), (true, false), (true, true)] {
        let mut s = five_color_setup(&["Resistance Squad", "Traveling Minister"]);
        let minister = human.then(|| s.force_permanent_on_battlefield(0, "Traveling Minister"));
        cast(&mut s, "Resistance Squad");
        spend_colorless(&mut s);
        let hand = s.zone_size(0, ZoneType::Hand);
        resolve_top(&mut s);
        if leaves {
            let card = card_of(&s, minister.unwrap());
            move_card(&mut s, card, ZoneType::Graveyard);
        }
        settle(&mut s);
        let drew = human && !leaves;
        s.assert_zone_size(0, ZoneType::Hand, hand + usize::from(drew));
    }
}

// ---------------------------------------------------------------------------
// Next-untap-step freezes, relational P/T, land types and counter history
// ---------------------------------------------------------------------------

fn chill(s: &mut Scenario, target: PermanentId) {
    let card = force_new_card_in_hand(s, 0, "Chill of the Grave");
    cast_card(s, card);
    drive(s, Target::Permanent(target));
}

fn freezes(s: &Scenario) -> usize {
    s.game()
        .state
        .effects
        .iter()
        .filter(|effect| effect.duration == EffectDuration::ControllersNextUntapStep)
        .count()
}

#[test]
fn chill_of_the_grave_costs_one_less_regardless_of_zombie_count() {
    let mut s = five_color_unfunded_setup(&[
        "Chill of the Grave",
        "Catapult Fodder",
        "Undead Butler",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Undead Butler");
    let card = force_new_card_in_hand(&mut s, 0, "Chill of the Grave");
    s.set_player_mana_pool(0, "1U");
    assert!(!castable(&mut s, card), "an opponent's Zombie isn't yours");
    s.force_permanent_on_battlefield(0, "Catapult Fodder");
    assert!(castable(&mut s, card));
    s.force_permanent_on_battlefield(0, "Undead Butler");
    assert!(castable(&mut s, card));
    s.set_player_mana_pool(0, "U");
    assert!(
        !castable(&mut s, card),
        "two Zombies still reduce by only one"
    );
}

/// The target misses only its controller's next untap step (CR 502.3).
/// Two freezes cast in one turn end together after that one step.
#[test]
fn chill_of_the_grave_skips_only_controllers_next_untap_step() {
    let mut s = five_color_setup(&["Chill of the Grave", "Gray Ogre"]);
    let card = force_new_card_in_hand(&mut s, 0, "Chill of the Grave");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast_card(&mut s, card);
    drive(&mut s, Target::Permanent(ogre));
    assert!(inspect::tapped(&s, ogre));
    assert_eq!(s.zone_size(0, ZoneType::Hand), 1, "drew a card");
    chill(&mut s, ogre);
    assert_eq!(freezes(&s), 2);

    s.advance_to_active_step(1, StepKind::Main);
    assert!(inspect::tapped(&s, ogre), "skipped one untap step");
    assert_eq!(freezes(&s), 0, "both end after that step");
    s.advance_to_active_step(0, StepKind::Main);
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!inspect::tapped(&s, ogre), "untaps on the following one");
}

/// "Its controller's next untap step" follows control (CR 611.2b): a frozen
/// creature that changes controllers misses its new controller's untap step,
/// not the old one's.
#[test]
fn chill_of_the_grave_follows_a_control_change() {
    let mut s = five_color_setup(&["Chill of the Grave", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    chill(&mut s, ogre);
    let affected = s.game().affected_permanent(ogre).unwrap();
    s.game_mut().apply_continuous(
        None,
        PlayerId(0),
        [affected],
        Modification::Control,
        EffectDuration::Indefinite,
    );

    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(freezes(&s), 1, "not its controller's untap step");
    s.advance_to_active_step(0, StepKind::Main);
    assert!(inspect::tapped(&s, ogre));
    assert_eq!(freezes(&s), 0);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(!inspect::tapped(&s, ogre));
}

/// Catapult Fodder counts effective toughness against effective power
/// (CR 208.1) when its trigger would trigger and again as it resolves
/// (CR 603.4); Catapult Captain drains the sacrificed creature's toughness.
#[test]
fn catapult_fodder_checks_layered_pt_and_captain_drains_toughness() {
    let names = [
        "Catapult Fodder",
        "Geralf, Visionary Stitcher",
        "Hiveheart Shaman",
    ];
    let setup = || {
        let mut s = five_color_setup(&names);
        let ids: Vec<PermanentId> = names
            .iter()
            .map(|name| s.force_permanent_on_battlefield(0, name))
            .collect();
        (s, ids)
    };

    // A pumped Geralf (4/4) leaves two: no trigger.
    let (mut s, ids) = setup();
    until_end_of_turn(&mut s, ids[1], Modification::pump(3, 0));
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert_eq!(stack_len(&s), 0);
    assert_eq!(name(&s, ids[0]), "Catapult Fodder");

    // Pumped in response: the intervening "if" fails on resolution.
    let (mut s, ids) = setup();
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert_eq!(stack_len(&s), 1);
    until_end_of_turn(&mut s, ids[1], Modification::pump(3, 0));
    settle(&mut s);
    assert_eq!(name(&s, ids[0]), "Catapult Fodder");

    let (mut s, ids) = setup();
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    settle(&mut s);
    let captain = ids[0];
    assert_eq!(name(&s, captain), "Catapult Captain");
    assert_eq!(s.game().characteristics(captain).pt(), (2, 6));

    clear_summoning_sickness(&mut s, captain);
    s.set_player_mana_pool(0, "2B");
    activate(&mut s, captain, 0);
    drive(&mut s, Target::Player(PlayerId(1)));
    let sacrificed = [ids[1], ids[2]]
        .into_iter()
        .find(|id| s.game().state.permanents[*id].is_none())
        .expect("another creature was sacrificed");
    let toughness = if sacrificed == ids[1] { 4 } else { 5 };
    assert_eq!(s.life(1), 20 - toughness);
}

/// CR 205.3i: Hiveheart Shaman finds a basic land sharing no land type with
/// any land you control, reading layered subtypes. Its Insect gets a counter
/// per basic land type among your lands.
#[test]
fn hiveheart_shaman_excludes_controlled_land_types_including_duals() {
    let mut s = five_color_setup(&["Hiveheart Shaman"]);
    for land in ["Plains", "Island", "Swamp", "Mountain", "Forest"] {
        for id in s.battlefield_permanents_named(0, land) {
            let object = s.game().permanent_object(id).unwrap();
            move_card(&mut s, object, ZoneType::Library);
        }
    }
    s.force_permanent_on_battlefield(0, "Forest");
    let dual = s.force_permanent_on_battlefield(0, "Forest");
    until_end_of_turn(
        &mut s,
        dual,
        Modification::AddSubtypes(vec!["Mountain".into(), "Plains".into()]),
    );
    let shaman = s.force_permanent_on_battlefield(0, "Hiveheart Shaman");
    clear_summoning_sickness(&mut s, shaman);

    activate(&mut s, shaman, 0);
    settle(&mut s);
    let insect = only(&s, 0, "Insect Token");
    assert_eq!(counters(&s, insect), 3, "Forest, Mountain and Plains");

    attack(&mut s, &[shaman]);
    while s.action_space().kind != ActionSpaceKind::Modal {
        let pass = s
            .action_space()
            .actions
            .iter()
            .position(|action| matches!(action, Action::PassPriority { .. }));
        s.step_action(pass.unwrap_or(0));
    }
    choose_mode(&mut s, 0);
    let mut offered: Vec<String> = offered_cards(&s)
        .into_iter()
        .map(|object| s.game().state[object].name.clone())
        .collect();
    offered.sort();
    offered.dedup();
    assert_eq!(offered, ["Island", "Swamp"]);
    // Sampling reads the land types captured as the search began.
    let Some(managym::flow::decision::Decision::SelectObjects {
        from: Some(managym::flow::decision::SelectionDomain::Zone(from)),
        ..
    }) = s
        .game()
        .state
        .suspended_decision
        .as_ref()
        .map(|d| &d.decision)
    else {
        panic!("the search is a zone selection");
    };
    assert_eq!(from.predicate.source_relation, None);
    let excluded: Vec<_> = from
        .predicate
        .none_of
        .iter()
        .filter_map(|p| p.subtype.as_deref())
        .collect();
    assert_eq!(excluded, ["Forest", "Mountain", "Plains"]);
    let island = offered_cards(&s)
        .into_iter()
        .find(|object| s.game().state[*object].name == "Island")
        .unwrap();
    select_card(&mut s, island);
    settle(&mut s);
    let island = only(&s, 0, "Island");
    assert!(!inspect::tapped(&s, island));
}

/// CR 122.6: Sigardian Paladin reads +1/+1 counters you put on creatures
/// this turn, including those a creature enters with, but not an
/// opponent's. The grant ends with the turn.
#[test]
fn sigardian_paladin_tracks_plus_one_counters_you_put_on_creatures() {
    let mut s = five_color_setup(&["Sigardian Paladin", "Hiveheart Shaman", "Mossborn Hydra"]);
    let paladin = s.force_permanent_on_battlefield(0, "Sigardian Paladin");
    let has_both = |s: &Scenario| {
        let k = keywords(s, paladin);
        k.has(Keyword::Trample) && k.has(Keyword::Lifelink)
    };
    assert!(!has_both(&s));

    // An opponent's Hydra enters with a counter they put on it.
    let theirs = game::put_onto_battlefield(&mut s, 1, "Mossborn Hydra");
    assert_eq!(counters(&s, theirs), 1);
    assert_eq!(
        s.game().state.turn.history[1].plus_one_counters_put_on_creatures,
        1
    );
    assert!(!has_both(&s));

    // Mossborn Hydra enters with a +1/+1 counter.
    let hydra = force_new_card_in_hand(&mut s, 0, "Mossborn Hydra");
    cast_card(&mut s, hydra);
    drive(&mut s, Target::Player(PlayerId(1)));
    assert_eq!(
        s.game().state.turn.history[0].plus_one_counters_put_on_creatures,
        1
    );
    assert!(has_both(&s), "the grant follows immediately");
    move_card(&mut s, hydra, ZoneType::Graveyard);
    assert_eq!(zone_of(&s, hydra), Some(ZoneType::Graveyard));
    assert!(
        has_both(&s),
        "the creature need not still be on the battlefield"
    );

    s.advance_to_active_step(1, StepKind::Main);
    assert!(!has_both(&s), "a new turn");
}

#[test]
fn sigardian_paladin_grant_outlasts_its_target_restrictions() {
    let mut s = five_color_setup(&["Sigardian Paladin", "Gray Ogre", "Hill Giant"]);
    let paladin = s.force_permanent_on_battlefield(0, "Sigardian Paladin");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    plus_one(&mut s, ogre, 1);
    let has_grant = |s: &Scenario| {
        let k = keywords(s, ogre);
        k.has(Keyword::Trample) && k.has(Keyword::Lifelink)
    };
    assert!(!has_grant(&s));
    activate(&mut s, paladin, 0);
    assert_eq!(offered_targets(&s), [Target::Permanent(ogre)]);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(has_grant(&s));
    assert!(!keywords(&s, giant).has(Keyword::Trample));

    plus_one(&mut s, ogre, 0);
    assert!(has_grant(&s));
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::SetTypes {
            types: vec![CardType::Artifact],
            subtypes: Vec::new(),
        },
    );
    assert!(!s.game().characteristics(ogre).is_creature());
    assert!(has_grant(&s));

    s.advance_to_active_step(1, StepKind::Main);
    assert!(!keywords(&s, ogre).has(Keyword::Trample));
    assert!(!keywords(&s, ogre).has(Keyword::Lifelink));
}

// ---------------------------------------------------------------------------
// Zombies, Humans and +1/+1 counters
// ---------------------------------------------------------------------------

/// Resolve everything, taking each "you may" with the first offered action
/// that is not a decline.
fn settle_accepting(s: &mut Scenario) {
    for _ in 0..100 {
        let kind = s.action_space().kind;
        if kind == ActionSpaceKind::Priority {
            if s.game().state.stack_objects.is_empty()
                && s.game().state.suspended_decision.is_none()
            {
                return;
            }
            s.pass_priority();
            continue;
        }
        let index = s
            .action_space()
            .actions
            .iter()
            .position(|a| !matches!(a, Action::Decline { .. } | Action::PassPriority { .. }))
            .unwrap_or(0);
        s.step_action(index);
    }
    panic!("resolution did not settle")
}

fn plus_one(s: &mut Scenario, id: PermanentId, count: i32) {
    set_counters(s, id, CounterKind::PlusOnePlusOne, count);
}

fn has_subtype(s: &Scenario, id: PermanentId, subtype: &str) -> bool {
    s.game()
        .characteristics(id)
        .subtypes
        .iter()
        .any(|t| t.as_str() == subtype)
}

/// Angelic Quartermaster counters up to two other creatures, never itself.
#[test]
fn angelic_quartermaster_counters_up_to_two_other_creatures() {
    let mut s = five_color_setup(&["Angelic Quartermaster", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    cast_paid(&mut s, "Angelic Quartermaster");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let quartermaster = only(&s, 0, "Angelic Quartermaster");
    assert!(!offered_targets(&s).contains(&Target::Permanent(quartermaster)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    assert_eq!(counters(&s, ogre), 1);
    assert_eq!(counters(&s, giant), 1);
    assert_eq!(counters(&s, quartermaster), 0);
}

/// Ollenbock Escort sacrifices itself to protect a countered creature you
/// control; uncountered creatures aren't legal targets.
#[test]
fn ollenbock_escort_protects_a_countered_creature_even_after_counter_removal() {
    let mut s = five_color_setup(&[
        "Ollenbock Escort",
        "Gray Ogre",
        "Hill Giant",
        "Llanowar Elves",
    ]);
    let escort = s.force_permanent_on_battlefield(0, "Ollenbock Escort");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    plus_one(&mut s, ogre, 1);
    plus_one(&mut s, giant, 1);
    activate(&mut s, escort, 0);
    let offered = offered_targets(&s);
    assert!(offered.contains(&Target::Permanent(giant)));
    assert!(!offered.contains(&Target::Permanent(elves)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(s.game().state.permanents[escort].is_none());
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 0);
    assert_eq!(counters(&s, ogre), 0);
    let k = keywords(&s, ogre);
    assert!(k.has(Keyword::Lifelink) && k.has(Keyword::Indestructible));
    assert!(!keywords(&s, giant).has(Keyword::Lifelink));
}

/// Sigarda's Summons sets countered creatures you control to base 4/4
/// flying Angels; counters still apply on top (CR 613.4b, 613.4c).
#[test]
fn sigardas_summons_makes_countered_creatures_four_four_flying_angels() {
    let mut s = five_color_setup(&["Sigarda's Summons", "Gray Ogre", "Llanowar Elves"]);
    s.force_permanent_on_battlefield(0, "Sigarda's Summons");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    plus_one(&mut s, ogre, 1);
    plus_one(&mut s, theirs, 1);
    assert_eq!(s.game().characteristics(ogre).pt(), (5, 5));
    assert!(keywords(&s, ogre).has(Keyword::Flying));
    assert!(has_subtype(&s, ogre, "Angel") && has_subtype(&s, ogre, "Ogre"));
    assert_eq!(s.game().characteristics(elves).pt(), (1, 1));
    assert!(!keywords(&s, elves).has(Keyword::Flying));
    assert_eq!(s.game().characteristics(theirs).pt(), (3, 3));
}

#[test]
fn sigardas_summons_loss_reopens_ground_blocks_and_can_make_damage_lethal() {
    for remove_summons in [false, true] {
        let mut s = five_color_setup(&[
            "Sigarda's Summons",
            "Gray Ogre",
            "Llanowar Elves",
            "Hill Giant",
            "Lightning Bolt",
        ]);
        let summons = s.force_permanent_on_battlefield(0, "Sigarda's Summons");
        let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let wounded = s.force_permanent_on_battlefield(0, "Llanowar Elves");
        s.force_permanent_on_battlefield(1, "Hill Giant");
        let wounded_card = card_of(&s, wounded);
        plus_one(&mut s, attacker, 1);
        plus_one(&mut s, wounded, 1);
        let burn = cast(&mut s, "Lightning Bolt");
        assert!(s.choose_target(Target::Permanent(wounded)));
        settle(&mut s);
        assert_eq!(zone_of(&s, burn), Some(ZoneType::Graveyard));
        assert_eq!(permanent(&s, wounded).damage, 3);
        attack(&mut s, &[attacker, wounded]);
        assert!(keywords(&s, attacker).has(Keyword::Flying));
        assert_eq!(declared_attackers(&s), [attacker, wounded]);
        assert!(!can_be_blocked(&mut s.clone(), attacker));

        if remove_summons {
            let summons_card = card_of(&s, summons);
            move_card(&mut s, summons_card, ZoneType::Graveyard);
        } else {
            plus_one(&mut s, attacker, 0);
            plus_one(&mut s, wounded, 0);
        }
        pass_and_settle(&mut s);
        assert_eq!(zone_of(&s, wounded_card), Some(ZoneType::Graveyard));
        assert_eq!(
            s.game().characteristics(attacker).pt(),
            if remove_summons { (3, 3) } else { (2, 2) }
        );
        assert!(!keywords(&s, attacker).has(Keyword::Flying));
        assert!(!has_subtype(&s, attacker, "Angel"));
        assert!(can_be_blocked(&mut s, attacker));
    }
}

/// Unholy Officiant grows itself for {4}{W}.
#[test]
fn unholy_officiant_buys_a_counter() {
    let mut s = five_color_setup(&["Unholy Officiant"]);
    let officiant = s.force_permanent_on_battlefield(0, "Unholy Officiant");
    activate(&mut s, officiant, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(counters(&s, officiant), 1);
    assert!(keywords(&s, officiant).has(Keyword::Vigilance));
}

/// Cobbled Lancer can't be cast without a creature card to exile; from the
/// graveyard it exiles itself to draw.
#[test]
fn cobbled_lancer_exiles_a_creature_card_to_cast_and_itself_to_draw() {
    let mut s = five_color_setup(&["Cobbled Lancer", "Gray Ogre", "Lightning Bolt"]);
    let lancer = force_new_card_in_hand(&mut s, 0, "Cobbled Lancer");
    plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    assert!(!castable(&mut s, lancer), "no creature card to exile");
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    assert!(castable(&mut s, lancer));
    cast_card(&mut s, lancer);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, ogre)), Some(ZoneType::Exile));
    let on_battlefield = only(&s, 0, "Cobbled Lancer");

    let lancer_card = card_of(&s, on_battlefield);
    let in_graveyard = move_card(&mut s, lancer_card, ZoneType::Graveyard);
    let hand_before = hand(&s, 0).len();
    activate_card(&mut s, in_graveyard, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), hand_before + 1);
    assert_eq!(zone_of(&s, now(&s, in_graveyard)), Some(ZoneType::Exile));
}

/// Necroduality copies a nontoken Zombie once: the token copy doesn't
/// trigger it again, and a non-Zombie isn't copied.
#[test]
fn necroduality_copies_each_nontoken_zombie_once() {
    let mut s = five_color_setup(&["Necroduality", "Headless Rider", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Necroduality");
    cast_paid(&mut s, "Headless Rider");
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Headless Rider").len(), 2);
    assert_eq!(tokens_named(&s, 0, "Headless Rider"), 1);
    cast_paid(&mut s, "Gray Ogre");
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
}

/// CR 608.2h, 707.2: a Zombie gone before Necroduality's trigger resolves
/// is copied as it last existed.
#[test]
fn necroduality_copies_a_zombie_that_died_in_response() {
    let mut s = five_color_setup(&["Necroduality", "Selhoff Entomber", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "Necroduality");
    cast_paid(&mut s, "Selhoff Entomber");
    resolve_top(&mut s);
    let entomber = only(&s, 0, "Selhoff Entomber");
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "the copy trigger waits"
    );
    bolt(&mut s, entomber);
    assert!(s.game().state.permanents[entomber].is_none());
    settle(&mut s);
    let copy = only(&s, 0, "Selhoff Entomber");
    assert!(observed(&s, copy).is_token);
    assert_eq!(s.game().characteristics(copy).pt(), (1, 3));
}

#[test]
fn necroduality_copies_mimics_copiable_values_and_both_butlers_mill() {
    let mut s = five_color_setup(&[
        "Necroduality",
        "Mirrorhall Mimic",
        "Undead Butler",
        "Embercleave",
    ]);
    s.force_permanent_on_battlefield(0, "Necroduality");
    let template = s.force_permanent_on_battlefield(1, "Undead Butler");
    let mimic = choose_mirrorhall_copy(&mut s, template);
    while s.action_space().kind == ActionSpaceKind::OrderTriggers {
        s.step_action(0);
    }
    let original = permanent_of(&s, mimic).unwrap();
    assert_eq!(s.game().state.stack_objects.len(), 2);
    s.game_mut().state.permanents[original]
        .as_mut()
        .unwrap()
        .tap();
    set_counters(&mut s, original, CounterKind::PlusOnePlusOne, 2);
    until_end_of_turn(&mut s, original, Modification::pump(1, 0));
    cast_paid(&mut s, "Embercleave");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(original)));
    resolve_top(&mut s);
    assert_eq!(s.game().characteristics(original).pt(), (5, 5));

    let library_before = inspect::library(&s, 0).len();
    settle(&mut s);
    assert_eq!(inspect::library(&s, 0).len(), library_before - 6);
    let butlers = s.battlefield_permanents_named(0, "Undead Butler");
    assert_eq!(butlers.len(), 2);
    let token = *butlers.iter().find(|&&id| id != original).unwrap();
    assert!(observed(&s, token).is_token);
    let view = s.game().characteristics(token);
    assert!(view.has_subtype("Zombie") && view.has_subtype("Spirit"));
    assert_eq!(view.pt(), (1, 2));
    assert!(!view.keywords.has(Keyword::DoubleStrike));
    assert_eq!(counters(&s, token), 0);
    assert!(!permanent(&s, token).tapped);
}

#[test]
fn necroduality_copy_runs_its_own_entry_abilities() {
    let mut s = five_color_setup(&[
        "Necroduality",
        "Adaptive Automaton",
        "Unhallowed Phalanx",
        "Undead Butler",
    ]);
    s.force_permanent_on_battlefield(0, "Necroduality");
    let original = cast_paid(&mut s, "Adaptive Automaton");
    resolve_top(&mut s);
    play::choose_entry_value(&mut s, "Zombie");
    resolve_top(&mut s);
    play::choose_entry_value(&mut s, "Elf");
    settle(&mut s);
    let original = permanent_of(&s, original).unwrap();
    let automatons = s.battlefield_permanents_named(0, "Adaptive Automaton");
    assert_eq!(automatons.len(), 2);
    let token = *automatons.iter().find(|&&id| id != original).unwrap();
    assert!(s.game().characteristics(original).has_subtype("Zombie"));
    assert!(s.game().characteristics(token).has_subtype("Elf"));
    assert!(!s.game().characteristics(token).has_subtype("Zombie"));

    let original = cast_paid(&mut s, "Unhallowed Phalanx");
    settle(&mut s);
    let original = permanent_of(&s, original).unwrap();
    let phalanxes = s.battlefield_permanents_named(0, "Unhallowed Phalanx");
    assert_eq!(phalanxes.len(), 2);
    let token = *phalanxes.iter().find(|&&id| id != original).unwrap();
    assert!(observed(&s, token).is_token);
    assert!(permanent(&s, token).tapped);

    cast_paid(&mut s, "Undead Butler");
    let library_before = inspect::library(&s, 0).len();
    settle(&mut s);
    assert_eq!(tokens_named(&s, 0, "Undead Butler"), 1);
    assert_eq!(inspect::library(&s, 0).len(), library_before - 6);
}

/// Selhoff Entomber discards only a creature card to draw.
#[test]
fn selhoff_entomber_discards_a_creature_card_to_draw() {
    let mut s = five_color_setup(&["Selhoff Entomber", "Gray Ogre", "Lightning Bolt"]);
    let entomber = s.force_permanent_on_battlefield(0, "Selhoff Entomber");
    clear_summoning_sickness(&mut s, entomber);
    let bolt_card = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, entomber), "no creature card to discard");
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_activate(&s, entomber));
    activate(&mut s, entomber, 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, ogre)), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, now(&s, bolt_card)), Some(ZoneType::Hand));
    assert_eq!(hand(&s, 0).len(), 2, "the Bolt and the drawn card");
}

/// Skywarp Skaab draws only by exiling two creature cards; with one, its
/// offer is a decline.
#[test]
fn skywarp_skaab_exiles_two_creature_cards_to_draw() {
    for creature_cards in [1, 2] {
        let mut s = five_color_setup(&["Skywarp Skaab", "Gray Ogre", "Hill Giant"]);
        let mut planted = vec![plant_in_graveyard(&mut s, 0, "Gray Ogre")];
        if creature_cards == 2 {
            planted.push(plant_in_graveyard(&mut s, 0, "Hill Giant"));
        }
        cast_paid(&mut s, "Skywarp Skaab");
        settle_accepting(&mut s);
        let exiled = planted
            .iter()
            .filter(|&&card| zone_of(&s, now(&s, card)) == Some(ZoneType::Exile))
            .count();
        let drew = creature_cards == 2;
        assert_eq!(exiled, if drew { 2 } else { 0 });
        assert_eq!(hand(&s, 0).len(), usize::from(drew));
    }
}

/// Wretched Throng may fetch another Wretched Throng when it dies.
#[test]
fn wretched_throng_fetches_another_throng_when_it_dies() {
    let mut s = five_color_setup(&["Wretched Throng", "Lightning Bolt"]);
    let throng = s.force_permanent_on_battlefield(0, "Wretched Throng");
    bolt(&mut s, throng);
    settle_accepting(&mut s);
    let held: Vec<_> = hand(&s, 0)
        .into_iter()
        .filter(|&card| s.game().state[card].name == "Wretched Throng")
        .collect();
    assert_eq!(held.len(), 1);
}

/// Aim for the Head exiles a Zombie, or makes an opponent exile two cards
/// of their choice from hand.
#[test]
fn aim_for_the_head_exiles_a_zombie_or_two_cards_from_hand() {
    let mut s = five_color_setup(&["Aim for the Head", "Headless Rider", "Gray Ogre"]);
    let rider = s.force_permanent_on_battlefield(1, "Headless Rider");
    let rider_card = card_of(&s, rider);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    for name in ["Gray Ogre", "Gray Ogre", "Headless Rider"] {
        force_new_card_in_hand(&mut s, 1, name);
    }

    let mut zombie = s.clone();
    cast(&mut zombie, "Aim for the Head");
    choose_mode(&mut zombie, 0);
    spend_colorless(&mut zombie);
    settle(&mut zombie);
    assert_eq!(
        zone_of(&zombie, now(&zombie, rider_card)),
        Some(ZoneType::Exile)
    );

    cast(&mut s, "Aim for the Head");
    choose_mode(&mut s, 1);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(hand(&s, 1).len(), 1);
    s.assert_zone_size(1, ZoneType::Exile, 2);
    assert!(s.game().state.permanents[rider].is_some());

    let last = hand(&s, 1)[0];
    cast(&mut s, "Aim for the Head");
    choose_mode(&mut s, 1);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, last), Some(ZoneType::Exile));
    assert!(hand(&s, 1).is_empty());
}

/// Archghoul of Thraben looks at the top card when a Zombie you control
/// dies: a Zombie card may go to hand; any card not taken may be milled.
#[test]
fn archghoul_of_thraben_takes_a_zombie_or_mills_the_top_card() {
    for (top, accept, to) in [
        ("Headless Rider", true, ZoneType::Hand),
        ("Gray Ogre", true, ZoneType::Graveyard),
        ("Gray Ogre", false, ZoneType::Library),
    ] {
        let mut s = five_color_setup(&[
            "Archghoul of Thraben",
            "Diregraf Scavenger",
            "Headless Rider",
            "Gray Ogre",
            "Lightning Bolt",
        ]);
        s.force_permanent_on_battlefield(0, "Archghoul of Thraben");
        let fodder = s.force_permanent_on_battlefield(0, "Diregraf Scavenger");
        let card = pin_top(&mut s, &[top])[0];
        bolt(&mut s, fodder);
        if accept {
            settle_accepting(&mut s);
        } else {
            pass_until(&mut s, ActionSpaceKind::Modal);
            choose_mode(&mut s, 1);
            settle(&mut s);
        }
        assert_eq!(zone_of(&s, now(&s, card)), Some(to), "{top} {accept}");
    }
}

#[test]
fn archghoul_triggers_for_itself_and_each_other_zombie_in_the_death_batch() {
    let mut s = five_color_setup(&[
        "Archghoul of Thraben",
        "Diregraf Scavenger",
        "Headless Rider",
        "Fumigate",
    ]);
    let ours = [
        s.force_permanent_on_battlefield(0, "Archghoul of Thraben"),
        s.force_permanent_on_battlefield(0, "Diregraf Scavenger"),
    ];
    let theirs = s.force_permanent_on_battlefield(1, "Diregraf Scavenger");
    let dead = [ours[0], ours[1], theirs].map(|id| card_of(&s, id));
    let cards = pin_top(&mut s, &["Headless Rider", "Archghoul of Thraben"]);
    cast_paid(&mut s, "Fumigate");
    resolve_top(&mut s);
    pass_until(&mut s, ActionSpaceKind::Priority);
    for card in dead {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    }
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [StackObject::TriggeredAbility(first), StackObject::TriggeredAbility(second)]
            if first.source_ref() == Some(dead[0]) && second.source_ref() == Some(dead[0])
    ));
    settle_accepting(&mut s);
    for card in cards {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
    }
}

/// Diregraf Scavenger drains 2 only when it exiles a creature card.
#[test]
fn diregraf_scavenger_drains_only_for_a_creature_card() {
    for (name, drained) in [("Gray Ogre", true), ("Lightning Bolt", false)] {
        let mut s = five_color_setup(&["Diregraf Scavenger", "Gray Ogre", "Lightning Bolt"]);
        let card = plant_in_graveyard(&mut s, 1, name);
        plant_in_graveyard(&mut s, 0, "Lightning Bolt");
        cast_paid(&mut s, "Diregraf Scavenger");
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::GraveyardCard(card)));
        settle(&mut s);
        assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Exile));
        let swing = if drained { 2 } else { 0 };
        assert_eq!((s.life(0), s.life(1)), (20 + swing, 20 - swing));
    }
}

/// Dying to Serve makes one tapped Zombie per turn, however many cards are
/// discarded at once.
#[test]
fn dying_to_serve_makes_one_tapped_zombie_a_turn() {
    let mut s = five_color_setup(&["Dying to Serve", "Selhoff Entomber", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Dying to Serve");
    let entomber = s.force_permanent_on_battlefield(0, "Selhoff Entomber");
    clear_summoning_sickness(&mut s, entomber);
    force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    activate(&mut s, entomber, 0);
    settle(&mut s);
    let zombie = only(&s, 0, "Zombie Token");
    assert!(observed(&s, zombie).tapped);

    let second = s.force_permanent_on_battlefield(0, "Selhoff Entomber");
    clear_summoning_sickness(&mut s, second);
    activate(&mut s, second, 0);
    settle(&mut s);
    assert_eq!(tokens_named(&s, 0, "Zombie Token"), 1, "once each turn");
}

/// Headless Rider makes a Zombie for itself and each nontoken Zombie you
/// control, but not for a token Zombie or a non-Zombie.
#[test]
fn headless_rider_replaces_nontoken_zombies() {
    let mut s = five_color_setup(&[
        "Headless Rider",
        "Selhoff Entomber",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    let rider = s.force_permanent_on_battlefield(0, "Headless Rider");
    let entomber = s.force_permanent_on_battlefield(0, "Selhoff Entomber");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    bolt(&mut s, entomber);
    settle(&mut s);
    assert_eq!(tokens_named(&s, 0, "Zombie Token"), 1);
    bolt(&mut s, ogre);
    settle(&mut s);
    assert_eq!(tokens_named(&s, 0, "Zombie Token"), 1, "not a Zombie");
    let token = only(&s, 0, "Zombie Token");
    bolt(&mut s, token);
    settle(&mut s);
    assert_eq!(tokens_named(&s, 0, "Zombie Token"), 0, "a token Zombie");
    bolt(&mut s, rider);
    settle(&mut s);
    assert_eq!(tokens_named(&s, 0, "Zombie Token"), 1, "itself");
}

/// Undead Butler mills three on entry; when it dies it may exile itself to
/// return another creature card, never itself.
#[test]
fn undead_butler_mills_then_trades_itself_for_a_creature_card() {
    let mut s = five_color_setup(&["Undead Butler", "Gray Ogre", "Lightning Bolt"]);
    pin_top(&mut s, &["Gray Ogre", "Lightning Bolt", "Lightning Bolt"]);
    let graveyard = s.zone_size(0, ZoneType::Graveyard);
    cast_paid(&mut s, "Undead Butler");
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Graveyard, graveyard + 3);
    let butler = only(&s, 0, "Undead Butler");
    let butler_card = card_of(&s, butler);
    bolt(&mut s, butler);
    pass_until(&mut s, ActionSpaceKind::Priority);
    assert_eq!(zone_of(&s, butler_card), Some(ZoneType::Graveyard));
    assert_eq!(stack_len(&s), 1, "the dies trigger has no target yet");
    let mut declined = s.clone();
    settle(&mut declined);
    assert_eq!(
        zone_of(&declined, now(&declined, butler_card)),
        Some(ZoneType::Graveyard)
    );

    let mut selected = false;
    for _ in 0..20 {
        match s.action_space().kind {
            ActionSpaceKind::ChooseTarget => {
                assert_eq!(zone_of(&s, butler_card), Some(ZoneType::Exile));
                assert!(!offered_targets(&s).contains(&Target::GraveyardCard(now(&s, butler_card))));
                s.step_action(0);
                selected = true;
                break;
            }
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
    assert!(
        selected,
        "the reflexive trigger asks for a target after exile"
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, butler_card)), Some(ZoneType::Exile));
    let returned = hand(&s, 0);
    assert_eq!(returned.len(), 1);
    assert_eq!(s.game().state[returned[0]].name, "Gray Ogre");
}

/// Unhallowed Phalanx enters tapped.
#[test]
fn unhallowed_phalanx_enters_tapped() {
    let mut s = five_color_setup(&["Unhallowed Phalanx"]);
    cast_paid(&mut s, "Unhallowed Phalanx");
    settle(&mut s);
    let phalanx = only(&s, 0, "Unhallowed Phalanx");
    assert!(observed(&s, phalanx).tapped);
    assert_eq!(s.game().characteristics(phalanx).pt(), (1, 13));
}

/// Wedding Security may sacrifice a Blood token as it attacks to grow and
/// draw; a non-Blood token doesn't qualify.
// Release notes: vow/blood #1 (CR 111.10g)
// Release notes: vow/blood #3 (CR 603.2c)
#[test]
fn wedding_security_sacrifices_blood_to_grow_and_draw() {
    for blood in [false, true] {
        let mut s = five_color_setup(&["Wedding Security", "Voldaren Epicure", "Gluttonous Guest"]);
        let security = s.force_permanent_on_battlefield(0, "Wedding Security");
        clear_summoning_sickness(&mut s, security);
        s.force_permanent_on_battlefield(0, "Gluttonous Guest");
        s.game_mut()
            .create_token("token.clue", PlayerId(0))
            .unwrap();
        let epicure = s.force_permanent_on_battlefield(0, "Voldaren Epicure");
        if blood {
            // Voldaren Epicure's entry makes the Blood token.
            let card = card_of(&s, epicure);
            move_card(&mut s, card, ZoneType::Hand);
            cast_paid(&mut s, "Voldaren Epicure");
            settle(&mut s);
            let token = only(&s, 0, "Blood Token");
            until_end_of_turn(
                &mut s,
                token,
                Modification::AddSubtypes(vec!["Food".into()]),
            );
            assert!(s.game().characteristics(token).has_subtype("Food"));
        }
        let held = hand(&s, 0).len();
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, security);
        settle_accepting(&mut s);
        assert_eq!(counters(&s, security), i32::from(blood));
        assert_eq!(hand(&s, 0).len(), held + usize::from(blood));
        assert!(s.battlefield_permanents_named(0, "Blood Token").is_empty());
        assert_eq!(tokens_named(&s, 0, "Clue Token"), 1);
        s.assert_life(0, 20 + i32::from(blood));
    }
}

/// Dormant Grove counters a creature each combat and transforms once that
/// creature reaches toughness 6; Gnarled Grovestrider shares vigilance.
#[test]
fn dormant_grove_transforms_at_six_toughness() {
    let mut s = five_color_setup(&["Dormant Grove", "Unhallowed Phalanx", "Gray Ogre"]);
    let grove = s.force_permanent_on_battlefield(0, "Dormant Grove");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    plus_one(&mut s, ogre, 2);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    settle(&mut s);
    assert_eq!(counters(&s, ogre), 3);
    assert_eq!(name(&s, grove), "Dormant Grove", "toughness 5");

    s.advance_to_active_step(0, StepKind::Main);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    settle(&mut s);
    assert_eq!(counters(&s, ogre), 4);
    assert_eq!(name(&s, grove), "Gnarled Grovestrider");
    assert_eq!(s.game().characteristics(grove).pt(), (3, 6));
    assert!(keywords(&s, grove).has(Keyword::Vigilance));
    assert!(keywords(&s, ogre).has(Keyword::Vigilance));
}

/// Hamlet Vanguard enters with two counters per other nontoken Human you
/// control; opponents' Humans and Human tokens don't count. Ward {2}
/// guards it.
#[test]
fn hamlet_vanguard_counts_other_nontoken_humans() {
    let mut s = five_color_setup(&[
        "Hamlet Vanguard",
        "Ollenbock Escort",
        "Doomed Dissenter",
        "Torens, Fist of the Angels",
    ]);
    s.force_permanent_on_battlefield(0, "Ollenbock Escort");
    s.force_permanent_on_battlefield(0, "Doomed Dissenter");
    s.force_permanent_on_battlefield(1, "Ollenbock Escort");
    let torens = s.force_permanent_on_battlefield(0, "Torens, Fist of the Angels");
    // Torens's Human Soldier token doesn't count; Torens does.
    cast_paid(&mut s, "Hamlet Vanguard");
    settle(&mut s);
    assert_eq!(tokens_named(&s, 0, "Human Soldier Token"), 1);
    let vanguard = only(&s, 0, "Hamlet Vanguard");
    assert_eq!(counters(&s, vanguard), 6);
    let _ = torens;
    assert!(s
        .game()
        .characteristics(vanguard)
        .static_abilities
        .iter()
        .any(|ability| matches!(ability, StaticAbility::Ward(_))));
}

/// Laid to Rest draws for a dying Human and gains 2 for a dying creature
/// that had a +1/+1 counter, both for one Human with a counter (CR 603.10a).
#[test]
fn laid_to_rest_reads_dying_creatures_as_they_last_existed() {
    let mut s = five_color_setup(&[
        "Laid to Rest",
        "Doomed Dissenter",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "Laid to Rest");
    let human = s.force_permanent_on_battlefield(0, "Doomed Dissenter");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    plus_one(&mut s, human, 1);
    plus_one(&mut s, ogre, 1);
    bolt(&mut s, human);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 1);
    assert_eq!(s.life(0), 22);
    bolt(&mut s, ogre);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 1, "not a Human");
    assert_eq!(s.life(0), 24);
}

/// Moldgraf Millipede counts the creature cards in your graveyard after
/// its own mill.
#[test]
fn moldgraf_millipede_counts_creature_cards_after_milling() {
    let mut s = five_color_setup(&["Moldgraf Millipede", "Gray Ogre", "Lightning Bolt"]);
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    plant_in_graveyard(&mut s, 1, "Gray Ogre");
    pin_top(&mut s, &["Gray Ogre", "Lightning Bolt", "Gray Ogre"]);
    cast_paid(&mut s, "Moldgraf Millipede");
    settle(&mut s);
    let millipede = only(&s, 0, "Moldgraf Millipede");
    assert_eq!(counters(&s, millipede), 3);
}

/// Sawblade Slinger chooses up to one mode: destroy an opponent's artifact,
/// fight an opponent's Zombie, or neither.
#[test]
fn sawblade_slinger_destroys_an_artifact_or_fights_a_zombie() {
    let mut s = five_color_setup(&["Sawblade Slinger", "Ceremonial Knife", "Selhoff Entomber"]);
    let knife = s.force_permanent_on_battlefield(1, "Ceremonial Knife");
    let rider = s.force_permanent_on_battlefield(1, "Selhoff Entomber");
    cast_paid(&mut s, "Sawblade Slinger");
    pass_until(&mut s, ActionSpaceKind::Modal);

    let mut none = s.clone();
    settle(&mut none);
    assert!(none.game().state.permanents[knife].is_some());
    assert!(none.game().state.permanents[rider].is_some());

    let mut artifact = s.clone();
    choose_mode(&mut artifact, 0);
    settle(&mut artifact);
    assert!(artifact.game().state.permanents[knife].is_none());

    choose_mode(&mut s, 1);
    settle(&mut s);
    assert!(s.game().state.permanents[rider].is_none());
    let slinger = only(&s, 0, "Sawblade Slinger");
    assert_eq!(
        s.game().state.permanents[slinger].as_ref().unwrap().damage,
        1
    );
}

// ---------------------------------------------------------------------------
// Cross-card scenarios
// ---------------------------------------------------------------------------

/// UB exploit engine: a nontoken Zombie exploiter triggers both exploit and
/// Necroduality. Exploiting a nontoken Zombie feeds Skull Skaab, Headless
/// Rider and the exploiter's payoff; the token copy may decline its own
/// exploit.
#[test]
fn exploit_zombie_engine_feeds_every_watcher_once() {
    let mut s = five_color_setup(&[
        "Necroduality",
        "Skull Skaab",
        "Headless Rider",
        "Fell Stinger",
        "Selhoff Entomber",
    ]);
    for name in ["Necroduality", "Skull Skaab", "Headless Rider"] {
        s.force_permanent_on_battlefield(0, name);
    }
    let entomber = s.force_permanent_on_battlefield(0, "Selhoff Entomber");
    let fodder = s.game().permanent_object(entomber).unwrap();
    let (held, life) = (hand(&s, 1).len(), s.life(1));
    cast_paid(&mut s, "Fell Stinger");
    let mut exploited = false;
    for _ in 0..60 {
        match s.action_space().kind {
            ActionSpaceKind::Priority if stack_len(&s) == 0 => break,
            ActionSpaceKind::Priority => s.pass_priority(),
            ActionSpaceKind::OrderTriggers => s.step_action(0),
            ActionSpaceKind::ChooseTarget => {
                assert!(s.choose_target(Target::Player(PlayerId(1))))
            }
            ActionSpaceKind::LookAndSelect if !exploited => {
                select_card(&mut s, fodder);
                exploited = true;
            }
            _ => choose(&mut s, |a| matches!(a, Action::Decline { .. })),
        }
    }
    assert!(exploited);
    assert!(s.game().state.permanents[entomber].is_none());
    assert_eq!(s.battlefield_permanents_named(0, "Fell Stinger").len(), 2);
    assert_eq!(
        tokens_named(&s, 0, "Fell Stinger"),
        1,
        "Necroduality's copy"
    );
    assert_eq!(
        tokens_named(&s, 0, "Zombie Token"),
        2,
        "Skull Skaab and Headless Rider"
    );
    assert_eq!((hand(&s, 1).len(), s.life(1)), (held + 2, life - 2));
}

/// GW counters engine: training puts a counter on Savior of Ollenbock, which
/// becomes a 4/4 flying Angel under Sigarda's Summons, draws for Cloaked
/// Cadet, turns on Sigardian Paladin and exiles an opposing creature.
#[test]
fn training_counter_drives_the_human_counter_payoffs() {
    let mut s = five_color_setup(&[
        "Savior of Ollenbock",
        "Sigarda's Summons",
        "Cloaked Cadet",
        "Sigardian Paladin",
        "Hill Giant",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Sigarda's Summons");
    s.force_permanent_on_battlefield(0, "Cloaked Cadet");
    let paladin = s.force_permanent_on_battlefield(0, "Sigardian Paladin");
    let savior = s.force_permanent_on_battlefield(0, "Savior of Ollenbock");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    assert!(!keywords(&s, paladin).has(Keyword::Lifelink));
    let held = hand(&s, 0).len();
    attack(&mut s, &[savior, giant]);
    drive(&mut s, Target::Permanent(ogre));
    assert_eq!(counters(&s, savior), 1);
    assert_eq!(s.game().characteristics(savior).pt(), (5, 5));
    assert!(keywords(&s, savior).has(Keyword::Flying));
    assert!(has_subtype(&s, savior, "Angel"));
    assert_eq!(hand(&s, 0).len(), held + 1, "Cloaked Cadet");
    let k = keywords(&s, paladin);
    assert!(k.has(Keyword::Trample) && k.has(Keyword::Lifelink));
    assert_eq!(zone_of(&s, now(&s, ogre_card)), Some(ZoneType::Exile));
}

/// Graveyard fuel: Selhoff Entomber's discard makes a Dying to Serve Zombie;
/// Patchwork Crawler inherits Entomber's loot from exile, but not Cobbled
/// Lancer's graveyard-only draw.
#[test]
fn discarded_zombies_feed_dying_to_serve_and_patchwork_crawler() {
    let mut s = five_color_setup(&[
        "Selhoff Entomber",
        "Dying to Serve",
        "Patchwork Crawler",
        "Cobbled Lancer",
    ]);
    s.force_permanent_on_battlefield(0, "Dying to Serve");
    let entomber = s.force_permanent_on_battlefield(0, "Selhoff Entomber");
    clear_summoning_sickness(&mut s, entomber);
    let crawler = s.force_permanent_on_battlefield(0, "Patchwork Crawler");
    clear_summoning_sickness(&mut s, crawler);
    let lancer = force_new_card_in_hand(&mut s, 0, "Cobbled Lancer");
    activate(&mut s, entomber, 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, lancer)), Some(ZoneType::Graveyard));
    assert!(observed(&s, only(&s, 0, "Zombie Token")).tapped);

    let own = s.game().characteristics(crawler).activated_abilities.len();
    activate(&mut s, crawler, 0);
    let lancer_in_graveyard = now(&s, lancer);
    drive(&mut s, Target::GraveyardCard(lancer_in_graveyard));
    assert_eq!(
        s.game().characteristics(crawler).activated_abilities.len(),
        own,
        "a graveyard-only ability does nothing on the battlefield"
    );

    let second = plant_in_graveyard(&mut s, 0, "Selhoff Entomber");
    activate(&mut s, crawler, 0);
    drive(&mut s, Target::GraveyardCard(second));
    let looting = s.game().characteristics(crawler).activated_abilities.len() - 1;
    force_new_card_in_hand(&mut s, 0, "Cobbled Lancer");
    let held = hand(&s, 0).len();
    activate(&mut s, crawler, looting);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), held, "discarded one, drew one");
    assert!(observed(&s, crawler).tapped);
}

/// Counters across death: Hopeful Initiate removes counters from two
/// creatures; a still-countered Parish-Blade Trainee then dies, moving its
/// counters and triggering both Laid to Rest abilities (CR 603.10a).
#[test]
fn trainee_counters_move_on_death_and_trigger_laid_to_rest() {
    let mut s = five_color_setup(&[
        "Parish-Blade Trainee",
        "Laid to Rest",
        "Hopeful Initiate",
        "Sol Ring",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "Laid to Rest");
    let trainee = s.force_permanent_on_battlefield(0, "Parish-Blade Trainee");
    let initiate = s.force_permanent_on_battlefield(0, "Hopeful Initiate");
    let ring = s.force_permanent_on_battlefield(1, "Sol Ring");
    plus_one(&mut s, trainee, 2);
    plus_one(&mut s, initiate, 1);

    activate(&mut s, initiate, 0);
    let mut picks = [trainee, initiate].into_iter();
    for _ in 0..20 {
        match s.action_space().kind {
            ActionSpaceKind::ChooseTarget => assert!(s.choose_target(Target::Permanent(ring))),
            ActionSpaceKind::LookAndSelect => {
                let object = s.game().permanent_object(picks.next().unwrap()).unwrap();
                select_card(&mut s, object);
            }
            ActionSpaceKind::Priority if stack_len(&s) > 0 => break,
            _ => s.step_action(0),
        }
    }
    settle(&mut s);
    assert!(s.game().state.permanents[ring].is_none());
    assert_eq!((counters(&s, trainee), counters(&s, initiate)), (1, 0));

    let (held, life) = (hand(&s, 0).len(), s.life(0));
    bolt(&mut s, trainee);
    drive(&mut s, Target::Permanent(initiate));
    assert_eq!(counters(&s, initiate), 1, "the Trainee's last counter");
    assert_eq!(hand(&s, 0).len(), held + 1, "a Human died");
    assert_eq!(s.life(0), life + 2, "it had a +1/+1 counter");
}

// ---------------------------------------------------------------------------
// Cleave (CR 702.148)
// ---------------------------------------------------------------------------

/// Exile `name` from the top of player 0's library with Reckless Impulse,
/// which lets player 0 play it through their next turn.
fn impulse_exile(s: &mut Scenario, name: &str) -> ObjectId {
    let card = pin_top(s, &[name])[0];
    s.set_player_mana_pool(0, "RR");
    play::cast(s, "Reckless Impulse");
    resolve_top_and_settle(s);
    assert_eq!(zone_of(s, card), Some(ZoneType::Exile));
    now(s, card)
}

#[test]
fn reckless_impulse_exile_respects_costs_and_normal_timing() {
    let mut s = five_color_unfunded_setup(&["Reckless Impulse", "Divination", "Lightning Bolt"]);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let cards = pin_top(&mut s, &["Mountain", "Divination"]);
    let (land, divination) = (cards[0], cards[1]);
    s.set_player_mana_pool(0, "1R");
    cast(&mut s, "Reckless Impulse");
    settle(&mut s);
    for card in [land, divination] {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    }

    assert_exiled_land_uses_normal_timing(&mut s, land);
    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    s.set_player_mana_pool(0, "2U");
    assert!(
        !castable(&mut s, divination),
        "a sorcery on the opponent's turn"
    );
    assert!(exiled_land_offer(&mut s, land).is_none());

    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "U");
    assert!(!castable(&mut s, divination), "still costs {{2}}{{U}}");
    s.set_player_mana_pool(0, "2U");
    cast_card(&mut s, divination);
    assert_eq!(top_spell(&s).cast_from, Some(ZoneType::Exile));
    assert_eq!(top_spell(&s).spent.mana().len(), 3);
    settle(&mut s);
    play_exiled_land(&mut s, land);
    assert_eq!(zone_of(&s, land), Some(ZoneType::Battlefield));
}

/// Uncleaved, Lantern Flare's X is the number of creatures its caster
/// controls, so no X is announced.
#[test]
fn lantern_flare_counts_your_creatures_when_not_cleaved() {
    let mut s = five_color_setup(&["Lantern Flare", "Gray Ogre", "Serra Angel"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let angel = s.force_permanent_on_battlefield(1, "Serra Angel");
    s.set_player_mana_pool(0, "1W");
    play::cast(&mut s, "Lantern Flare");
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(angel)));
    resolve_top_and_settle(&mut s);
    assert_eq!(s.game().state.permanents[angel].as_ref().unwrap().damage, 2);
    s.assert_life(0, 22);
}

/// Cleaved Lantern Flare announces X from its cleave cost before targets
/// (CR 601.2b), keeps mana value 2 on the stack (CR 118.9c, 202.3e), and
/// can be cleaved wherever it is cast from: here, Reckless Impulse's exile.
// Release notes: vow/cleave #2 (CR 118.9c)
#[test]
fn lantern_flare_cleave_announces_x_keeps_mana_value_and_casts_from_exile() {
    let mut s = five_color_setup(&["Lantern Flare", "Reckless Impulse", "Serra Angel"]);
    let angel = s.force_permanent_on_battlefield(1, "Serra Angel");
    let flare = impulse_exile(&mut s, "Lantern Flare");
    s.set_player_mana_pool(0, "4RW");
    assert_eq!(
        cast_profiles(&mut s, flare),
        [SpellProfile::Front, SpellProfile::Swapped(TextSwap::Cleave)]
    );
    let labels = inspect::offer_labels(&s);
    assert!(
        labels.iter().any(|label| label
            == "Cast Lantern Flare for its cleave cost {X}{W}{R} using Reckless Impulse"),
        "{labels:?}"
    );
    play::cast_profile(&mut s, flare, SpellProfile::Swapped(TextSwap::Cleave));
    choose_mode(&mut s, 4);
    assert!(s.choose_target(Target::Permanent(angel)));
    let observation = managym::agent::observation::Observation::for_player(s.game(), PlayerId(0));
    let spell = &observation.stack_objects[0];
    assert_eq!((spell.x, spell.effective_mana_value()), (4, Some(2)));
    resolve_top_and_settle(&mut s);
    assert!(
        s.game().state.permanents[angel].is_none(),
        "4 damage kills the 4/4"
    );
    s.assert_life(0, 24);
}

/// Uncleaved Wash Away can't target a spell cast from its owner's hand,
/// but can target one cast from exile; cleaved, it counters either.
#[test]
fn wash_away_counters_a_hand_cast_spell_only_when_cleaved() {
    let mut s = five_color_setup(&["Wash Away", "Gray Ogre", "Reckless Impulse"]);
    let exiled = impulse_exile(&mut s, "Gray Ogre");
    s.set_player_mana_pool(0, "2R");
    let ogre = play::cast(&mut s, "Gray Ogre");
    let wash = force_new_card_in_hand(&mut s, 0, "Wash Away");
    s.set_player_mana_pool(0, "1UU");
    assert_eq!(
        cast_profiles(&mut s, wash),
        [SpellProfile::Swapped(TextSwap::Cleave)],
        "no spell on the stack was cast from somewhere other than its owner's hand"
    );
    play::cast_profile(&mut s, wash, SpellProfile::Swapped(TextSwap::Cleave));
    assert_eq!(offered_targets(&s), [Target::StackSpell(ogre)]);
    s.step_action(0);
    resolve_top_and_settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));

    s.set_player_mana_pool(0, "2R");
    play::cast_card(&mut s, exiled);
    let exiled = now(&s, exiled);
    s.set_player_mana_pool(0, "U");
    play::cast(&mut s, "Wash Away");
    assert_eq!(offered_targets(&s), [Target::StackSpell(exiled)]);
    s.step_action(0);
    resolve_top_and_settle(&mut s);
    assert_eq!(zone_of(&s, exiled), Some(ZoneType::Graveyard));
}

#[test]
fn wash_away_without_cleave_counters_only_the_copy_of_a_hand_cast_spell() {
    let mut s = five_color_setup(&["Fire Lord Azula", "Lightning Bolt", "Wash Away"]);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let azula = s.force_permanent_on_battlefield(0, "Fire Lord Azula");
    clear_summoning_sickness(&mut s, azula);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, azula);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.set_player_mana_pool(0, "R");
    let bolt = cast(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    resolve_top(&mut s);
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    assert_eq!(stack_len(&s), 2);
    let copy = top_spell(&s).object;
    assert_ne!(copy, now(&s, bolt));

    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    s.set_player_mana_pool(1, "U");
    let wash = force_new_card_in_hand(&mut s, 1, "Wash Away");
    assert_eq!(cast_profiles(&mut s, wash), [SpellProfile::Front]);
    cast_card(&mut s, wash);
    assert_eq!(offered_targets(&s).len(), 1, "only the copy is legal");
    s.step_action(0);
    resolve_top(&mut s);
    assert_eq!(stack_len(&s), 1);
    assert_eq!(top_spell(&s).object, now(&s, bolt));
    settle(&mut s);
    s.assert_life(1, 17);
}

/// A free cast is an alternative cost. Paying for cleave is a separate route.
// Release notes: vow/cleave #4 (CR 118.9a)
#[test]
fn a_free_cast_is_never_cleaved() {
    use managym::flow::cast_permission::PlayRoute;

    let mut s = five_color_unfunded_setup(&["Inspired Idea", "Omniscience"]);
    let omni = s.force_permanent_on_battlefield(0, "Omniscience");
    let omni = card_of(&s, omni);
    let idea = force_new_card_in_hand(&mut s, 0, "Inspired Idea");
    s.set_player_mana_pool(0, "4UU");
    assert!(cast_profiles(&mut s, idea).contains(&SpellProfile::Swapped(TextSwap::Cleave)));
    let free: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|action| match action {
            Action::CastSpell {
                object,
                profile,
                route: Some(PlayRoute::Static { source, .. }),
                ..
            } if *object == idea && *source == omni => Some(*profile),
            _ => None,
        })
        .collect();
    assert_eq!(free, [SpellProfile::Front]);
}

// Release notes: vow/cleave #3 (CR 118.9a)
#[test]
fn cleave_is_available_with_normal_cost_and_exile_on_departure() {
    use managym::{
        flow::cast_permission::PlayGrant,
        state::permission::{LeaveStack, PlayDuration, PlayTerms},
    };

    let mut s = five_color_setup(&["Inspired Idea", "Iroh, Grand Lotus"]);
    s.force_permanent_on_battlefield(0, "Iroh, Grand Lotus");
    let idea = plant_in_graveyard(&mut s, 0, "Inspired Idea");
    s.set_player_mana_pool(0, "4UU");
    assert_eq!(cast_profiles(&mut s, idea), [SpellProfile::Front]);

    s.game_mut().state.cast_permissions.grant(PlayGrant::new(
        idea,
        PlayerId(0),
        PlayDuration::ThisTurn,
        PlayTerms {
            leave_stack: LeaveStack::Exile,
            ..PlayTerms::default()
        },
    ));
    assert_eq!(
        cast_profiles(&mut s, idea),
        [
            SpellProfile::Front,
            SpellProfile::Front,
            SpellProfile::Swapped(TextSwap::Cleave)
        ],
    );
    play::cast_profile(&mut s, idea, SpellProfile::Swapped(TextSwap::Cleave));
    resolve_top_and_settle(&mut s);
    assert_eq!(zone_of(&s, idea), Some(ZoneType::Exile));
}

/// Hullbreaker Horror's first mode returns only a spell you don't control.
#[test]
fn hullbreaker_horror_returns_only_a_spell_you_dont_control() {
    let mut s = five_color_setup(&["Hullbreaker Horror", "Gray Ogre", "Lightning Bolt"]);
    s.set_player_mana_pool(0, "2R");
    let ogre = play::cast(&mut s, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Hullbreaker Horror");
    let theirs = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    s.set_player_mana_pool(1, "R");
    s.pass_priority();
    play::cast_card(&mut s, theirs);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    let theirs = now(&s, theirs);
    // Player 1's only remaining choice was to pass, so player 0 responds.
    let ours = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");
    s.pass_priority(); // the caster holds priority until they pass (CR 117.3c)
    play::cast_card(&mut s, ours);
    target_opponent(&mut s);
    choose_mode(&mut s, 0);
    assert_eq!(offered_targets(&s), [Target::StackSpell(theirs)]);
    assert!(!offered_targets(&s).contains(&Target::StackSpell(ogre)));
    s.step_action(0);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, theirs), Some(ZoneType::Hand));
    assert_eq!(s.game().state[now(&s, theirs)].owner, PlayerId(1));
}

/// Each cleave targeting restriction holds only for the uncleaved text:
/// against one opponent's Gray Ogre, only the cleaved spell is castable,
/// and a creature meeting the bracketed words makes the ordinary one
/// castable too.
// Release notes: vow/cleave #1 (CR 702.148a)
#[test]
fn cleave_removes_each_bracketed_targeting_restriction() {
    for (card, mana, cleave_mana, fitting) in [
        ("Fierce Retribution", "1W", "5W", None),
        ("Alchemist's Retrieval", "U", "1U", Some((0, "Gray Ogre"))),
        ("Lunar Rejection", "1U", "3U", Some((1, "Snarling Wolf"))),
        (
            "Parasitic Grasp",
            "1B",
            "1BB",
            Some((1, "Fearful Villager")),
        ),
    ] {
        let mut names = vec![card, "Gray Ogre"];
        names.extend(fitting.map(|(_, name)| name));
        let mut s = five_color_setup(&names);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let spell = force_new_card_in_hand(&mut s, 0, card);
        s.set_player_mana_pool(0, &format!("{mana}{cleave_mana}"));
        assert_eq!(
            cast_profiles(&mut s, spell),
            [SpellProfile::Swapped(TextSwap::Cleave)],
            "{card}"
        );
        play::cast_profile(&mut s, spell, SpellProfile::Swapped(TextSwap::Cleave));
        assert!(
            offered_targets(&s).contains(&Target::Permanent(ogre)),
            "{card}"
        );
        if let Some((player, name)) = fitting {
            let mut s = five_color_setup(&names);
            s.force_permanent_on_battlefield(1, "Gray Ogre");
            let fits = s.force_permanent_on_battlefield(player, name);
            let spell = force_new_card_in_hand(&mut s, 0, card);
            s.set_player_mana_pool(0, mana);
            assert_eq!(
                cast_profiles(&mut s, spell),
                [SpellProfile::Front],
                "{card}"
            );
            play::cast_card(&mut s, spell);
            assert_eq!(offered_targets(&s), [Target::Permanent(fits)], "{card}");
        }
    }
}

/// Path of Peril destroys only creatures with mana value 2 or less unless
/// cleaved.
#[test]
fn path_of_peril_destroys_small_creatures_unless_cleaved() {
    for (profile, mana, survivors) in [
        (SpellProfile::Front, "1BB", 1),
        (SpellProfile::Swapped(TextSwap::Cleave), "4WB", 0),
    ] {
        let mut s = five_color_setup(&["Path of Peril", "Llanowar Elves", "Gray Ogre"]);
        s.force_permanent_on_battlefield(1, "Llanowar Elves");
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        let path = force_new_card_in_hand(&mut s, 0, "Path of Peril");
        s.set_player_mana_pool(0, mana);
        play::cast_profile(&mut s, path, profile);
        resolve_top_and_settle(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(1, "Gray Ogre").len(),
            survivors
        );
        assert!(s
            .battlefield_permanents_named(1, "Llanowar Elves")
            .is_empty());
    }
}

/// Winged Portent counts only fliers unless cleaved.
#[test]
fn winged_portent_counts_fliers_unless_cleaved() {
    for (profile, mana, drawn) in [
        (SpellProfile::Front, "1UU", 1),
        (SpellProfile::Swapped(TextSwap::Cleave), "4GU", 2),
    ] {
        let mut s = five_color_setup(&["Winged Portent", "Serra Angel", "Gray Ogre"]);
        s.force_permanent_on_battlefield(0, "Serra Angel");
        s.force_permanent_on_battlefield(0, "Gray Ogre");
        let portent = force_new_card_in_hand(&mut s, 0, "Winged Portent");
        let before = hand(&s, 0).len();
        s.set_player_mana_pool(0, mana);
        play::cast_profile(&mut s, portent, profile);
        resolve_top_and_settle(&mut s);
        assert_eq!(hand(&s, 0).len(), before - 1 + drawn);
    }
}

/// Dread Fugue chooses among nonland cards with mana value 2 or less
/// unless cleaved.
#[test]
fn dread_fugue_takes_any_nonland_card_only_when_cleaved() {
    for (profile, mana, choices) in [
        (SpellProfile::Front, "B", 1),
        (SpellProfile::Swapped(TextSwap::Cleave), "2B", 2),
    ] {
        let mut s = five_color_setup(&["Dread Fugue", "Serra Angel", "Llanowar Elves"]);
        game::clear_hand(&mut s, 1);
        force_new_card_in_hand(&mut s, 1, "Serra Angel");
        force_new_card_in_hand(&mut s, 1, "Llanowar Elves");
        force_new_card_in_hand(&mut s, 1, "Forest");
        let fugue = force_new_card_in_hand(&mut s, 0, "Dread Fugue");
        s.set_player_mana_pool(0, mana);
        play::cast_profile(&mut s, fugue, profile);
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        play::resolve_top(&mut s);
        let offered = offered_cards(&s);
        assert_eq!(offered.len(), choices, "{profile:?}");
        assert!(offered
            .iter()
            .all(|card| !s.game().state[*card].types.is_land()));
    }
}

/// Dig Up finds only a basic land unless cleaved, when it finds any card.
#[test]
fn dig_up_finds_any_card_only_when_cleaved() {
    for (profile, mana, any) in [
        (SpellProfile::Front, "G", false),
        (SpellProfile::Swapped(TextSwap::Cleave), "1BBG", true),
    ] {
        let mut s = five_color_setup(&["Dig Up", "Gray Ogre"]);
        let dig = force_new_card_in_hand(&mut s, 0, "Dig Up");
        s.set_player_mana_pool(0, mana);
        play::cast_profile(&mut s, dig, profile);
        play::resolve_top(&mut s);
        let offered = offered_cards(&s);
        let lands = offered
            .iter()
            .filter(|card| s.game().state[**card].types.is_land())
            .count();
        assert!(lands > 0);
        assert_eq!(lands < offered.len(), any, "{profile:?}");
        if any {
            assert!(!s
                .action_space()
                .actions
                .iter()
                .any(|a| matches!(a, Action::Decline { .. })));
            let card = *offered
                .iter()
                .find(|id| !s.game().state[**id].types.is_land())
                .unwrap();
            select_card(&mut s, card);
            settle(&mut s);
            assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
        }
    }
}

// ---------------------------------------------------------------------------
// The Cemetery cycle and Jacob Hauken (CR 607.2a)
// ---------------------------------------------------------------------------

/// Whether `viewer`'s observation shows `object`, and if so face down.
fn shown_face_down(s: &Scenario, viewer: usize, object: ObjectId) -> Option<bool> {
    let id = s.game().state[object].id.0 as i32;
    let observation =
        managym::agent::observation::Observation::for_player(s.game(), PlayerId(viewer));
    observation
        .agent_cards
        .iter()
        .chain(&observation.opponent_cards)
        .find(|card| card.id == id)
        .map(|card| card.face_down)
}

/// Gatekeeper and Protector exile a land card as they enter. Playing a land
/// (the special action, CR 305.1) shares a type with it, so each triggers;
/// a creature spell shares none, and a land put onto the battlefield by an
/// effect is not played.
#[test]
fn cemetery_gatekeeper_and_protector_trigger_on_a_land_play_sharing_the_exiled_type() {
    let mut s = five_color_setup(&["Cemetery Gatekeeper", "Cemetery Protector", "Gray Ogre"]);
    plant_in_graveyard(&mut s, 1, "Forest");
    plant_in_graveyard(&mut s, 1, "Forest");
    play::enter_and_settle(&mut s, "Cemetery Gatekeeper");
    play::enter_and_settle(&mut s, "Cemetery Protector");
    assert_eq!(
        s.game().state.zones.size(ZoneType::Graveyard, PlayerId(1)),
        0
    );

    let permanents = |s: &Scenario| {
        s.game()
            .state
            .zones
            .size(ZoneType::Battlefield, PlayerId(0))
    };
    let before = permanents(&s);
    play::play_land(&mut s, "Forest");
    settle(&mut s);
    s.assert_life(0, 18);
    assert_eq!(permanents(&s), before + 2, "the Forest and a Human token");

    s.set_player_mana_pool(0, "2R");
    play::cast(&mut s, "Gray Ogre");
    settle(&mut s);
    s.assert_life(0, 18);
    assert_eq!(permanents(&s), before + 3, "only the Gray Ogre");

    play::enter_and_settle(&mut s, "Forest");
    s.assert_life(0, 18);
    assert_eq!(permanents(&s), before + 4, "only the Forest");
}

/// The Cemetery links compare card types, not supertypes or subtypes.
/// Enchanting or equipping isn't necessary for an Aura or Equipment card
/// in the graveyard to share enchantment or artifact, respectively.
#[test]
fn cemetery_gatekeeper_matches_card_types_not_supertypes_or_subtypes() {
    for (buried, played) in [
        ("Embercleave", "Honored Heirloom"),
        ("Cemetery Protector", "Gray Ogre"),
        ("Pacifism", "Howling Moon"),
        ("Island", "Forest"),
        ("Sorin the Mirthless", "Chandra, Dressed to Kill"),
        ("Giant Growth", "Thirst for Discovery"),
        ("Arm the Cathars", "Mulch"),
    ] {
        let legendary_creature = "Halana and Alena, Partners";
        let mut s = five_color_setup(&["Cemetery Gatekeeper", buried, played, legendary_creature]);
        let exiled = plant_in_graveyard(&mut s, 1, buried);
        play::enter_and_settle(&mut s, "Cemetery Gatekeeper");
        assert_eq!(zone_of(&s, exiled), Some(ZoneType::Exile), "{buried}");
        if buried == "Embercleave" {
            cast_paid(&mut s, legendary_creature);
            settle(&mut s);
            assert_eq!(s.life(0), 20, "sharing legendary doesn't count");
        }
        if played == "Forest" {
            play::play_land(&mut s, played);
        } else {
            cast_paid(&mut s, played);
        }
        settle(&mut s);
        assert_eq!(s.life(0), 18, "{buried} and {played} share a card type");
    }
}

/// Prowler counts each card type once: an exiled artifact creature card
/// takes {2} from an artifact creature spell and {1} from a creature
/// spell, and nothing from an instant.
#[test]
fn cemetery_prowler_reduces_once_per_shared_card_type() {
    let mut s = five_color_setup(&[
        "Cemetery Prowler",
        "Juggernaut",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    plant_in_graveyard(&mut s, 1, "Juggernaut");
    let prowler = play::enter_and_settle(&mut s, "Cemetery Prowler");
    let prowler = permanent_of(&s, prowler).unwrap();
    let buried = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    attack_and_settle(&mut s, &[prowler]);
    assert_eq!(zone_of(&s, buried), Some(ZoneType::Exile));
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    let juggernaut = force_new_card_in_hand(&mut s, 0, "Juggernaut");
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "11");
    assert!(castable(&mut s, juggernaut));
    s.set_player_mana_pool(0, "1");
    assert!(!castable(&mut s, juggernaut));
    s.set_player_mana_pool(0, "1R");
    assert!(castable(&mut s, ogre));
    s.set_player_mana_pool(0, "R");
    assert!(!castable(&mut s, ogre));
    assert!(castable(&mut s, bolt));
}

/// Illuminator casts one spell a turn from the top of its controller's
/// library, and only one sharing a type with a card exiled with it.
#[test]
fn cemetery_illuminator_casts_once_each_turn_from_the_top() {
    let mut s = five_color_setup(&["Cemetery Illuminator", "Lightning Bolt", "Gray Ogre"]);
    let exiled = plant_in_graveyard(&mut s, 1, "Lightning Bolt");
    play::enter_and_settle(&mut s, "Cemetery Illuminator");
    let top = pin_top(&mut s, &["Gray Ogre"]);
    s.set_player_mana_pool(0, "2RR");
    assert!(
        !castable(&mut s, top[0]),
        "a creature shares no type with the Bolt"
    );
    let top = pin_top(&mut s, &["Lightning Bolt", "Lightning Bolt"]);
    assert!(castable(&mut s, top[0]));

    let mut unlinked = s.clone();
    let returned = move_card(&mut unlinked, exiled, ZoneType::Graveyard);
    move_card(&mut unlinked, returned, ZoneType::Exile);
    assert!(
        !castable(&mut unlinked, top[0]),
        "the new exile object has no link"
    );

    play::cast_card(&mut s, top[0]);
    target_opponent(&mut s);
    settle(&mut s);
    s.assert_life(1, 17);
    assert_eq!(library_top(&s, 0), now(&s, top[1]));
    assert!(!castable(&mut s, top[1]), "once each turn");
}

#[test]
fn cemetery_illuminator_tests_the_cast_face_against_the_exiled_card_type() {
    let adventurer = "Great Ugly-Looking Goblin";
    for (buried, allowed, destination) in [
        ("Gray Ogre", SpellProfile::Front, ZoneType::Battlefield),
        ("Mulch", SpellProfile::Adventure, ZoneType::Exile),
    ] {
        let mut s = response_priority_setup(&["Cemetery Illuminator", adventurer, buried]);
        let exiled = plant_in_graveyard(&mut s, 0, buried);
        let top = pin_top(&mut s, &[adventurer])[0];
        play::enter_and_settle(&mut s, "Cemetery Illuminator");
        assert_eq!(zone_of(&s, exiled), Some(ZoneType::Exile));
        assert_eq!(casts(&s, top), [(allowed, None)]);
        cast_card(&mut s, top);
        assert_eq!(top_spell(&s).profile, allowed);
        assert_eq!(top_spell(&s).cast_from, Some(ZoneType::Library));
        settle(&mut s);
        assert_eq!(zone_of(&s, top), Some(destination));
        if allowed == SpellProfile::Adventure {
            only(&s, 0, "Goblin Army Token");
        } else {
            only(&s, 0, adventurer);
        }
        only(&s, 0, "Cemetery Illuminator");
    }
}

#[test]
fn cemetery_desecrator_can_exile_itself_on_entry_but_not_on_death() {
    use crate::support::game::enter_battlefield;

    let mut s = five_color_setup(&["Cemetery Desecrator"]);
    let desecrator = enter_battlefield(&mut s, "Cemetery Desecrator");
    let object = card_of(&s, desecrator);
    s.pass_priority();
    assert_eq!(s.game().state.stack_objects.len(), 1, "entry trigger");
    move_card(&mut s, object, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    assert_eq!(s.game().state.stack_objects.len(), 2, "death above entry");
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
    resolve_top(&mut s);
    if s.action_space().kind == ActionSpaceKind::LookAndSelect {
        let arrival = now(&s, object);
        select_card(&mut s, arrival);
    }
    assert_eq!(zone_of(&s, object), Some(ZoneType::Exile));
}

/// Dying, Desecrator exiles another card, never the card it became. "When
/// you do" reads that card's mana value as X and must remove X counters
/// across kinds.
#[test]
fn cemetery_desecrator_dies_exiling_another_card_and_removes_x_counters() {
    for (plus, stun, left) in [(3, 3, 1), (2, 1, 0)] {
        let mut s = five_color_setup(&["Cemetery Desecrator", "Juggernaut", "Serra Angel"]);
        let juggernaut = plant_in_graveyard(&mut s, 1, "Juggernaut");
        let desecrator = s.force_permanent_on_battlefield(0, "Cemetery Desecrator");
        let angel = s.force_permanent_on_battlefield(1, "Serra Angel");
        set_counters(&mut s, angel, CounterKind::PlusOnePlusOne, plus);
        set_counters(&mut s, angel, CounterKind::Stun, stun);
        let object = card_of(&s, desecrator);
        move_card(&mut s, object, ZoneType::Graveyard);
        s.game_mut().scenario_refresh_priority().unwrap();
        s.pass_priority();
        assert_eq!(s.game().state.stack_objects.len(), 1);
        assert_eq!(zone_of(&s, juggernaut), Some(ZoneType::Graveyard));
        resolve_top(&mut s);
        if s.action_space().kind == ActionSpaceKind::LookAndSelect {
            select_card(&mut s, juggernaut);
        }
        assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
        assert_eq!(
            zone_of(&s, juggernaut),
            Some(ZoneType::Exile),
            "already exiled before choosing a mode"
        );
        choose_mode(&mut s, 0);
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::Permanent(angel)));
        }
        resolve_top(&mut s);
        assert_eq!(
            s.action_space().player,
            Some(PlayerId(0)),
            "the Desecrator's controller chooses"
        );
        if left > 0 {
            choose_mode(&mut s, 1);
            assert_eq!(counters_of(&s, angel, CounterKind::Stun), stun - 1);
            assert_eq!(counters_of(&s, angel, CounterKind::PlusOnePlusOne), plus);
            choose_mode(&mut s, 1);
            choose_mode(&mut s, 0);
            choose_mode(&mut s, 0);
        }
        settle(&mut s);
        assert_eq!(counters_of(&s, angel, CounterKind::PlusOnePlusOne), left);
        assert_eq!(counters_of(&s, angel, CounterKind::Stun), left);
        assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
    }
}

fn hauken_exiles_from_hand(
    s: &mut Scenario,
    jacob: PermanentId,
    name: &str,
    transform: bool,
) -> ObjectId {
    let card = force_new_card_in_hand(s, 0, name);
    let drawn = pin_top(s, &["Mountain"])[0];
    s.game_mut().state.permanents[jacob]
        .as_mut()
        .unwrap()
        .tapped = false;
    activate(s, jacob, 0);
    resolve_top(s);
    assert_eq!(
        zone_of(s, drawn),
        Some(ZoneType::Hand),
        "draw before choosing a card to exile"
    );
    select_card(s, card);
    assert_eq!(
        zone_of(s, card),
        Some(ZoneType::Exile),
        "exile before choosing to pay"
    );
    choose(s, |action| {
        matches!(action, Action::Decline { .. }) != transform
    });
    settle(s);
    let card = now(s, card);
    assert_eq!(zone_of(s, card), Some(ZoneType::Exile));
    assert_eq!(shown_face_down(s, 0, card), Some(true));
    assert_eq!(shown_face_down(s, 1, card), None);
    card
}

/// Jacob exiles a card from hand face down: its controller sees it, the
/// opponent doesn't. Transformed, Hauken's Insight still owns that exile
/// (CR 607.2a) and adds its upkeep's. Once during each of its controller's
/// turns, they play one of those cards without paying its mana cost; never
/// cleaved (CR 118.9a), never on the opponent's turn.
#[test]
fn jacob_hauken_face_down_exile_stays_private_and_playable_after_transform() {
    let mut s = five_color_setup(&[
        "Jacob Hauken, Inspector",
        "Gray Ogre",
        "Fierce Retribution",
        "Lightning Bolt",
        "Serra Angel",
    ]);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let jacob = s.force_permanent_on_battlefield(0, "Jacob Hauken, Inspector");
    clear_summoning_sickness(&mut s, jacob);
    let retribution = hauken_exiles_from_hand(&mut s, jacob, "Fierce Retribution", false);
    assert_eq!(
        s.game().characteristics(jacob).name,
        "Jacob Hauken, Inspector"
    );
    let bolt = hauken_exiles_from_hand(&mut s, jacob, "Lightning Bolt", true);
    assert_eq!(s.game().characteristics(jacob).name, "Hauken's Insight");
    assert_eq!(shown_face_down(&s, 0, retribution), Some(true));

    s.advance_to_active_step(1, StepKind::Main);
    assert!(!castable(&mut s, bolt), "only during its controller's turn");

    let ogre = pin_top(&mut s, &["Gray Ogre"])[0];
    s.advance_to_active_step(0, StepKind::Main);
    let ogre = now(&s, ogre);
    assert_eq!(
        zone_of(&s, ogre),
        Some(ZoneType::Exile),
        "Insight's upkeep exile"
    );
    assert_eq!(shown_face_down(&s, 0, ogre), Some(true));
    assert_eq!(shown_face_down(&s, 1, ogre), None);

    s.force_permanent_on_battlefield(1, "Serra Angel");
    s.set_player_mana_pool(0, "5WW");
    assert!(
        cast_profiles(&mut s, retribution).is_empty(),
        "no attacker for the printed text, and a free play is never cleaved"
    );
    s.set_player_mana_pool(0, "");
    assert!(castable(&mut s, ogre));
    play::cast_card(&mut s, bolt);
    target_opponent(&mut s);
    settle(&mut s);
    s.assert_life(1, 17);
    assert!(!castable(&mut s, ogre), "once during each of your turns");
}

#[test]
fn haukens_insight_exiled_land_uses_normal_timing() {
    let mut s = five_color_setup(&["Jacob Hauken, Inspector", "Lightning Bolt"]);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let jacob = s.force_permanent_on_battlefield(0, "Jacob Hauken, Inspector");
    clear_summoning_sickness(&mut s, jacob);
    let land = hauken_exiles_from_hand(&mut s, jacob, "Forest", true);
    assert_exiled_land_uses_normal_timing(&mut s, land);
}

#[test]
fn haukens_insight_cannot_play_cards_exiled_before_it_left() {
    let mut s = five_color_setup(&["Jacob Hauken, Inspector", "Gray Ogre", "Divination"]);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let jacob = s.force_permanent_on_battlefield(0, "Jacob Hauken, Inspector");
    clear_summoning_sickness(&mut s, jacob);
    let ogre = hauken_exiles_from_hand(&mut s, jacob, "Gray Ogre", true);
    assert!(castable(&mut s, ogre));
    let source = card_of(&s, jacob);
    let graveyard = move_card(&mut s, source, ZoneType::Graveyard);
    assert!(!castable(&mut s, ogre));

    let returned = move_card(&mut s, graveyard, ZoneType::Battlefield);
    assert_ne!(returned, source);
    let jacob = permanent_of(&s, returned).unwrap();
    clear_summoning_sickness(&mut s, jacob);
    let divination = hauken_exiles_from_hand(&mut s, jacob, "Divination", true);
    assert_eq!(name(&s, jacob), "Hauken's Insight");
    assert!(castable(&mut s, divination));
    assert!(
        !castable(&mut s, ogre),
        "the earlier object still owns the link"
    );
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Exile));
}

fn battlefield_named(s: &Scenario, player: usize, name: &str) -> usize {
    s.game()
        .state
        .zones
        .zone_objects(ZoneType::Battlefield, PlayerId(player))
        .iter()
        .filter(|&&id| s.game().state[id].name == name)
        .count()
}

/// Each card Divination would draw is its own replaced event (CR 121.2): the
/// first exiles two cards, the second the last one. Nothing is drawn, so the
/// empty library loses nothing (CR 121.4), and the exiled Bolt is playable.
#[test]
fn eruth_replaces_each_draw_and_an_empty_library_loses_nothing() {
    let mut s = five_color_setup(&["Eruth, Tormented Prophet", "Divination", "Lightning Bolt"]);
    play::enter_and_settle(&mut s, "Eruth, Tormented Prophet");
    let another = plant_in_graveyard(&mut s, 0, "Divination");
    let divination = force_new_card_in_hand(&mut s, 0, "Divination");
    let bolt = pin_top(&mut s, &["Lightning Bolt"])[0];
    let library = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Library, PlayerId(0))
        .to_vec();
    for &object in &library[..library.len() - 3] {
        s.game_mut().move_object(object, ZoneType::Graveyard);
    }
    let drawn = s.game().state.turn.history[0].cards_drawn;
    let exiled = s.game().state.zones.size(ZoneType::Exile, PlayerId(0));
    cast_card(&mut s, divination);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 0, "nothing was drawn");
    assert_eq!(s.game().state.turn.history[0].cards_drawn, drawn);
    assert_eq!(s.game().state.zones.size(ZoneType::Library, PlayerId(0)), 0);
    assert_eq!(
        s.game().state.zones.size(ZoneType::Exile, PlayerId(0)),
        exiled + 3
    );
    let bolt = now(&s, bolt);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Exile));
    let another = move_card(&mut s, another, ZoneType::Hand);
    cast_card(&mut s, another);
    settle(&mut s);
    assert!(
        !s.game().is_game_over(),
        "Eruth replaces draws from an empty library"
    );
    assert_eq!(
        s.game().state.zones.size(ZoneType::Exile, PlayerId(0)),
        exiled + 3
    );
    play::cast_card(&mut s, bolt);
    target_opponent(&mut s);
    settle(&mut s);
    s.assert_life(1, 17);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(!s.game().is_game_over());
}

/// The draw step's draw is replaced too, and the cards are playable only
/// that turn.
#[test]
fn eruth_replaces_the_draw_step() {
    let mut s = five_color_setup(&["Eruth, Tormented Prophet", "Lightning Bolt"]);
    play::enter_and_settle(&mut s, "Eruth, Tormented Prophet");
    s.advance_to_active_step(1, StepKind::Main);
    let top = pin_top(&mut s, &["Lightning Bolt", "Lightning Bolt"]);
    let exiled = s.game().state.zones.size(ZoneType::Exile, PlayerId(0));
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(hand(&s, 0).len(), 0);
    assert_eq!(
        s.game().state.zones.size(ZoneType::Exile, PlayerId(0)),
        exiled + 2
    );
    s.set_player_mana_pool(0, "R");
    let first = now(&s, top[0]);
    assert!(castable(&mut s, first));
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "R");
    let second = now(&s, top[1]);
    assert!(!castable(&mut s, second), "only that turn");
}

/// Kaya's −2 is a player record until end of turn that doubles a creation
/// (CR 614.1a), ordered with other token replacements (CR 616.1). Next turn the −6
/// exiles both graveyards and makes one Spirit per card, undoubled.
#[test]
fn kaya_doubles_tokens_this_turn_and_exiles_graveyards_for_spirits() {
    let mut s = five_color_setup(&["Kaya, Geist Hunter", "Gray Ogre", "Lightning Bolt"]);
    let kaya = s.force_permanent_on_battlefield(0, "Kaya, Geist Hunter");
    game::set_counters(&mut s, kaya, CounterKind::Loyalty, 9);
    activate(&mut s, kaya, 1);
    settle(&mut s);
    s.game_mut()
        .create_token("token.flying_spirit", PlayerId(0));
    let doubled = s.battlefield_permanents_named(0, "Spirit Token");
    assert_eq!(doubled.len(), 2);
    let original = s
        .game_mut()
        .create_token("token.flying_spirit", PlayerId(1))
        .unwrap();
    let expected = s.game().characteristics(original);
    for token in doubled {
        let actual = s.game().characteristics(token);
        assert_eq!(
            s.game().state[card_of(&s, token)].definition_id,
            s.game().state[card_of(&s, original)].definition_id
        );
        assert_eq!(actual.pt(), expected.pt());
        assert_eq!(actual.keywords, expected.keywords);
    }
    assert_eq!(
        battlefield_named(&s, 1, "Spirit Token"),
        1,
        "only under your control"
    );

    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    plant_in_graveyard(&mut s, 1, "Gray Ogre");
    plant_in_graveyard(&mut s, 1, "Lightning Bolt");
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    activate(&mut s, kaya, 2);
    settle(&mut s);
    for seat in [0, 1] {
        assert_eq!(
            s.game()
                .state
                .zones
                .size(ZoneType::Graveyard, PlayerId(seat)),
            0
        );
    }
    assert_eq!(battlefield_named(&s, 0, "Spirit Token"), 2 + 3);
}

fn advance_to_next_turn_step(s: &mut Scenario, step: StepKind) {
    let turn = s.game().state.turn.turn_number;
    s.advance_until(
        |s| s.game().state.turn.turn_number > turn && s.current_step() == step,
        format!("failed to reach {step:?} of the next turn"),
    );
}

/// Alchemist's Gambit's extra turn comes right after this one. During it,
/// and only then, damage can't be prevented (CR 615.12): Crystal Barricade
/// stops a Bolt this turn but not during the extra turn. Uncleaved, its
/// controller loses as that turn's end step begins; cleaved, play passes on.
#[test]
fn alchemists_gambit_extra_turn_prevents_no_damage_and_loses_unless_cleaved() {
    for (profile, mana) in [
        (SpellProfile::Front, "1RR"),
        (SpellProfile::Swapped(TextSwap::Cleave), "4UUR"),
    ] {
        let mut s = five_color_setup(&[
            "Alchemist's Gambit",
            "Crystal Barricade",
            "Gray Ogre",
            "Lightning Bolt",
        ]);
        s.force_permanent_on_battlefield(1, "Crystal Barricade");
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let gambit = force_new_card_in_hand(&mut s, 0, "Alchemist's Gambit");
        s.set_player_mana_pool(0, mana);
        play::cast_profile(&mut s, gambit, profile);
        resolve_top_and_settle(&mut s);
        assert_eq!(zone_of(&s, now(&s, gambit)), Some(ZoneType::Exile));
        bolt(&mut s, ogre);
        assert_eq!(
            s.battlefield_permanents_named(1, "Gray Ogre").len(),
            1,
            "prevented this turn"
        );

        let turn = s.game().state.turn.turn_number;
        advance_to_next_turn_step(&mut s, StepKind::Main);
        assert_eq!(s.active_player(), 0, "the extra turn");
        bolt(&mut s, ogre);
        assert!(
            s.battlefield_permanents_named(1, "Gray Ogre").is_empty(),
            "{profile:?}: damage can't be prevented during the extra turn"
        );
        s.advance_to_step(StepKind::End);
        settle(&mut s);
        if profile == SpellProfile::Front {
            s.assert_winner(1);
            continue;
        }
        assert!(!s.game().is_game_over());
        advance_to_next_turn_step(&mut s, StepKind::Main);
        assert_eq!(
            (s.game().state.turn.turn_number, s.active_player()),
            (turn + 2, 1)
        );
    }
}

/// Extra turns are taken newest first (CR 500.7), and each Gambit's
/// end-step loss belongs to its own turn: the cleaved Gambit cast last is
/// taken first and ends quietly; the uncleaved one's turn follows, and its
/// controller loses then.
#[test]
fn alchemists_gambit_end_step_loss_belongs_to_its_own_extra_turn() {
    let mut s = five_color_setup(&["Alchemist's Gambit"]);
    for (profile, mana) in [
        (SpellProfile::Front, "1RR"),
        (SpellProfile::Swapped(TextSwap::Cleave), "4UUR"),
    ] {
        let gambit = force_new_card_in_hand(&mut s, 0, "Alchemist's Gambit");
        s.set_player_mana_pool(0, mana);
        play::cast_profile(&mut s, gambit, profile);
        resolve_top_and_settle(&mut s);
    }
    let turn = s.game().state.turn.turn_number;
    advance_to_next_turn_step(&mut s, StepKind::End);
    settle(&mut s);
    assert!(
        !s.game().is_game_over(),
        "the cleaved Gambit's turn ends without a loss"
    );
    advance_to_next_turn_step(&mut s, StepKind::End);
    assert_eq!(
        (s.game().state.turn.turn_number, s.active_player()),
        (turn + 2, 0)
    );
    settle(&mut s);
    s.assert_winner(1);
}

#[test]
fn alchemists_gambit_end_step_loss_expires_if_its_end_step_is_skipped() {
    for (profile, mana) in [
        (SpellProfile::Front, "1RR"),
        (SpellProfile::Swapped(TextSwap::Cleave), "4UUR"),
    ] {
        let mut s = five_color_setup(&["Alchemist's Gambit", "Sundial of the Infinite"]);
        let sundial = s.force_permanent_on_battlefield(0, "Sundial of the Infinite");
        let gambit = force_new_card_in_hand(&mut s, 0, "Alchemist's Gambit");
        s.set_player_mana_pool(0, mana);
        play::cast_profile(&mut s, gambit, profile);
        resolve_top_and_settle(&mut s);
        assert!(s.game().state.delayed_triggers.is_empty());

        let turn = s.game().state.turn.turn_number;
        advance_to_next_turn_step(&mut s, StepKind::Main);
        assert_eq!(s.active_player(), 0, "the Gambit extra turn");
        assert_eq!(
            s.game().state.delayed_triggers.len(),
            usize::from(profile == SpellProfile::Front),
            "only the uncleaved Gambit creates a loss trigger"
        );
        s.set_player_mana_pool(0, "1");
        activate(&mut s, sundial, 0);
        spend_colorless(&mut s);
        resolve_top_and_settle(&mut s);
        assert_eq!(
            (s.game().state.turn.turn_number, s.active_player()),
            (turn + 2, 1)
        );
        assert!(s.game().state.delayed_triggers.is_empty());

        s.advance_to_active_step(0, StepKind::End);
        settle(&mut s);
        assert!(
            !s.game().is_game_over(),
            "the loss cannot fire on a later end step"
        );
    }
}

#[test]
fn alchemists_gambit_goes_to_graveyard_if_countered() {
    let mut s = five_color_setup(&["Alchemist's Gambit", "Negate"]);
    let gambit = cast_paid(&mut s, "Alchemist's Gambit");
    let target = Target::StackSpell(now(&s, gambit));
    cast(&mut s, "Negate");
    assert!(s.choose_target(target));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, gambit), Some(ZoneType::Graveyard));
    advance_to_next_turn_step(&mut s, StepKind::Upkeep);
    assert_eq!(
        s.active_player(),
        1,
        "a countered Gambit grants no extra turn"
    );
}

/// Uncleaved, each Inspired Idea lowers its caster's maximum hand size by
/// three for the rest of the game (CR 402.2): two leave one, and cleanup
/// discards down to it. Cleaved, it only draws.
#[test]
fn inspired_idea_lowers_maximum_hand_size_unless_cleaved() {
    for (profile, mana, maximum) in [
        (SpellProfile::Front, "2U", 1),
        (SpellProfile::Swapped(TextSwap::Cleave), "3UU", 7),
    ] {
        let mut s = five_color_setup(&["Inspired Idea", "Gray Ogre"]);
        for _ in 0..2 {
            let idea = force_new_card_in_hand(&mut s, 0, "Inspired Idea");
            s.set_player_mana_pool(0, mana);
            play::cast_profile(&mut s, idea, profile);
            resolve_top_and_settle(&mut s);
        }
        assert_eq!(hand(&s, 0).len(), 6);
        for _ in 0..4 {
            force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        }
        assert_eq!(s.game().maximum_hand_size(PlayerId(0)), Some(maximum));
        assert_eq!(hand(&s, 0).len(), 10, "no discards before cleanup");
        s.advance_to_active_step(1, StepKind::Upkeep);
        assert_eq!(hand(&s, 0).len(), maximum, "{profile:?}");
        s.advance_to_active_step(0, StepKind::Upkeep);
        assert_eq!(s.game().maximum_hand_size(PlayerId(0)), Some(maximum));
    }
}

#[test]
fn inspired_idea_reduces_hand_size_after_the_unlimited_effect_ends() {
    use managym::state::effect::MaxHandSize;

    let player = PlayerId(0);
    let mut s = five_color_setup(&["Inspired Idea"]);
    player_effect(
        &mut s,
        0,
        Modification::MaxHandSize(MaxHandSize::Unlimited),
        EffectDuration::EndOfTurn,
    );
    cast_paid(&mut s, "Inspired Idea");
    settle(&mut s);
    assert_eq!(s.game().maximum_hand_size(player), None);
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(s.game().maximum_hand_size(player), Some(4));
}

#[test]
fn inspired_idea_and_a_fixed_hand_size_apply_in_timestamp_order() {
    use managym::state::effect::MaxHandSize;

    let set_maximum = |s: &mut Scenario| {
        player_effect(
            s,
            0,
            Modification::MaxHandSize(MaxHandSize::Set(2)),
            EffectDuration::Indefinite,
        );
    };
    for (set_first, maximum) in [(true, 0), (false, 2)] {
        let mut s = five_color_setup(&["Inspired Idea"]);
        if set_first {
            set_maximum(&mut s);
        }
        cast_paid(&mut s, "Inspired Idea");
        settle(&mut s);
        if !set_first {
            set_maximum(&mut s);
        }
        assert_eq!(s.game().maximum_hand_size(PlayerId(0)), Some(maximum));
    }
}

/// By Invitation Only's number is chosen as it resolves, from fourteen
/// offers; each player then sacrifices that many creatures, all of them
/// when they have fewer.
#[test]
fn by_invitation_only_sacrifices_the_chosen_number() {
    use managym::cards::tokens::TokenKind::{Structure, Variant};

    for (number, mine, theirs) in [(0, 3, 1), (2, 1, 0), (13, 0, 0)] {
        let mut s = five_color_setup(&["By Invitation Only", "Gray Ogre"]);
        for _ in 0..3 {
            s.force_permanent_on_battlefield(0, "Gray Ogre");
        }
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        let spell = force_new_card_in_hand(&mut s, 0, "By Invitation Only");
        s.set_player_mana_pool(0, "3WW");
        cast_card(&mut s, spell);
        play::resolve_top(&mut s);
        assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
        assert_eq!(s.action_space().actions.len(), 14);
        if number == 2 {
            inspect::assert_execution_tokens(&s, &[(Variant, "EntryChoiceKind::Number")]);
        }
        play::choose_entry_value(&mut s, &number.to_string());
        if number == 2 {
            inspect::assert_execution_tokens(
                &s,
                &[
                    (Variant, "EntryChoice::Number"),
                    (Structure, "/EntryChoice::Number"),
                ],
            );
        }
        settle(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(0, "Gray Ogre").len(),
            mine,
            "{number}"
        );
        assert_eq!(
            s.battlefield_permanents_named(1, "Gray Ogre").len(),
            theirs,
            "{number}"
        );
    }
}

#[test]
fn by_invitation_only_reveals_choices_before_sacrificing_together() {
    let mut s = five_color_setup(&[
        "By Invitation Only",
        "Panicked Bystander",
        "Gray Ogre",
        "Hill Giant",
        "Llanowar Elves",
    ]);
    let mut board = Vec::new();
    for (player, creatures) in [
        (0, ["Panicked Bystander", "Gray Ogre", "Hill Giant"]),
        (1, ["Llanowar Elves", "Gray Ogre", "Hill Giant"]),
    ] {
        board.push(creatures.map(|name| {
            let permanent = s.force_permanent_on_battlefield(player, name);
            card_of(&s, permanent)
        }));
    }
    cast_paid(&mut s, "By Invitation Only");
    resolve_top(&mut s);
    play::choose_entry_value(&mut s, "2");

    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    for object in &board[0][..2] {
        select_card(&mut s, *object);
    }
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert!(s
        .game()
        .decision_context(PlayerId(1))
        .unwrap()
        .pending
        .iter()
        .any(|line| line == "chosen by earlier players: Panicked Bystander, Gray Ogre."));
    for &object in board.iter().flatten() {
        assert_eq!(zone_of(&s, object), Some(ZoneType::Battlefield));
    }
    for object in &board[1][..2] {
        select_card(&mut s, *object);
    }
    settle(&mut s);
    for [first, second, kept] in board {
        assert_eq!(zone_of(&s, first), Some(ZoneType::Graveyard));
        assert_eq!(zone_of(&s, second), Some(ZoneType::Graveyard));
        assert_eq!(zone_of(&s, kept), Some(ZoneType::Battlefield));
    }
    // The Bystander was sacrificed first but saw both of its controller's deaths.
    s.assert_life(0, 22);
}

/// Cultivator Colossus puts lands from hand onto the battlefield tapped and
/// draws for each, all in one resolution, offering the next land after each
/// draw until its controller declines; its P/T counts the lands.
#[test]
fn cultivator_colossus_repeats_land_and_draw_until_declined() {
    let mut s = five_color_setup(&["Cultivator Colossus", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Plains");
    let forest = force_new_card_in_hand(&mut s, 0, "Forest");
    let island = force_new_card_in_hand(&mut s, 0, "Island");
    force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let colossus = force_new_card_in_hand(&mut s, 0, "Cultivator Colossus");
    let drawn = pin_top(&mut s, &["Gray Ogre", "Mountain"]);
    s.set_player_mana_pool(0, "4GGG");
    cast_card(&mut s, colossus);
    play::resolve_top(&mut s);
    play::resolve_top(&mut s);
    select_card(&mut s, forest);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    assert_eq!(
        offered_cards(&s),
        [now(&s, island)],
        "the drawn Ogre is no land"
    );
    select_card(&mut s, island);
    assert_eq!(offered_cards(&s), [now(&s, drawn[1])], "the drawn Mountain");
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    settle(&mut s);

    for land in [forest, island] {
        let land = permanent_of(&s, land).expect("on the battlefield");
        assert!(inspect::tapped(&s, land));
    }
    let colossus = s.battlefield_permanents_named(0, "Cultivator Colossus")[0];
    let view = s.game().characteristics(colossus);
    assert_eq!((view.power, view.toughness), (3, 3), "three lands");
    assert_eq!(hand(&s, 0).len(), 3);
}

#[test]
fn cultivator_colossus_finishes_repeating_before_land_triggers_are_stacked() {
    let mut s = five_color_setup(&["Cultivator Colossus", "Thornwood Falls", "Rugged Highlands"]);
    s.force_permanent_on_battlefield(0, "Plains");
    let falls = force_new_card_in_hand(&mut s, 0, "Thornwood Falls");
    let drawn = pin_top(&mut s, &["Rugged Highlands", "Forest"]);
    cast_paid(&mut s, "Cultivator Colossus");
    resolve_top(&mut s);
    resolve_top(&mut s);
    for (land, next) in [(falls, drawn[0]), (drawn[0], drawn[1])] {
        let land = now(&s, land);
        select_card(&mut s, land);
        assert_eq!(zone_of(&s, land), Some(ZoneType::Battlefield));
        assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
        assert_eq!(offered_cards(&s), [now(&s, next)]);
        assert!(s.game().state.stack_objects.iter().all(|object| !matches!(
            object,
            StackObject::TriggeredAbility(trigger)
                if [Some(now(&s, falls)), Some(now(&s, drawn[0]))].contains(&trigger.source_ref())
        )));
        s.assert_life(0, 20);
    }
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    pass_until(&mut s, ActionSpaceKind::Priority);
    let sources: Vec<_> = s
        .game()
        .state
        .stack_objects
        .iter()
        .filter_map(|object| match object {
            StackObject::TriggeredAbility(trigger) => trigger.source_ref(),
            _ => None,
        })
        .collect();
    assert_eq!(stack_len(&s), 2);
    assert!(sources.contains(&now(&s, falls)) && sources.contains(&now(&s, drawn[0])));
    s.assert_life(0, 20);
    settle(&mut s);
    s.assert_life(0, 22);
    assert_eq!(zone_of(&s, drawn[1]), Some(ZoneType::Hand));
}

/// Each end step puts a slime counter on each creature Toxrill's controller
/// doesn't control, and each shrinks it by -1/-1 (layer 7c). A creature that
/// dies of them still had them as it last existed (CR 603.10a), so it makes
/// a Slug; its own creatures are untouched.
#[test]
fn toxrill_slime_counters_shrink_and_trigger_slugs_via_lki() {
    let mut s = five_color_setup(&["Toxrill, the Corrosive", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Toxrill, the Corrosive");
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(counters_of(&s, theirs, CounterKind::Slime), 1);
    assert_eq!(s.game().characteristics(theirs).pt(), (1, 1));
    assert_eq!(counters_of(&s, mine, CounterKind::Slime), 0);
    assert_eq!(s.game().characteristics(mine).pt(), (2, 2));
    assert!(s.battlefield_permanents_named(0, "Slug Token").is_empty());

    s.advance_to_active_step(1, StepKind::End);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    assert_eq!(s.battlefield_permanents_named(0, "Slug Token").len(), 1);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
}

#[test]
fn toxrill_uses_slime_counters_it_did_not_place_and_sees_a_bolted_creature_die() {
    let mut s = five_color_setup(&["Toxrill, the Corrosive", "Hill Giant", "Lightning Bolt"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let card = card_of(&s, giant);
    set_counters(&mut s, giant, CounterKind::Slime, 1);
    assert_eq!(s.game().characteristics(giant).pt(), (3, 3));
    let toxrill = s.force_permanent_on_battlefield(0, "Toxrill, the Corrosive");
    assert_eq!(s.game().characteristics(giant).pt(), (2, 2));
    bolt(&mut s, giant);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [StackObject::TriggeredAbility(trigger)] if trigger.source_ref() == Some(card_of(&s, toxrill))
    ));
    settle(&mut s);
    assert_eq!(tokens_named(&s, 0, "Slug Token"), 1);
}

/// Grolnok exiles each permanent card milled from its controller's library
/// with a croak counter; its controller may play them under the normal
/// rules: the Forest as a land play on their turn, the flash Stasis Snare on
/// the opponent's turn, paying its colors (no any-mana spending). A second
/// Grolnok's permission reads the same counters.
#[test]
fn grolnok_casts_owned_croak_exile_on_opponents_turn_without_any_mana() {
    let mut s = five_color_setup(&[
        "Grolnok, the Omnivore",
        "Stasis Snare",
        "Lightning Bolt",
        "Gray Ogre",
    ]);
    let grolnok = s
        .game_mut()
        .scenario_force_battlefield(PlayerId(0), "Grolnok, the Omnivore", true)
        .unwrap();
    let milled = pin_top(&mut s, &["Stasis Snare", "Lightning Bolt", "Forest"]);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, grolnok);
    settle(&mut s);
    let [snare, bolt, forest] = [milled[0], milled[1], milled[2]];
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Graveyard));
    for card in [snare, forest] {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
        let exiled = now(&s, card);
        assert_eq!(
            s.game().state.object_counters[&exiled].get(CounterKind::Croak),
            1
        );
    }

    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert!(exiled_land_offer(&mut s, forest).is_some());
    let source = card_of(&s, grolnok);
    move_card(&mut s, source, ZoneType::Graveyard);
    assert!(exiled_land_offer(&mut s, forest).is_none());
    s.set_player_mana_pool(0, "1WW");
    assert!(!castable(&mut s, snare), "no Grolnok, no permission");
    s.game_mut()
        .scenario_force_battlefield(PlayerId(0), "Grolnok, the Omnivore", true)
        .unwrap();
    play_exiled_land(&mut s, forest);
    assert_eq!(zone_of(&s, forest), Some(ZoneType::Battlefield));

    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    s.set_player_mana_pool(0, "RRR");
    let exiled = now(&s, snare);
    assert!(!castable(&mut s, exiled), "its own colors, not any mana");
    s.set_player_mana_pool(0, "1WW");
    assert!(castable(&mut s, exiled), "flash on the opponent's turn");
}

#[test]
fn grolnok_exiles_permanents_milled_without_a_frog_attacking() {
    let mut s = five_color_setup(&[
        "Grolnok, the Omnivore",
        "Undead Butler",
        "Lightning Bolt",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Grolnok, the Omnivore");
    let cards = pin_top(&mut s, &["Forest", "Lightning Bolt", "Gray Ogre"]);
    play::enter_and_settle(&mut s, "Undead Butler");
    for card in [cards[0], cards[2]] {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
        assert_eq!(
            s.game().state.object_counters[&now(&s, card)].get(CounterKind::Croak),
            1
        );
    }
    assert_eq!(zone_of(&s, cards[1]), Some(ZoneType::Graveyard));
}

/// Dollhouse of Horrors copies the card its cost exiled (CR 400.7j): a 0/0
/// artifact Construct Gray Ogre with "+1/+1 for each Construct you control"
/// and haste until end of turn. A second token grows both.
#[test]
fn dollhouse_copies_cost_exiled_creature_as_construct_scaling_with_constructs() {
    let mut s = five_color_setup(&["Dollhouse of Horrors", "Gray Ogre"]);
    let dollhouse = s.force_permanent_on_battlefield(0, "Dollhouse of Horrors");
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "1");
    activate(&mut s, dollhouse, 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Exile));
    let tokens = s.battlefield_permanents_named(0, "Gray Ogre");
    assert_eq!(tokens.len(), 1);
    let first = tokens[0];
    let view = s.game().characteristics(first);
    assert!(view.types.is_artifact() && view.types.is_creature());
    assert!(view.subtypes.iter().any(|t| t == "Construct"));
    assert!(view.subtypes.iter().any(|t| t == "Ogre"));
    assert_eq!(view.pt(), (1, 1), "0/0 plus one Construct");
    assert!(keywords(&s, first).has(Keyword::Haste));

    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    s.game_mut().state.permanents[dollhouse]
        .as_mut()
        .unwrap()
        .tapped = false;
    s.set_player_mana_pool(0, "1");
    activate(&mut s, dollhouse, 0);
    settle(&mut s);
    let tokens = s.battlefield_permanents_named(0, "Gray Ogre");
    assert_eq!(tokens.len(), 2);
    for &token in &tokens {
        assert_eq!(s.game().characteristics(token).pt(), (2, 2));
    }
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(
        !keywords(&s, first).has(Keyword::Haste),
        "until end of turn"
    );

    s.advance_to_active_step(1, StepKind::Main);
    let opposing_house = s.force_permanent_on_battlefield(1, "Dollhouse of Horrors");
    plant_in_graveyard(&mut s, 1, "Gray Ogre");
    s.set_player_mana_pool(1, "1");
    activate(&mut s, opposing_house, 0);
    settle(&mut s);
    let opposing_copy = only(&s, 1, "Gray Ogre");
    assert_eq!(s.game().characteristics(opposing_copy).pt(), (1, 1));
    for &token in &tokens {
        assert_eq!(s.game().characteristics(token).pt(), (2, 2));
    }

    let leaving = card_of(&s, tokens[1]);
    move_card(&mut s, leaving, ZoneType::Graveyard);
    assert_eq!(s.game().characteristics(tokens[0]).pt(), (1, 1));
    assert_eq!(s.game().characteristics(opposing_copy).pt(), (1, 1));
}

#[test]
fn dollhouse_does_not_copy_the_exiled_creatures_pt_defining_ability() {
    let mut s = five_color_setup(&["Dollhouse of Horrors", "Cultivator Colossus"]);
    force_lands(&mut s, 0, "Forest", 3);
    let dollhouse = s.force_permanent_on_battlefield(0, "Dollhouse of Horrors");
    let colossus = plant_in_graveyard(&mut s, 0, "Cultivator Colossus");
    s.set_player_mana_pool(0, "1");
    activate(&mut s, dollhouse, 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, colossus), Some(ZoneType::Exile));
    let copy = only(&s, 0, "Cultivator Colossus");
    let view = s.game().characteristics(copy);
    assert!(view.has_subtype("Construct") && view.keywords.has(Keyword::Trample));
    assert_eq!(view.pt(), (1, 1), "one Construct, not three lands");
    force_lands(&mut s, 0, "Island", 1);
    assert_eq!(s.game().characteristics(copy).pt(), (1, 1));
}

fn equip(s: &mut Scenario, equipment: PermanentId, creature: PermanentId) {
    activate(s, equipment, 0);
    assert!(s.choose_target(Target::Permanent(creature)));
    spend_colorless(s);
    settle(s);
}

/// Each wedding Equipment gives +2/+0, and +0/+2 with its keyword while the
/// other is attached to a creature its controller controls, on the same
/// creature or another.
#[test]
fn brides_gown_and_grooms_finery_complete_each_other_on_your_creatures() {
    let mut s = five_color_setup(&["Bride's Gown", "Groom's Finery", "Gray Ogre"]);
    let gown = s.force_permanent_on_battlefield(0, "Bride's Gown");
    let finery = s.force_permanent_on_battlefield(0, "Groom's Finery");
    let bride = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let groom = s.force_permanent_on_battlefield(0, "Gray Ogre");
    equip(&mut s, gown, bride);
    assert_eq!(s.game().characteristics(bride).pt(), (4, 2));
    assert!(!keywords(&s, bride).has(Keyword::FirstStrike));

    equip(&mut s, finery, groom);
    assert_eq!(s.game().characteristics(bride).pt(), (4, 4));
    assert!(keywords(&s, bride).has(Keyword::FirstStrike));
    assert_eq!(s.game().characteristics(groom).pt(), (4, 4));
    assert!(keywords(&s, groom).has(Keyword::Deathtouch));
    assert!(!keywords(&s, groom).has(Keyword::FirstStrike));

    equip(&mut s, finery, bride);
    assert_eq!(s.game().characteristics(bride).pt(), (6, 6));
    assert!(keywords(&s, bride).has(Keyword::FirstStrike));
    assert!(keywords(&s, bride).has(Keyword::Deathtouch));
    assert_eq!(s.game().characteristics(groom).pt(), (2, 2));
}

#[test]
fn wedding_attire_checks_its_own_controller_after_equipped_creature_is_stolen() {
    for steal_bride in [false, true] {
        let mut s = five_color_setup(&[
            "Bride's Gown",
            "Groom's Finery",
            "Gray Ogre",
            "Act of Treason",
        ]);
        let bride = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let groom = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let gown = s.force_permanent_on_battlefield(1, "Bride's Gown");
        let finery = s.force_permanent_on_battlefield(1, "Groom's Finery");
        for (equipment, host) in [(gown, bride), (finery, groom)] {
            let host = card_of(&s, host);
            s.game_mut().state.permanents[equipment]
                .as_mut()
                .unwrap()
                .attached_to = Some(AttachmentTarget::Permanent(host));
        }
        let (stolen, donor, bonus, lost) = if steal_bride {
            (bride, groom, Keyword::FirstStrike, Keyword::Deathtouch)
        } else {
            (groom, bride, Keyword::Deathtouch, Keyword::FirstStrike)
        };
        cast(&mut s, "Act of Treason");
        assert!(s.choose_target(Target::Permanent(stolen)));
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(permanent(&s, stolen).controller, PlayerId(0));
        for equipment in [gown, finery] {
            assert_eq!(permanent(&s, equipment).controller, PlayerId(1));
        }
        assert_eq!(s.game().characteristics(stolen).pt(), (4, 4));
        assert!(keywords(&s, stolen).has(bonus));
        assert_eq!(s.game().characteristics(donor).pt(), (4, 2));
        assert!(!keywords(&s, donor).has(lost));
    }
}

#[test]
fn chandra_untargeted_first_ability_can_be_responded_to() {
    let mut s = five_color_unfunded_setup(&["Chandra, Dressed to Kill", "Lightning Bolt"]);
    let chandra = s.force_permanent_on_battlefield(0, "Chandra, Dressed to Kill");
    set_counters(&mut s, chandra, CounterKind::Loyalty, 3);
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    s.set_player_mana_pool(1, "R");
    activate(&mut s, chandra, 0);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert_eq!(stack_len(&s), 1);
    assert_eq!(inspect::top_activation(&s).answers.chosen.len(), 0);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);

    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(chandra)));
    resolve_top(&mut s);
    assert_eq!(counters_of(&s, chandra, CounterKind::Loyalty), 1);
    assert_eq!(stack_len(&s), 1);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    settle(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 1);
    s.assert_life(1, 20);
}

#[test]
fn chandra_middle_checks_the_exiled_card_and_keeps_normal_casting_rules() {
    for ability in [1, 2] {
        let mut s = five_color_unfunded_setup(&[
            "Chandra, Dressed to Kill",
            "Consider",
            "Runescale Stormbrood",
        ]);
        s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
        let chandra = s.force_permanent_on_battlefield(0, "Chandra, Dressed to Kill");
        set_counters(&mut s, chandra, CounterKind::Loyalty, 8);
        let dragon = pin_top(&mut s, &["Runescale Stormbrood"])[0];
        activate(&mut s, chandra, ability);
        settle(&mut s);
        assert_eq!(zone_of(&s, dragon), Some(ZoneType::Exile));

        s.set_player_mana_pool(0, "2R");
        assert!(!castable(&mut s, dragon), "both abilities require payment");
        s.set_player_mana_pool(0, "3R");
        assert_eq!(cast_profiles(&mut s, dragon), [SpellProfile::Front]);

        s.set_player_mana_pool(0, "3RUU");
        let consider = cast(&mut s, "Consider");
        let expected: &[_] = if ability == 1 {
            &[SpellProfile::Omen]
        } else {
            &[]
        };
        assert_eq!(cast_profiles(&mut s, dragon), expected);
        if ability == 1 {
            cast_card(&mut s, dragon);
            assert!(s.choose_target(Target::StackSpell(consider)));
            assert_eq!(top_spell(&s).profile, SpellProfile::Omen);
            assert_eq!(top_spell(&s).cast_from, Some(ZoneType::Exile));
            assert_eq!(top_spell(&s).spent.mana().len(), 2);
            let hand_size = hand(&s, 0).len();
            settle(&mut s);
            assert_eq!(hand(&s, 0).len(), hand_size, "Consider was countered");
        }
    }
}

/// Chandra's −7 exiles five cards she lets her controller cast only as red
/// spells this turn, and the emblem deals the mana spent on each red spell
/// to any target. Only the red spell shows a permission to viewers.
#[test]
fn chandra_ultimate_casts_red_spells_and_emblem_deals_mana_spent() {
    let mut s = five_color_setup(&[
        "Chandra, Dressed to Kill",
        "Lightning Bolt",
        "Divination",
        "Twinmaw Stormbrood",
        "Gray Ogre",
    ]);
    let chandra = s.force_permanent_on_battlefield(0, "Chandra, Dressed to Kill");
    game::set_counters(&mut s, chandra, CounterKind::Loyalty, 7);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let top = pin_top(
        &mut s,
        &[
            "Lightning Bolt",
            "Divination",
            "Forest",
            "Island",
            "Twinmaw Stormbrood",
        ],
    );
    activate(&mut s, chandra, 2);
    settle(&mut s);
    for card in &top {
        assert_eq!(zone_of(&s, *card), Some(ZoneType::Exile));
    }
    for viewer in [PlayerId(0), PlayerId(1)] {
        let observation = managym::agent::observation::Observation::for_player(s.game(), viewer);
        let exiled = |card: ObjectId| {
            let id = s.game().state[now(&s, card)].id.0 as i32;
            observation
                .agent_cards
                .iter()
                .chain(&observation.opponent_cards)
                .find(|listed| listed.id == id)
                .expect("Chandra's exile is public")
        };
        let bolt = exiled(top[0]).cast_permissions.as_slice();
        let [permission] = bolt else {
            panic!("the Bolt has one permission, got {bolt:?}")
        };
        assert_eq!(
            permission.cost.as_ref().map(|cost| cost.mana_value),
            Some(1)
        );
        assert!(permission.this_turn);
        // The white Dragon's red Omen, Charring Bite, costs {1}{R}.
        let [omen] = exiled(top[4]).cast_permissions.as_slice() else {
            panic!("the red Omen should have a casting permission");
        };
        assert_eq!(
            omen.cost.as_ref(),
            Some(&managym::state::mana::ManaCost::parse("{1}{R}"))
        );
        for other in &top[1..4] {
            let listed = exiled(*other);
            assert!(
                listed.cast_permissions.is_empty(),
                "{} is no red spell",
                listed.characteristics.name
            );
        }
    }
    s.set_player_mana_pool(0, "5WR");
    assert_eq!(cast_profiles(&mut s, top[4]), [SpellProfile::Omen]);
    s.set_player_mana_pool(0, "2U");
    let divination = now(&s, top[1]);
    assert!(!castable(&mut s, divination), "Divination is blue");
    let land = now(&s, top[2]);
    assert!(
        !s.action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::PlayLand { object, .. } if *object == land)),
        "a land is no red spell"
    );
    s.set_player_mana_pool(0, "R");
    let bolt = now(&s, top[0]);
    assert!(castable(&mut s, bolt));
    cast_card(&mut s, bolt);
    target_opponent(&mut s);
    if s.action_space().kind != ActionSpaceKind::Priority {
        target_opponent(&mut s);
    }
    settle(&mut s);
    s.assert_life(1, 20 - 3 - 1);
}

#[test]
fn chandra_emblem_counts_the_casting_tax_but_not_ward_payment() {
    let mut s = five_color_unfunded_setup(&[
        "Chandra, Dressed to Kill",
        "Thalia, Guardian of Thraben",
        "Lightning Bolt",
        "Dirgur Island Dragon",
    ]);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let chandra = s.force_permanent_on_battlefield(0, "Chandra, Dressed to Kill");
    set_counters(&mut s, chandra, CounterKind::Loyalty, 7);
    s.force_permanent_on_battlefield(1, "Thalia, Guardian of Thraben");
    let dragon = s.force_permanent_on_battlefield(1, "Dirgur Island Dragon");
    let bolt = pin_top(&mut s, &["Lightning Bolt"])[0];
    activate(&mut s, chandra, 2);
    settle(&mut s);

    s.set_player_mana_pool(0, "3R");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(dragon)));
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    target_opponent(&mut s);
    assert_eq!(top_spell(&s).spent.mana().len(), 2, "one extra from Thalia");
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    assert!(s.take_action_by_type(ActionType::PayCost));
    settle(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Graveyard));
    assert_eq!(permanent(&s, dragon).damage, 3, "the Bolt resolved");
    s.assert_life(1, 18);
}

#[test]
fn chandra_emblem_is_colorless_not_red_or_a_planeswalker() {
    use managym::state::{card::SourceQuality, mana::Color, player::ManaPayment};

    let mut s = five_color_setup(&["Chandra, Dressed to Kill", "Boltwave", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let chandra = s.force_permanent_on_battlefield(0, "Chandra, Dressed to Kill");
    set_counters(&mut s, chandra, CounterKind::Loyalty, 7);
    let targets: Vec<_> = [
        (SourceQuality::Color(Color::Colorless), false),
        (SourceQuality::Color(Color::Red), true),
        (SourceQuality::CardType(CardType::Planeswalker), true),
        (SourceQuality::Everything, false),
    ]
    .into_iter()
    .map(|(quality, legal)| {
        let creature = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let card = card_of(&s, creature);
        s.game_mut().state[card]
            .statics
            .push(StaticAbility::Protection(quality));
        (Target::Permanent(creature), quality, legal)
    })
    .collect();
    activate(&mut s, chandra, 2);
    settle(&mut s);
    cast(&mut s, "Boltwave");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let offered = inspect::offered_targets_with_aliases(&s);
    for (target, quality, legal) in targets {
        assert_eq!(offered.contains(&target), legal, "{quality:?}");
    }
}

/// Foreboding Statue's omen counter is part of its mana ability, so paying
/// with it puts the counter on at once (CR 605.3b). With three, its
/// controller's end step untaps and transforms it.
#[test]
fn foreboding_statue_counts_omens_off_the_stack_and_transforms() {
    let mut s = five_color_unfunded_setup(&["Foreboding Statue", "Lightning Bolt"]);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let statue = s
        .game_mut()
        .scenario_force_battlefield(PlayerId(0), "Foreboding Statue", true)
        .unwrap();
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    cast_card(&mut s, bolt);
    target_opponent(&mut s);
    assert_eq!(counters_of(&s, statue, CounterKind::Omen), 1);
    assert_eq!(s.game().state.stack_objects.len(), 1, "only the Bolt");
    settle(&mut s);
    s.assert_life(1, 17);

    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(name(&s, statue), "Foreboding Statue", "one omen is too few");
    set_counters(&mut s, statue, CounterKind::Omen, 3);
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(name(&s, statue), "Forsaken Thresher");
    assert!(!inspect::tapped(&s, statue));
    assert_eq!(s.game().characteristics(statue).pt(), (5, 5));
}

#[test]
fn foreboding_statue_cannot_tap_between_untapping_and_transforming() {
    let mut s = five_color_unfunded_setup(&["Foreboding Statue", "Lightning Bolt"]);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let statue = s.force_permanent_on_battlefield(0, "Foreboding Statue");
    clear_summoning_sickness(&mut s, statue);
    set_counters(&mut s, statue, CounterKind::Omen, 2);
    bolt_self(&mut s);
    assert!(inspect::tapped(&s, statue));
    assert_eq!(counters_of(&s, statue, CounterKind::Omen), 3);

    s.advance_to_active_step(0, StepKind::End);
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [StackObject::TriggeredAbility(_)]
    ));
    assert!(
        !can_activate(&s, statue),
        "still tapped with the trigger on the stack"
    );
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(name(&s, statue), "Forsaken Thresher");
    assert!(!inspect::tapped(&s, statue));
    assert!(
        !can_activate(&s, statue),
        "only the back face remains at priority"
    );
    assert_eq!(counters_of(&s, statue, CounterKind::Omen), 3);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
}

/// Investigator's Journal enters with suspect counters equal to the most
/// creatures any one player controls, and removes one to draw.
#[test]
fn investigators_journal_counts_the_greatest_creature_count() {
    let mut s = five_color_setup(&["Investigator's Journal", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    for _ in 0..3 {
        s.force_permanent_on_battlefield(1, "Gray Ogre");
    }
    let journal = play::enter_and_settle(&mut s, "Investigator's Journal");
    let journal = permanent_of(&s, journal).expect("on the battlefield");
    assert_eq!(counters_of(&s, journal, CounterKind::Suspect), 3);
    let cards = hand(&s, 0).len();
    s.set_player_mana_pool(0, "2");
    activate(&mut s, journal, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(counters_of(&s, journal, CounterKind::Suspect), 2);
    assert_eq!(hand(&s, 0).len(), cards + 1);
}

/// Creepy Puppeteer remembers the one other creature declared beside it
/// (CR 508.1) and may make it 4/3 until end of turn; with two others it
/// does not trigger.
#[test]
fn creepy_puppeteer_resets_its_one_co_attacker() {
    let mut s = five_color_setup(&["Creepy Puppeteer", "Gray Ogre"]);
    let puppeteer = s.force_permanent_on_battlefield(0, "Creepy Puppeteer");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[puppeteer, ogre]);
    play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let chosen = card_of(&s, ogre);
    select_card(&mut s, chosen);
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 3));
    assert_eq!(s.game().characteristics(puppeteer).pt(), (4, 3));
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));

    let other = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, other);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[puppeteer, ogre, other]);
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
    assert_eq!(s.game().characteristics(other).pt(), (2, 2));
}

// ---------------------------------------------------------------------------
// Rares composed from shared rules types
// ---------------------------------------------------------------------------

/// Thalia's tax applies to the cleaved cost (CR 601.2f), and Manaform
/// Hellkite's Dragon Illusion counts every mana spent, tax included.
#[test]
fn thalia_taxes_cleave_and_manaform_hellkite_counts_the_tax() {
    let mut s = five_color_setup(&[
        "Thalia, Guardian of Thraben",
        "Manaform Hellkite",
        "Fierce Retribution",
        "Gray Ogre",
        "Archmage of Runes",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(1, "Thalia, Guardian of Thraben");
    s.force_permanent_on_battlefield(0, "Manaform Hellkite");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let spell = force_new_card_in_hand(&mut s, 0, "Fierce Retribution");
    s.set_player_mana_pool(0, "5W");
    assert!(
        cast_profiles(&mut s, spell).is_empty(),
        "{{5}}{{W}} plus {{1}}"
    );
    s.set_player_mana_pool(0, "6W");
    play::cast_profile(&mut s, spell, SpellProfile::Swapped(TextSwap::Cleave));
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    let observation = managym::agent::observation::Observation::for_player(s.game(), PlayerId(0));
    let spell = observation
        .stack_objects
        .iter()
        .find_map(|item| item.effective_mana_value());
    assert_eq!(
        spell,
        Some(2),
        "neither cleave nor the tax changes mana value"
    );
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    let dragons = s.battlefield_permanents_named(0, "Dragon Illusion Token");
    assert_eq!(dragons.len(), 1);
    assert_eq!(s.game().characteristics(dragons[0]).pt(), (7, 7));
    assert!(keywords(&s, dragons[0]).has(Keyword::Haste));

    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");
    assert!(!castable(&mut s, bolt), "Thalia adds a generic mana");
    s.force_permanent_on_battlefield(0, "Archmage of Runes");
    assert!(
        castable(&mut s, bolt),
        "the reduction applies to that increase"
    );
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Dragon Illusion Token")
        .is_empty());
}

/// Wedding Announcement makes a Human without two attackers, draws with
/// them, and turns into Wedding Festivity at its third invitation.
#[test]
fn wedding_announcement_invites_then_becomes_wedding_festivity() {
    let mut s = five_color_setup(&["Wedding Announcement", "Gray Ogre"]);
    let announcement = s.force_permanent_on_battlefield(0, "Wedding Announcement");
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(counters_of(&s, announcement, CounterKind::Invitation), 1);
    assert_eq!(s.battlefield_permanents_named(0, "Human Token").len(), 1);

    set_counters(&mut s, announcement, CounterKind::Invitation, 2);
    let ogres = [
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
    ];
    for ogre in ogres {
        clear_summoning_sickness(&mut s, ogre);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &ogres);
    settle(&mut s);
    let cards = hand(&s, 0).len();
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), cards + 1, "two attackers draw");
    assert_eq!(s.battlefield_permanents_named(0, "Human Token").len(), 1);
    assert_eq!(name(&s, announcement), "Wedding Festivity");
    assert_eq!(counters_of(&s, announcement, CounterKind::Invitation), 3);
    let ogre = s.battlefield_permanents_named(0, "Gray Ogre")[0];
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 3));
}

#[test]
fn wedding_announcement_draws_for_attackers_that_attacked_before_it_entered() {
    let mut s = five_color_setup(&["Wedding Announcement", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    for attacker in [ogre, giant] {
        clear_summoning_sickness(&mut s, attacker);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[ogre, giant]);
    let departed = card_of(&s, ogre);
    move_card(&mut s, departed, ZoneType::Graveyard);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.set_player_mana_pool(0, "2W");
    play::enter_and_settle(&mut s, "Wedding Announcement");

    let held = hand(&s, 0).len();
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), held + 1);
    assert!(s.battlefield_permanents_named(0, "Human Token").is_empty());
}

#[test]
fn wedding_announcement_at_three_invitations_waits_for_its_trigger() {
    let mut s = five_color_setup(&["Wedding Announcement"]);
    let announcement = s.force_permanent_on_battlefield(0, "Wedding Announcement");
    set_counters(&mut s, announcement, CounterKind::Invitation, 3);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(name(&s, announcement), "Wedding Announcement");
    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(name(&s, announcement), "Wedding Announcement");
    settle(&mut s);
    assert_eq!(name(&s, announcement), "Wedding Festivity");
    assert_eq!(counters_of(&s, announcement, CounterKind::Invitation), 4);
}

/// Dreadfeast Demon sacrifices Biolume Egg and copies itself; the Egg returns
/// transformed at the next end step, unless it left the graveyard first
/// (CR 400.7).
#[test]
fn biolume_egg_fed_to_dreadfeast_demon_returns_as_biolume_serpent() {
    for exiled_first in [false, true] {
        let mut s = five_color_setup(&["Dreadfeast Demon", "Biolume Egg"]);
        let egg = s.force_permanent_on_battlefield(0, "Biolume Egg");
        let card = card_of(&s, egg);
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(
            !can_activate(&s, egg),
            "the Egg has no sacrifice activation"
        );
        s.force_permanent_on_battlefield(0, "Dreadfeast Demon");
        s.advance_to_active_step(0, StepKind::End);
        settle(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(0, "Dreadfeast Demon").len(),
            2
        );
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
        if exiled_first {
            let card = now(&s, card);
            move_card(&mut s, card, ZoneType::Exile);
        }
        s.advance_to_active_step(1, StepKind::End);
        settle(&mut s);
        let serpents = s.battlefield_permanents_named(0, "Biolume Serpent");
        assert_eq!(serpents.len(), usize::from(!exiled_first));
        if let Some(&serpent) = serpents.first() {
            assert_eq!(s.game().characteristics(serpent).pt(), (4, 4));
        }
    }
}

#[test]
fn biolume_eggs_sacrifice_trigger_cannot_return_a_single_faced_copy() {
    let mut s = five_color_setup(&["Dreadfeast Demon", "Biolume Egg", "Clone"]);
    let egg = s.force_permanent_on_battlefield(1, "Biolume Egg");
    let clone = play::cast_clone_as(&mut s, egg);
    let copy = permanent_of(&s, clone).unwrap();
    assert_eq!(name(&s, copy), "Biolume Egg");
    s.force_permanent_on_battlefield(0, "Dreadfeast Demon");
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(zone_of(&s, clone), Some(ZoneType::Graveyard));
    assert_eq!(
        s.game().state.delayed_triggers.len(),
        1,
        "the copied sacrifice ability triggered"
    );

    s.advance_to_active_step(1, StepKind::End);
    settle(&mut s);
    assert!(s.game().state.delayed_triggers.is_empty());
    assert_eq!(zone_of(&s, clone), Some(ZoneType::Graveyard));
    assert_eq!(current_object(&s, clone).name, "Clone");
}

#[test]
fn biolume_serpent_can_sacrifice_nonbasic_islands_but_not_other_lands() {
    let mut s = five_color_setup(&["Biolume Egg", "Theorist's Sanctum", "Gray Ogre"]);
    let serpent = s.force_permanent_on_battlefield(0, "Biolume Egg");
    s.game_mut()
        .transform_permanent(serpent, TransformCause::Instruction);
    assert_eq!(name(&s, serpent), "Biolume Serpent");
    let first = s.force_permanent_on_battlefield(0, "Theorist's Sanctum");
    s.force_permanent_on_battlefield(0, "Forest");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        !can_activate(&s, serpent),
        "one Island and a Forest cannot pay"
    );

    let second = s.force_permanent_on_battlefield(0, "Theorist's Sanctum");
    let islands = [card_of(&s, first), card_of(&s, second)];
    let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    assert!(blocks_against(&mut s.clone(), serpent)
        .iter()
        .any(|(id, targets)| *id == blocker && targets.contains(&serpent)));
    activate(&mut s, serpent, 0);
    drive(&mut s, Target::Player(PlayerId(1)));
    for island in islands {
        assert_eq!(zone_of(&s, island), Some(ZoneType::Graveyard));
    }
    assert!(blocks_against(&mut s, serpent)
        .iter()
        .all(|(_, targets)| !targets.contains(&serpent)));
}

/// Discarding Edgar's Awakening to Change of Fortune offers {B} to return a
/// creature card; Change of Fortune draws for every card discarded this turn,
/// earlier discards included.
#[test]
fn change_of_fortune_discards_edgars_awakening_and_counts_the_turns_discards() {
    let mut s = five_color_setup(&[
        "Change of Fortune",
        "Edgar's Awakening",
        "Gray Ogre",
        "Llanowar Elves",
    ]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let token = blood(&mut s, 0);
    sacrifice_blood(&mut s, token);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 1, "Blood discarded one and drew one");

    force_new_card_in_hand(&mut s, 0, "Island");
    force_new_card_in_hand(&mut s, 0, "Island");
    force_new_card_in_hand(&mut s, 0, "Edgar's Awakening");
    s.set_player_mana_pool(0, "3RB");
    cast(&mut s, "Change of Fortune");
    play::spend_colorless(&mut s);
    play::resolve_top(&mut s);
    assert_eq!(hand(&s, 0).len(), 5, "four discarded now and one before");
    play::resolve_top(&mut s);
    s.step_action(0);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Hand));
    assert_eq!(hand(&s, 0).len(), 6);
}

#[test]
fn edgars_awakening_can_only_be_discarded_when_instructed() {
    let mut s = five_color_setup(&["Edgar's Awakening", "Gray Ogre"]);
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let awakening = force_new_card_in_hand(&mut s, 0, "Edgar's Awakening");
    assert!(castable(&mut s, awakening), "its normal sorcery is legal");
    assert!(s.action_space().actions.iter().all(|action| matches!(
        action,
        Action::PassPriority { .. } | Action::CastSpell { .. }
    )));
    assert_eq!(zone_of(&s, awakening), Some(ZoneType::Hand));
    assert_eq!(stack_len(&s), 0);

    let token = blood(&mut s, 0);
    s.set_player_mana_pool(0, "1B");
    activate(&mut s, token, 0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
    select_card(&mut s, awakening);
    spend_colorless(&mut s);
    assert_eq!(zone_of(&s, awakening), Some(ZoneType::Graveyard));
    assert!(matches!(
        s.game().state.stack_objects.last(),
        Some(StackObject::TriggeredAbility(_))
    ));
}

/// Witness the Future's card targets must belong to its target player
/// (CR 115.1); they are shuffled in before its caster looks at four.
#[test]
fn witness_the_future_shuffles_the_target_players_cards_then_takes_one_of_four() {
    let mut s = five_color_setup(&["Witness the Future", "Gray Ogre"]);
    let theirs = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    let ours = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    cast(&mut s, "Witness the Future");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    let offered = offered_targets(&s);
    assert!(
        !offered.contains(&Target::GraveyardCard(now(&s, ours))),
        "{offered:?}"
    );
    assert!(s.choose_target(Target::GraveyardCard(now(&s, theirs))));
    let announced = s.snapshot();
    settle(&mut s);
    assert_eq!(zone_of(&s, theirs), Some(ZoneType::Library));
    assert_eq!(zone_of(&s, ours), Some(ZoneType::Graveyard));
    assert_eq!(hand(&s, 0).len(), 1);

    // The graveyard card is unchanged, but its host player is now illegal.
    // Even the untargeted library instruction must not resolve (CR 608.2b).
    s.restore(&announced);
    let library = inspect::library(&s, 1);
    player_effect(&mut s, 1, Modification::Hexproof, EffectDuration::EndOfTurn);
    settle(&mut s);
    assert_eq!(zone_of(&s, theirs), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, ours), Some(ZoneType::Graveyard));
    assert_eq!(inspect::library(&s, 1), library, "no shuffle");
    assert!(hand(&s, 0).is_empty());
}

#[test]
fn witness_the_future_shuffles_even_without_a_legal_graveyard_target() {
    let mut s = five_color_setup(&["Witness the Future", "Gray Ogre"]);
    let ogre = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    cast(&mut s, "Witness the Future");
    target_opponent(&mut s);

    for pick in [false, true] {
        let mut line = s.clone();
        if pick {
            assert!(line.choose_target(Target::GraveyardCard(ogre)));
        }
        if line.action_space().kind == ActionSpaceKind::ChooseTarget {
            choose(&mut line, |action| matches!(action, Action::Decline { .. }));
        }
        spend_colorless(&mut line);
        if pick {
            move_card(&mut line, ogre, ZoneType::Exile);
        }
        let before = inspect::library(&line, 1);
        settle(&mut line);
        let after = inspect::library(&line, 1);
        assert_eq!(after.len(), before.len());
        assert_ne!(after, before, "the legal target player still shuffles");
        assert_eq!(hand(&line, 0).len(), 1);
        let zone = if pick {
            ZoneType::Exile
        } else {
            ZoneType::Graveyard
        };
        assert_eq!(zone_of(&line, ogre), Some(zone));
    }
}

/// Sorin's +1 takes the top card at the cost of its mana value; −2 makes a
/// 2/3 flying, lifelink Vampire.
#[test]
fn sorin_the_mirthless_takes_the_top_card_for_its_mana_value() {
    let mut s = five_color_setup(&["Sorin the Mirthless", "Gray Ogre"]);
    let sorin = s.force_permanent_on_battlefield(0, "Sorin the Mirthless");
    game::set_counters(&mut s, sorin, CounterKind::Loyalty, 4);
    let top = pin_top(&mut s, &["Gray Ogre"]);
    activate(&mut s, sorin, 0);
    play::resolve_top(&mut s);
    let chosen = now(&s, top[0]);
    select_card(&mut s, chosen);
    settle(&mut s);
    assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Hand));
    s.assert_life(0, 17);

    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    activate(&mut s, sorin, 1);
    settle(&mut s);
    let vampires = s.battlefield_permanents_named(0, "Vampire Token");
    assert_eq!(vampires.len(), 1);
    assert_eq!(s.game().characteristics(vampires[0]).pt(), (2, 3));
    assert!(keywords(&s, vampires[0]).has(Keyword::Lifelink));
}

#[test]
fn sorin_the_mirthless_leaves_the_unrevealed_card_on_top() {
    let mut s = five_color_setup(&["Sorin the Mirthless", "Gray Ogre"]);
    let sorin = s.force_permanent_on_battlefield(0, "Sorin the Mirthless");
    set_counters(&mut s, sorin, CounterKind::Loyalty, 4);
    let top = pin_top(&mut s, &["Gray Ogre"])[0];
    activate(&mut s, sorin, 0);
    resolve_top(&mut s);
    assert!(offered_cards(&s).contains(&top));
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(library_top(&s, 0), top);
    s.assert_life(0, 20);
    assert!(!s
        .drain_events()
        .iter()
        .any(|event| matches!(event, GameEvent::CardRevealed { .. })));
}

/// Stensia Uprising offers its sacrifice only with exactly thirteen
/// permanents after its Human, then deals 7 damage.
#[test]
fn stensia_uprising_deals_seven_at_exactly_thirteen_permanents() {
    for (lands, fires) in [(11, true), (12, false)] {
        let mut s = five_color_setup(&["Stensia Uprising"]);
        let uprising = s.force_permanent_on_battlefield(0, "Stensia Uprising");
        let card = card_of(&s, uprising);
        force_lands(&mut s, 0, "Mountain", lands);
        s.advance_to_active_step(0, StepKind::End);
        play::pass_until(&mut s, ActionSpaceKind::Priority);
        loop {
            match s.action_space().kind {
                ActionSpaceKind::ChooseTarget => target_opponent(&mut s),
                ActionSpaceKind::Priority if s.game().state.stack_objects.is_empty() => break,
                ActionSpaceKind::Priority => s.pass_priority(),
                _ => {
                    let accept = s
                        .action_space()
                        .actions
                        .iter()
                        .position(|a| !matches!(a, Action::Decline { .. }))
                        .unwrap();
                    s.step_action(accept);
                }
            }
        }
        assert_eq!(s.battlefield_permanents_named(0, "Human Token").len(), 1);
        if fires {
            assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
            s.assert_life(1, 13);
        } else {
            assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
            s.assert_life(1, 20);
        }
    }
}

/// Glorious Sunrise's land mode grants "{T}: Add {G}{G}{G}" until end of turn.
#[test]
fn glorious_sunrise_grants_a_land_three_green_until_end_of_turn() {
    let mut s = five_color_unfunded_setup(&["Glorious Sunrise", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Glorious Sunrise");
    force_lands(&mut s, 0, "Plains", 1);
    let plains = s.battlefield_permanents_named(0, "Plains")[0];
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(plains)));
    settle(&mut s);
    let abilities = |s: &Scenario| s.game().characteristics(plains).activated_abilities.len();
    // A basic land's {T}: Add {W} is intrinsic (CR 305.6), not a listed ability.
    assert_eq!(abilities(&s), 1, "the granted {{G}}{{G}}{{G}}");
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(abilities(&s), 0, "the grant ends with the turn");
}

#[test]
fn glorious_sunrise_draw_mode_checks_power_only_at_resolution() {
    for pump in [false, true] {
        let mut s = five_color_setup(&["Glorious Sunrise", "Gray Ogre", "Giant Growth"]);
        let sunrise = s.force_permanent_on_battlefield(0, "Glorious Sunrise");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        assert_eq!(s.game().characteristics(ogre).power, 2);
        choose_mode(&mut s, 2);
        assert!(matches!(
            s.game().state.stack_objects.as_slice(),
            [StackObject::TriggeredAbility(trigger)] if trigger.source_ref() == Some(card_of(&s, sunrise))
        ));
        if pump {
            s.set_player_mana_pool(0, "G");
            cast(&mut s, "Giant Growth");
            assert!(s.choose_target(Target::Permanent(ogre)));
            resolve_top(&mut s);
            assert_eq!(s.game().characteristics(ogre).power, 5);
        }
        settle(&mut s);
        s.assert_zone_size(0, ZoneType::Hand, usize::from(pump));
    }
}

/// Consuming Tide reveals the earlier player's choice while everything is
/// still in play and returns the unchosen nonlands together.
#[test]
fn consuming_tide_reveals_kept_permanents_before_returning_others_together() {
    let mut s = five_color_setup(&[
        "Consuming Tide",
        "Gray Ogre",
        "Hill Giant",
        "Llanowar Elves",
        "Suki, Courageous Rescuer",
    ]);
    let ours = [
        s.force_permanent_on_battlefield(0, "Suki, Courageous Rescuer"),
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
        s.force_permanent_on_battlefield(0, "Hill Giant"),
    ];
    let theirs = [
        s.force_permanent_on_battlefield(1, "Gray Ogre"),
        s.force_permanent_on_battlefield(1, "Hill Giant"),
        s.force_permanent_on_battlefield(1, "Llanowar Elves"),
    ];
    let cards = ours.map(|id| card_of(&s, id));
    let their_cards = theirs.map(|id| card_of(&s, id));
    force_lands(&mut s, 0, "Island", 1);
    cast(&mut s, "Consuming Tide");
    play::spend_colorless(&mut s);
    play::resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    select_card(&mut s, cards[2]);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert!(s
        .game()
        .decision_context(PlayerId(1))
        .unwrap()
        .pending
        .iter()
        .any(|line| line == "chosen by earlier players: Hill Giant."));
    for object in cards.into_iter().chain(their_cards) {
        assert_eq!(zone_of(&s, object), Some(ZoneType::Battlefield));
    }
    select_card(&mut s, their_cards[0]);
    settle(&mut s);
    assert_eq!(zone_of(&s, cards[0]), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, cards[1]), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, cards[2]), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, their_cards[0]), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, their_cards[1]), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, their_cards[2]), Some(ZoneType::Hand));
    // Suki sees the Ogre leave even though both were returned in that batch.
    assert_eq!(tokens_named(&s, 0, "Ally Token"), 1);
    assert_eq!(s.battlefield_permanents_named(0, "Island").len(), 1);
    assert_eq!(hand(&s, 0).len(), 2, "equal hands: no draw");
}

/// Ancient Lumberknot's creatures assign combat damage by toughness only
/// while it exceeds power.
#[test]
fn ancient_lumberknot_assigns_toughness_when_greater() {
    let mut s = five_color_setup(&[
        "Ancient Lumberknot",
        "Gray Ogre",
        "Wolf Strike",
        "Hill Giant",
    ]);
    let knot = s.force_permanent_on_battlefield(0, "Ancient Lumberknot");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    assert_eq!(s.game().characteristics(knot).pt(), (1, 4));
    cast(&mut s, "Wolf Strike");
    assert!(s.choose_target(Target::Permanent(knot)));
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    assert_eq!(permanent(&s, giant).damage, 1, "noncombat uses power");
    let giant = card_of(&s, giant);
    move_card(&mut s, giant, ZoneType::Hand);
    clear_summoning_sickness(&mut s, knot);
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[knot, ogre]);
    s.advance_to_active_step(0, StepKind::End);
    s.assert_life(1, 20 - 4 - 2);
}

/// Honeymoon Hearse becomes a creature by tapping two untapped creatures.
#[test]
fn honeymoon_hearse_animates_by_tapping_two_creatures() {
    let mut s = five_color_setup(&["Honeymoon Hearse", "Gray Ogre"]);
    let hearse = s.force_permanent_on_battlefield(0, "Honeymoon Hearse");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(!can_activate(&s, hearse), "one creature is too few");
    let other = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_activate(&s, hearse));
    activate(&mut s, hearse, 0);
    settle(&mut s);
    assert!(inspect::tapped(&s, ogre) && inspect::tapped(&s, other));
    let view = s.game().characteristics(hearse);
    assert!(view.types.is_creature() && view.types.is_artifact());
    assert!(keywords(&s, hearse).has(Keyword::Trample));
}

/// Demonic Bargain exiles thirteen cards before its search, and Wandering
/// Mind takes only a noncreature, nonland card from six.
#[test]
fn demonic_bargain_and_wandering_mind_dig_their_libraries() {
    let mut s = five_color_setup(&[
        "Demonic Bargain",
        "Wandering Mind",
        "Lightning Bolt",
        "Gray Ogre",
    ]);
    cast(&mut s, "Demonic Bargain");
    play::spend_colorless(&mut s);
    let library = inspect::library(&s, 0).len();
    play::resolve_top(&mut s);
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), library - 13);
    assert!(!inspect::has_action(&s, |action| matches!(
        action,
        Action::Decline { .. }
    )));
    s.drain_events();
    select_card(&mut s, offered[0]);
    settle(&mut s);
    assert!(!s
        .drain_events()
        .iter()
        .any(|event| matches!(event, GameEvent::CardRevealed { .. })));
    assert_eq!(inspect::library(&s, 0).len(), library - 14);
    assert_eq!(hand(&s, 0).len(), 1);
    s.assert_zone_size(0, ZoneType::Exile, 13);

    let top = pin_top(&mut s, &["Gray Ogre", "Forest", "Lightning Bolt"]);
    game::enter_battlefield(&mut s, "Wandering Mind");
    play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let offered = offered_cards(&s);
    assert!(offered.contains(&now(&s, top[2])), "{offered:?}");
    assert!(!offered.contains(&now(&s, top[0])) && !offered.contains(&now(&s, top[1])));
    let chosen = now(&s, top[2]);
    select_card(&mut s, chosen);
    settle(&mut s);
    assert_eq!(zone_of(&s, top[2]), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Library));
}

#[test]
fn demonic_bargain_exiles_a_short_library_and_finds_nothing() {
    for kept in [0, 8, 13] {
        let mut s = five_color_setup(&["Demonic Bargain"]);
        let bargain = force_new_card_in_hand(&mut s, 0, "Demonic Bargain");
        let library = inspect::library(&s, 0);
        let (removed, kept) = library.split_at(library.len() - kept);
        for &object in removed {
            move_card(&mut s, object, ZoneType::Graveyard);
        }
        cast_card(&mut s, bargain);
        settle(&mut s);
        assert!(inspect::library(&s, 0).is_empty());
        assert!(hand(&s, 0).is_empty());
        for &object in kept {
            assert_eq!(zone_of(&s, object), Some(ZoneType::Exile));
        }
    }
}

#[test]
fn vizier_and_cemetery_illuminator_keep_separate_unlimited_and_once_per_turn_offers() {
    let mut s = five_color_setup(&[
        "Cemetery Illuminator",
        "Vizier of the Menagerie",
        "Gray Ogre",
        "Bear Cub",
    ]);
    plant_in_graveyard(&mut s, 1, "Gray Ogre");
    play::enter_and_settle(&mut s, "Cemetery Illuminator");
    s.force_permanent_on_battlefield(0, "Vizier of the Menagerie");
    let top = pin_top(&mut s, &["Bear Cub"])[0];
    s.game_mut().scenario_refresh_priority().unwrap();
    let observation = managym::agent::observation::Observation::for_player(s.game(), PlayerId(0));
    let codes: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .zip(&observation.action_space.actions)
        .filter_map(|(action, offer)| {
            matches!(action, Action::CastSpell {object, ..} if *object == top)
                .then_some(offer.play_route)
        })
        .collect();
    assert_eq!(codes, [Some(3), Some(11)]);
}

/// Boarded Window shrinks only creatures attacking its controller: a
/// creature attacking that player's planeswalker is not attacking them
/// (CR 506.3, 508.1b), so it keeps its power and deals full damage.
#[test]
fn boarded_window_shrinks_only_creatures_attacking_you_not_your_planeswalker() {
    let mut s = five_color_setup(&["Boarded Window", "Gray Ogre", "Ajani, Caller of the Pride"]);
    // The two defending Windows stack. The attacking player's Window has no recipients.
    s.force_permanent_on_battlefield(1, "Boarded Window");
    s.force_permanent_on_battlefield(1, "Boarded Window");
    s.force_permanent_on_battlefield(0, "Boarded Window");
    let ajani = s.force_permanent_on_battlefield(1, "Ajani, Caller of the Pride");
    set_counters(&mut s, ajani, CounterKind::Loyalty, 4);
    let idle = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let at_player = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let at_ajani = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, at_player);
    clear_summoning_sickness(&mut s, at_ajani);
    assert_eq!(s.game().characteristics(at_player).pt(), (2, 2));
    let ajani_object = s.game().permanent_object(ajani).unwrap();
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        choose(&mut s, |action| {
            matches!(action, Action::DeclareAttacker { permanent, attack, .. }
                if (*permanent == at_player && *attack == Some(AttackTarget::Player(PlayerId(1))))
                    || (*permanent == at_ajani
                        && *attack == Some(AttackTarget::Permanent(ajani_object))))
        });
    }
    assert_eq!(s.game().characteristics(at_player).pt(), (0, 2));
    assert_eq!(s.game().characteristics(idle).pt(), (2, 2));
    assert_eq!(s.game().characteristics(at_ajani).pt(), (2, 2));
    // CR 511.3: creatures stay attacking through the end of combat step.
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    s.assert_life(1, 20);
    assert_eq!(counters_of(&s, ajani, CounterKind::Loyalty), 2);
    assert_eq!(s.game().characteristics(at_player).pt(), (0, 2));
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(
        s.game().characteristics(at_player).pt(),
        (2, 2),
        "no longer attacking after combat"
    );
}

/// Boarded Window counts damage dealt to its controller this turn (CR
/// 120.3), combat and noncombat together: damage while their life total
/// can't change counts (CR 119.7); life loss without damage and prevented
/// damage do not.
#[test]
fn boarded_window_exiles_after_four_damage_not_life_loss() {
    #[derive(Debug, Clone, Copy)]
    enum Case {
        StrikeAndOgre,
        StrikeOnly,
        LifeLossOnly,
        LockedLife,
        Prevented,
    }
    // Boarded Window shrinks each Gray Ogre to 1 power.
    for (case, dealt, life) in [
        (Case::StrikeAndOgre, 4, 16),
        (Case::StrikeOnly, 3, 17),
        (Case::LifeLossOnly, 0, 16),
        (Case::LockedLife, 4, 20),
        (Case::Prevented, 0, 20),
    ] {
        let mut s = five_color_setup(&["Boarded Window", "Gray Ogre", "Lightning Strike"]);
        let window = s.force_permanent_on_battlefield(1, "Boarded Window");
        let window = card_of(&s, window);
        let ogres = (0..if matches!(case, Case::Prevented) {
            4
        } else {
            1
        })
            .map(|_| {
                let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
                clear_summoning_sickness(&mut s, ogre);
                ogre
            })
            .collect::<Vec<_>>();
        let ogre = ogres[0];
        match case {
            Case::LockedLife => player_effect(
                &mut s,
                1,
                Modification::LifeTotalCantChange,
                EffectDuration::EndOfTurn,
            ),
            Case::Prevented => player_effect(
                &mut s,
                1,
                protection(SourceQuality::Everything),
                EffectDuration::EndOfTurn,
            ),
            Case::LifeLossOnly => {
                let ogre = card_of(&s, ogre);
                inject_ability(
                    &mut s,
                    ogre,
                    Ability::Triggered {
                        condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                        intervening_if: None,
                        program: vec![Effect::LoseLife {
                            player: PlayerSelector::EachOpponent,
                            amount: EffectValue::Fixed(4),
                        }]
                        .into(),
                    },
                )
            }
            Case::StrikeAndOgre | Case::StrikeOnly => {}
        }
        s.game_mut().scenario_refresh_priority().unwrap();
        if matches!(
            case,
            Case::StrikeAndOgre | Case::StrikeOnly | Case::LockedLife
        ) {
            cast(&mut s, "Lightning Strike");
            assert!(s.choose_target(Target::Player(PlayerId(1))));
            spend_colorless(&mut s);
            settle(&mut s);
        }
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        if matches!(
            case,
            Case::StrikeAndOgre | Case::LockedLife | Case::Prevented
        ) {
            attack_with_group(&mut s, &ogres);
        } else {
            attack_with_group(&mut s, &[]);
        }
        s.advance_to_active_step(0, StepKind::End);
        settle(&mut s);
        let history = s.game().state.turn.history[1];
        assert_eq!(
            history.combat_damage_taken + history.noncombat_damage_taken,
            dealt,
            "{case:?}"
        );
        assert_eq!(
            zone_of(&s, window) == Some(ZoneType::Exile),
            dealt >= 4,
            "{case:?}"
        );
        s.assert_life(1, life);
    }
}

#[test]
fn boarded_window_stays_destroyed_if_removed_in_response() {
    let mut s = five_color_setup(&["Boarded Window", "Lightning Bolt"]);
    let window = s.force_permanent_on_battlefield(0, "Boarded Window");
    let card = card_of(&s, window);
    bolt_self(&mut s);
    bolt_self(&mut s);
    s.advance_to_active_step(0, StepKind::End);
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [StackObject::TriggeredAbility(_)]
    ));

    move_card(&mut s, card, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

#[test]
fn boarded_window_counts_earlier_damage_despite_life_gain() {
    let mut s = five_color_setup(&["Boarded Window", "Lightning Bolt"]);
    bolt_self(&mut s);
    bolt_self(&mut s);
    s.assert_life(0, 14);
    s.game_mut().create_token("token.food", PlayerId(0));
    activate_named(&mut s, "Food Token", 0);
    settle(&mut s);
    s.assert_life(0, 17);
    let window = cast_paid(&mut s, "Boarded Window");
    settle(&mut s);
    assert_eq!(zone_of(&s, window), Some(ZoneType::Battlefield));

    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(zone_of(&s, window), Some(ZoneType::Exile));
}

/// Screaming Swarm's graveyard ability puts it second from the top of its
/// owner's library; a library with fewer than one card above that position
/// takes it on the bottom (CR 401.5).
#[test]
fn screaming_swarm_returns_second_from_the_top() {
    for kept in [None, Some(1), Some(0)] {
        let mut s = five_color_setup(&["Screaming Swarm"]);
        let swarm = plant_in_graveyard(&mut s, 0, "Screaming Swarm");
        if let Some(kept) = kept {
            let library = inspect::library(&s, 0);
            for object in &library[..library.len() - kept] {
                move_card(&mut s, *object, ZoneType::Exile);
            }
        }
        let before = inspect::library(&s, 0);
        activate_card(&mut s, swarm, 0);
        spend_colorless(&mut s);
        resolve_top(&mut s);
        let after = inspect::library(&s, 0);
        assert_eq!(after.len(), before.len() + 1, "{kept:?}");
        let swarm = now(&s, swarm);
        match before.last() {
            // Bottom first: the old top stays on top with Swarm beneath it.
            Some(&top) => assert_eq!(after[after.len() - 2..], [swarm, now(&s, top)]),
            None => assert_eq!(after, [swarm]),
        }
    }
}

/// "That many" is the number of creatures declared as attackers, even after
/// one of them leaves before the trigger resolves (CR 508.3a, 603.10).
#[test]
fn screaming_swarm_mills_the_declared_attacker_count() {
    let mut s = five_color_setup(&["Screaming Swarm", "Gray Ogre"]);
    let attackers = [
        s.force_permanent_on_battlefield(0, "Screaming Swarm"),
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
    ];
    for attacker in attackers {
        clear_summoning_sickness(&mut s, attacker);
    }
    let removed = s.game().permanent_object(attackers[2]).unwrap();
    let library = inspect::library(&s, 1).len();
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        choose(&mut s, |action| {
            matches!(action, Action::DeclareAttacker { permanent, attack, .. }
                if attackers.contains(permanent)
                    && *attack == Some(AttackTarget::Player(PlayerId(1))))
        });
    }
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    move_card(&mut s, removed, ZoneType::Graveyard);
    resolve_top(&mut s);
    assert_eq!(inspect::library(&s, 1).len(), library - 3);
}

#[test]
fn screaming_swarm_can_mill_its_controller() {
    let mut s = five_color_setup(&["Screaming Swarm"]);
    let swarm = s.force_permanent_on_battlefield(0, "Screaming Swarm");
    clear_summoning_sickness(&mut s, swarm);
    let top = library_top(&s, 0);
    let opposing_top = library_top(&s, 1);
    attack(&mut s, &[swarm]);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    settle(&mut s);
    assert_eq!(zone_of(&s, top), Some(ZoneType::Graveyard));
    assert_eq!(library_top(&s, 1), opposing_top);
}

/// Cartographer's Survey puts up to two looked-at lands onto the battlefield
/// tapped together, and the rest on the bottom in an order nobody knows.
#[test]
fn cartographers_survey_lands_enter_tapped_and_the_rest_go_to_the_bottom() {
    for chosen in [2, 0] {
        let mut s = five_color_setup(&[
            "Cartographer's Survey",
            "Gray Ogre",
            "Hill Giant",
            "Lightning Bolt",
        ]);
        let top = pin_top(
            &mut s,
            &[
                "Forest",
                "Gray Ogre",
                "Island",
                "Hill Giant",
                "Mountain",
                "Lightning Bolt",
                "Gray Ogre",
                "Plains",
            ],
        );
        let survey = game::move_to_hand(&mut s, "Cartographer's Survey");
        let size = inspect::library(&s, 0).len();
        let forests = s.battlefield_permanents_named(0, "Forest").len();
        let islands = s.battlefield_permanents_named(0, "Island").len();
        cast_card(&mut s, survey);
        spend_colorless(&mut s);
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        let offered: Vec<_> = offered_cards(&s);
        assert_eq!(offered.len(), 3, "only the three looked-at lands");
        if chosen == 2 {
            select_card(&mut s, top[0]);
            select_card(&mut s, top[2]);
        } else {
            choose(&mut s, |action| matches!(action, Action::Decline { .. }));
        }
        settle(&mut s);

        let library = inspect::library(&s, 0);
        assert_eq!(library.len(), size - chosen);
        assert_eq!(
            *library.last().unwrap(),
            now(&s, top[7]),
            "the eighth card is on top"
        );
        let rest: Vec<_> = top[..7]
            .iter()
            .filter(|object| chosen == 0 || ![top[0], top[2]].contains(object))
            .map(|object| now(&s, *object))
            .collect();
        let mut bottom = library[..7 - chosen].to_vec();
        bottom.sort();
        let mut expected = rest.clone();
        expected.sort();
        assert_eq!(bottom, expected, "the rest are on the bottom");
        let knowledge = &s.game().state.players[0].known_library;
        assert!(
            knowledge.own.keys().all(|position| *position < size - 7),
            "the random bottom order is unknown: {knowledge:?}"
        );
        if chosen == 2 {
            for (name, before) in [("Forest", forests), ("Island", islands)] {
                let lands = s.battlefield_permanents_named(0, name);
                assert_eq!(lands.len(), before + 1, "{name}");
                let land = permanent_of(&s, top[if name == "Forest" { 0 } else { 2 }]).unwrap();
                assert!(s.game().state.permanents[land].as_ref().unwrap().tapped);
            }
        }
    }
}

/// Arm the Cathars pumps each target by its clause and gives every target
/// vigilance; a creature chosen for one clause is not offered for the next.
#[test]
fn arm_the_cathars_pumps_three_distinct_creatures() {
    for chosen in [3, 1] {
        let mut s = five_color_setup(&["Arm the Cathars", "Gray Ogre"]);
        let ogres = [
            s.force_permanent_on_battlefield(0, "Gray Ogre"),
            s.force_permanent_on_battlefield(0, "Gray Ogre"),
            s.force_permanent_on_battlefield(1, "Gray Ogre"),
        ];
        cast_paid(&mut s, "Arm the Cathars");
        for (index, ogre) in ogres.iter().enumerate() {
            if index >= chosen {
                choose(&mut s, |action| matches!(action, Action::Decline { .. }));
                break;
            }
            for earlier in &ogres[..index] {
                assert!(!offered_targets(&s).contains(&Target::Permanent(*earlier)));
            }
            assert!(s.choose_target(Target::Permanent(*ogre)));
        }
        spend_colorless(&mut s);
        settle(&mut s);
        let expected = [(5, 5), (4, 4), (3, 3)];
        for (index, ogre) in ogres.iter().enumerate() {
            let pumped = index < chosen;
            let pt = if pumped { expected[index] } else { (2, 2) };
            assert_eq!(
                s.game().characteristics(*ogre).pt(),
                pt,
                "{chosen}: {index}"
            );
            assert_eq!(keywords(&s, *ogre).has(Keyword::Vigilance), pumped);
        }
    }
}

/// Piercing Light can target only a creature in combat, then scries 1.
#[test]
fn piercing_light_hits_only_an_attacking_or_blocking_creature() {
    let mut s = five_color_setup(&["Piercing Light", "Gray Ogre"]);
    let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let home = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, attacker);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    play::attack_with_group(&mut s, &[attacker]);
    // Floating mana empties between steps.
    s.set_player_mana_pool(0, "20WWWW");
    cast_paid(&mut s, "Piercing Light");
    let library = inspect::library(&s, 0).len();
    let offered = offered_targets(&s);
    assert!(offered.contains(&Target::Permanent(attacker)));
    assert!(!offered.contains(&Target::Permanent(home)));
    assert!(s.choose_target(Target::Permanent(attacker)));
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Scry);
    settle(&mut s);
    assert!(s.game().state.permanents[attacker].is_none());
    assert_eq!(inspect::library(&s, 0).len(), library);
}

/// Sanctify destroys an artifact and gains 3 life; Courier Bat then returns a
/// creature card because its controller gained life this turn.
#[test]
fn courier_bat_returns_a_creature_only_after_life_was_gained() {
    for (gained, lost) in [(false, false), (false, true), (true, false), (true, true)] {
        let mut s = five_color_setup(&[
            "Sanctify",
            "Honored Heirloom",
            "Courier Bat",
            "Gray Ogre",
            "Lightning Bolt",
        ]);
        let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
        if gained {
            let heirloom = s.force_permanent_on_battlefield(1, "Honored Heirloom");
            cast_paid(&mut s, "Sanctify");
            settle(&mut s);
            assert!(s.game().state.permanents[heirloom].is_none());
            s.assert_life(0, 23);
        }
        if lost {
            bolt_self(&mut s);
            s.assert_life(0, if gained { 20 } else { 17 });
        }
        cast_paid(&mut s, "Courier Bat");
        resolve_top(&mut s);
        if gained {
            assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
            assert!(s.choose_target(Target::GraveyardCard(ogre)));
        }
        settle(&mut s);
        let returned = zone_of(&s, now(&s, ogre)) == Some(ZoneType::Hand);
        assert_eq!(returned, gained);
    }
}

/// Dreadlight Monstrosity's evasion is offered only while its controller
/// owns a card in exile; an opponent's exiled card does not count.
#[test]
fn dreadlight_monstrosity_needs_a_card_you_own_in_exile() {
    let mut s = five_color_setup(&["Dreadlight Monstrosity", "Gray Ogre"]);
    let monstrosity = s.force_permanent_on_battlefield(0, "Dreadlight Monstrosity");
    let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    assert!(s
        .game()
        .characteristics(monstrosity)
        .static_abilities
        .iter()
        .any(|ability| matches!(ability, StaticAbility::Ward(_))));
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, monstrosity), "empty exile");

    let card = inspect::library(&s, 1)[0];
    move_card(&mut s, card, ZoneType::Exile);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, monstrosity), "the opponent's card");

    let card = inspect::library(&s, 0)[0];
    move_card(&mut s, card, ZoneType::Exile);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_activate(&s, monstrosity), "a card you own");
    activate(&mut s, monstrosity, 0);
    spend_colorless(&mut s);
    settle(&mut s);

    clear_summoning_sickness(&mut s, monstrosity);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    play::attack_with_group(&mut s, &[monstrosity]);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    assert!(!s.action_space().actions.iter().any(|action| matches!(
        action,
        Action::DeclareBlocker { blocker: b, attacker: Some(a), .. }
            if *b == blocker && *a == monstrosity
    )));
}

/// Scattered Thoughts puts two of the top four into the hand and the other
/// two into the graveyard; a shorter library gives what it has.
#[test]
fn scattered_thoughts_keeps_two_of_four() {
    let mut s = five_color_setup(&["Scattered Thoughts", "Gray Ogre", "Hill Giant"]);
    let top = pin_top(&mut s, &["Gray Ogre", "Island", "Hill Giant", "Forest"]);
    cast_paid(&mut s, "Scattered Thoughts");
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(offered_cards(&s).len(), 4);
    select_card(&mut s, top[0]);
    select_card(&mut s, top[2]);
    settle(&mut s);
    let zones: Vec<_> = top.iter().map(|card| zone_of(&s, now(&s, *card))).collect();
    use ZoneType::{Graveyard, Hand};
    assert_eq!(
        zones,
        [Some(Hand), Some(Graveyard), Some(Hand), Some(Graveyard)]
    );

    let mut short = five_color_setup(&["Scattered Thoughts"]);
    let thoughts = game::move_to_hand(&mut short, "Scattered Thoughts");
    let library = inspect::library(&short, 0);
    for card in &library[1..] {
        move_card(&mut short, *card, ZoneType::Exile);
    }
    cast_card(&mut short, thoughts);
    spend_colorless(&mut short);
    settle(&mut short);
    assert_eq!(zone_of(&short, now(&short, library[0])), Some(Hand));
}

/// Serpentine Ambush sets color, creature type and base P/T in their layers;
/// a pump still applies on top of the new base (CR 613.4b, 613.4c).
#[test]
fn serpentine_ambush_makes_a_blue_five_five_serpent() {
    let mut s = five_color_setup(&["Serpentine Ambush", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    until_end_of_turn(&mut s, ogre, Modification::pump(1, 1));
    cast_paid(&mut s, "Serpentine Ambush");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let view = s.game().characteristics(ogre);
    assert_eq!(view.pt(), (6, 6));
    assert_eq!(view.subtypes, vec!["Serpent".to_string()]);
    assert_eq!(
        view.colors.iter().copied().collect::<Vec<_>>(),
        vec![Color::Blue]
    );
    assert!(view.types.is_creature());
}

#[test]
fn serpentine_ambush_replaces_creature_types_and_color_but_preserves_equipment_and_abilities() {
    for name in ["Runeclaw Bear", "Twin Blades"] {
        let mut s = response_priority_setup(&["Serpentine Ambush", name]);
        let target = s.force_permanent_on_battlefield(0, name);
        let equipment = name == "Twin Blades";
        if equipment {
            for modification in [
                Modification::AddTypes(vec![CardType::Creature]),
                Modification::AddSubtypes(vec!["Lizard".into()]),
                Modification::SetBasePt {
                    power: Some(1),
                    toughness: Some(1),
                },
                Modification::AddKeywords(Keywords::of(&[Keyword::DoubleStrike])),
            ] {
                until_end_of_turn(&mut s, target, modification);
            }
        }
        cast(&mut s, "Serpentine Ambush");
        settle(&mut s);
        let view = s.game().characteristics(target);
        assert_eq!(view.pt(), (5, 5), "{name}");
        assert_eq!(
            view.colors.iter().copied().collect::<Vec<_>>(),
            [Color::Blue]
        );
        assert_eq!(view.types.is_artifact(), equipment);
        assert!(view.types.is_creature());
        assert_eq!(view.keywords.has(Keyword::DoubleStrike), equipment);
        let mut subtypes = view.subtypes.clone();
        subtypes.sort_unstable();
        assert_eq!(
            subtypes,
            if equipment {
                vec!["Equipment", "Serpent"]
            } else {
                vec!["Serpent"]
            }
        );
    }
}

/// Thirst for Discovery draws three, then discards a basic land or two cards.
#[test]
fn thirst_for_discovery_discards_a_basic_land_or_two_cards() {
    for (top, discard_land, kept) in [
        (["Island", "Gray Ogre", "Hill Giant"], true, 2),
        (["Island", "Gray Ogre", "Hill Giant"], false, 1),
        (["Gray Ogre", "Hill Giant", "Gray Ogre"], false, 1),
    ] {
        let mut s = five_color_setup(&["Thirst for Discovery", "Gray Ogre", "Hill Giant"]);
        let drawn = pin_top(&mut s, &top);
        cast_paid(&mut s, "Thirst for Discovery");
        resolve_top(&mut s);
        if top[0] == "Island" {
            if discard_land {
                choose(&mut s, |action| !matches!(action, Action::Decline { .. }));
            } else {
                choose(&mut s, |action| matches!(action, Action::Decline { .. }));
            }
        }
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), kept, "{top:?} {discard_land}");
        if discard_land {
            assert_eq!(zone_of(&s, now(&s, drawn[0])), Some(ZoneType::Graveyard));
        }
    }
}

/// Bleed Dry exiles the creature whether -13/-13 kills it or it dies later.
#[test]
fn bleed_dry_exiles_the_creature_if_it_dies_that_turn() {
    for survives in [false, true] {
        let mut s = five_color_setup(&["Bleed Dry", "Gray Ogre", "Lightning Bolt"]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let card = card_of(&s, ogre);
        let modification = if survives {
            Modification::ModifyPt {
                power: 12,
                toughness: 12,
            }
        } else {
            Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible]))
        };
        until_end_of_turn(&mut s, ogre, modification);
        cast_paid(&mut s, "Bleed Dry");
        assert!(s.choose_target(Target::Permanent(ogre)));
        settle(&mut s);
        if survives {
            assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
            s.set_player_mana_pool(0, "R");
            bolt(&mut s, ogre);
        }
        assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Exile));
    }
}

/// Persistent Specimen returns from the graveyard tapped.
#[test]
fn persistent_specimen_returns_tapped() {
    let mut s = five_color_setup(&["Persistent Specimen"]);
    let specimen = plant_in_graveyard(&mut s, 0, "Persistent Specimen");
    activate_card(&mut s, specimen, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    let permanent = permanent_of(&s, now(&s, specimen)).expect("on the battlefield");
    assert!(observed(&s, permanent).tapped);
}

/// Honored Heirloom exiles a card from any graveyard; Lantern of the Lost
/// exiles one as it enters and later empties every graveyard and draws.
#[test]
fn graveyard_hate_artifacts_exile_cards() {
    let mut s = five_color_setup(&["Honored Heirloom", "Lantern of the Lost", "Gray Ogre"]);
    let theirs = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    let heirloom = s.force_permanent_on_battlefield(0, "Honored Heirloom");
    activate(&mut s, heirloom, 1);
    assert!(s.choose_target(Target::GraveyardCard(theirs)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, theirs)), Some(ZoneType::Exile));

    let first = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    let mine = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let others = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    let lantern = play::enter_until_target(&mut s, "Lantern of the Lost");
    assert!(s.choose_target(Target::GraveyardCard(first)));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, first)), Some(ZoneType::Exile));

    let cards = hand(&s, 0).len();
    let lantern = permanent_of(&s, now(&s, lantern)).unwrap();
    activate(&mut s, lantern, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    for card in [mine, others] {
        assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Exile));
    }
    assert!(s.game().state.permanents[lantern].is_none());
    assert_eq!(hand(&s, 0).len(), cards + 1);
}

/// Ancestral Anger counts the copies already in the graveyard, not itself,
/// then draws a card.
#[test]
fn ancestral_anger_grows_with_copies_in_the_graveyard() {
    for copies in [0, 2] {
        let mut s = five_color_setup(&["Ancestral Anger", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        for _ in 0..copies {
            plant_in_graveyard(&mut s, 0, "Ancestral Anger");
        }
        cast_paid(&mut s, "Ancestral Anger");
        assert!(s.choose_target(Target::Permanent(ogre)));
        settle(&mut s);
        assert_eq!(s.game().characteristics(ogre).pt(), (3 + copies, 2));
        assert!(keywords(&s, ogre).has(Keyword::Trample));
        assert_eq!(hand(&s, 0).len(), 1);
    }
}

/// Daybreak Combatants has haste and gives a creature +2/+0 as it enters.
#[test]
fn daybreak_combatants_pumps_a_creature_as_it_enters() {
    let mut s = five_color_setup(&["Daybreak Combatants", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = cast_paid(&mut s, "Daybreak Combatants");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 2));
    let combatants = permanent_of(&s, now(&s, card)).unwrap();
    assert!(keywords(&s, combatants).has(Keyword::Haste));
}

/// End the Festivities deals 1 damage to the opponent and each of their
/// creatures, and none to its controller's.
#[test]
fn end_the_festivities_hits_only_the_opponent_side() {
    let mut s = five_color_setup(&["End the Festivities", "Persistent Specimen"]);
    let mine = s.force_permanent_on_battlefield(0, "Persistent Specimen");
    let theirs = s.force_permanent_on_battlefield(1, "Persistent Specimen");
    cast_paid(&mut s, "End the Festivities");
    settle(&mut s);
    s.assert_life(0, 20);
    s.assert_life(1, 19);
    assert!(s.game().state.permanents[mine].is_some());
    assert!(s.game().state.permanents[theirs].is_none());
}

/// A creature Flame-Blessed Bolt damaged is exiled when it dies later that
/// turn, so its dies trigger never happens.
#[test]
fn flame_blessed_bolt_exiles_even_a_later_death() {
    let mut s = five_color_setup(&[
        "Flame-Blessed Bolt",
        "Spore Crawler",
        "Pyre Spawn",
        "Lightning Bolt",
    ]);
    let crawler = s.force_permanent_on_battlefield(1, "Spore Crawler");
    let crawler_card = card_of(&s, crawler);
    cast_paid(&mut s, "Flame-Blessed Bolt");
    assert!(s.choose_target(Target::Permanent(crawler)));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, crawler_card)), Some(ZoneType::Exile));
    assert!(hand(&s, 1).is_empty(), "no dies draw");

    let spawn = s.force_permanent_on_battlefield(1, "Pyre Spawn");
    let spawn_card = card_of(&s, spawn);
    cast_paid(&mut s, "Flame-Blessed Bolt");
    assert!(s.choose_target(Target::Permanent(spawn)));
    settle(&mut s);
    assert!(s.game().state.permanents[spawn].is_some());
    bolt(&mut s, spawn);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, spawn_card)), Some(ZoneType::Exile));
    s.assert_life(0, 20);
}

/// Frenzied Devils and Kessig Flamebreather trigger on noncreature spells
/// only; Massive Might is one.
#[test]
fn noncreature_spells_pump_devils_and_ping_with_flamebreather() {
    let mut s = five_color_setup(&[
        "Frenzied Devils",
        "Kessig Flamebreather",
        "Massive Might",
        "Gray Ogre",
    ]);
    let devils = s.force_permanent_on_battlefield(0, "Frenzied Devils");
    s.force_permanent_on_battlefield(0, "Kessig Flamebreather");
    assert!(keywords(&s, devils).has(Keyword::Haste));
    cast_paid(&mut s, "Gray Ogre");
    settle(&mut s);
    s.assert_life(1, 20);
    assert_eq!(s.game().characteristics(devils).pt(), (3, 3));

    cast_paid(&mut s, "Massive Might");
    assert!(s.choose_target(Target::Permanent(devils)));
    settle(&mut s);
    s.assert_life(1, 19);
    assert_eq!(s.game().characteristics(devils).pt(), (7, 7));
    assert!(keywords(&s, devils).has(Keyword::Trample));
}

/// Pyre Spawn deals 3 damage to any target when it dies.
#[test]
fn pyre_spawn_deals_three_when_it_dies() {
    let mut s = five_color_setup(&["Pyre Spawn", "Hero's Downfall"]);
    let spawn = s.force_permanent_on_battlefield(0, "Pyre Spawn");
    cast_paid(&mut s, "Hero's Downfall");
    assert!(s.choose_target(Target::Permanent(spawn)));
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    s.assert_life(1, 17);
}

/// Bramble Wurm gains 5 life as it enters and again when exiled from the
/// graveyard.
#[test]
fn bramble_wurm_gains_life_twice() {
    let mut s = five_color_setup(&["Bramble Wurm"]);
    let wurm = play::enter_and_settle(&mut s, "Bramble Wurm");
    let wurm = permanent_of(&s, wurm).unwrap();
    assert!(keywords(&s, wurm).has(Keyword::Reach));
    assert!(keywords(&s, wurm).has(Keyword::Trample));
    s.assert_life(0, 25);
    let dead = plant_in_graveyard(&mut s, 0, "Bramble Wurm");
    activate_card(&mut s, dead, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    s.assert_life(0, 30);
    assert_eq!(zone_of(&s, now(&s, dead)), Some(ZoneType::Exile));
}

/// Crawling Infestation makes one Insect for creature cards put into its
/// controller's graveyard during their turn, however many and however
/// often; not during the opponent's turn.
#[test]
fn crawling_infestation_triggers_once_each_of_your_turns() {
    let mut s = five_color_setup(&["Crawling Infestation", "Gray Ogre", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Crawling Infestation");
    let top = pin_top(&mut s, &["Gray Ogre", "Hill Giant", "Gray Ogre"]);
    for card in &top[..2] {
        move_card(&mut s, *card, ZoneType::Graveyard);
    }
    settle_triggers(&mut s);
    assert_eq!(tokens_named(&s, 0, "Insect Token"), 1);
    move_card(&mut s, top[2], ZoneType::Graveyard);
    settle_triggers(&mut s);
    assert_eq!(tokens_named(&s, 0, "Insect Token"), 1, "once each turn");

    s.advance_to_active_step(1, StepKind::Main);
    let card = pin_top(&mut s, &["Hill Giant"])[0];
    move_card(&mut s, card, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        s.game().state.pending_triggers.is_empty(),
        "opponent's turn"
    );
}

#[test]
fn crawling_infestation_does_not_see_creatures_destroyed_with_it() {
    for destroyed_with_creatures in [false, true] {
        let mut s = five_color_setup(&[
            "Crawling Infestation",
            "Gray Ogre",
            "Hill Giant",
            "Fumigate",
        ]);
        let infestation = s.force_permanent_on_battlefield(0, "Crawling Infestation");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        let [source, ogre, giant] = [infestation, ogre, giant].map(|id| card_of(&s, id));
        if destroyed_with_creatures {
            for modification in [
                Modification::BecomeCreature,
                Modification::SetBasePt {
                    power: Some(2),
                    toughness: Some(2),
                },
            ] {
                until_end_of_turn(&mut s, infestation, modification);
            }
        }
        cast_paid(&mut s, "Fumigate");
        resolve_top(&mut s);
        for card in [ogre, giant] {
            assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
        }
        assert_eq!(
            zone_of(&s, source),
            Some(if destroyed_with_creatures {
                ZoneType::Graveyard
            } else {
                ZoneType::Battlefield
            })
        );
        assert_eq!(stack_len(&s), usize::from(!destroyed_with_creatures));
        settle(&mut s);
        assert_eq!(
            tokens_named(&s, 0, "Insect Token"),
            usize::from(!destroyed_with_creatures)
        );
    }
}

/// At its controller's upkeep Crawling Infestation may mill two; milling
/// creature cards makes an Insect.
#[test]
fn crawling_infestation_may_mill_two_at_upkeep() {
    use managym::experience::PlayerId as Seat;

    for (mill, redirected) in [(true, false), (false, false), (true, true)] {
        let mut s = five_color_setup(&[
            "Crawling Infestation",
            "Gray Ogre",
            "Hill Giant",
            "Dryad Militant",
            "Lightning Bolt",
        ]);
        s.force_permanent_on_battlefield(0, "Crawling Infestation");
        if redirected {
            s.force_permanent_on_battlefield(0, "Dryad Militant");
        }
        s.advance_to_active_step(1, StepKind::Main);
        let cards = if redirected {
            ["Lightning Bolt", "Lightning Bolt"]
        } else {
            ["Gray Ogre", "Hill Giant"]
        };
        let top = pin_top(&mut s, &cards);
        s.advance_to_active_step(0, StepKind::Upkeep);
        s.game_mut().enable_presentation();
        pass_until(&mut s, ActionSpaceKind::Modal);
        choose_mode(&mut s, if mill { 0 } else { 1 });
        settle(&mut s);

        let expected_zone = if redirected {
            ZoneType::Exile
        } else if mill {
            ZoneType::Graveyard
        } else {
            ZoneType::Library
        };
        let successful = mill && !redirected;
        assert_eq!(zone_of(&s, now(&s, top[1])), Some(expected_zone));
        assert_eq!(tokens_named(&s, 0, "Insect Token"), usize::from(successful));

        for viewer in [PlayerId(0), PlayerId(1)] {
            let facts = s.game().presentation_facts(viewer);
            let milled: Vec<_> = facts
                .iter()
                .flat_map(|fact| fact.lines.iter().map(move |line| (fact, line)))
                .filter_map(|(fact, line)| match &line.kind {
                    PresentationKind::Milled {
                        player: Seat(0),
                        objects,
                    } => {
                        let [object] = objects.as_slice() else {
                            panic!("expected a fact for one card");
                        };
                        let key = format!("{}:{}", object.entity, object.incarnation);
                        assert!(line.labels.object_keys.contains_key(&key));
                        assert!(facts.iter().any(|parent| {
                            Some(parent.id) == fact.cause
                                && parent.lines.iter().any(|line| {
                                    matches!(line.kind, PresentationKind::AbilityResolved { .. })
                                })
                        }));
                        Some((fact.id, line.labels.objects[&key].as_str()))
                    }
                    PresentationKind::Milled { .. } => {
                        panic!("mill attributed to the wrong player")
                    }
                    _ => None,
                })
                .collect();
            if successful {
                assert_eq!(
                    milled.iter().map(|(_, name)| *name).collect::<Vec<_>>(),
                    cards
                );
                assert!(facts.iter().any(|fact| {
                    milled.iter().any(|(id, _)| fact.cause == Some(*id))
                        && fact
                            .lines
                            .iter()
                            .any(|line| matches!(line.kind, PresentationKind::Triggered { .. }))
                }));
            } else {
                assert!(milled.is_empty());
            }
            let exiled = facts
                .iter()
                .flat_map(|fact| &fact.lines)
                .filter(|line| matches!(line.kind, PresentationKind::Exiled { .. }))
                .count();
            assert_eq!(exiled, if redirected { 2 } else { 0 });
        }
    }
}

#[test]
fn crawling_infestation_tells_a_shuffled_replacement_and_the_card_actually_milled() {
    let mut s = five_color_setup(&["Crawling Infestation", "Progenitus", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Crawling Infestation");
    s.advance_to_active_step(1, StepKind::Main);
    let top = pin_top(&mut s, &["Progenitus", "Gray Ogre"]);
    s.advance_to_active_step(0, StepKind::Upkeep);
    s.game_mut().enable_presentation();
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, top[0])), Some(ZoneType::Library));
    assert_eq!(zone_of(&s, now(&s, top[1])), Some(ZoneType::Graveyard));

    let facts = s.game().presentation_facts(PlayerId(1));
    let lines = || facts.iter().flat_map(|fact| &fact.lines);
    let milled: Vec<_> = lines()
        .filter_map(|line| match line.kind {
            PresentationKind::Milled { .. } => Some(&line.labels.objects),
            _ => None,
        })
        .flat_map(|objects| objects.values().map(String::as_str))
        .collect();
    assert_eq!(milled, ["Gray Ogre"]);
    assert!(lines().any(|line| matches!(
        &line.kind,
        PresentationKind::Revealed { cards, .. } if cards == &["Progenitus"]
    )));
}

/// Dawnhart Disciple grows when another Human enters under its
/// controller's control, not for a non-Human.
#[test]
fn dawnhart_disciple_counts_other_humans() {
    let mut s = five_color_setup(&["Dawnhart Disciple", "Kessig Flamebreather", "Gray Ogre"]);
    let disciple = s.force_permanent_on_battlefield(0, "Dawnhart Disciple");
    play::enter_and_settle(&mut s, "Gray Ogre");
    assert_eq!(s.game().characteristics(disciple).pt(), (2, 2));
    play::enter_and_settle(&mut s, "Kessig Flamebreather");
    assert_eq!(s.game().characteristics(disciple).pt(), (3, 3));
}

/// Reclusive Taxidermist gets +3/+2 with four creature cards in its
/// controller's graveyard.
#[test]
fn reclusive_taxidermist_grows_at_four_creature_cards() {
    let mut s = five_color_setup(&["Reclusive Taxidermist", "Gray Ogre", "Massive Might"]);
    let taxidermist = s.force_permanent_on_battlefield(0, "Reclusive Taxidermist");
    plant_in_graveyard(&mut s, 0, "Massive Might");
    for _ in 0..3 {
        plant_in_graveyard(&mut s, 0, "Gray Ogre");
    }
    plant_in_graveyard(&mut s, 1, "Gray Ogre");
    assert_eq!(s.game().characteristics(taxidermist).pt(), (1, 2));
    plant_in_graveyard(&mut s, 0, "Reclusive Taxidermist");
    assert_eq!(s.game().characteristics(taxidermist).pt(), (4, 4));
}

/// Retrieve returns up to one creature card and up to one noncreature
/// permanent card, then exiles itself.
#[test]
fn retrieve_returns_a_creature_and_a_noncreature_permanent() {
    let mut s = five_color_setup(&["Retrieve", "Gray Ogre", "Spiked Ripsaw", "Massive Might"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let ripsaw = plant_in_graveyard(&mut s, 0, "Spiked Ripsaw");
    let might = plant_in_graveyard(&mut s, 0, "Massive Might");
    let retrieve = cast_paid(&mut s, "Retrieve");
    let offered = offered_targets(&s);
    assert!(offered.contains(&Target::GraveyardCard(ogre)));
    assert!(!offered.contains(&Target::GraveyardCard(ripsaw)));
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    let offered = offered_targets(&s);
    assert!(offered.contains(&Target::GraveyardCard(ripsaw)));
    assert!(!offered.contains(&Target::GraveyardCard(might)));
    assert!(s.choose_target(Target::GraveyardCard(ripsaw)));
    spend_colorless(&mut s);
    settle(&mut s);
    for card in [ogre, ripsaw] {
        assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Hand));
    }
    assert_eq!(zone_of(&s, now(&s, might)), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, now(&s, retrieve)), Some(ZoneType::Exile));
}

/// Spiked Ripsaw gives +3/+3; sacrificing a Forest as the creature attacks
/// gives it trample, declining gives none.
#[test]
fn spiked_ripsaw_trades_a_forest_for_trample() {
    for sacrifice in [true, false] {
        let mut s = five_color_setup(&["Spiked Ripsaw", "Gray Ogre"]);
        let ripsaw = s.force_permanent_on_battlefield(0, "Spiked Ripsaw");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let forest = s.force_permanent_on_battlefield(0, "Forest");
        clear_summoning_sickness(&mut s, ogre);
        activate(&mut s, ripsaw, 0);
        assert!(s.choose_target(Target::Permanent(ogre)));
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(s.game().characteristics(ogre).pt(), (5, 5));
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        play::attack_with_group(&mut s, &[ogre]);
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        if sacrifice {
            let card = card_of(&s, forest);
            select_card(&mut s, card);
        }
        settle(&mut s);
        assert_eq!(s.game().state.permanents[forest].is_none(), sacrifice);
        assert_eq!(keywords(&s, ogre).has(Keyword::Trample), sacrifice);
    }
}

/// Spore Crawler draws a card when it dies.
#[test]
fn spore_crawler_draws_when_it_dies() {
    let mut s = five_color_setup(&["Spore Crawler", "Lightning Bolt"]);
    let crawler = s.force_permanent_on_battlefield(0, "Spore Crawler");
    bolt(&mut s, crawler);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 1);
}

/// Toxic Scorpion gives deathtouch to another creature its controller
/// controls, never itself.
#[test]
fn toxic_scorpion_shares_deathtouch_with_another_creature() {
    let mut s = five_color_setup(&["Toxic Scorpion", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let scorpion = play::enter_until_target(&mut s, "Toxic Scorpion");
    let offered = offered_targets(&s);
    let scorpion = permanent_of(&s, now(&s, scorpion)).unwrap();
    assert!(!offered.contains(&Target::Permanent(scorpion)));
    assert!(!offered.contains(&Target::Permanent(theirs)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(keywords(&s, ogre).has(Keyword::Deathtouch));
    assert!(keywords(&s, scorpion).has(Keyword::Deathtouch));
}

/// Witch's Web pumps, grants reach and untaps its target.
#[test]
fn witchs_web_untaps_a_bigger_creature_with_reach() {
    let mut s = five_color_setup(&["Witch's Web", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_paid(&mut s, "Witch's Web");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (5, 5));
    assert!(keywords(&s, ogre).has(Keyword::Reach));
    assert!(!observed(&s, ogre).tapped);
}

/// Vilespawn Spider's sacrifice makes an Insect for each creature card in
/// the graveyard, counting itself.
#[test]
fn vilespawn_spider_counts_itself_among_the_creature_cards() {
    let mut s = five_color_setup(&["Vilespawn Spider", "Gray Ogre"]);
    let spider = s.force_permanent_on_battlefield(0, "Vilespawn Spider");
    clear_summoning_sickness(&mut s, spider);
    for _ in 0..2 {
        plant_in_graveyard(&mut s, 0, "Gray Ogre");
    }
    activate(&mut s, spider, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(tokens_named(&s, 0, "Insect Token"), 3);
}

/// Put pending triggers on the stack and resolve them.
fn settle_triggers(s: &mut Scenario) {
    s.game_mut().scenario_refresh_priority().unwrap();
    if !s.game().state.pending_triggers.is_empty() {
        s.pass_priority();
    }
    settle(s);
}

/// A slow land enters tapped unless its controller already controls two
/// other lands, nonbasic ones included, and taps for either of its colors.
#[test]
fn vow_slow_lands_enter_untapped_with_two_other_lands_and_pay_either_color() {
    use crate::support::{
        inspect::tapped,
        play::{play_land, tapped_dual_land_pays_either_color},
    };

    for (land, colors) in [
        ("Deathcap Glade", "BG"),
        ("Dreamroot Cascade", "GU"),
        ("Shattered Sanctum", "WB"),
        ("Stormcarved Coast", "UR"),
        ("Sundown Pass", "RW"),
    ] {
        tapped_dual_land_pays_either_color(land, colors, |_, _| {});
        for others in [&[][..], &["Forest"][..], &["Forest", "Evolving Wilds"][..]] {
            let mut s = five_color_unfunded_setup(&[land, "Evolving Wilds"]);
            for other in others {
                s.force_permanent_on_battlefield(0, other);
            }
            force_lands(&mut s, 1, "Island", 2);
            let entered = play_land(&mut s, land);
            assert_eq!(
                tapped(&s, entered),
                others.len() < 2,
                "{land} with {others:?}"
            );
        }
    }
}

// Release notes: vow/dual-land-cycle #1 (CR 614.12)
#[test]
fn slow_lands_do_not_count_their_simultaneous_entrants() {
    crate::support::cards::slow_lands_ignore_simultaneous_entrants([
        "Deathcap Glade",
        "Stormcarved Coast",
    ]);
}

// Cross-card interactions of the commons cohort.

/// Mulch's milled creature cards make one Insect from Crawling Infestation
/// and bring Reclusive Taxidermist to four creature cards.
#[test]
fn mulch_feeds_crawling_infestation_once_and_grows_reclusive_taxidermist() {
    let mut s = five_color_setup(&[
        "Mulch",
        "Crawling Infestation",
        "Reclusive Taxidermist",
        "Gray Ogre",
        "Hill Giant",
    ]);
    s.force_permanent_on_battlefield(0, "Crawling Infestation");
    let taxidermist = s.force_permanent_on_battlefield(0, "Reclusive Taxidermist");
    plant_in_graveyard(&mut s, 0, "Hill Giant");
    pin_top(&mut s, &["Gray Ogre", "Hill Giant", "Gray Ogre", "Forest"]);
    cast_paid(&mut s, "Mulch");
    settle(&mut s);

    assert_eq!(
        tokens_named(&s, 0, "Insect Token"),
        1,
        "one batch, one Insect"
    );
    assert_eq!(s.game().characteristics(taxidermist).pt(), (4, 4));
}

/// Each Ancestral Anger is a noncreature spell for Frenzied Devils and
/// Kessig Flamebreather, and the second counts the first in the graveyard.
#[test]
fn ancestral_anger_feeds_devils_flamebreather_and_the_next_anger() {
    let mut s = five_color_setup(&["Frenzied Devils", "Kessig Flamebreather", "Ancestral Anger"]);
    let devils = s.force_permanent_on_battlefield(0, "Frenzied Devils");
    s.force_permanent_on_battlefield(0, "Kessig Flamebreather");
    for (life, pt) in [(19, (6, 5)), (18, (10, 7))] {
        cast_paid(&mut s, "Ancestral Anger");
        assert!(s.choose_target(Target::Permanent(devils)));
        settle(&mut s);
        s.assert_life(1, life);
        assert_eq!(s.game().characteristics(devils).pt(), pt);
    }
    assert!(keywords(&s, devils).has(Keyword::Trample));
}

/// Serpentine Ambush sets base power and toughness (layer 7b), so Bramble
/// Armor's +2/+1 (layer 7c) applies on top in either casting order.
#[test]
fn serpentine_ambush_and_bramble_armor_make_a_seven_six_serpent() {
    for spells in [
        ["Serpentine Ambush", "Bramble Armor"],
        ["Bramble Armor", "Serpentine Ambush"],
    ] {
        let mut s = five_color_setup(&["Serpentine Ambush", "Bramble Armor", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        for spell in spells {
            cast_paid(&mut s, spell);
            pass_until(&mut s, ActionSpaceKind::ChooseTarget);
            assert!(s.choose_target(Target::Permanent(ogre)));
            settle(&mut s);
        }
        let view = s.game().characteristics(ogre);
        assert_eq!(view.pt(), (7, 6), "{spells:?}");
        assert_eq!(view.subtypes, vec!["Serpent".to_string()]);
    }
}

/// Cartographer's Survey puts two slow lands onto the battlefield tapped;
/// they then count as the two other lands a slow land played from hand
/// needs to enter untapped.
#[test]
fn cartographers_survey_lands_let_the_next_slow_land_enter_untapped() {
    use crate::support::{inspect::tapped, play::play_and_settle};
    use managym::state::player::ManaPayment;

    for chosen in [2, 1] {
        let mut s = five_color_unfunded_setup(&[
            "Cartographer's Survey",
            "Deathcap Glade",
            "Stormcarved Coast",
            "Sundown Pass",
            "Gray Ogre",
            "Hill Giant",
            "Lightning Bolt",
        ]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.set_player_mana_pool(0, "3G");
        let top = pin_top(
            &mut s,
            &[
                "Deathcap Glade",
                "Stormcarved Coast",
                "Gray Ogre",
                "Hill Giant",
                "Lightning Bolt",
                "Gray Ogre",
                "Hill Giant",
            ],
        );
        let survey = game::move_to_hand(&mut s, "Cartographer's Survey");
        cast_card(&mut s, survey);
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        for card in &top[..chosen] {
            select_card(&mut s, *card);
        }
        if s.action_space().kind == ActionSpaceKind::LookAndSelect {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        for card in &top[..chosen] {
            let land = permanent_of(&s, *card).unwrap();
            assert!(inspect::tapped(&s, land), "surveyed lands enter tapped");
        }
        play_and_settle(&mut s, "Sundown Pass");
        let pass = s.battlefield_permanents_named(0, "Sundown Pass")[0];
        assert_eq!(tapped(&s, pass), chosen < 2, "{chosen} surveyed lands");
    }
}

// Release notes: vow/disturb #4 (CR 118.9d)
#[test]
fn disturb_cost_is_modified_before_payment() {
    use managym::state::{
        cost_modification::{CostModification, CostSubject},
        mana::ManaCost,
    };
    let mut s = five_color_unfunded_setup(&["Drogskol Infantry", "Gray Ogre"]);
    let host = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = move_from_library(&mut s, 0, "Drogskol Infantry", ZoneType::Graveyard);
    s.set_player_mana_pool(0, "CCCW");
    assert!(castable(&mut s, card));

    let mut taxed = s.clone();
    taxed.game_mut().skip_trivial = true;
    let source = taxed.force_permanent_on_battlefield(1, "Forest");
    let source = card_of(&taxed, source);
    taxed.game_mut().state[source].statics.push(
        CostModification::increase(
            CostSubject::spells(CardPredicate::default()),
            ManaCost::parse("{1}"),
        )
        .who(Actor::Opponent)
        .into(),
    );
    assert!(!castable(&mut taxed, card));

    s.set_player_mana_pool(0, "CCW");
    assert!(!castable(&mut s, card));
    s.force_permanent_on_battlefield(1, "Island");
    s.game_mut().skip_trivial = true;
    s.allow_priority_floats();
    let source = card_of(&s, host);
    s.game_mut().state[source]
        .statics
        .push(CostModification::reduce(CostSubject::spells(CardPredicate::default()), 1).into());
    assert!(castable(&mut s, card));
    cast_card(&mut s, card);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(host)));
    }
    let spell = top_spell(&s);
    assert_eq!(spell.spent.mana().len(), 3);
    assert_eq!(s.game().state[spell.object].mana_value_with_x(0), 2);
    settle(&mut s);
    assert_eq!(current_object(&s, card).name, "Drogskol Armaments");
}

#[test]
fn disturbed_sinners_judgment_triggers_for_noncreature_spells() {
    let mut s = game::response_priority_setup(&["Faithbound Judge", "Firebrand Archer"]);
    s.force_permanent_on_battlefield(0, "Firebrand Archer");
    let card = move_from_library(&mut s, 0, "Faithbound Judge", ZoneType::Graveyard);
    let before = s.life(1);
    cast_card(&mut s, card);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Player(PlayerId(1))));
    }
    spend_colorless(&mut s);
    settle(&mut s);
    let curse = permanent_of(&s, card).expect("the Curse resolves");
    assert_eq!(current_object(&s, card).name, "Sinner's Judgment");
    assert_eq!(permanent(&s, curse).attached_player(), Some(PlayerId(1)));
    s.assert_life(1, before - 1);
}

#[test]
fn ghastly_mimicry_resolves_attached_and_is_exiled_after_its_host_dies() {
    let mut s = game::response_priority_setup(&["Mirrorhall Mimic", "Gray Ogre", "Lightning Bolt"]);
    let host = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = move_from_library(&mut s, 0, "Mirrorhall Mimic", ZoneType::Graveyard);
    cast_card(&mut s, card);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(host)));
    }
    settle(&mut s);
    let aura = permanent_of(&s, card).expect("the Aura resolves");
    assert_eq!(current_object(&s, card).name, "Ghastly Mimicry");
    assert_eq!(
        permanent(&s, aura).attached_object(),
        Some(card_of(&s, host))
    );

    bolt(&mut s, host);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert_eq!(current_object(&s, card).name, "Mirrorhall Mimic");
}

#[test]
fn twinblade_invocation_requires_a_target_and_its_host_hits_twice() {
    let mut s = game::response_priority_setup(&["Twinblade Geist", "Gray Ogre"]);
    let card = move_from_library(&mut s, 0, "Twinblade Geist", ZoneType::Graveyard);
    assert!(!castable(&mut s, card));
    let host = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, host);
    assert!(castable(&mut s, card));
    cast_card(&mut s, card);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(host)));
    }
    spend_colorless(&mut s);
    settle(&mut s);
    let aura = permanent_of(&s, card).expect("the Aura resolves");
    assert_eq!(
        permanent(&s, aura).attached_object(),
        Some(card_of(&s, host))
    );
    assert!(s
        .game()
        .characteristics(host)
        .keywords
        .has(Keyword::DoubleStrike));
    let before = s.life(1);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, host);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, before - 4);
}

#[test]
fn disturb_cost_predicates_read_the_back_face_and_front_mana_value() {
    use managym::state::{
        card::CardType,
        cost_modification::{CostModification, CostSubject},
        mana::ManaCost,
    };

    let mut s = five_color_unfunded_setup(&["Faithbound Judge", "Gray Ogre"]);
    let card = move_from_library(&mut s, 0, "Faithbound Judge", ZoneType::Graveyard);
    let local = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let opponent = s.force_permanent_on_battlefield(1, "Forest");
    let local = card_of(&s, local);
    let opponent = card_of(&s, opponent);
    s.game_mut().skip_trivial = true;
    s.allow_priority_floats();
    s.game_mut().state[opponent].statics.push(
        CostModification::increase(
            CostSubject::spells(CardPredicate {
                none_of: vec![CardPredicate::creature()],
                min_mana_value: Some(4),
                ..Default::default()
            }),
            ManaCost::parse("{2}"),
        )
        .who(Actor::Opponent)
        .into(),
    );
    s.set_player_mana_pool(0, "CCCWW");
    assert!(!castable(&mut s, card));
    for predicate in [
        CardPredicate {
            subtype: Some("Aura".into()),
            ..Default::default()
        },
        CardPredicate {
            colors_any: vec![Color::White],
            ..Default::default()
        },
    ] {
        s.game_mut().state[local]
            .statics
            .push(CostModification::reduce(CostSubject::spells(predicate), 1).into());
    }
    assert!(castable(&mut s, card));
    cast_card(&mut s, card);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Player(PlayerId(1))));
    }
    spend_colorless(&mut s);
    let spell = top_spell(&s);
    let face = &s.game().state[spell.object];
    assert_eq!(face.types.types, [CardType::Enchantment].into());
    assert_eq!(face.mana_value_with_x(0), 3);
    assert_eq!(spell.spent.mana().len(), 5);
    settle(&mut s);
    assert_eq!(current_object(&s, card).name, "Sinner's Judgment");
}

// Release notes: vow/disturb #6 (CR 707.10g)
#[test]
fn copy_of_disturbed_aura_is_a_double_faced_token() {
    use managym::state::game_object::ObjectKind;
    let mut s = game::response_priority_setup(&["Drogskol Infantry", "Gray Ogre"]);
    let host = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let source = s.force_permanent_on_battlefield(0, "Mountain");
    let source = card_of(&s, source);
    inject_ability(
        &mut s,
        source,
        Ability::Triggered {
            condition: TriggerCondition::casts(Actor::You, CardPredicate::default()),
            intervening_if: None,
            program: vec![Effect::CopyTriggeringObject].into(),
        },
    );
    let card = move_from_library(&mut s, 0, "Drogskol Infantry", ZoneType::Graveyard);
    cast_card(&mut s, card);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(host)));
    }
    resolve_top(&mut s);
    let spells: Vec<_> = s
        .game()
        .state
        .stack_objects
        .iter()
        .filter_map(|stack| match stack {
            StackObject::Spell(spell) => Some(&s.game().state[spell.object]),
            _ => None,
        })
        .collect();
    assert_eq!(spells.len(), 2);
    assert!(spells
        .iter()
        .all(|face| face.name == "Drogskol Armaments" && face.is_transformed()));
    settle(&mut s);
    let auras = s.battlefield_permanents_named(0, "Drogskol Armaments");
    assert_eq!(auras.len(), 2);
    let token = auras
        .iter()
        .map(|&aura| permanent(&s, aura))
        .find(|aura| s.game().state[aura.object].kind() == ObjectKind::Token)
        .expect("the copy resolves as a token");
    assert_eq!(token.attached_object(), Some(card_of(&s, host)));
    let token = &s.game().state[token.object];
    let faces = token.form_faces().expect("the token keeps both faces");
    assert_eq!(faces.front.1.name, "Drogskol Infantry");
    assert_eq!(faces.back.1.name, "Drogskol Armaments");
    assert!(token.is_transformed());
    assert_eq!(token.mana_value_with_x(0), 2);
}

#[test]
fn falkenrath_celebrants_creates_two_blood_tokens_and_has_menace() {
    let mut s = five_color_setup(&["Falkenrath Celebrants"]);
    play::enter_and_settle(&mut s, "Falkenrath Celebrants");
    let celebrants = s.battlefield_permanents_named(0, "Falkenrath Celebrants")[0];
    assert_eq!(s.battlefield_permanents_named(0, "Blood Token").len(), 2);
    assert!(keywords(&s, celebrants).has(Keyword::Menace));
}

#[test]
fn bloody_betrayal_steals_untaps_and_hastes_the_creature_and_makes_blood() {
    let mut s = five_color_setup(&["Bloody Betrayal", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    s.set_player_mana_pool(0, "RRR");
    let spell = force_new_card_in_hand(&mut s, 0, "Bloody Betrayal");
    cast_card(&mut s, spell);
    if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(ogre)));
    }
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Blood Token").len(), 1);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre"), vec![ogre]);
    assert!(!inspect::tapped(&s, ogre));
    assert!(keywords(&s, ogre).has(Keyword::Haste));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre"), vec![ogre]);
}

#[test]
fn undying_malice_returns_the_owners_card_tapped_with_a_counter_once() {
    use crate::support::{
        game::{five_color_setup, move_card},
        inspect::{card_of, counters_of, permanent_of, tapped},
        play::{cast, settle, stack_departures},
    };
    use managym::state::{game_object::Target, permanent::CounterKind, zone::ZoneType};
    let mut s = five_color_setup(&["Undying Malice", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = card_of(&s, ogre);
    cast(&mut s, "Undying Malice");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    move_card(&mut s, card, ZoneType::Graveyard);
    stack_departures(&mut s);
    settle(&mut s);
    let returned = permanent_of(&s, card).unwrap();
    assert!(tapped(&s, returned));
    assert_eq!(counters_of(&s, returned, CounterKind::PlusOnePlusOne), 1);
    move_card(&mut s, card, ZoneType::Graveyard);
    stack_departures(&mut s);
    assert!(s.game().state.stack_objects.is_empty());
}

/// CR 701.17b: "you may mill two" isn't offered with fewer than two cards.
#[test]
fn crawling_infestation_offers_no_mill_from_a_short_library() {
    use managym::experience::PlayerId as Seat;

    for library in [0, 1, 2] {
        let mut s = five_color_setup(&["Crawling Infestation"]);
        s.force_permanent_on_battlefield(0, "Crawling Infestation");
        s.advance_to_active_step(1, StepKind::Main);
        game::shorten_library(&mut s, 0, library);
        s.advance_to_active_step(0, StepKind::Upkeep);
        s.game_mut().enable_presentation();
        resolve_top(&mut s);
        for viewer in [PlayerId(0), PlayerId(1)] {
            let facts = s.game().presentation_facts(viewer);
            assert!(!facts
                .iter()
                .flat_map(|fact| &fact.lines)
                .any(|line| { matches!(line.kind, PresentationKind::Milled { .. }) }));
            let skipped: Vec<_> = facts
                .iter()
                .filter(|fact| {
                    fact.lines
                        .iter()
                        .any(|line| matches!(line.kind, PresentationKind::MillSkipped { .. }))
                })
                .collect();
            assert_eq!(skipped.len(), usize::from(library < 2));
            if let [fact] = skipped.as_slice() {
                assert_eq!(fact.rule, None);
                assert!(matches!(
                    fact.lines[0].kind,
                    PresentationKind::MillSkipped {
                        player: Seat(0),
                        count: 2
                    }
                ));
                assert!(facts.iter().any(|parent| {
                    Some(parent.id) == fact.cause
                        && parent.lines.iter().any(|line| {
                            matches!(line.kind, PresentationKind::AbilityResolved { .. })
                        })
                }));
            }
        }
        if library < 2 {
            assert_ne!(s.action_space().kind, ActionSpaceKind::Modal);
            assert!(s.game().state.stack_objects.is_empty());
            assert_eq!(s.zone_size(0, ZoneType::Library), library);
            assert!(s.battlefield_permanents_named(0, "Insect").is_empty());
            continue;
        }
        choose_mode(&mut s, 0);
        assert_eq!(s.zone_size(0, ZoneType::Library), 0);
        assert_eq!(s.zone_size(0, ZoneType::Graveyard), 2);
    }
}
