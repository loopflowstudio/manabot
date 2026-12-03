//! Tests for cards filed in `src/vow.rs`, in card order.

use crate::support::{
    game::{
        clear_summoning_sickness, five_color_setup, move_card, move_from_library, pin_top,
        plant_in_graveyard, Scenario,
    },
    inspect::{
        can_activate, can_activate_card, library_top, now, offered_cards, permanent_of, zone_of,
    },
    play::{activate, activate_card, activate_named, choose, select_card, settle},
};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    flow::{combat::AttackTarget, turn::StepKind},
    state::{
        game_object::{ObjectId, PermanentId, PlayerId, Target},
        permanent::CounterKind,
        stack_object::StackObject,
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
    let [other] = sacrifice_offers(&s)[..] else {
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
        object(&s, token)
    });
    activate_card(&mut s, forebear, 0);
    assert_eq!(sacrifice_offers(&s), tokens);
    for first in tokens {
        let mut pending = s.clone();
        select_card(&mut pending, first);
        let remaining: Vec<_> = tokens.into_iter().filter(|&id| id != first).collect();
        assert_eq!(sacrifice_offers(&pending), remaining);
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
    crate::support::play::enter_and_settle(&mut s, "Falkenrath Forebear");
    crate::support::game::ready(&mut s, "Falkenrath Forebear");
    let forebear = crate::support::inspect::permanent_named(&s, "Falkenrath Forebear");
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
    crate::support::play::enter_and_settle(&mut s, "Restless Bloodseeker");
    let seeker = crate::support::inspect::permanent_named(&s, "Restless Bloodseeker");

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
    let reveler = crate::support::inspect::permanent_named(&s, "Bloodsoaked Reveler");
    let view = s.game().characteristics(reveler);
    assert_eq!((view.power, view.toughness), (3, 3));
    activate(&mut s, reveler, 0);
    settle(&mut s);
    s.assert_life(0, 25);
    s.assert_life(1, 18);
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
    let id = object(&s, permanent);
    assert!(Arc::ptr_eq(&front.text_box, &s.game().state[id].text_box));

    s.game_mut().transform_permanent(permanent);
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
    crate::support::play::enter_and_settle(&mut s, "Restless Bloodseeker");
    let seeker = crate::support::inspect::permanent_named(&s, "Restless Bloodseeker");
    blood(&mut s, 0);
    blood(&mut s, 0);
    s.advance_to_active_step(0, StepKind::Upkeep);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, seeker));
}

/// Player 0 attacks with `attackers` alone and resolves the attack
/// triggers, choosing `target` for target choices when given.
fn attack_and_settle(s: &mut Scenario, attackers: &[PermanentId], target: Option<Target>) {
    for attacker in attackers {
        crate::support::game::clear_summoning_sickness(s, *attacker);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    crate::support::play::attack_with_group(s, attackers);
    if let Some(target) = target {
        assert!(s.choose_target(target));
    }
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

#[test]
fn olivia_returns_a_creature_tapped_and_attacking_that_leaves_with_the_last_legendary_vampire() {
    let mut s = five_color_setup(&["Olivia, Crimson Bride", "Gray Ogre", "High-Society Hunter"]);
    let olivia = s.force_permanent_on_battlefield(0, "Olivia, Crimson Bride");
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    attack_and_settle(&mut s, &[olivia], None);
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
    let ogre_now = object(&s, returned);
    let view = s.game().characteristics(returned);
    let [grant] = view.triggered_abilities.as_slice() else {
        panic!("Olivia's grant")
    };
    assert!(grant.acquired.is_some() && grant.program);
    let rule = grant.ability.trigger_rule();
    let olivia = object(&s, olivia);
    move_card(&mut s, olivia, ZoneType::Graveyard);
    s.pass_priority();
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    let waiting = s
        .game()
        .state
        .trigger_placement
        .as_ref()
        .unwrap()
        .remaining
        .iter()
        .find(|t| t.source_ref() == Some(ogre_now))
        .unwrap()
        .clone();
    let lki = waiting.source_lki.as_ref().unwrap();
    assert_eq!(lki.object, ogre_now);
    assert_eq!(lki.granted_abilities.as_ref(), std::slice::from_ref(grant));
    assert_eq!(waiting.acquired, grant.acquired);
    assert_eq!(waiting.ability_index, grant.ability_index);
    assert_eq!(waiting.program, grant.program);
    assert_eq!(waiting.inline_effects.as_deref(), Some(rule.effects));
    assert_eq!(waiting.intervening_if.as_deref(), rule.intervening_if);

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
        assert_eq!(exile.inline_effects, waiting.inline_effects);
        assert_eq!(exile.intervening_if, waiting.intervening_if);
    }
    // Only the original appearance can be exiled (CR 400.7).
    move_card(&mut bounced, ogre_now, ZoneType::Hand);
    settle(&mut bounced);
    assert_eq!(zone_of(&bounced, ogre), Some(ZoneType::Hand));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Exile));
}

/// Olivia has returned a Gray Ogre and left; the Ogre's granted exile
/// trigger is on the stack.
fn olivia_exile_on_the_stack() -> (Scenario, ObjectId) {
    let mut s = five_color_setup(&["Olivia, Crimson Bride", "Gray Ogre"]);
    let olivia = s.force_permanent_on_battlefield(0, "Olivia, Crimson Bride");
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    attack_and_settle(&mut s, &[olivia], None);
    s.advance_to_step(StepKind::PostcombatMain);
    settle(&mut s);
    let olivia = object(&s, olivia);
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
fn olivia_keeps_the_returned_creature_while_another_legendary_vampire_stays() {
    let mut s = five_color_setup(&["Olivia, Crimson Bride", "Gray Ogre", "Runo Stromkirk"]);
    let olivia = s.force_permanent_on_battlefield(0, "Olivia, Crimson Bride");
    s.force_permanent_on_battlefield(0, "Runo Stromkirk");
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    attack_and_settle(&mut s, &[olivia], None);
    let olivia = object(&s, olivia);
    move_card(&mut s, olivia, ZoneType::Graveyard);
    s.pass_priority();
    settle(&mut s);
    assert!(
        permanent_of(&s, ogre).is_some(),
        "Runo is a legendary Vampire"
    );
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
    crate::support::game::set_counters(&mut s, walker, CounterKind::Loyalty, 4);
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
            condition: Some(Condition::GraveyardAtLeast {
                count: 1,
                predicate: CardPredicate {
                    named: Some("Gray Ogre".into()),
                    ..Default::default()
                },
            }),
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
    let walker_object = object(&s, walker);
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
    let spec = TargetSpec::GraveyardCardYouOwn {
        predicate: managym::state::predicate::CardPredicate::creature(),
    };
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let elves = object(&s, elves);
    crate::support::game::inject_ability(
        &mut s,
        elves,
        managym::state::ability::Ability::Triggered {
            condition: managym::state::ability::TriggerCondition::beginning_of(
                managym::state::ability::TurnStep::End,
                managym::state::ability::Actor::You,
            ),
            intervening_if: None,
            effects: vec![Effect::TargetClause {
                requirement: TargetRequirement::one(spec.clone()),
                effects: vec![Effect::Move {
                    unrevealed: false,
                    face_down: false,
                    library_end: None,
                    what: ObjectSelector::Target(spec),
                    to: ZoneType::Battlefield,
                    tapped: true,
                    transformed: false,
                    attacking: true,
                    under: None,
                    with_counter: None,
                    add_type: None,
                    linked: None,
                }],
            }],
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
    crate::support::play::enter_until_target(&mut s, "Runo Stromkirk");
    assert!(s.choose_target(Target::GraveyardCard(wurm)));
    settle(&mut s);
    assert_eq!(library_top(&s, 0), now(&s, wurm));

    let mut declined = five_color_setup(&["Runo Stromkirk", "Craw Wurm"]);
    let wurm = plant_in_graveyard(&mut declined, 0, "Craw Wurm");
    crate::support::play::enter_until_target(&mut declined, "Runo Stromkirk");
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
    let krothuss = crate::support::inspect::permanent_named(&s, "Krothuss, Lord of the Deep");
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
    let select = |from: ObjectSelector, effects: Vec<Effect>| Effect::SelectCards {
        from,
        predicate: CardPredicate::default(),
        max_mana_value: None,
        min: 0,
        max: EffectValue::Fixed(1),
        effects,
        if_declined: Vec::new(),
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
    let ogre = object(&s, ogre);
    crate::support::game::inject_ability(
        &mut s,
        ogre,
        Ability::Triggered {
            condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
            intervening_if: None,
            effects: vec![select(
                ObjectSelector::LibraryTop(Box::new(EffectValue::Fixed(2))),
                inner,
            )],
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
    let mut revealed = crate::support::play::fork_selecting(&s, wurm);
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
    s.game_mut().transform_permanent(runo);
    runo
}

#[test]
fn krothuss_copies_another_attacker_tapped_and_attacking() {
    let mut s = five_color_setup(&["Runo Stromkirk", "Gray Ogre"]);
    let krothuss = krothuss(&mut s);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    attack_and_settle(&mut s, &[krothuss, ogre], None);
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

/// Krothuss attacks beside an animated Sanguine Statuette, with an opposing
/// planeswalker when `walker`; returns the Statuette copy.
fn krothuss_copies_an_animated_statuette(walker: bool) -> (Scenario, PermanentId) {
    use managym::state::effect::Modification;
    let mut s = five_color_setup(&[
        "Runo Stromkirk",
        "Sanguine Statuette",
        "Ajani, Caller of the Pride",
    ]);
    let krothuss = krothuss(&mut s);
    let statuette = s.force_permanent_on_battlefield(0, "Sanguine Statuette");
    for modification in [
        Modification::BecomeCreature,
        Modification::SetBasePt {
            power: Some(3),
            toughness: Some(3),
        },
    ] {
        crate::support::game::until_end_of_turn(&mut s, statuette, modification);
    }
    if walker {
        let ajani = s.force_permanent_on_battlefield(1, "Ajani, Caller of the Pride");
        crate::support::game::set_counters(&mut s, ajani, CounterKind::Loyalty, 4);
    }
    clear_summoning_sickness(&mut s, krothuss);
    clear_summoning_sickness(&mut s, statuette);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    crate::support::play::attack_with_group(&mut s, &[krothuss, statuette]);
    for _ in 0..40 {
        if s.action_space().kind == ActionSpaceKind::Priority
            && s.game().state.stack_objects.is_empty()
        {
            break;
        }
        assert!(
            !crate::support::inspect::offered_targets(&s)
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
    (s, copy)
}

#[test]
fn krothuss_copy_of_an_animated_artifact_stays_out_of_combat() {
    for walker in [false, true] {
        let (s, copy) = krothuss_copies_an_animated_statuette(walker);
        let entered = s.game().state.permanents[copy].as_ref().unwrap();
        assert!(!s.game().characteristics(copy).types.is_creature());
        assert!(entered.tapped, "still created tapped");
        assert!(!entered.attacking);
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
        let deck = crate::support::game::deck(&[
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
        crate::support::game::until_end_of_turn(&mut s, crewed, Modification::BecomeCreature);
        let ajani = walker.then(|| {
            let ajani = s.force_permanent_on_battlefield(1, "Ajani, Caller of the Pride");
            crate::support::game::set_counters(&mut s, ajani, CounterKind::Loyalty, 4);
            ajani
        });
        clear_summoning_sickness(&mut s, krothuss);
        clear_summoning_sickness(&mut s, crewed);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        crate::support::play::attack_with_group(&mut s, &[krothuss, crewed]);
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
            Some(ajani) => AttackTarget::Permanent(object(&s, ajani)),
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
    attack_and_settle(&mut s, &[krothuss, inkmage], None);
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
    attack_and_settle(&mut s, &[krothuss], None);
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
        attack_and_settle(&mut attack, &attackers, None);
        assert_eq!(
            attack.game().characteristics(suitor).name,
            "Alluring Suitor",
            "{} attackers",
            attackers.len()
        );
    }

    // Suitor itself need not attack.
    let mut s = s;
    attack_and_settle(&mut s, &[ogre, giant], None);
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
fn deadly_dancer_pumps_itself_and_another_target_creature() {
    let (mut s, [suitor, ogre, giant]) = suitor_board();
    attack_and_settle(&mut s, &[ogre, giant], None);
    s.advance_to_step(StepKind::PostcombatMain);
    s.set_player_mana_pool(0, "");
    s.game_mut().state.players[0]
        .mana_pool
        .add(&managym::state::mana::Mana::parse("RR"), None);
    s.game_mut().scenario_refresh_priority().unwrap();

    activate(&mut s, suitor, 0);
    assert!(!crate::support::inspect::offered_targets(&s).contains(&Target::Permanent(suitor)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    let pending = s.clone();
    settle(&mut s);
    assert_eq!(s.game().characteristics(suitor).power, 4);
    assert_eq!(s.game().characteristics(ogre).power, 3);
    assert_eq!(s.game().characteristics(giant).power, 3);

    // With its only target gone, the ability does nothing (CR 608.2b).
    let mut s = pending;
    let card = crate::support::inspect::card_of(&s, ogre);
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
    let olivia_card = crate::support::inspect::card_of(&s, olivia);
    crate::support::game::clear_summoning_sickness(&mut s, slayer);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    crate::support::play::attack_with(&mut s, slayer);
    s.advance_to_step(StepKind::DeclareBlockers);
    s.declare_block();
    s.advance_to_step(StepKind::CombatDamage);
    settle(&mut s);
    assert_eq!(
        zone_of(&s, now(&s, olivia_card)),
        Some(ZoneType::Graveyard),
        "two damage to a 3/4 Vampire, then destroyed"
    );
}

/// Vampire Slayer, under player 0, bites player 1's `victim`.
fn slayer_bites(victim: &str) -> (Scenario, ObjectId) {
    let mut s = five_color_setup(&["Vampire Slayer", "Bite Down", victim]);
    s.force_permanent_on_battlefield(0, "Vampire Slayer");
    let victim_permanent = s.force_permanent_on_battlefield(1, victim);
    let victim_card = crate::support::inspect::card_of(&s, victim_permanent);
    let spell = crate::support::game::force_new_card_in_hand(&mut s, 0, "Bite Down");
    crate::support::play::cast_card(&mut s, spell);
    s.choose_target_named("Vampire Slayer");
    s.choose_target_named(victim);
    settle(&mut s);
    (s, victim_card)
}

#[test]
fn vampire_slayer_destroys_a_vampire_it_damages_outside_combat() {
    let (s, vampire) = slayer_bites("Dominating Vampire");
    assert_eq!(zone_of(&s, now(&s, vampire)), Some(ZoneType::Graveyard));

    let (s, giant) = slayer_bites("Hill Giant");
    let giant = permanent_of(&s, now(&s, giant)).expect("a damaged non-Vampire survives");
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
    crate::support::play::enter_until_target(&mut s, "Dominating Vampire");
    (s, elves, ogre)
}

#[test]
fn dominating_vampire_steals_a_creature_within_its_vampire_count() {
    let (s, elves, ogre) = dominating_vampire_enters(0);
    let offered = crate::support::inspect::offered_targets(&s);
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
    assert!(crate::support::inspect::keywords(&s, ogre).has(managym::state::card::Keyword::Haste));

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
    assert_eq!(
        crate::support::inspect::offered_targets(&s),
        representatives
    );
    assert_eq!(
        s.game().action_aliases(),
        &[(0, crate::support::inspect::card_of(&s, seekers[1]))]
    );
}

#[test]
fn dominating_vampire_loses_a_target_whose_mana_value_outgrows_its_vampires() {
    let (mut s, _, ogre) = dominating_vampire_enters(2);
    assert!(s.choose_target(Target::Permanent(ogre)));
    let seeker = s.battlefield_permanents_named(0, "Restless Bloodseeker")[0];
    let card = crate::support::inspect::card_of(&s, seeker);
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
    let card = crate::support::inspect::card_of(&s, wearer);
    s.game_mut().state.permanents[aura]
        .as_mut()
        .unwrap()
        .attached_to = Some(card);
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
    crate::support::game::until_end_of_turn(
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
    let card = crate::support::inspect::card_of(&s, ogre);
    crate::support::play::cast(&mut s, "Gift of Fangs");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Graveyard));
}

/// Circle of Confinement exiling player 1's `exiled`, then player 1's main
/// phase with exactly one color of mana, `pool`, and `cast` in hand.
fn confined(exiled: &str, cast: &str, pool: &str) -> (Scenario, ObjectId, ObjectId) {
    let mut s = five_color_setup(&["Circle of Confinement", exiled, cast, "Hill Giant"]);
    let victim = s.force_permanent_on_battlefield(1, exiled);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let victim_card = crate::support::inspect::card_of(&s, victim);
    let circle = crate::support::play::enter_until_target(&mut s, "Circle of Confinement");
    let offered = crate::support::inspect::offered_targets(&s);
    assert!(
        !offered.contains(&Target::Permanent(giant)),
        "mana value 4 is too high"
    );
    assert!(s.choose_target(Target::Permanent(victim)));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, victim_card)), Some(ZoneType::Exile));
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, pool);
    let spell = crate::support::game::force_new_card_in_hand(&mut s, 1, cast);
    let circle = now(&s, circle);
    (s, circle, spell)
}

#[test]
fn circle_of_confinement_gains_life_when_the_exiled_vampires_namesake_is_cast() {
    let (mut s, _, spell) = confined("Dominating Vampire", "Dominating Vampire", "RRR");
    crate::support::play::cast_card(&mut s, spell);
    assert_eq!(
        s.game().state.stack_objects.len(),
        2,
        "the spell and Circle's trigger"
    );
    crate::support::play::resolve_top(&mut s);
    s.assert_life(0, 22);
}

#[test]
fn circle_of_confinement_ignores_other_names_and_non_vampires() {
    let (mut s, _, spell) = confined("Dominating Vampire", "Restless Bloodseeker", "BB");
    crate::support::play::cast_card(&mut s, spell);
    assert_eq!(s.game().state.stack_objects.len(), 1, "a different name");

    let (mut s, circle, spell) = confined("Gray Ogre", "Gray Ogre", "RRR");
    crate::support::play::cast_card(&mut s, spell);
    assert_eq!(s.game().state.stack_objects.len(), 1, "not a Vampire");
    settle(&mut s);

    // Leaving the battlefield returns the exiled card.
    let exiled = crate::support::inspect::find_owned_card_off_battlefield(&s, 1, "Gray Ogre");
    assert_eq!(zone_of(&s, exiled), Some(ZoneType::Exile));
    crate::support::play::move_and_settle(&mut s, circle, ZoneType::Graveyard);
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 2);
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
        crate::support::play::enter_until_target(&mut s, "Circle of Confinement");
        assert!(s.choose_target(Target::Permanent(victim)));
        settle(&mut s);
    }
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "RRR");
    let spell = crate::support::game::force_new_card_in_hand(&mut s, 1, "Dominating Vampire");
    crate::support::play::cast_card(&mut s, spell);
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
    crate::support::game::until_end_of_turn(
        &mut s,
        theirs,
        Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
    );
    crate::support::game::until_end_of_turn(
        &mut s,
        elves,
        Modification::AddKeywords(Keywords::of(&[Keyword::Vigilance, Keyword::Defender])),
    );
    crate::support::play::enter_and_settle(&mut s, "Odric, Blood-Cursed");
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
        crate::support::play::enter_and_settle(&mut s, "Odric, Blood-Cursed");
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

    let card = crate::support::inspect::card_of(&s, edgar);
    crate::support::play::move_and_settle(&mut s, card, ZoneType::Graveyard);
    let coffin = s.battlefield_permanents_named(0, "Edgar Markov's Coffin");
    assert_eq!(coffin.len(), 1, "returned transformed");
    assert_eq!(s.game().characteristics(seeker).pt(), (1, 3));
}

/// "Under its owner's control": Edgar stolen by Involuntary Employment and
/// dying on the thief's side returns to the player who owns it.
#[test]
fn edgar_returns_to_its_owner_after_dying_under_an_opponents_control() {
    let mut s = five_color_setup(&["Edgar, Charmed Groom", "Involuntary Employment"]);
    let edgar = s.force_permanent_on_battlefield(0, "Edgar, Charmed Groom");
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "RRRR");
    let spell = crate::support::game::force_new_card_in_hand(&mut s, 1, "Involuntary Employment");
    crate::support::play::cast_card(&mut s, spell);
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

    let card = crate::support::inspect::card_of(&s, edgar);
    crate::support::play::move_and_settle(&mut s, card, ZoneType::Graveyard);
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
    let card = crate::support::inspect::card_of(&s, edgar);
    crate::support::play::move_and_settle(&mut s, card, ZoneType::Graveyard);
    let coffin = s.battlefield_permanents_named(0, "Edgar Markov's Coffin")[0];
    crate::support::game::set_counters(&mut s, coffin, CounterKind::Charge, 1);

    for upkeep in 1..=2 {
        next_upkeep(&mut s);
        let counters = crate::support::inspect::counters_of(&s, coffin, CounterKind::Bloodline);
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
    assert_eq!(
        crate::support::inspect::counters_of(&s, coffin, CounterKind::Bloodline),
        0
    );
    assert_eq!(
        crate::support::inspect::counters_of(&s, coffin, CounterKind::Charge),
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
    let discard = crate::support::game::force_new_card_in_hand(s, 0, "Llanowar Elves");
    s.set_player_mana_pool(0, "C");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(s, token, 0);
    select_card(s, discard);
}

#[test]
fn syphon_essence_counters_a_creature_spell_but_not_an_instant() {
    let mut s = five_color_setup(&["Syphon Essence", "Gray Ogre", "Lightning Bolt"]);
    s.set_player_mana_pool(0, "RRR");
    let ogre = crate::support::play::cast(&mut s, "Gray Ogre");
    s.set_player_mana_pool(0, "R");
    crate::support::play::cast(&mut s, "Lightning Bolt");
    crate::support::play::target_opponent(&mut s);
    s.set_player_mana_pool(0, "UUU");
    crate::support::play::cast(&mut s, "Syphon Essence");
    assert_eq!(
        crate::support::inspect::offered_targets(&s).len(),
        1,
        "the creature spell, never the instant"
    );
    s.step_action(0);
    resolve_top_and_settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, ogre)), Some(ZoneType::Graveyard));
    assert_eq!(blood_count(&s, 0), 1);
    s.assert_life(1, 17);
}

fn resolve_top_and_settle(s: &mut Scenario) {
    crate::support::play::resolve_top(s);
    settle(s);
}

/// Each sacrificed Blood token feeds Gluttonous Guest; Blood Hypnotist's
/// "one or more" trigger fires only for the turn's first.
#[test]
fn gluttonous_guest_gains_per_blood_and_blood_hypnotist_once_a_turn() {
    let mut s = five_color_setup(&[
        "Gluttonous Guest",
        "Blood Hypnotist",
        "Gray Ogre",
        "Hill Giant",
        "Llanowar Elves",
    ]);
    crate::support::play::enter_and_settle(&mut s, "Gluttonous Guest");
    s.force_permanent_on_battlefield(0, "Blood Hypnotist");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let first = crate::support::inspect::permanent_named(&s, "Blood Token");
    let second = blood(&mut s, 0);
    settle(&mut s);

    sacrifice_blood(&mut s, first);
    settle_targeting(&mut s, Target::Permanent(ogre));
    s.assert_life(0, 21);
    assert!(s.game().cant_block(ogre));

    sacrifice_blood(&mut s, second);
    assert_eq!(
        s.action_space().kind,
        ActionSpaceKind::Priority,
        "no second Hypnotist target"
    );
    settle(&mut s);
    s.assert_life(0, 22);
    assert!(!s.game().cant_block(giant));
}

#[test]
fn sanguine_statuette_may_become_a_hasty_vampire_when_blood_is_sacrificed() {
    let mut s = five_color_setup(&["Sanguine Statuette", "Llanowar Elves"]);
    crate::support::play::enter_and_settle(&mut s, "Sanguine Statuette");
    let statuette = crate::support::inspect::permanent_named(&s, "Sanguine Statuette");
    let token = crate::support::inspect::permanent_named(&s, "Blood Token");
    sacrifice_blood(&mut s, token);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::Modal);

    let mut declined = crate::support::play::fork_stepping(&s, 1);
    settle(&mut declined);
    assert!(!declined.game().characteristics(statuette).is_creature());

    crate::support::play::choose_mode(&mut s, 0);
    settle(&mut s);
    let view = s.game().characteristics(statuette);
    assert_eq!((view.power, view.toughness), (3, 3));
    assert!(view.has_subtype("Vampire"));
    assert!(
        crate::support::inspect::keywords(&s, statuette).has(managym::state::card::Keyword::Haste)
    );
    s.advance_to_active_step(1, StepKind::Main);
    assert!(
        !s.game().characteristics(statuette).is_creature(),
        "only until end of turn"
    );
}

#[test]
fn bloodcrazed_socialite_grows_by_sacrificing_blood_as_it_attacks() {
    let mut s = five_color_setup(&["Bloodcrazed Socialite"]);
    crate::support::play::enter_and_settle(&mut s, "Bloodcrazed Socialite");
    let socialite = crate::support::inspect::permanent_named(&s, "Bloodcrazed Socialite");

    let mut kept = s.clone();
    attack_and_settle(&mut kept, &[socialite], None);
    let declined = kept.game().characteristics(socialite);
    assert_eq!(blood_count(&kept, 0), 1, "the sacrifice is optional");
    assert_eq!((declined.power, declined.toughness), (3, 3));

    clear_summoning_sickness(&mut s, socialite);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    crate::support::play::attack_with(&mut s, socialite);
    crate::support::play::resolve_top(&mut s);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    settle(&mut s);
    assert_eq!(blood_count(&s, 0), 0);
    let view = s.game().characteristics(socialite);
    assert_eq!((view.power, view.toughness), (5, 5));
}

#[test]
fn bloodvial_purveyor_feeds_casters_and_feasts_on_their_blood() {
    let mut s = five_color_setup(&["Bloodvial Purveyor", "Gray Ogre"]);
    let purveyor = s.force_permanent_on_battlefield(0, "Bloodvial Purveyor");
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "RRR");
    let spell = crate::support::game::force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    crate::support::play::cast_card(&mut s, spell);
    settle(&mut s);
    assert_eq!(blood_count(&s, 1), 1, "that player creates the Blood");
    assert_eq!(blood_count(&s, 0), 0);

    blood(&mut s, 1);
    blood(&mut s, 0);
    s.advance_to_active_step(0, StepKind::Main);
    attack_and_settle(&mut s, &[purveyor], None);
    let view = s.game().characteristics(purveyor);
    assert_eq!(
        (view.power, view.toughness),
        (7, 6),
        "the defender's two Blood, not ours"
    );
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
    crate::support::play::bolt(&mut s, ogre);
    settle(&mut s);
    assert_eq!(blood_count(&s, 0), 1, "a nontoken creature died");

    let token = s
        .game_mut()
        .create_token("token.vampire_1_1_wb_lifelink", PlayerId(0))
        .unwrap();
    settle(&mut s);
    crate::support::play::bolt(&mut s, token);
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
    crate::support::play::cast(&mut s, "Vampire's Kiss");
    crate::support::play::target_opponent(&mut s);
    resolve_top_and_settle(&mut s);
    assert_eq!(blood_count(&s, 0), 6);
    assert_eq!(
        s.game().characteristics(caster).name,
        "Bloodbat Summoner",
        "two triggers flip it once (CR 701.27f)"
    );
}

/// A copied permanent spell that resolves as a Blood token was not created
/// (CR 111.12, 608.3f), so it leaves Bloodcaster alone; a Blood that Vampire's
/// Kiss creates then flips it. The probe gives Fire Lord Azula's copy of
/// Invasion Reinforcements the Blood subtype, as a copied Clone copying an
/// animated Blood would have.
#[test]
fn voldaren_bloodcaster_ignores_a_spell_copy_that_becomes_a_blood_token() {
    use managym::state::{effect::CopyException, game_object::ObjectKind};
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
    crate::support::play::attack_with(&mut s, azula);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.set_player_mana_pool(0, "1W");
    crate::support::play::cast(&mut s, "Invasion Reinforcements");
    crate::support::play::spend_colorless(&mut s);
    crate::support::play::resolve_top(&mut s);
    let Some(StackObject::Spell(copy)) = s.game().state.stack_objects.last().cloned() else {
        panic!("Azula's copy is on top of the stack");
    };
    s.game_mut().state[copy.object]
        .apply_copy_exceptions(&[CopyException::AddSubtypes(vec!["Blood".into()])]);
    crate::support::play::resolve_top(&mut s);
    settle(&mut s);
    let copies = s.battlefield_permanents_named(0, "Invasion Reinforcements");
    let card_of = crate::support::inspect::card_of;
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

    crate::support::play::resolve_everything(&mut s);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "BB");
    crate::support::play::cast(&mut s, "Vampire's Kiss");
    crate::support::play::target_opponent(&mut s);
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
    let mut s = five_color_setup(&["Voldaren Bloodcaster"]);
    let summoner = s.force_permanent_on_battlefield(0, "Voldaren Bloodcaster");
    s.game_mut().transform_permanent(summoner);
    let token = blood(&mut s, 0);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    settle_targeting(&mut s, Target::Permanent(token));
    let view = s.game().characteristics(token);
    assert_eq!((view.power, view.toughness), (2, 2));
    assert!(view.has_subtype("Bat"));
    assert!(view.has_subtype("Blood"));
    let keywords = crate::support::inspect::keywords(&s, token);
    assert!(keywords.has(Keyword::Flying) && keywords.has(Keyword::Haste));

    s.advance_to_active_step(1, StepKind::Main);
    assert!(
        s.game().characteristics(token).is_creature(),
        "no duration: it stays a Bat"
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
        crate::support::play::cast(&mut s, "Lacerate Flesh");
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
    crate::support::play::target_opponent(&mut s);
    resolve_top_and_settle(&mut s);
    assert_eq!(blood_count(&s, 0), 1);

    attack_and_settle(&mut s, &[attendants], None);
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
    assert!(!crate::support::inspect::keywords(&s, celebrant).has(Keyword::FirstStrike));
    let mut attacking = s.clone();
    attack_and_settle(&mut attacking, &[celebrant], None);
    assert!(crate::support::inspect::keywords(&attacking, celebrant).has(Keyword::FirstStrike));

    crate::support::play::bolt(&mut s, celebrant);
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
    crate::support::play::enter_and_settle(&mut s, "Blood Fountain");
    assert_eq!(blood_count(&s, 0), 1);
    let fountain = crate::support::inspect::permanent_named(&s, "Blood Fountain");
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let giant = plant_in_graveyard(&mut s, 0, "Hill Giant");
    let bolt = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "BBBB");
    activate(&mut s, fountain, 0);
    let offered = crate::support::inspect::offered_targets(&s);
    assert!(!offered.contains(&Target::GraveyardCard(bolt)));
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    assert!(s.choose_target(Target::GraveyardCard(giant)));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, ogre)), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, now(&s, giant)), Some(ZoneType::Hand));
    assert!(s
        .battlefield_permanents_named(0, "Blood Fountain")
        .is_empty());
}

#[test]
fn vampires_vengeance_spares_vampires() {
    let mut s = five_color_setup(&["Vampires' Vengeance", "Gray Ogre", "Restless Bloodseeker"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = crate::support::inspect::card_of(&s, ogre);
    let seeker = s.force_permanent_on_battlefield(1, "Restless Bloodseeker");
    s.set_player_mana_pool(0, "RRR");
    crate::support::play::cast(&mut s, "Vampires' Vengeance");
    resolve_top_and_settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, ogre_card)), Some(ZoneType::Graveyard));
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
    crate::support::play::cast(&mut s, "Pointed Discussion");
    resolve_top_and_settle(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, 2);
    assert_eq!(s.zone_size(0, ZoneType::Library), library - 3);
    s.assert_life(0, 18);
    assert_eq!(blood_count(&s, 0), 1);

    s.set_player_mana_pool(0, "BB");
    crate::support::play::cast(&mut s, "Vampire's Kiss");
    crate::support::play::target_opponent(&mut s);
    resolve_top_and_settle(&mut s);
    s.assert_life(0, 20);
    s.assert_life(1, 18);
    assert_eq!(blood_count(&s, 0), 3);
}

// ---------------------------------------------------------------------------
// Vampire payoffs and double-faced cards
// ---------------------------------------------------------------------------

#[test]
fn voldaren_epicure_pings_each_opponent_and_bleeds() {
    let mut s = five_color_setup(&["Voldaren Epicure"]);
    crate::support::play::enter_and_settle(&mut s, "Voldaren Epicure");
    s.assert_life(1, 19);
    s.assert_life(0, 20);
    assert_eq!(blood_count(&s, 0), 1);
}

/// Anje bleeds once a turn for entering Vampires, herself included, and
/// drains by sacrificing another creature or a Blood token.
#[test]
fn anje_bleeds_once_a_turn_and_drains_by_sacrificing_another() {
    let mut s = five_color_setup(&["Anje, Maid of Dishonor", "Voldaren Epicure", "Gray Ogre"]);
    crate::support::play::enter_and_settle(&mut s, "Anje, Maid of Dishonor");
    assert_eq!(blood_count(&s, 0), 1, "Anje's own entry");
    crate::support::play::enter_and_settle(&mut s, "Voldaren Epicure");
    assert_eq!(
        blood_count(&s, 0),
        2,
        "Epicure's Blood, not a second Anje trigger"
    );

    let anje = crate::support::inspect::permanent_named(&s, "Anje, Maid of Dishonor");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, anje, 0);
    let offers = sacrifice_offers(&s);
    assert!(!offers.contains(&object(&s, anje)), "another creature");
    assert!(offers.contains(&object(&s, ogre)));
    assert!(offers.len() >= 3, "creatures and Blood: {offers:?}");
    let ogre_object = object(&s, ogre);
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
fn bloodtithe_harvester_shrinks_by_twice_your_blood_at_sorcery_speed() {
    let mut s = five_color_setup(&["Bloodtithe Harvester", "Hill Giant"]);
    crate::support::play::enter_and_settle(&mut s, "Bloodtithe Harvester");
    blood(&mut s, 0);
    let harvester = crate::support::inspect::permanent_named(&s, "Bloodtithe Harvester");
    clear_summoning_sickness(&mut s, harvester);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");

    s.advance_to_active_step(0, StepKind::Upkeep);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, harvester), "only as a sorcery");

    s.advance_to_active_step(0, StepKind::Main);
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, harvester, 0);
    assert!(s.choose_target(Target::Permanent(giant)));
    crate::support::play::resolve_top(&mut s);
    assert!(s.game().state.permanents[harvester].is_none());
    assert!(
        s.game().state.permanents[giant].is_none(),
        "-4/-4 for two Blood"
    );
}

/// Old Rutstein enters with `top` on top of its library and mills it.
fn rutstein_mills(top: &str) -> Scenario {
    let mut s = five_color_setup(&["Old Rutstein", "Llanowar Elves", "Lightning Bolt"]);
    pin_top(&mut s, &[top]);
    crate::support::play::enter_and_settle(&mut s, "Old Rutstein");
    assert_eq!(
        s.game().state[library_top(&s, 0)].name == top,
        false,
        "{top} was milled"
    );
    s
}

#[test]
fn old_rutstein_makes_a_token_for_each_kind_of_milled_card() {
    let land = rutstein_mills("Forest");
    assert_eq!(
        land.battlefield_permanents_named(0, "Treasure Token").len(),
        1
    );
    assert_eq!(
        land.battlefield_permanents_named(0, "Insect Token").len(),
        0
    );
    assert_eq!(blood_count(&land, 0), 0);

    let creature = rutstein_mills("Llanowar Elves");
    let insects = creature.battlefield_permanents_named(0, "Insect Token");
    assert_eq!(insects.len(), 1);
    assert_eq!(creature.game().characteristics(insects[0]).pt(), (1, 1));
    assert_eq!(
        creature
            .battlefield_permanents_named(0, "Treasure Token")
            .len(),
        0
    );

    let spell = rutstein_mills("Lightning Bolt");
    assert_eq!(blood_count(&spell, 0), 1);
    assert_eq!(
        spell.battlefield_permanents_named(0, "Insect Token").len(),
        0
    );
}

/// A milled land creature is both a land and a creature card, so it makes a
/// Treasure and an Insect.
#[test]
fn old_rutstein_makes_both_tokens_for_a_milled_land_creature() {
    let mut s = five_color_setup(&["Old Rutstein", "Dryad Arbor"]);
    pin_top(&mut s, &["Dryad Arbor"]);
    crate::support::play::enter_and_settle(&mut s, "Old Rutstein");
    assert_eq!(
        s.zone_size(0, ZoneType::Graveyard),
        1,
        "Dryad Arbor was milled"
    );
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);
    assert_eq!(s.battlefield_permanents_named(0, "Insect Token").len(), 1);
    assert_eq!(blood_count(&s, 0), 0);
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
    crate::support::play::enter_and_settle(&mut s, "Blood Servitor");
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

    attack_and_settle(&mut s, &[ogre], None);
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
    let guest = object(&s, guest);
    move_card(&mut s, guest, ZoneType::Graveyard);
    assert_eq!(prices(&s), [5, 5, 5, 5]);
}

#[test]
fn voldaren_estate_pays_life_for_mana_only_vampire_spells_spend() {
    let mut s = five_color_setup(&["Voldaren Estate", "Voldaren Epicure", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "Voldaren Estate");
    s.set_player_mana_pool(0, "");
    let bolt = crate::support::game::force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    let epicure = crate::support::game::force_new_card_in_hand(&mut s, 0, "Voldaren Epicure");
    assert!(
        !crate::support::play::castable(&mut s, bolt),
        "not a Vampire spell"
    );
    assert!(crate::support::play::castable(&mut s, epicure));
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
        let epicure = crate::support::game::force_new_card_in_hand(&mut s, 0, "Voldaren Epicure");
        crate::support::play::cast_card(&mut s, epicure);
        if !auto {
            // The Estate's life ability is the one source; red is the only
            // color Epicure's {R} can use.
            assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
            choose(
                &mut s,
                |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == estate),
            );
            assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
            crate::support::play::choose_mode(&mut s, 3);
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
    ]);
    s.force_permanent_on_battlefield(0, "Welcoming Vampire");
    let hand = s.zone_size(0, ZoneType::Hand);
    crate::support::play::enter_and_settle(&mut s, "Hill Giant");
    s.assert_zone_size(0, ZoneType::Hand, hand);

    move_from_library(&mut s, 0, "Savannah Lions", ZoneType::Battlefield);
    move_from_library(&mut s, 0, "Llanowar Elves", ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    if !s.game().state.pending_triggers.is_empty() {
        s.pass_priority();
    }
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, hand + 1);

    crate::support::play::enter_and_settle(&mut s, "Savannah Lions");
    s.assert_zone_size(0, ZoneType::Hand, hand + 1);
}

#[test]
fn bloodsworn_squire_transforms_once_its_discard_makes_four_creature_cards() {
    let mut s = five_color_setup(&["Bloodsworn Squire", "Gray Ogre", "Hill Giant"]);
    let squire = s.force_permanent_on_battlefield(0, "Bloodsworn Squire");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    plant_in_graveyard(&mut s, 0, "Hill Giant");
    crate::support::game::clear_hand(&mut s, 0);

    let mut land = s.clone();
    let forest = crate::support::game::force_new_card_in_hand(&mut land, 0, "Forest");
    activate(&mut land, squire, 0);
    select_card(&mut land, forest);
    settle(&mut land);
    assert_eq!(
        land.game().characteristics(squire).name,
        "Bloodsworn Squire"
    );
    assert!(crate::support::inspect::tapped(&land, squire));
    assert!(crate::support::inspect::keywords(&land, squire)
        .has(managym::state::card::Keyword::Indestructible));

    let giant = crate::support::game::force_new_card_in_hand(&mut s, 0, "Hill Giant");
    activate(&mut s, squire, 0);
    select_card(&mut s, giant);
    settle(&mut s);
    let knight = s.game().characteristics(squire);
    assert_eq!(knight.name, "Bloodsworn Knight");
    assert_eq!(knight.pt(), (4, 4));

    plant_in_graveyard(&mut s, 0, "Hill Giant");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(
        s.game().characteristics(squire).pt(),
        (5, 5),
        "counts as it changes"
    );
}

/// Player 0's next beginning of combat with Henrika's trigger waiting on a
/// mode.
fn henrika_combat(s: &mut Scenario) {
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    crate::support::play::pass_until(s, ActionSpaceKind::Modal);
}

#[test]
fn henrika_never_repeats_a_mode_and_transforms_into_the_seer() {
    let mut s = five_color_setup(&["Henrika Domnathi", "Gray Ogre", "Falkenrath Forebear"]);
    let henrika = s.force_permanent_on_battlefield(0, "Henrika Domnathi");
    henrika_combat(&mut s);
    assert_eq!(crate::support::inspect::mode_labels(&s).len(), 3);
    let hand = s.zone_size(0, ZoneType::Hand);
    crate::support::play::choose_mode(&mut s, 1);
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
    crate::support::play::choose_mode(&mut s, 2);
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
    crate::support::play::choose_mode(&mut s, 0);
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
    let (mut fed, traveler) = traveler_upkeep(&["Gray Ogre"]);
    while !fed
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::SelectCard { .. }))
    {
        fed.pass_priority();
    }
    choose(&mut fed, |a| matches!(a, Action::SelectCard { .. }));
    settle(&mut fed);
    assert!(fed.battlefield_permanents_named(1, "Gray Ogre").is_empty());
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
    crate::support::play::enter_until_target(&mut s, "Skulking Killer");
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
    crate::support::play::cast(&mut s, "Markov Retribution");
    crate::support::play::choose_mode(&mut s, mode);
    assert!(s.choose_target(Target::Permanent(epicure)));
    assert!(
        !crate::support::inspect::offered_targets(&s).contains(&Target::Permanent(epicure)),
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
    crate::support::play::cast(&mut s, "Markov Retribution");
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
        let mut fork = crate::support::play::fork_stepping(&s, index);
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
    let mut s = five_color_setup(&["Markov Purifier"]);
    let purifier = s.force_permanent_on_battlefield(0, "Markov Purifier");
    let hand = s.zone_size(0, ZoneType::Hand);
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, hand);

    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    attack_and_settle(&mut s, &[purifier], None);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(0, 22);
    let hand = s.zone_size(0, ZoneType::Hand);
    s.advance_to_active_step(0, StepKind::End);
    s.set_player_mana_pool(0, "CC");
    crate::support::play::resolve_top(&mut s);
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
    crate::support::play::pass_until(&mut s, ActionSpaceKind::ChooseTarget);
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
    crate::support::play::enter_and_settle(&mut s, "Wedding Invitation");
    s.assert_zone_size(0, ZoneType::Hand, hand + 1);
    let invitation = crate::support::inspect::permanent_named(&s, "Wedding Invitation");
    let epicure = s.force_permanent_on_battlefield(0, "Voldaren Epicure");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");

    let mut human = s.clone();
    activate(&mut human, invitation, 0);
    assert!(human.choose_target(Target::Permanent(ogre)));
    settle(&mut human);
    assert!(human.game().cant_be_blocked(ogre));
    assert!(!crate::support::inspect::keywords(&human, ogre).has(Keyword::Lifelink));

    activate(&mut s, invitation, 0);
    assert!(s.choose_target(Target::Permanent(epicure)));
    settle(&mut s);
    assert!(s.game().cant_be_blocked(epicure));
    assert!(crate::support::inspect::keywords(&s, epicure).has(Keyword::Lifelink));
}
