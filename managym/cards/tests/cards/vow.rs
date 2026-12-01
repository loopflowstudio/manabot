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
    let mut s = five_color_setup(&["Olivia, Crimson Bride", "Gray Ogre"]);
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

    // Olivia leaves: one occurrence triggers and waits (CR 603.8).
    let olivia = object(&s, olivia);
    move_card(&mut s, olivia, ZoneType::Graveyard);
    // Triggers are put on the stack when a player next receives priority.
    s.pass_priority();
    let ogre_now = now(&s, ogre);
    let waiting = s
        .game()
        .state
        .stack_objects
        .iter()
        .filter(|item| match item {
            StackObject::TriggeredAbility(trigger) => trigger.source_ref() == Some(ogre_now),
            _ => false,
        })
        .count();
    assert_eq!(waiting, 1, "a state trigger waits once on the stack");
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Exile));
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

fn blood_count(s: &Scenario, player: usize) -> usize {
    s.battlefield_permanents_named(player, "Blood").len()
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
            s.battlefield_permanents_named(0, "Vampire").len(),
            upkeep as usize
        );
    }
    let token = s.battlefield_permanents_named(0, "Vampire")[0];
    let view = s.game().characteristics(token);
    assert_eq!(view.pt(), (1, 1));
    assert!(view.keywords.has(managym::state::card::Keyword::Lifelink));

    next_upkeep(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Vampire").len(), 3);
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
