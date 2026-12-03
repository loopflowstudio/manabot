//! Innistrad: Crimson Vow behavior.

use managym::{
    agent::action::{Action, ActionSpaceKind},
    flow::event::GameEvent,
    state::{
        game_object::{ObjectId, PermanentId, PlayerId, Target},
        zone::ZoneType,
    },
};

use crate::support::{
    game::Scenario,
    game::{five_color_setup, force_new_card_in_hand},
    inspect::{hand, now, observed, zone_of},
    play::{bolt, cast, cast_card, pass_until, resolve_top, select_card, settle, spend_colorless},
};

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
