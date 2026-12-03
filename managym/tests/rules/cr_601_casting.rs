use managym::{
    agent::action::ActionType,
    flow::turn::StepKind,
    state::{game_object::PlayerId, zone::ZoneType},
};

use crate::support::game::*;

/// CR 601.2 — A legal cast at sorcery speed becomes available in main phase.
#[test]
fn cr_601_2_cast_spell_available_when_cost_is_payable() {
    let mut s = Scenario::new(
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        deck(&[("Mountain", 40)]),
        61,
    );

    s.advance_to_active_step(0, StepKind::Main);
    s.force_card_in_hand(0, "Forest");
    s.force_card_in_hand(0, "Llanowar Elves");

    assert!(s.take_action_by_type(ActionType::PriorityPlayLand));
    s.assert_action_available(ActionType::PriorityCastSpell);
}

/// CR 601.2i and 608.3 — Cast spells go to stack, then resolve to battlefield.
#[test]
fn cr_601_2i_spell_moves_from_stack_to_battlefield_on_resolution() {
    let mut s = Scenario::new(
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        deck(&[("Mountain", 40)]),
        62,
    );

    s.advance_to_active_step(0, StepKind::Main);
    s.force_card_in_hand(0, "Forest");
    s.force_card_in_hand(0, "Llanowar Elves");

    assert!(s.take_action_by_type(ActionType::PriorityPlayLand));
    assert!(s.take_action_by_type(ActionType::PriorityCastSpell));
    assert_eq!(s.zone_size(0, ZoneType::Stack), 1);

    s.pass_priority();
    s.pass_priority();

    assert_eq!(s.zone_size(0, ZoneType::Stack), 0);
    assert!(
        !s.battlefield_permanents_named(0, "Llanowar Elves")
            .is_empty(),
        "spell should resolve as a permanent"
    );
}

/// CR 117.1a / 307.1 — Sorcery-speed casting is unavailable during combat.
#[test]
fn cr_601_negative_no_sorcery_casting_during_combat() {
    let mut s = Scenario::new(
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        deck(&[("Mountain", 40)]),
        63,
    );

    s.advance_to_active_step(0, StepKind::Main);
    s.force_card_in_hand(0, "Forest");
    s.force_card_in_hand(0, "Llanowar Elves");
    assert!(s.take_action_by_type(ActionType::PriorityPlayLand));

    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    s.assert_action_not_available(ActionType::PriorityCastSpell);
}

/// Negative: lands are played, not cast as spells.
#[test]
fn cr_601_negative_land_cards_are_not_cast_actions() {
    let mut s = Scenario::new(deck(&[("Mountain", 40)]), deck(&[("Mountain", 40)]), 64);

    s.advance_to_active_step(0, StepKind::Main);
    s.assert_action_not_available(ActionType::PriorityCastSpell);
}

/// CR 117.1a / 307.1 — Sorceries cannot be cast as responses on a nonempty stack.
#[test]
fn cr_601_sorcery_cannot_respond() {
    let mut s = Scenario::new(
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        68,
    );

    s.advance_to_active_step(0, StepKind::Main);
    s.force_card_in_hand(0, "Forest");
    s.force_card_in_hand(0, "Llanowar Elves");
    assert!(s.take_action_by_type(ActionType::PriorityPlayLand));
    assert!(s.take_action_by_type(ActionType::PriorityCastSpell));
    s.pass_priority();

    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    s.assert_action_not_available(ActionType::PriorityCastSpell);
}

#[test]
fn cr_601_2c_target_uniqueness_is_per_clause() {
    use crate::support::{
        inspect::{card_of, offered_targets, top_spell, zone_of},
        play::{cast_card, castable, settle, spend_colorless},
    };
    use managym::state::{
        ability::{Effect, ObjectSelector, TargetRequirement, TargetSpec},
        card::CardType,
        game_object::Target,
        predicate::CardPredicate,
    };

    let mut s = five_color_setup(&["Day of Judgment", "Gray Ogre", "Bear Cub"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let spell = move_to_hand(&mut s, "Day of Judgment");
    s.game_mut().state[spell].spell_effects = vec![Effect::TargetClause {
        requirement: TargetRequirement {
            min: 2,
            max: 2,
            ..TargetRequirement::one(TargetSpec::Creature)
        },
        effects: vec![Effect::tap(ObjectSelector::ClauseTarget(0))],
    }];
    assert!(!castable(&mut s, spell));
    let other = s.force_permanent_on_battlefield(0, "Bear Cub");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert_eq!(offered_targets(&s), [Target::Permanent(other)]);
    assert!(s.choose_target(Target::Permanent(other)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(crate::support::inspect::tapped(&s, ogre));
    assert!(crate::support::inspect::tapped(&s, other));

    let land = s.force_permanent_on_battlefield(0, "Forest");
    let land_card = card_of(&s, land);
    s.game_mut().state[land_card]
        .types
        .types
        .insert(CardType::Artifact);
    let spell = move_to_hand(&mut s, "Day of Judgment");
    s.game_mut().state[spell].spell_effects = [CardType::Artifact, CardType::Land]
        .into_iter()
        .enumerate()
        .map(|(index, card_type)| Effect::TargetClause {
            requirement: TargetRequirement::one(TargetSpec::Permanent {
                predicate: CardPredicate {
                    card_type: Some(card_type),
                    ..Default::default()
                },
            }),
            effects: vec![Effect::destroy(ObjectSelector::ClauseTarget(index))],
        })
        .collect();
    cast_card(&mut s, spell);
    for _ in 0..2 {
        assert!(s.choose_target(Target::Permanent(land)));
    }
    spend_colorless(&mut s);
    assert_eq!(top_spell(&s).targets, [Target::Permanent(land); 2]);
    settle(&mut s);
    assert_eq!(zone_of(&s, land_card), Some(ZoneType::Graveyard));
}

#[test]
fn cr_601_2h_altar_s_reap_keeps_thunderscape_familiar_discount() {
    use crate::support::{
        inspect::{can_cast, card_of, top_spell, zone_of},
        play::{cast_card, select_card, settle},
    };
    use managym::state::mana::Mana;

    let mut s = five_color_unfunded_setup(&["Altar's Reap", "Thunderscape Familiar", "Gray Ogre"]);
    let reap = move_to_hand(&mut s, "Altar's Reap");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "B");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, reap));

    let familiar = s.force_permanent_on_battlefield(0, "Thunderscape Familiar");
    let sacrifice = card_of(&s, familiar);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, reap));
    cast_card(&mut s, reap);
    select_card(&mut s, sacrifice);
    assert_eq!(zone_of(&s, sacrifice), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, card_of(&s, ogre)), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, reap), Some(ZoneType::Stack));
    assert_eq!(top_spell(&s).spent.amounts(), Mana::parse("B").mana);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, 2);
}

/// CR 601.2a–c: the card becomes the spell on the stack as it is announced,
/// and each choice is part of that spell from the moment it is made, so
/// both viewers read the announced X while targets are still being chosen.
#[test]
fn cr_601_2a_announced_spell_is_on_the_stack_with_its_choices() {
    use crate::support::inspect::{top_spell, zone_of};
    use crate::support::play::{cast, choose};
    use managym::{
        agent::{action::Action, observation::Observation},
        flow::game::PendingChoice,
        state::stack_object::StackObject,
    };

    let mut s = five_color_setup(&["Goblin Negotiation", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let spell = cast(&mut s, "Goblin Negotiation");
    assert!(matches!(
        s.game().pending_choice,
        Some(PendingChoice::AnnounceX { .. })
    ));
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Stack));
    let entries = s
        .game()
        .state
        .stack_objects
        .iter()
        .filter(|item| matches!(item, StackObject::Spell(entry) if entry.object == spell))
        .count();
    assert_eq!(entries, 1);
    assert_eq!(top_spell(&s).cast_from, ZoneType::Hand);

    choose(&mut s, |action| {
        matches!(action, Action::ChooseMode { mode: 3, .. })
    });
    assert!(matches!(
        s.game().pending_choice,
        Some(PendingChoice::ChooseTargets { .. })
    ));
    assert_eq!(top_spell(&s).x, 3);
    for viewer in [PlayerId(0), PlayerId(1)] {
        let observation = Observation::for_player(s.game(), viewer);
        assert_eq!(observation.stack_objects.len(), 1);
        assert_eq!(observation.stack_objects[0].x, 3, "viewer {viewer:?}");
    }
}

/// CR 111.8: a token that has left the battlefield can't move to another
/// zone; it stays where it is until it ceases to exist.
#[test]
fn cr_111_8_token_off_the_battlefield_cannot_change_zones() {
    let mut s = five_color_unfunded_setup(&["Gray Ogre"]);
    let permanent = s
        .game_mut()
        .create_token("token.spirit", PlayerId(0))
        .unwrap();
    let token = s.game().state.permanents[permanent]
        .as_ref()
        .unwrap()
        .object;
    let token = s.game_mut().move_object(token, ZoneType::Graveyard);
    assert_eq!(
        s.game().state.zones.zone_of(token),
        Some(ZoneType::Graveyard)
    );
    assert_eq!(s.game_mut().move_object(token, ZoneType::Exile), token);
    assert_eq!(
        s.game().state.zones.zone_of(token),
        Some(ZoneType::Graveyard)
    );
}
