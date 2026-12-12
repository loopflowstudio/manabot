//! Instructions do as much as possible with the objects available (CR 609.3).

use crate::support::{
    game::{
        five_color_setup, force_new_card_in_hand, move_card, move_from_library, move_to_hand,
        Scenario,
    },
    inspect::{card_of, counters, counters_of, hand, library, zone_of},
    play::{cast_card, resolve_top, select_card, settle, spend_colorless},
};
use managym::{
    agent::action::ActionSpaceKind,
    cards::tokens::{name_value, TokenKind},
    state::{
        ability::{
            Ability, Actor, Condition, Effect, ObjectClause, ObjectSelector, PlayerControlDuration,
            PlayerSelector, TargetSpec, TriggerCondition, TriggerSubject,
        },
        card::ReplacementEffect,
        effect::Modification,
        game_object::{ObjectId, PlayerId},
        permanent::CounterKind,
        predicate::CardPredicate,
        target::Target,
        zone::ZoneType,
    },
};

fn resolve_spell_with(s: &mut Scenario, spell: ObjectId, effects: Vec<Effect>) {
    s.game_mut().state[spell].spell_effects = effects.into();
    cast_card(s, spell);
    spend_colorless(s);
    resolve_top(s);
}

#[test]
fn player_damage_uses_the_departed_sources_lifelink() {
    for by in [None, Some(ObjectSelector::Triggering)] {
        let mut s = five_color_setup(&["Day of Judgment", "Healer's Hawk", "Gray Ogre"]);
        let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let (watcher, subject) = if by.is_some() {
            (
                ogre,
                TriggerSubject::another_you_control(CardPredicate::subtype("Bird")),
            )
        } else {
            (hawk, TriggerSubject::This)
        };
        let watcher = card_of(&s, watcher);
        s.game_mut().state[watcher]
            .abilities
            .push(Ability::Triggered {
                condition: TriggerCondition::dies(subject),
                intervening_if: None,
                program: vec![Effect::DealDamage {
                    amount: 2.into(),
                    what: ObjectSelector::Players(PlayerSelector::EachOpponent),
                    by,
                    excess_to_controller: false,
                }]
                .into(),
            });
        let spell = move_to_hand(&mut s, "Day of Judgment");
        cast_card(&mut s, spell);
        spend_colorless(&mut s);
        settle(&mut s);
        assert!(s.game().state.permanents[hawk].is_none());
        assert_eq!((s.life(0), s.life(1)), (22, 18));
    }
}

#[test]
fn players_selector_union_damages_each_permanent_and_player_once() {
    let mut s = five_color_setup(&["Day of Judgment", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let spell = move_to_hand(&mut s, "Day of Judgment");
    resolve_spell_with(
        &mut s,
        spell,
        vec![Effect::deal_damage(
            1,
            ObjectSelector::Union(vec![
                ObjectSelector::each(ObjectClause::creature()),
                ObjectSelector::Union(vec![
                    ObjectSelector::Players(PlayerSelector::EachPlayer),
                    ObjectSelector::you(),
                ]),
            ]),
        )],
    );
    assert_eq!((s.life(0), s.life(1)), (19, 19));
    assert_eq!(s.game().state.permanents[ogre].as_ref().unwrap().damage, 1);
}

#[test]
fn excess_damage_goes_to_the_creatures_controller_after_lethal_damage() {
    // CR 120.4a: lethal is the toughness left after marked damage.
    for (marked, expected_to_player) in [(0, 4), (1, 5)] {
        let mut s = five_color_setup(&["Day of Judgment", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        s.game_mut().state.permanents[ogre].as_mut().unwrap().damage = marked;
        let spell = move_to_hand(&mut s, "Day of Judgment");
        resolve_spell_with(
            &mut s,
            spell,
            vec![Effect::DealDamage {
                amount: 6.into(),
                what: ObjectSelector::each(ObjectClause::creature()),
                by: None,
                excess_to_controller: true,
            }],
        );
        assert_eq!(s.life(1), 20 - expected_to_player);
        assert_eq!(s.life(0), 20);
        assert!(s.game().state.permanents[ogre].is_none());
    }
}

#[test]
fn player_counter_placements_bind_results_and_skip_empty_instructions() {
    let mut s = five_color_setup(&["Day of Judgment"]);
    let spell = move_to_hand(&mut s, "Day of Judgment");
    let gain_if_counters_put = |amount| Effect::If {
        condition: Box::new(Condition::CountersPut),
        then: vec![Effect::gain_life(amount)],
        otherwise: vec![],
    };
    let mut effects = vec![];
    for (who, amount) in [
        (PlayerSelector::EachOpponent, 0),
        (PlayerSelector::EachOpponent, -1),
        (PlayerSelector::TriggeringPlayer, 1),
    ] {
        // Seed a successful result before each no-op. It must not leak.
        effects.extend([
            Effect::put_counters(ObjectSelector::you(), CounterKind::Poison, 1),
            gain_if_counters_put(1),
            Effect::put_counters(ObjectSelector::Players(who), CounterKind::Poison, amount),
            gain_if_counters_put(10),
        ]);
    }
    resolve_spell_with(&mut s, spell, effects);
    assert_eq!(s.life(0), 23);
    assert_eq!(
        s.game().state.players[0].counters.get(CounterKind::Poison),
        3
    );
    assert_eq!(
        s.game().state.players[1].counters.get(CounterKind::Poison),
        0
    );
}

#[test]
fn counter_instructions_apply_once_to_each_player_and_permanent_in_a_union() {
    let mut s = five_color_setup(&["Day of Judgment", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let spell = move_to_hand(&mut s, "Day of Judgment");
    let creature = ObjectSelector::each(ObjectClause::creature());
    let players = ObjectSelector::Players(PlayerSelector::EachPlayer);
    let mixed = ObjectSelector::Union(vec![
        creature.clone(),
        players.clone(),
        creature,
        ObjectSelector::you(),
    ]);
    resolve_spell_with(
        &mut s,
        spell,
        vec![
            Effect::put_counters(mixed.clone(), CounterKind::Charge, 2),
            Effect::AddCounterOfEachKind { what: mixed },
            Effect::AddCounterOfEachKind { what: players },
        ],
    );
    assert_eq!(counters_of(&s, ogre, CounterKind::Charge), 3);
    for player in &s.game().state.players {
        assert_eq!(player.counters.get(CounterKind::Charge), 4);
    }
}

#[test]
fn put_counters_targets_a_player() {
    let mut s = five_color_setup(&["Day of Judgment"]);
    let spell = move_to_hand(&mut s, "Day of Judgment");
    s.game_mut().state[spell].spell_effects = vec![Effect::put_counters(
        ObjectSelector::target(TargetSpec::player()),
        CounterKind::Poison,
        2,
    )]
    .into();
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(
        s.game().state.players[0].counters.get(CounterKind::Poison),
        0
    );
    assert_eq!(
        s.game().state.players[1].counters.get(CounterKind::Poison),
        2
    );
}

#[test]
fn players_selector_for_opponent_restricts_controls_and_discards() {
    let mut s = five_color_setup(&["Day of Judgment"]);
    let plains = force_new_card_in_hand(&mut s, 1, "Plains");
    let forest = force_new_card_in_hand(&mut s, 1, "Forest");
    let spell = move_to_hand(&mut s, "Day of Judgment");
    let opponent = ObjectSelector::Players(PlayerSelector::EachOpponent);
    resolve_spell_with(
        &mut s,
        spell,
        vec![
            Effect::until_end_of_turn(opponent.clone(), Modification::CantGainLife),
            Effect::ForPlayer {
                player: PlayerSelector::EachPlayer,
                effects: vec![Effect::gain_life(1)],
            },
            Effect::ControlPlayer {
                player: PlayerSelector::EachOpponent,
                duration: PlayerControlDuration::NextTurn,
            },
            Effect::Discard {
                who: PlayerSelector::EachOpponent,
                count: 1.into(),
            },
        ],
    );
    assert_eq!((s.life(0), s.life(1)), (21, 20));
    let [control] = s.game().state.turn.player_controls.as_slice() else {
        panic!("expected one pending control");
    };
    assert_eq!(
        (control.controller, control.player, control.active),
        (PlayerId(0), PlayerId(1), false)
    );
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
    select_card(&mut s, plains);
    assert_eq!(hand(&s, 1), vec![forest]);
}

#[test]
fn players_selector_without_trigger_resolves_to_no_recipients() {
    let mut s = five_color_setup(&["Day of Judgment"]);
    let card = force_new_card_in_hand(&mut s, 0, "Plains");
    let spell = move_to_hand(&mut s, "Day of Judgment");
    let nobody = ObjectSelector::Players(PlayerSelector::TriggeringPlayer);
    assert!(nobody.needs().triggering);
    resolve_spell_with(
        &mut s,
        spell,
        vec![
            Effect::until_end_of_turn(nobody.clone(), Modification::CantGainLife),
            Effect::ControlPlayer {
                player: PlayerSelector::TriggeringPlayer,
                duration: PlayerControlDuration::NextTurn,
            },
            Effect::deal_damage(5, nobody.clone()),
            Effect::Discard {
                who: PlayerSelector::TriggeringPlayer,
                count: 1.into(),
            },
            Effect::gain_life(1),
        ],
    );
    assert_eq!((s.life(0), s.life(1)), (21, 20));
    assert!(s.game().state.turn.player_controls.is_empty());
    assert_eq!(hand(&s, 0), vec![card]);
    assert!(s.game().state.suspended_decision.is_none());
}

#[test]
fn single_player_verbs_do_nothing_unless_the_selector_names_one_player() {
    for player in [PlayerSelector::TriggeringPlayer, PlayerSelector::EachPlayer] {
        let mut s = five_color_setup(&["Day of Judgment"]);
        let spell = move_to_hand(&mut s, "Day of Judgment");
        resolve_spell_with(
            &mut s,
            spell,
            vec![
                Effect::NameAndExileFromTargetPlayer {
                    player: player.clone(),
                    count: None,
                    artifact_only: false,
                },
                Effect::RevealHandDiscardChosen {
                    player,
                    predicate: Box::new(CardPredicate::nonland()),
                    optional: false,
                },
            ],
        );
        assert!(s.game().state.suspended_decision.is_none());
    }
}

#[test]
fn each_player_chooses_over_no_players_does_nothing() {
    let mut s = five_color_setup(&["Day of Judgment"]);
    let spell = move_to_hand(&mut s, "Day of Judgment");
    resolve_spell_with(
        &mut s,
        spell,
        vec![Effect::EachPlayerChooses {
            from: ObjectSelector::Zone(ZoneType::Hand),
            own: true,
            starting_with_you: false,
            chooser: PlayerSelector::TriggeringPlayer,
            by_you: false,
            per_chooser: false,
            min: 0.into(),
            max: Some(1.into()),
            max_total_power: None,
            effects: vec![Effect::gain_life(5)],
        }],
    );
    assert_eq!((s.life(0), s.life(1)), (20, 20));
    assert!(s.game().state.suspended_decision.is_none());
}

#[test]
fn players_selector_discards_bind_this_way_without_exporting_nested_choice_results() {
    let field = |name| (TokenKind::Text as u16, name_value(name));
    let binding = [
        field("bind result"),
        (
            TokenKind::Variant as u16,
            name_value("EventBinding::ThisWay"),
        ),
    ];
    for direct in [true, false] {
        let mut s = five_color_setup(&["Day of Judgment"]);
        // The first player has fewer cards than the discard count.
        let plains = force_new_card_in_hand(&mut s, 0, "Plains");
        let forest = force_new_card_in_hand(&mut s, 1, "Forest");
        let island = force_new_card_in_hand(&mut s, 1, "Island");
        let swamp = force_new_card_in_hand(&mut s, 1, "Swamp");
        let spell = move_to_hand(&mut s, "Day of Judgment");
        let discard = if direct {
            Effect::Discard {
                who: PlayerSelector::EachPlayer,
                count: 2.into(),
            }
        } else {
            Effect::EachPlayerChooses {
                from: ObjectSelector::Zone(ZoneType::Hand),
                own: true,
                starting_with_you: false,
                chooser: PlayerSelector::EachPlayer,
                by_you: false,
                per_chooser: false,
                min: 2.into(),
                max: Some(2.into()),
                max_total_power: None,
                effects: vec![Effect::DiscardCards {
                    what: ObjectSelector::Selected,
                }],
            }
        };
        resolve_spell_with(
            &mut s,
            spell,
            vec![
                discard,
                Effect::gain_life(ObjectSelector::CardsThisWay.count()),
            ],
        );
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
        let frames = s.game().continuation_frames(PlayerId(1));
        let selection = frames
            .iter()
            .find(|frame| frame.effect_execution.contains(&field("selection limits")))
            .unwrap();
        assert_eq!(
            selection
                .effect_execution
                .windows(binding.len())
                .any(|tokens| tokens == binding),
            direct,
        );
        select_card(&mut s, forest);
        assert_eq!(hand(&s, 0), vec![plains]);
        s.assert_zone_size(1, ZoneType::Hand, 3);
        select_card(&mut s, island);
        s.assert_zone_size(0, ZoneType::Hand, 0);
        assert_eq!(hand(&s, 1), vec![swamp]);
        assert_eq!(s.life(0), if direct { 23 } else { 20 });
    }
}

#[test]
fn cr_609_3_discard_and_library_moves_do_as_much_as_possible() {
    let mut s = five_color_setup(&["Day of Judgment"]);
    let only_card = move_from_library(&mut s, 0, "Mountain", ZoneType::Hand);
    let spell = move_to_hand(&mut s, "Day of Judgment");
    resolve_spell_with(
        &mut s,
        spell,
        vec![Effect::Discard {
            who: PlayerSelector::You,
            count: 2.into(),
        }],
    );
    if s.action_space().kind == ActionSpaceKind::Discard {
        select_card(&mut s, only_card);
    }
    assert_eq!(zone_of(&s, only_card), Some(ZoneType::Graveyard));
    s.assert_zone_size(0, ZoneType::Hand, 0);

    // Keep the second spell and precisely one card in the library.
    let spell = move_from_library(&mut s, 0, "Day of Judgment", ZoneType::Hand);
    let cards = library(&s, 0);
    let (only_card, rest) = cards.split_first().unwrap();
    for &card in rest {
        move_card(&mut s, card, ZoneType::Exile);
    }
    resolve_spell_with(
        &mut s,
        spell,
        vec![Effect::move_to(
            ObjectSelector::LibraryTop(Box::new(2.into())),
            ZoneType::Graveyard,
        )],
    );
    assert_eq!(zone_of(&s, *only_card), Some(ZoneType::Graveyard));
    s.assert_zone_size(0, ZoneType::Library, 0);
    assert!(!s.game().is_game_over());
}

#[test]
fn cr_122_5_and_609_3_move_counters() {
    let mut s = five_color_setup(&["Day of Judgment", "Gray Ogre", "Runeclaw Bear"]);
    let source = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let dest = s.force_permanent_on_battlefield(0, "Runeclaw Bear");
    let source_obj = card_of(&s, source);
    let dest_obj = card_of(&s, dest);

    // Watch LastCounterRemoved on source and PutsCountersOn on dest.
    s.game_mut().state[source_obj]
        .abilities
        .push(Ability::Triggered {
            condition: TriggerCondition::LastCounterRemoved {
                subject: TriggerSubject::This,
                kind: CounterKind::PlusOnePlusOne,
            },
            intervening_if: None,
            program: vec![Effect::gain_life(5)].into(),
        });
    s.game_mut().state[dest_obj]
        .abilities
        .push(Ability::Triggered {
            condition: TriggerCondition::PutsCountersOn {
                first_this_turn: false,
                who: Actor::AnyPlayer,
                kind: Some(CounterKind::PlusOnePlusOne),
                subject: TriggerSubject::This,
                players: false,
                per: managym::state::ability::Per::Object,
            },
            intervening_if: None,
            program: vec![Effect::gain_life(3)].into(),
        });
    s.game_mut().state.permanents[source]
        .as_mut()
        .unwrap()
        .change_counters(CounterKind::PlusOnePlusOne, 2);
    s.game_mut().scenario_refresh_priority().unwrap();

    // Moving onto the same permanent does nothing (CR 122.5): no triggers, no counter history.
    let mut same = s.clone();
    let spell = move_to_hand(&mut same, "Day of Judgment");
    same.game_mut().state[spell].spell_effects = vec![Effect::MoveCounters {
        from: ObjectSelector::target(TargetSpec::creature()),
        to: ObjectSelector::target(TargetSpec::creature()),
        kind: Some(CounterKind::PlusOnePlusOne),
        count: 2.into(),
    }]
    .into();
    cast_card(&mut same, spell);
    assert!(same.choose_target(Target::Permanent(source)));
    spend_colorless(&mut same);
    settle(&mut same);
    assert_eq!(counters(&same, source), 2);
    same.assert_life(0, 20);
    assert!(!same
        .game()
        .state
        .turn
        .put_counter_on(PlayerId(0), source_obj, None));

    // Moving more counters than available moves all available (CR 609.3), applies
    // ModifyCounters replacement on placement, fires both removal & placement triggers,
    // and records counters_put_this_turn on the recipient (CR 122.6).
    let mut clamped = s.clone();
    clamped.game_mut().state[dest_obj].replacement_effects.push(
        ReplacementEffect::ModifyCounters {
            controlled_by: Actor::You,
            kind: Some(CounterKind::PlusOnePlusOne),
            predicate: CardPredicate::creature(),
            multiplier: 2,
            additional: 0,
            effects_only: true,
            who: Actor::AnyPlayer,
        },
    );
    let spell = move_to_hand(&mut clamped, "Day of Judgment");
    clamped.game_mut().state[spell].spell_effects = vec![Effect::MoveCounters {
        from: ObjectSelector::each_you_control(CardPredicate::subtype("Ogre")),
        to: ObjectSelector::each_you_control(CardPredicate::subtype("Bear")),
        kind: Some(CounterKind::PlusOnePlusOne),
        count: 5.into(),
    }]
    .into();
    cast_card(&mut clamped, spell);
    spend_colorless(&mut clamped);
    settle(&mut clamped);
    assert_eq!(counters(&clamped, source), 0);
    // 2 removed from source, doubled to 4 placed on dest.
    assert_eq!(counters(&clamped, dest), 4);
    // Both LastCounterRemoved (+5) and PutsCountersOn (+3) fired.
    clamped.assert_life(0, 28);
    assert!(clamped.game().state.turn.put_counter_on(
        PlayerId(0),
        dest_obj,
        Some(CounterKind::PlusOnePlusOne),
    ));
    assert!(clamped
        .game()
        .state
        .turn
        .put_counter_on(PlayerId(0), dest_obj, None));
    assert!(!clamped.game().state.turn.put_counter_on(
        PlayerId(0),
        dest_obj,
        Some(CounterKind::Lore)
    ));

    // Moving 0 available counters does nothing and fires no triggers.
    let mut empty = s.clone();
    empty.game_mut().state.permanents[source]
        .as_mut()
        .unwrap()
        .change_counters(CounterKind::PlusOnePlusOne, -2);
    let spell = move_to_hand(&mut empty, "Day of Judgment");
    empty.game_mut().state[spell].spell_effects = vec![Effect::MoveCounters {
        from: ObjectSelector::each_you_control(CardPredicate::subtype("Ogre")),
        to: ObjectSelector::each_you_control(CardPredicate::subtype("Bear")),
        kind: Some(CounterKind::PlusOnePlusOne),
        count: 2.into(),
    }]
    .into();
    cast_card(&mut empty, spell);
    spend_colorless(&mut empty);
    settle(&mut empty);
    assert_eq!(counters(&empty, dest), 0);
    empty.assert_life(0, 20);
    assert!(!empty
        .game()
        .state
        .turn
        .put_counter_on(PlayerId(0), dest_obj, None));
}

#[test]
fn cr_701_9a_only_a_card_in_a_hand_can_be_discarded() {
    let mut s = five_color_setup(&["Day of Judgment", "Gray Ogre"]);
    let bears = move_from_library(&mut s, 0, "Gray Ogre", ZoneType::Battlefield);
    let spell = move_to_hand(&mut s, "Day of Judgment");
    resolve_spell_with(
        &mut s,
        spell,
        vec![Effect::DiscardCards {
            what: ObjectSelector::each(ObjectClause::permanent(CardPredicate::creature())),
        }],
    );
    assert!(s
        .game()
        .state
        .zones
        .contains(bears, ZoneType::Battlefield, PlayerId(0)));
    s.assert_zone_size(0, ZoneType::Graveyard, 1);
}
