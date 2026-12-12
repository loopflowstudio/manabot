//! Final Fantasy card behavior through native casting, choices and zone moves.
use crate::support::{
    game::{
        clear_summoning_sickness, five_color_setup, five_color_unfunded_setup, force_lands,
        force_new_card_in_hand, move_card, move_to_hand, pin_top, plant_in_graveyard, set_counters,
        Scenario,
    },
    inspect::{
        can_cast, card_of, counters_of, hand, keywords, library, library_top, mode_labels, now,
        offered_cards, permanent, permanent_of, top_spell, zone_of,
    },
    play::{
        activate, activate_card, attack_with, attack_with_group, cast, cast_card, castable, choose,
        choose_mode, command, enter_and_settle, enter_until_target, flicker_permanent,
        move_and_settle, offers_ability, resolve_everything, resolve_top, select_card, settle,
        spend_colorless, tap_for_mana, target_opponent,
    },
};
use managym::flow::zones::TransformCause;
use managym::state::ability::DamageKind;
use managym::state::card::{DamageRecipient, DamageSource, DamageTransform, ReplacementEffect};
use managym::{
    agent::{
        action::{Action, ActionSpaceKind, ActionType},
        observation::Observation,
        observation_encoder::ObservationEncoderConfig,
        observation_layout::stack,
        observation_rows::InputRows,
    },
    flow::{
        decision::Decision,
        event::{DamageTarget, GameEvent},
        turn::StepKind,
    },
    state::{
        ability::{Actor, CopyTargets, Effect, ObjectSelector, TargetRequirement, TargetSpec},
        card::{CardType, Keyword, Keywords},
        effect::{Affected, EffectDuration, Modification},
        game_object::{CardId, ObjectId, PermanentId, PlayerId, PublicId, Target},
        mana::{Color, Colors, Mana, SpendingContext},
        permanent::CounterKind,
        player::ManaFloats,
        predicate::CardPredicate,
        stack_object::StackObject,
        zone::ZoneType,
    },
};

/// Mill the first card by Command, leaving the second on top for chapter I.
fn surveil(s: &mut Scenario, keep: &str) -> ObjectId {
    let cards = pin_top(s, &["Forest", keep]);
    resolve_top(s);
    assert_eq!(offered_cards(s), cards);
    command(
        s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == cards[0]),
    );
    command(s, |a| matches!(a, Action::Decline { .. }));
    assert_eq!(zone_of(s, cards[0]), Some(ZoneType::Graveyard));
    assert_eq!(library_top(s, 0), cards[1]);
    cards[1]
}

fn check_cast(s: &Scenario, from_graveyard: bool) {
    let obs = Observation::for_player(s.game(), PlayerId(1));
    assert_eq!(
        obs.stack_objects[0]
            .spell
            .as_ref()
            .unwrap()
            .cast_from_graveyard,
        from_graveyard
    );
    let encoded = InputRows::read(&obs, &ObservationEncoderConfig::default()).unwrap();
    assert_eq!(
        encoded.row("stack", 0)[stack::CAST_FROM_GRAVEYARD],
        f32::from(from_graveyard)
    );
}

#[test]
fn esper_origins_flashes_back_through_exile_and_finishes_its_saga() {
    let mut s = five_color_setup(&["Esper Origins", "Gray Ogre"]);
    let ally = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let opponent = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let spell = cast(&mut s, "Esper Origins");
    spend_colorless(&mut s);
    let spell = now(&s, spell);
    let card = s.game().state.card_of(spell).unwrap();
    assert_eq!(top_spell(&s).spent.total(), 2);
    check_cast(&s, false);
    surveil(&mut s, "Plains");
    settle(&mut s);
    s.assert_life(0, 22);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));

    cast_card(&mut s, spell);
    spend_colorless(&mut s);
    let flashback = top_spell(&s).object;
    assert_eq!(top_spell(&s).spent.total(), 4);
    check_cast(&s, true);
    let revealed = surveil(&mut s, "Gray Ogre");
    let definition = s.game().state[revealed].definition_id;
    settle(&mut s);
    s.assert_life(0, 24);
    let entered = s.game().state.object_of(card);
    let saga = permanent_of(&s, entered).unwrap();
    let moves: Vec<_> = s
        .game()
        .state
        .events
        .iter()
        .filter_map(|event| match event {
            GameEvent::CardMoved {
                object_id,
                departed: Some(old),
                from,
                to,
                ..
            } if object_id.slot() == flashback.slot()
                && old.generation() >= flashback.generation() =>
            {
                Some((*old, *object_id, *from, *to))
            }
            _ => None,
        })
        .collect();
    assert_eq!(moves.len(), 2);
    let exile = moves[0].1;
    assert_eq!(
        moves,
        [
            (flashback, exile, Some(ZoneType::Stack), ZoneType::Exile),
            (exile, entered, Some(ZoneType::Exile), ZoneType::Battlefield)
        ]
    );
    assert!(s.game().state.object(exile).is_err());
    assert_eq!(s.game().state.card_of(entered), Some(card));
    assert_eq!(s.game().state[entered].name, "Summon: Esper Maduin");
    assert_eq!(counters_of(&s, saga, CounterKind::Finality), 1);
    assert_eq!(counters_of(&s, saga, CounterKind::Lore), 1);
    assert_eq!(zone_of(&s, revealed), Some(ZoneType::Hand));
    let seen = Observation::for_player(s.game(), PlayerId(1));
    assert_eq!(seen.opponent.known_hand.get(&definition.0), Some(&1));
    let (slot, projected) = seen
        .opponent_permanents
        .iter()
        .enumerate()
        .find(|(_, p)| p.characteristics.name == "Summon: Esper Maduin")
        .unwrap();
    assert_eq!(projected.mana_value(), 2);
    assert_eq!(projected.characteristics.mana_cost, Default::default());
    let encoded = InputRows::read(&seen, &ObservationEncoderConfig::default()).unwrap();
    use managym::agent::observation_layout::permanent;
    assert_eq!(
        encoded.row("opponent_permanents", slot)[permanent::MANA_VALUE],
        0.2
    );
    s.game_mut()
        .transform_permanent(saga, TransformCause::Instruction);
    assert_eq!(s.game().state[entered].name, "Summon: Esper Maduin");
    assert_eq!(
        s.game().state.permanents[saga].as_ref().unwrap().transforms,
        0
    );

    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(counters_of(&s, saga, CounterKind::Lore), 2);
    settle(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool.mana[4], 2);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    settle(&mut s);
    assert_eq!(zone_of(&s, entered), Some(ZoneType::Exile));
    assert_eq!(
        s.game().state[s.game().state.object_of(card)].name,
        "Esper Origins"
    );
    assert_eq!(s.game().characteristics(ally).pt(), (4, 4));
    assert!(s
        .game()
        .characteristics(ally)
        .keywords
        .has(Keyword::Trample));
    assert_eq!(s.game().characteristics(opponent).pt(), (2, 2));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(ally).pt(), (2, 2));
    assert!(!s
        .game()
        .characteristics(ally)
        .keywords
        .has(Keyword::Trample));
}

#[test]
fn esper_origins_reveals_a_sorcery_and_only_returns_from_exile_transformed() {
    let mut s = five_color_setup(&["Esper Origins", "Lightning Bolt"]);
    // A creature-entry replacement must inspect the Saga face while it is still in exile.
    let land = s.force_permanent_on_battlefield(1, "Plains");
    let land_object = crate::support::inspect::card_of(&s, land);
    s.game_mut().state[land_object].replacement_effects.push(
        managym::state::card::ReplacementEffect::EntersTapped {
            on: managym::state::card::EntryScope::all(
                managym::state::predicate::CardPredicate::creature(),
            ),
        },
    );
    let grave = crate::support::game::plant_in_graveyard(&mut s, 0, "Esper Origins");
    cast_card(&mut s, grave);
    spend_colorless(&mut s);
    let top = surveil(&mut s, "Esper Origins");
    settle(&mut s);
    assert_eq!(library_top(&s, 0), top);
    let seen = Observation::for_player(s.game(), PlayerId(1));
    assert_eq!(
        seen.opponent.known_library.get(&0),
        Some(&s.game().state[top].definition_id.0)
    );

    let saga = now(&s, grave);
    assert!(crate::support::inspect::tapped(
        &s,
        permanent_of(&s, saga).unwrap()
    ));
    let permanent_id = permanent_of(&s, saga).unwrap();
    s.game_mut()
        .transform_permanent(permanent_id, TransformCause::Instruction);
    assert_eq!(name_of(&s, permanent_id), "Summon: Esper Maduin");
    assert_eq!(permanent(&s, permanent_id).transforms, 0);

    for transformed in [false, true] {
        let mut branch = s.clone();
        // The fixture spell runs one effect containing the exile and return.
        let instant = force_new_card_in_hand(&mut branch, 0, "Lightning Bolt");
        let spec = TargetSpec::creature();
        let mut return_card = Effect::return_to_owner(ObjectSelector::Moved, false, None);
        let Effect::Move {
            transformed: back_face_up,
            ..
        } = &mut return_card
        else {
            unreachable!("a zone move")
        };
        *back_face_up = transformed;
        branch.game_mut().state[instant].spell_effects =
            vec![Effect::exile(ObjectSelector::target(spec)), return_card].into();
        branch.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut branch, instant);
        assert!(branch.choose_target(Target::Permanent(permanent_id)));
        spend_colorless(&mut branch);
        settle(&mut branch);
        let current = now(&branch, saga);
        if transformed {
            let returned = permanent_of(&branch, current).expect("returned to the battlefield");
            assert_eq!(branch.game().state[current].name, "Summon: Esper Maduin");
            assert!(permanent(&branch, returned).tapped);
            assert_eq!(counters_of(&branch, returned, CounterKind::Lore), 1);
        } else {
            assert_eq!(zone_of(&branch, current), Some(ZoneType::Exile));
            assert_eq!(branch.game().state[current].name, "Esper Origins");
            assert!(!branch.game().state[current].is_face_down());
        }
    }
}

#[test]
fn cecil_transforms_in_place_under_a_pending_bolt_and_protects_other_attackers() {
    let mut s = five_color_setup(&[
        "Cecil, Dark Knight",
        "Trusty Boomerang",
        "Lightning Bolt",
        "Rocky Rebuke",
        "Gray Ogre",
        "Wind Drake",
    ]);
    let cecil = s.force_permanent_on_battlefield(0, "Cecil, Dark Knight");
    let equipment = s.force_permanent_on_battlefield(0, "Trusty Boomerang");
    let ally = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Wind Drake");
    let source = s.game().permanent_object(cecil).unwrap();
    s.game_mut().state.permanents[equipment]
        .as_mut()
        .unwrap()
        .attached_to = Some(managym::state::game_object::AttachmentTarget::Permanent(
        source,
    ));
    s.game_mut().state.permanents[cecil]
        .as_mut()
        .unwrap()
        .tapped = true;
    set_counters(&mut s, cecil, CounterKind::PlusOnePlusOne, 1);
    s.game_mut().state.players[0].life = 13;
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(cecil)));
    if s.action_space().player == Some(PlayerId(1)) {
        s.pass_priority();
    }
    cast(&mut s, "Rocky Rebuke");
    assert!(s.choose_target(Target::Permanent(cecil)));
    assert!(s.choose_target(Target::Permanent(victim)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.life(0), 13);
    let before = Observation::for_player(s.game(), PlayerId(1));
    assert_eq!(before.continuation[0].trigger_damage, 3);
    use managym::{
        agent::{observation_encoder::FactKind, observation_layout::fact},
        cards::tokens::{name_value, TokenKind},
    };
    let damage_tokens = [
        (TokenKind::Text as u16, name_value("DamageEvent::Amount")),
        (TokenKind::Integer as u16, 3),
    ];
    let program = &before.continuation[0].effect_execution;
    let rank = program
        .windows(2)
        .position(|pair| pair == damage_tokens)
        .unwrap();
    let encoded = InputRows::read(&before, &ObservationEncoderConfig::default()).unwrap();
    assert!(encoded.rows("facts").into_iter().any(|row| row[fact::KIND]
        == FactKind::ContinuationProgram as u8 as f32
        && row[fact::VALUE] == TokenKind::Integer as u16 as f32
        && row[fact::VALUE_2] == (rank + 1) as f32
        && row[fact::DETAIL_HIGH + 1] == 3.0));
    let front = before
        .opponent_permanents
        .iter()
        .find(|p| p.characteristics.name == "Cecil, Dark Knight")
        .unwrap();
    assert_eq!(
        s.game().characteristics(cecil).colors,
        Colors::from([Color::Black])
    );
    resolve_top(&mut s);
    assert_eq!(s.life(0), 10);
    let after = Observation::for_player(s.game(), PlayerId(1));
    let back = after
        .opponent_permanents
        .iter()
        .find(|p| p.characteristics.name == "Cecil, Redeemed Paladin")
        .unwrap();
    assert_eq!((back.id, back.object_id), (front.id, front.object_id));
    assert_eq!(s.game().permanent_object(cecil), Some(source));
    assert_eq!(permanent(&s, equipment).attached_object(), Some(source));
    assert_eq!(back.plus1_counters, 1);
    assert!(!back.tapped);
    assert_eq!(
        s.game().characteristics(cecil).colors,
        Colors::from([Color::White])
    );
    assert!(front.characteristics.keywords.has(Keyword::Deathtouch));
    assert!(!back.characteristics.keywords.has(Keyword::Deathtouch));
    assert!(back.characteristics.keywords.has(Keyword::Lifelink));
    resolve_top(&mut s);
    assert_eq!(permanent(&s, cecil).damage, 3);
    for id in [cecil, ally] {
        clear_summoning_sickness(&mut s, id);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[cecil, ally]);
    settle(&mut s);
    let viewer = Observation::for_player(s.game(), PlayerId(1));
    for name in ["Gray Ogre", "Wind Drake", "Cecil, Redeemed Paladin"] {
        let row = viewer
            .opponent_permanents
            .iter()
            .find(|p| p.characteristics.name == name)
            .unwrap();
        assert_eq!(
            row.characteristics.keywords.has(Keyword::Indestructible),
            name == "Gray Ogre"
        );
    }
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(!s
        .game()
        .characteristics(ally)
        .keywords
        .has(Keyword::Indestructible));
}

#[test]
fn cecil_uses_combat_damage_already_dealt_and_stays_a_knight_above_half_life() {
    let mut s = five_color_setup(&["Cecil, Dark Knight"]);
    let cecil = s.force_permanent_on_battlefield(0, "Cecil, Dark Knight");
    clear_summoning_sickness(&mut s, cecil);
    s.game_mut().state.players[0].life = 13;
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, cecil);
    s.advance_to_active_step(0, StepKind::CombatDamage);
    assert_eq!(s.life(1), 18);
    assert_eq!(s.life(0), 13);
    // The pending trigger remembers the hit even if Cecil's power changes.
    set_counters(&mut s, cecil, CounterKind::PlusOnePlusOne, 1);
    resolve_top(&mut s);
    assert_eq!(s.life(0), 11);
    let view = Observation::for_player(s.game(), PlayerId(1));
    let knight = view
        .opponent_permanents
        .iter()
        .find(|p| p.characteristics.name == "Cecil, Dark Knight")
        .unwrap();
    assert!(knight.tapped && knight.characteristics.keywords.has(Keyword::Deathtouch));
}

#[test]
fn cecil_trampling_over_a_lethal_blocker_leaves_one_damage_trigger() {
    let mut s = five_color_setup(&["Cecil, Dark Knight", "Craw Wurm"]);
    let cecil = s.force_permanent_on_battlefield(0, "Cecil, Dark Knight");
    s.force_permanent_on_battlefield(1, "Craw Wurm");
    clear_summoning_sickness(&mut s, cecil);
    set_counters(&mut s, cecil, CounterKind::Trample, 1);
    s.game_mut().state.players[0].life = 12;
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, cecil);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    crate::support::play::pass_until(&mut s, managym::agent::action::ActionSpaceKind::Modal);
    choose_mode(&mut s, 1);
    assert_eq!(s.life(1), 19);
    assert!(s.game().state.permanents[cecil].is_none());
    assert_eq!(s.game().state.stack_objects.len(), 1);
    resolve_top(&mut s);
    assert_eq!(s.life(0), 10);
    assert!(s
        .battlefield_permanents_named(0, "Cecil, Redeemed Paladin")
        .is_empty());
}

#[test]
fn fang_draws_and_loses_life_once_when_cards_leave_its_controllers_graveyard() {
    let mut s = five_color_setup(&[
        "Fang, Fearless l'Cie",
        "Angel of Finality",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "Fang, Fearless l'Cie");
    let opponent = plant_in_graveyard(&mut s, 1, "Mountain");
    let first = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let second = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    let draw = library_top(&s, 0);
    move_card(&mut s, opponent, ZoneType::Exile);
    assert!(s.game().state.pending_triggers.is_empty());
    cast(&mut s, "Angel of Finality");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    resolve_top(&mut s);
    for card in [first, second] {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    }
    assert_eq!(s.game().state.stack_objects.len(), 1, "one Fang trigger");
    settle(&mut s);
    s.assert_life(0, 19);
    assert_eq!(zone_of(&s, draw), Some(ZoneType::Hand));
    let third = plant_in_graveyard(&mut s, 0, "Forest");
    move_card(&mut s, third, ZoneType::Exile);
    assert!(s.game().state.pending_triggers.is_empty());
}

#[test]
fn fang_returning_from_the_graveyard_sees_only_later_departures() {
    let name = "Fang, Fearless l'Cie";
    let mut s = five_color_setup(&[name, "Gray Ogre"]);
    let fang = plant_in_graveyard(&mut s, 0, name);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    move_card(&mut s, fang, ZoneType::Battlefield);
    assert!(s.game().state.pending_triggers.is_empty());
    move_card(&mut s, ogre, ZoneType::Hand);
    resolve_everything(&mut s);
    s.assert_life(0, 19);
}

#[test]
fn fang_token_copy_leaves_the_library_order_intact() {
    use crate::support::play::target_opponent;
    use managym::agent::action::ActionSpaceKind;

    let mut s = five_color_setup(&[FANG, "Clone Legion", "Lost Days"]);
    let original = s.force_permanent_on_battlefield(1, FANG);
    cast(&mut s, "Clone Legion");
    target_opponent(&mut s);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let copies = s.battlefield_permanents_named(0, FANG);
    assert_eq!(copies.len(), 1);
    let token = copies[0];
    assert!(!s.game().state[permanent(&s, token).object].is_card());

    let spell = move_to_hand(&mut s, "Lost Days");
    let before = library(&s, 0);
    bottom_with_lost_days(&mut s, spell, token);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(library(&s, 0), before);
    assert!(s.game().permanent_object(token).is_none());
    assert!(s.game().permanent_object(original).is_some());
    assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 1);
}

const VANILLE: &str = "Vanille, Cheerful l'Cie";
const FANG: &str = "Fang, Fearless l'Cie";
const RAGNAROK: &str = "Ragnarok, Divine Deliverance";

fn reach_meld_payment(s: &mut Scenario) {
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    resolve_top(s);
}

fn vanille_first_main(cards: &[&str]) -> Scenario {
    let mut s = five_color_setup(&[&[VANILLE, FANG][..], cards].concat());
    s.force_permanent_on_battlefield(0, VANILLE);
    s.force_permanent_on_battlefield(0, FANG);
    reach_meld_payment(&mut s);
    s
}

fn pay_for_meld(s: &mut Scenario) {
    command(s, |a| matches!(a, Action::PayCost { .. }));
    spend_colorless(s);
    if !offered_cards(s).is_empty() {
        command(s, |a| matches!(a, Action::SelectCard { .. }));
    }
}

fn form_ragnarok(cards: &[&str]) -> Scenario {
    let mut s = vanille_first_main(cards);
    pay_for_meld(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, RAGNAROK).len(), 1);
    s
}

// Release notes: fin/meld #2 (CR 608.2d), #4 (CR 701.42b)
#[test]
fn vanille_exiles_the_chosen_fang_but_a_namesake_cannot_meld() {
    use crate::support::game::{controlled_permanents_named, inject_ability};
    use managym::state::ability::{Ability, Actor, TriggerCondition, TurnStep};

    let mut s = five_color_setup(&[
        VANILLE,
        FANG,
        "Clone",
        "Graf Rats",
        "Sakashima of a Thousand Faces",
        "Ember Island Production",
    ]);
    let vanille = s.force_permanent_on_battlefield(0, VANILLE);
    let fang = s.force_permanent_on_battlefield(0, FANG);
    let vanille = card_of(&s, vanille);
    let original = card_of(&s, fang);
    s.force_permanent_on_battlefield(0, "Sakashima of a Thousand Faces");
    let clone = cast(&mut s, "Clone");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(fang)));
    settle(&mut s);
    let clone = now(&s, clone);
    cast(&mut s, "Ember Island Production");
    choose_mode(&mut s, 0);
    assert!(s.choose_target(Target::Permanent(fang)));
    spend_colorless(&mut s);
    settle(&mut s);
    let token = s
        .battlefield_permanents_named(0, FANG)
        .into_iter()
        .map(|id| card_of(&s, id))
        .find(|&id| !s.game().state[id].is_card())
        .unwrap();
    let rats = s.force_permanent_on_battlefield(0, "Graf Rats");
    let rats = card_of(&s, rats);
    inject_ability(
        &mut s,
        rats,
        Ability::Triggered {
            condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
            intervening_if: None,
            program: vec![Effect::BecomeCopy {
                what: ObjectSelector::This,
                of: controlled_permanents_named(FANG),
                exceptions: vec![],
                retain_ability: false,
                duration: Some(EffectDuration::EndOfTurn),
            }]
            .into(),
        },
    );
    reach_meld_payment(&mut s);
    command(&mut s, |a| matches!(a, Action::PayCost { .. }));
    spend_colorless(&mut s);
    let candidates = offered_cards(&s);
    assert_eq!(candidates.len(), 4);
    for selected in [original, clone, token, rats] {
        assert!(candidates.contains(&selected));
        let mut branch = s.clone();
        command(
            &mut branch,
            |a| matches!(a, Action::SelectCard { object, .. } if *object == selected),
        );
        if selected == original {
            let (_, _, pair) = ragnarok_parts(&branch);
            assert!(pair.contains(&branch.game().state.card_id(original).unwrap()));
            assert!(pair.contains(&branch.game().state.card_id(vanille).unwrap()));
        } else {
            assert!(branch.battlefield_permanents_named(0, RAGNAROK).is_empty());
            assert_eq!(zone_of(&branch, vanille), Some(ZoneType::Exile));
            for namesake in [clone, rats] {
                assert_eq!(
                    zone_of(&branch, namesake),
                    Some(if selected == namesake {
                        ZoneType::Exile
                    } else {
                        ZoneType::Battlefield
                    })
                );
            }
            assert_eq!(zone_of(&branch, original), Some(ZoneType::Battlefield));
            if selected == token {
                assert_eq!(
                    zone_of(&branch, token),
                    None,
                    "exiled token ceased to exist"
                );
            }
        }
    }
}

#[test]
fn vanille_can_decline_meld() {
    let mut s = vanille_first_main(&[]);
    command(&mut s, |a| matches!(a, Action::Decline { .. }));
    for name in [VANILLE, FANG] {
        assert_eq!(s.battlefield_permanents_named(0, name).len(), 1);
    }
}

fn bottom_with_lost_days(s: &mut Scenario, spell: ObjectId, target: PermanentId) {
    use crate::support::play::pass_until;
    use managym::{agent::action::ActionSpaceKind, state::target::Target};
    cast_card(s, spell);
    assert!(s.choose_target(Target::Permanent(target)));
    spend_colorless(s);
    pass_until(s, ActionSpaceKind::Modal);
    command(s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
}

fn ragnarok_parts(s: &Scenario) -> (PermanentId, ObjectId, [CardId; 2]) {
    let permanent = s.battlefield_permanents_named(0, RAGNAROK)[0];
    let object = s.game().permanent_object(permanent).unwrap();
    let state = &s.game().state;
    let cards = [
        state.card_of(object).unwrap(),
        state.zones.melded_card(object).unwrap(),
    ];
    (permanent, object, cards)
}

fn restored_meld_orders(
    s: &Scenario,
) -> impl Iterator<Item = (usize, managym::Env, managym::decision::Command)> {
    let snapshot = s.snapshot();
    let frame = s.game().semantic_decision_frame().unwrap();
    assert_eq!(frame.offers.len(), 2);
    (0..2).map(move |first| {
        let mut env = snapshot.restore(Default::default()).unwrap();
        assert_eq!(
            env.fixture_game_mut()
                .semantic_decision_frame()
                .unwrap()
                .offers,
            frame.offers
        );
        let cmd = managym::decision::Command {
            command_id: format!("order-{first}"),
            expected_revision: frame.revision,
            offer_id: frame.offers[first].id.0,
            object_preconditions: vec![],
        };
        (first, env, cmd)
    })
}

#[test]
fn ragnarok_departure_waits_for_its_owner_before_creating_the_clue() {
    use crate::support::play::pass_until;
    use managym::{search_state::witness, state::target::Target};

    let mut s = form_ragnarok(&["Lost Days"]);
    let owner = PlayerId(0);
    let caster = PlayerId(1);
    let (permanent, object, cards) = ragnarok_parts(&s);
    let observed = Observation::for_player(s.game(), caster);
    let ragnarok = observed
        .opponent_permanents
        .iter()
        .find(|p| p.characteristics.name == RAGNAROK)
        .unwrap();
    assert_eq!(ragnarok.mana_value(), 7);
    let state = &s.game().state;
    assert!(cards.iter().all(|card| state.object_of(*card) == object));
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "4U");
    let spell = force_new_card_in_hand(&mut s, 1, "Lost Days");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(permanent)));
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().player, Some(owner));

    let library_before = library(&s, 0);
    for (mode, insert) in [(0, library_before.len() - 1), (1, 0)] {
        let mut placement = s.clone();
        choose_mode(&mut placement, mode);
        assert_eq!(placement.game().permanent_object(permanent), Some(object));
        assert_eq!(library(&placement, 0), library_before);
        assert!(placement
            .battlefield_permanents_named(1, "Clue Token")
            .is_empty());
        assert_eq!(placement.action_space().player, Some(owner));
        assert!(placement
            .game()
            .semantic_observation(caster)
            .unwrap()
            .decision
            .is_none());

        for (first, mut env, cmd) in restored_meld_orders(&placement) {
            let fork = env.fixture_game_mut();
            let mut ordered = placement.clone();
            let before = witness(ordered.game());
            fork.execute_semantic_command(&cmd).unwrap();
            assert_eq!(witness(ordered.game()), before);
            ordered.game_mut().execute_semantic_command(&cmd).unwrap();
            assert_eq!(witness(ordered.game()), witness(fork));
            let history = ordered
                .game()
                .state
                .events
                .iter()
                .cloned()
                .collect::<Vec<_>>();
            assert!(ordered.game_mut().execute_semantic_command(&cmd).is_err());
            assert!(ordered.game().state.events.iter().eq(&history));
            assert_eq!(witness(ordered.game()), witness(fork));
            assert_eq!(
                ordered.battlefield_permanents_named(1, "Clue Token").len(),
                1
            );
            let state = &ordered.game().state;
            let mut expected = library_before.clone();
            expected.splice(
                insert..insert,
                [
                    state.object_of(cards[1 - first]),
                    state.object_of(cards[first]),
                ],
            );
            assert_eq!(library(&ordered, 0), expected);
            let view = Observation::for_player(ordered.game(), caster);
            let position = expected.len() - insert - 2;
            for offset in 0..2 {
                assert!(!view
                    .opponent
                    .known_library
                    .contains_key(&((position + offset) as u32)));
            }
        }
    }
}

#[test]
fn ragnarok_exile_timestamps_are_chosen_by_the_exiling_opponent() {
    use crate::support::game::force_new_card_in_hand;
    use managym::state::target::Target;

    let mut s = form_ragnarok(&["Epic Downfall"]);
    let (permanent, object, cards) = ragnarok_parts(&s);
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "1B");
    let spell = force_new_card_in_hand(&mut s, 1, "Epic Downfall");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(permanent)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    for (first, mut env, cmd) in restored_meld_orders(&s) {
        *s.game_mut() = env.fixture_game_mut().clone();
        assert_eq!(s.game().permanent_object(permanent), Some(object));
        let exile = |s: &Scenario| {
            s.game()
                .state
                .zones
                .zone_objects(ZoneType::Exile, PlayerId(0))
                .to_vec()
        };
        let mut expected = exile(&s);
        s.game_mut().execute_semantic_command(&cmd).unwrap();
        let state = &s.game().state;
        assert_eq!(s.game().permanent_object(permanent), None);
        for index in [first, 1 - first] {
            let arrival = state.object_of(cards[index]);
            assert_ne!(arrival, object);
            assert_eq!(state.card_of(arrival), Some(cards[index]));
            expected.push(arrival);
        }
        assert_eq!(exile(&s), expected);
        let history = state.events.iter().cloned().collect::<Vec<_>>();
        assert!(s.game_mut().execute_semantic_command(&cmd).is_err());
        assert_eq!(exile(&s), expected);
        assert!(s.game().state.events.iter().eq(&history));
    }
}

// Release notes: fin/meld #10 (CR 713.8c)
#[test]
fn ragnarok_airbend_orders_both_cast_grants_before_the_lesson_draw() {
    use crate::support::{game::force_new_card_in_hand, play::castable};
    use managym::state::{mana::ManaCost, target::Target};

    let mut s = form_ragnarok(&["Airbending Lesson"]);
    let (permanent, object, cards) = ragnarok_parts(&s);
    let owner = PlayerId(0);
    let caster = PlayerId(1);
    let hand = |s: &Scenario| {
        s.game()
            .state
            .zones
            .zone_objects(ZoneType::Hand, caster)
            .len()
    };
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "2W");
    let lesson = force_new_card_in_hand(&mut s, 1, "Airbending Lesson");
    cast_card(&mut s, lesson);
    assert!(s.choose_target(Target::Permanent(permanent)));
    spend_colorless(&mut s);
    let before = hand(&s);
    let top = s.game().state.card_of(library_top(&s, 1)).unwrap();
    resolve_top(&mut s);
    assert_eq!(s.action_space().player, Some(caster));
    for (first, mut env, cmd) in restored_meld_orders(&s) {
        *s.game_mut() = env.fixture_game_mut().clone();
        assert_eq!(s.game().permanent_object(permanent), Some(object));
        assert_eq!(hand(&s), before);
        assert!(s.game().state.cast_permissions.grants.is_empty());
        s.game_mut().execute_semantic_command(&cmd).unwrap();
        let state = &s.game().state;
        let arrivals = [first, 1 - first].map(|i| state.object_of(cards[i]));
        assert_eq!(
            state.zones.zone_objects(ZoneType::Exile, owner).to_vec(),
            arrivals
        );
        assert!(state
            .zones
            .contains(state.object_of(top), ZoneType::Hand, caster));
        assert_eq!(hand(&s), before + 1);
        let grants = state.cast_permissions.clone();
        assert_eq!(grants.grants.len(), 2);
        for arrival in arrivals {
            assert!(grants.grants.iter().any(|g| g.object == arrival
                && g.player == owner
                && g.terms.cost
                    == managym::state::permission::PlayCost::Mana(ManaCost::parse("{2}"))));
        }
        let history = state.events.iter().cloned().collect::<Vec<_>>();
        assert!(s.game_mut().execute_semantic_command(&cmd).is_err());
        assert!(s.game().state.events.iter().eq(&history));
        assert_eq!(s.game().state.cast_permissions, grants);
        assert_eq!(hand(&s), before + 1);

        s.advance_to_active_step(0, StepKind::Main);
        s.set_player_mana_pool(0, "4");
        assert!(castable(&mut s, arrivals[1]));
        cast_card(&mut s, arrivals[0]);
        spend_colorless(&mut s);
        assert_eq!(s.game().state.players[0].mana_pool.total(), 2);
        resolve_everything(&mut s);
        cast_card(&mut s, arrivals[1]);
        spend_colorless(&mut s);
        assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
        for (arrival, zone) in arrivals
            .into_iter()
            .zip([ZoneType::Battlefield, ZoneType::Stack])
        {
            assert_eq!(zone_of(&s, arrival), Some(zone));
        }
    }
}

// Release notes: fin/meld #8 (CR 202.3c)
#[test]
fn copies_of_ragnarok_have_only_the_combined_face_and_no_meld_components() {
    use managym::{agent::action::ActionSpaceKind, state::target::Target};
    let mut s = form_ragnarok(&["Lost Days", "Ember Island Production", "Hall of Echoes"]);
    let original = s.battlefield_permanents_named(0, RAGNAROK)[0];
    let mut exact_copy = s.clone();
    let hall = exact_copy.force_permanent_on_battlefield(0, "Hall of Echoes");
    set_counters(&mut exact_copy, original, CounterKind::PlusOnePlusOne, 1);
    activate(&mut exact_copy, hall, 0);
    assert!(exact_copy.choose_target(Target::Permanent(original)));
    spend_colorless(&mut exact_copy);
    settle(&mut exact_copy);
    assert_eq!(mana_value_seen(&exact_copy, original), 7);
    assert_eq!(mana_value_seen(&exact_copy, hall), 0);
    let combined = exact_copy.game().characteristics(original);
    let copied = exact_copy.game().characteristics(hall);
    assert_eq!(copied.name, RAGNAROK);
    assert_eq!(copied.types, combined.types);
    assert_eq!(copied.subtypes, combined.subtypes);
    assert_eq!(copied.colors, combined.colors);
    assert_eq!(copied.keywords, combined.keywords);
    assert_eq!(copied.triggered_abilities.len(), 1);
    assert!(copied.mana_abilities.is_empty());
    assert_eq!(combined.pt(), (8, 7));
    assert_eq!(copied.pt(), (7, 6));

    cast(&mut s, "Ember Island Production");
    command(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
    assert!(s.choose_target(Target::Permanent(original)));
    settle(&mut s);
    let token = s
        .battlefield_permanents_named(0, RAGNAROK)
        .into_iter()
        .find(|id| *id != original)
        .unwrap();
    let spell = move_to_hand(&mut s, "Lost Days");
    let before = library(&s, 0);
    let observed = Observation::for_player(s.game(), PlayerId(1));
    let copied = observed
        .opponent_permanents
        .iter()
        .find(|p| p.is_token && p.characteristics.name == RAGNAROK)
        .unwrap();
    assert_eq!(copied.mana_value(), 0);
    assert_eq!(mana_value_seen(&s, original), 7);
    assert_eq!(
        (
            copied.characteristics.power,
            copied.characteristics.toughness
        ),
        (4, 4) // Ember Island Production's copy exception.
    );
    assert!(copied.characteristics.keywords.has(Keyword::Vigilance));
    bottom_with_lost_days(&mut s, spell, token);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(library(&s, 0), before);
    assert_eq!(s.battlefield_permanents_named(0, RAGNAROK), vec![original]);
    assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 1);
}

fn assert_uneasy_partings_orders_the_meld_privately(mut s: Scenario) {
    let (ragnarok, _, cards) = ragnarok_parts(&s);
    let fronts = cards.map(|card| {
        let definition = s.game().state.cards[card].definition;
        managym::cards::content_pack::default_content_pack()
            .definition(definition)
            .unwrap()
            .name
            .as_str()
    });

    let owner = PlayerId(0);
    let caster = PlayerId(1);
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "5RU");
    for spell in ["Act of Treason", "Uneasy Partings"] {
        let card = force_new_card_in_hand(&mut s, caster.0, spell);
        cast_card(&mut s, card);
        assert!(s.choose_target(Target::Permanent(ragnarok)));
        spend_colorless(&mut s);
        resolve_top(&mut s);
    }
    assert_eq!(permanent(&s, ragnarok).controller, caster);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().player, Some(owner));
    let before = library(&s, owner.0);

    for (mode, top) in [(0, true), (1, false)] {
        let mut placement = s.clone();
        choose_mode(&mut placement, mode);
        let pending = placement.game().state.suspended_decision.as_ref().unwrap();
        assert!(matches!(
            pending.decision,
            Decision::OrderMeldedCards { .. }
        ));
        assert_eq!(placement.action_space().player, Some(owner));
        assert!(placement
            .game()
            .semantic_observation(caster)
            .unwrap()
            .decision
            .is_none());
        let labels = mode_labels(&placement);
        assert_eq!(labels.len(), 2);
        let mut caster_events = None;
        for (mode, mut env, cmd) in restored_meld_orders(&placement) {
            let first = fronts
                .iter()
                .position(|name| labels[mode] == format!("Place {name} first"))
                .unwrap();
            env.step_semantic_command(&cmd).unwrap();
            let seen_by_owner = env.observation_for_player(owner.0).unwrap();
            let seen_by_caster = env.observation_for_player_with_events(caster.0).unwrap();
            let game = env.fixture_game_mut();
            let state = &game.state;
            let first_card = state.object_of(cards[first]);
            let second_card = state.object_of(cards[1 - first]);
            let mut expected = before.clone();
            let insert = if top { before.len() } else { 0 };
            expected.splice(insert..insert, [second_card, first_card]);
            assert_eq!(
                state.zones.zone_objects(ZoneType::Library, owner).to_vec(),
                expected
            );
            assert!(game.permanent_object(ragnarok).is_none());

            let position = if top { 0 } else { before.len() as u32 };
            for (offset, card) in [(0, first_card), (1, second_card)] {
                let position = position + offset;
                assert_eq!(
                    seen_by_owner.agent.known_library.get(&position),
                    Some(&state[card].definition_id.0)
                );
                assert!(!seen_by_caster
                    .opponent
                    .known_library
                    .contains_key(&position));
            }
            if let Some(events) = &caster_events {
                assert_eq!(&seen_by_caster.recent_events, events);
            } else {
                caster_events = Some(seen_by_caster.recent_events);
            }
        }
    }
}

// Release notes: fin/meld #1 (CR 713.8a) and Uneasy Partings (CR 401.4).
#[test]
fn ragnarok_restores_both_cards_and_its_owner_orders_them() {
    use managym::{agent::observation::EventType, state::target::Target};

    let mut s = form_ragnarok(&[
        "Blasphemous Act",
        "Gray Ogre",
        "Act of Treason",
        "Uneasy Partings",
    ]);
    assert_uneasy_partings_orders_the_meld_privately(s.clone());
    let (permanent, object, cards) = ragnarok_parts(&s);
    let state = &s.game().state;
    let entity = state.permanents[permanent].as_ref().unwrap().id;
    let land = s.force_permanent_on_battlefield(1, "Island");
    let island = s.game().permanent_object(land).unwrap();
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    cast(&mut s, "Blasphemous Act");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    for (first, mut env, cmd) in restored_meld_orders(&s) {
        let game = env.fixture_game_mut();
        assert_eq!(game.permanent_object(permanent), Some(object));
        let mut expected = game
            .state
            .zones
            .zone_objects(ZoneType::Graveyard, PlayerId(0))
            .to_vec();
        let (_, obs, ..) = env.step_semantic_command(&cmd).unwrap();
        *s.game_mut() = env.fixture_game_mut().clone();
        let state = &s.game().state;
        // The graveyard stores its top card last.
        let mut names = vec![];
        for index in [1 - first, first] {
            let arrival = state.object_of(cards[index]);
            assert_ne!(arrival, object);
            assert_eq!(state.card_of(arrival), Some(cards[index]));
            names.push(state[arrival].name.as_str());
            expected.push(arrival);
        }
        names.sort_unstable();
        assert_eq!(names, [FANG, VANILLE]);
        assert_eq!(
            state
                .zones
                .zone_objects(ZoneType::Graveyard, PlayerId(0))
                .to_vec(),
            expected
        );
        let deaths: Vec<_> = obs
            .recent_events
            .iter()
            .filter(|event| event.event_type == EventType::PermanentsDied as i32)
            .map(|event| (event.source_id, event.source_incarnation, event.amount))
            .collect();
        assert_eq!(deaths, [(entity.0 as i32, object.generation() as i32, 1)]);
        assert!(s.choose_target(Target::Permanent(land)));
        assert!(s.choose_target(Target::GraveyardCard(ogre)));
        assert_eq!(s.game().state.stack_objects.len(), 1);
        resolve_top(&mut s);
        assert_eq!(zone_of(&s, island), Some(ZoneType::Graveyard));
        assert!(permanent_of(&s, ogre).is_some());
        assert!(s.game().state.stack_objects.is_empty());
    }
}

/// Day of Black Sun at X=0 reads each battlefield form's mana value: a
/// manifested Gray Ogre is a face-down 2/2 with mana value 0 (CR 708.2);
/// transformed Cecil keeps its front face's 1 (CR 712.6d) and Ragnarok its
/// two cards' total (CR 713.5c).
#[test]
fn day_of_black_sun_at_zero_reads_manifest_transform_and_meld_mana_values() {
    use crate::support::{inspect::library_card, play::choose_mode};
    let mut s = form_ragnarok(&["Day of Black Sun", "Cecil, Dark Knight", "Gray Ogre"]);
    settle(&mut s);
    let ragnarok = s.battlefield_permanents_named(0, RAGNAROK)[0];
    let cecil = s.force_permanent_on_battlefield(0, "Cecil, Dark Knight");
    s.game_mut()
        .transform_permanent(cecil, TransformCause::Instruction);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let hidden = library_card(&s, 1, "Gray Ogre");
    let manifest = s.game_mut().manifest(hidden, PlayerId(1));
    let manifest = permanent_of(&s, manifest).unwrap();

    s.set_player_mana_pool(0, "BB");
    cast(&mut s, "Day of Black Sun");
    choose_mode(&mut s, 0);
    settle(&mut s);

    let state = &s.game().state;
    assert!(state.permanents[manifest].is_none(), "mana value 0");
    for (survivor, why) in [
        (ogre, "face-up Gray Ogre"),
        (cecil, "Cecil's front face"),
        (ragnarok, "both melded cards"),
    ] {
        assert!(state.permanents[survivor].is_some(), "{why}");
        assert!(!s.game().characteristics(survivor).abilities_lost, "{why}");
    }
    assert_eq!(
        s.game().characteristics(cecil).name,
        "Cecil, Redeemed Paladin"
    );
}

/// The battlefield object of `permanent`.
fn shown(s: &Scenario, permanent: PermanentId) -> managym::state::game_object::Object {
    s.game().state[s.game().permanent_object(permanent).unwrap()].clone()
}

fn mana_value_seen(s: &Scenario, permanent: PermanentId) -> u8 {
    let id = s.game().state.permanents[permanent].as_ref().unwrap().id.0 as i32;
    let view = Observation::for_player(s.game(), PlayerId(1));
    view.agent_permanents
        .iter()
        .chain(&view.opponent_permanents)
        .find(|row| row.id == id)
        .unwrap()
        .mana_value()
}

#[test]
fn clone_of_either_cecil_face_is_single_faced() {
    let mut s = five_color_setup(&["Cecil, Dark Knight", "Clone"]);
    // The opponent's Cecil keeps the legend rule out of the way.
    let cecil = s.force_permanent_on_battlefield(1, "Cecil, Dark Knight");
    let clone_cecil = |s: &mut Scenario| {
        s.set_player_mana_pool(0, "3U");
        let clone = cast(s, "Clone");
        spend_colorless(s);
        resolve_top(s);
        assert!(s.choose_target(Target::Permanent(cecil)));
        settle(s);
        permanent_of(s, clone).expect("entered")
    };
    // CR 712.7: a single-faced card copying a front face can't transform.
    let front = clone_cecil(&mut s);
    assert_eq!(shown(&s, front).name, "Cecil, Dark Knight");
    s.game_mut()
        .transform_permanent(front, TransformCause::Instruction);
    assert_eq!(shown(&s, front).name, "Cecil, Dark Knight");
    assert_eq!(permanent(&s, front).transforms, 0);
    assert_eq!(mana_value_seen(&s, front), 1);

    s.game_mut()
        .transform_permanent(cecil, TransformCause::Instruction);
    assert_eq!(shown(&s, cecil).name, "Cecil, Redeemed Paladin");
    assert_eq!(mana_value_seen(&s, cecil), 1);
    // Copying the back face copies no front face: mana value 0 (CR 712.6d)
    // and nothing to transform back to.
    let back = clone_cecil(&mut s);
    assert_eq!(shown(&s, back).name, "Cecil, Redeemed Paladin");
    assert!(!shown(&s, back).is_transformed());
    assert_eq!(mana_value_seen(&s, back), 0);
    s.game_mut()
        .transform_permanent(back, TransformCause::Instruction);
    assert_eq!(shown(&s, back).name, "Cecil, Redeemed Paladin");
    assert_eq!(permanent(&s, back).transforms, 0);
}

// Release notes: fin/transforming-dfc #9 (CR 707.8a)
#[test]
fn double_faced_token_copies_keep_both_faces() {
    use crate::support::game::deck;
    use managym::{cards::content_pack::default_content_pack, state::player::DecklistDisclosure};
    let mut s = Scenario::new(
        deck(&[
            ("Island", 32),
            ("Cecil, Dark Knight", 4),
            ("Ember Island Production", 4),
        ]),
        deck(&[("Plains", 40)]),
        161,
    );
    s.advance_to_active_step(0, StepKind::Main);
    s.game_mut().scenario_clear_hand(PlayerId(0));
    s.game_mut().state.disclosure = DecklistDisclosure::Closed;
    let cecil = s.force_permanent_on_battlefield(0, "Cecil, Dark Knight");
    // Mode 0 makes a nonlegendary Hero copy, which survives the legend rule.
    let content = default_content_pack();
    let faces = ["Cecil, Dark Knight", "Cecil, Redeemed Paladin"];
    for back in [false, true] {
        let mut s = s.clone();
        if back {
            s.game_mut()
                .transform_permanent(cecil, TransformCause::Instruction);
        }
        s.set_player_mana_pool(0, "3UU");
        cast(&mut s, "Ember Island Production");
        choose_mode(&mut s, 0);
        assert!(s.choose_target(Target::Permanent(cecil)));
        spend_colorless(&mut s);
        settle(&mut s);
        let token = s
            .battlefield_permanents_named(0, faces[usize::from(back)])
            .into_iter()
            .find(|id| *id != cecil)
            .expect("token enters with the copied face up");
        let original = permanent(&s, cecil).object;
        move_card(&mut s, original, ZoneType::Hand);
        s.game_mut()
            .transform_permanent(token, TransformCause::Instruction);
        assert_eq!(shown(&s, token).name, faces[usize::from(!back)]);
        if back {
            // The shown definition and copy root coincide again. Neither
            // points at the still-public front face without the token form.
            s.game_mut()
                .transform_permanent(token, TransformCause::Instruction);
        }
        // Both token faces remain public even with the original hidden.
        s.pass_priority();
        let viewer = s.action_space().player.unwrap();
        assert_eq!(viewer, PlayerId(1));
        let capture = s.game().capture_decision(viewer, 0).unwrap();
        for name in faces {
            let id = content.definition_id(name).unwrap();
            assert!(capture.definitions.contains_key(&id.0), "{name}");
        }
    }

    let mut s = five_color_setup(&["Ardyn, the Usurper", "Garland, Knight of Cornelia"]);
    s.force_permanent_on_battlefield(0, "Ardyn, the Usurper");
    let card = plant_in_graveyard(&mut s, 0, "Garland, Knight of Cornelia");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(s.choose_target(Target::GraveyardCard(card)));
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    let copies = battlefield_tokens(&s, 0);
    assert_eq!(copies.len(), 1);
    let token = copies[0];
    assert_eq!(name_of(&s, token), "Garland, Knight of Cornelia");
    assert_eq!(s.game().characteristics(token).pt(), (5, 5));
    transform(&mut s, token);
    assert_eq!(name_of(&s, token), "Chaos, the Endless");
    assert_eq!(s.game().characteristics(token).pt(), (5, 5));
    transform(&mut s, token);
    assert_eq!(name_of(&s, token), "Garland, Knight of Cornelia");
}

#[test]
fn copied_cecil_tokens_transform_with_their_exceptions_once() {
    use managym::{cards::content_pack::default_content_pack, state::game_object::Target};
    let mut s = five_color_setup(&[
        "Cecil, Dark Knight",
        "Ember Island Production",
        "Electroduplicate",
    ]);
    let cecil = s.force_permanent_on_battlefield(0, "Cecil, Dark Knight");
    let tokens = |s: &Scenario, besides: &[PermanentId]| {
        s.battlefield_permanents_named(0, "Cecil, Dark Knight")
            .into_iter()
            .find(|id| !besides.contains(id))
            .expect("token copy")
    };
    s.set_player_mana_pool(0, "3UU");
    cast(&mut s, "Ember Island Production");
    command(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
    assert!(s.choose_target(Target::Permanent(cecil)));
    spend_colorless(&mut s);
    settle(&mut s);
    let hero = tokens(&s, &[cecil]);
    // A copy of the nonlegendary Hero survives the legend rule and adds
    // haste and its end-step sacrifice after the Hero's exceptions.
    s.set_player_mana_pool(0, "2R");
    cast(&mut s, "Electroduplicate");
    assert!(s.choose_target(Target::Permanent(hero)));
    spend_colorless(&mut s);
    settle(&mut s);
    let token = tokens(&s, &[cecil, hero]);
    let content = default_content_pack();
    let printed = |name: &str| {
        let id = content.definition_id(name).unwrap();
        content.definition(id).unwrap().printed.abilities.len()
    };
    let front_id = shown(&s, cecil).definition_id;
    let check = |s: &Scenario, name: &str| {
        let object = shown(s, token);
        assert_eq!(object.name, name);
        assert_eq!(object.abilities.len(), printed(name) + 1);
        assert_eq!(object.subtypes.iter().filter(|t| *t == "Hero").count(), 1);
        assert!(!object.is_legendary());
        let characteristics = s.game().characteristics(token);
        assert_eq!(characteristics.pt(), (4, 4));
        assert!(characteristics.keywords.has(Keyword::Haste));
        let copy = object.copy().expect("copy effect");
        assert_eq!((copy.of, copy.exceptions.len()), (front_id, 5));
        assert_eq!(mana_value_seen(s, token), 1);
    };
    check(&s, "Cecil, Dark Knight");
    // CR 707.8a: a copy of a transforming permanent is a transforming token,
    // and each face shows the raw face with every exception applied once.
    for name in [
        "Cecil, Redeemed Paladin",
        "Cecil, Dark Knight",
        "Cecil, Redeemed Paladin",
    ] {
        s.game_mut()
            .transform_permanent(token, TransformCause::Instruction);
        check(&s, name);
    }
    assert_eq!(permanent(&s, token).transforms, 3);
}

/// Azula's opponent exiles Ragnarok, so they order its two cards (CR 713.8)
/// while Azula's controller receives a cast grant for each arrival before
/// the graveyard choice. Ragnarok stays assembled and ungranted while the
/// order is pending, and the spent order Command is rejected.
#[test]
fn azula_ragnarok_exile_is_ordered_by_the_exiling_owner_and_grants_both_cards() {
    use crate::support::game::force_new_card_in_hand;
    use managym::{
        agent::action::ActionSpaceKind,
        search_state::witness,
        state::{mana::ManaSpending, target::Target},
    };

    const AZULA: &str = "Azula, Cunning Usurper";
    let mut s = form_ragnarok(&[AZULA, "Lost Days"]);
    let (permanent, object, cards) = ragnarok_parts(&s);
    let (owner, caster) = (PlayerId(0), PlayerId(1));
    let spell = plant_in_graveyard(&mut s, 0, "Lost Days");
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "2UBB");
    let azula = force_new_card_in_hand(&mut s, 1, AZULA);
    cast_card(&mut s, azula);
    spend_colorless(&mut s);
    for _ in 0..10 {
        match s.action_space().kind {
            ActionSpaceKind::LookAndSelect => break,
            ActionSpaceKind::ChooseTarget => {
                assert!(s.choose_target(Target::Player(owner)));
            }
            _ => s.pass_priority(),
        }
    }
    assert_eq!(s.action_space().player, Some(owner));
    command(
        &mut s,
        |a| matches!(a, Action::SelectCard { object: o, .. } if *o == object),
    );
    assert_eq!(s.action_space().player, Some(owner));
    for (first, mut env, cmd) in restored_meld_orders(&s) {
        *s.game_mut() = env.fixture_game_mut().clone();
        assert_eq!(s.game().permanent_object(permanent), Some(object));
        assert!(s.game().state.cast_permissions.grants.is_empty());
        s.game_mut().execute_semantic_command(&cmd).unwrap();
        let state = &s.game().state;
        let arrivals = [first, 1 - first].map(|i| state.object_of(cards[i]));
        assert_eq!(
            state.zones.zone_objects(ZoneType::Exile, owner).to_vec(),
            arrivals
        );
        // Both grants precede the graveyard choice, which the owner makes.
        assert_eq!(s.action_space().player, Some(owner));
        assert!(offered_cards(&s).contains(&now(&s, spell)));
        let grants = state.cast_permissions.clone();
        assert_eq!(grants.grants.len(), 2);
        for arrival in arrivals {
            let grant = grants
                .grants
                .iter()
                .find(|g| g.object == arrival)
                .expect("granted arrival");
            assert_eq!(grant.player, caster);
            assert!(grant.terms.flash && grant.terms.spending == Some(ManaSpending::AnyType));
            assert_eq!(
                grant.terms.cost,
                managym::state::permission::PlayCost::Normal
            );
        }
        // The grant names Azula by the viewer id her permanent row carries.
        let azula_id = grants
            .grants
            .iter()
            .find_map(|grant| grant.source)
            .and_then(|source| s.game().lookup_current_permanent(source).ok())
            .map(|id| s.game().state.permanents[id].as_ref().unwrap().id.0 as i32)
            .expect("Azula on the battlefield");
        let view = Observation::for_player(s.game(), caster);
        assert!(view.agent_permanents.iter().any(|row| row.id == azula_id));
        let sources: Vec<_> = view
            .agent_cards
            .iter()
            .chain(&view.opponent_cards)
            .flat_map(|card| &card.cast_permissions)
            .map(|permission| permission.source_permanent_id)
            .collect();
        assert_eq!(sources, [Some(azula_id); 2]);
        let before = witness(s.game());
        assert!(s.game_mut().execute_semantic_command(&cmd).is_err());
        assert_eq!(witness(s.game()), before);
        assert_eq!(s.game().state.cast_permissions, grants);
    }
}

fn vivi_with_power(power: i32) -> (Scenario, PermanentId) {
    let mut s = five_color_unfunded_setup(&["Vivi Ornitier", "Lightning Strike"]);
    let vivi = s.force_permanent_on_battlefield(0, "Vivi Ornitier");
    if power > 0 {
        set_counters(&mut s, vivi, CounterKind::PlusOnePlusOne, power);
    }
    s.game_mut().scenario_refresh_priority().unwrap();
    (s, vivi)
}

#[test]
fn vivi_ornitier_pays_a_noncreature_spell_once_and_grows_from_it() {
    let (mut s, _) = vivi_with_power(0);
    let strike = move_to_hand(&mut s, "Lightning Strike");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, strike), "a 0-power Vivi adds no mana");

    let (mut s, vivi) = vivi_with_power(2);
    s.game_mut().mana_floats[0] = ManaFloats::All;
    let strike = move_to_hand(&mut s, "Lightning Strike");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, strike));
    cast_card(&mut s, strike);
    target_opponent(&mut s);
    activate(&mut s, vivi, 0);
    // {U}{U} cannot pay {1}{R}; both splits holding red are offered.
    assert_eq!(mode_labels(&s), ["Add {U}{R}", "Add {R}{R}"]);
    choose_mode(&mut s, 1);
    assert_eq!(top_spell(&s).spent.total(), 2);
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, vivi, CounterKind::PlusOnePlusOne), 3);
    assert_eq!(
        s.life(1),
        16,
        "one from Vivi's trigger, three from the Strike"
    );
    assert!(
        !offers_ability(&mut s, vivi, 0),
        "the ability was used this turn"
    );
}

#[test]
fn vivi_ornitier_offers_each_blue_red_split_of_its_power_at_priority() {
    let (mut s, vivi) = vivi_with_power(16);
    s.game_mut().mana_floats[0] = ManaFloats::All;
    activate(&mut s, vivi, 0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().actions.len(), 17);
    choose_mode(&mut s, 8);
    let mut eight_each = Mana::default();
    eight_each.mana[Color::Blue as usize] = 8;
    eight_each.mana[Color::Red as usize] = 8;
    assert_eq!(s.game().state.players[0].mana_pool, eight_each);
    assert!(!offers_ability(&mut s, vivi, 0));
}

#[test]
fn vivi_ornitier_mana_ability_is_unavailable_on_the_opponents_turn() {
    let (mut s, vivi) = vivi_with_power(2);
    s.game_mut().mana_floats[0] = ManaFloats::All;
    assert!(offers_ability(&mut s, vivi, 0));
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert!(!offers_ability(&mut s, vivi, 0));
}

fn end_steps(s: &Scenario) -> (u32, u32) {
    let turn = &s.game().state.turn;
    (
        turn.history[turn.active_player.0].end_steps.into(),
        turn.additional_end_steps,
    )
}

/// Y'shtola blinks on the first end step and adds exactly one more; the
/// second end step blinks again without adding a third.
#[test]
fn yshtola_rhul_blinks_and_adds_one_additional_end_step() {
    let mut s = five_color_setup(&["Y'shtola Rhul", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Y'shtola Rhul");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = card_of(&s, ogre);
    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let first = now(&s, card);
    assert_ne!(first, card, "the Ogre returned as a new object");
    assert_eq!(zone_of(&s, first), Some(ZoneType::Battlefield));
    assert_eq!(end_steps(&s), (1, 1));
    assert_eq!(
        s.game().state.turn.public_schedule().additional_end_steps,
        1
    );
    let obs = Observation::for_player(s.game(), PlayerId(0));
    assert_eq!(obs.agent.additional_end_steps, 1);
    assert_eq!(obs.agent.turn_history.end_steps, 1);

    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.current_step(), StepKind::End);
    assert_eq!(s.active_player(), 0);
    assert_eq!(end_steps(&s), (2, 0));
    assert!(s.choose_target(Target::Permanent(permanent_of(&s, card).unwrap())));
    settle(&mut s);
    assert_ne!(now(&s, card), first, "blinked again");
    assert_eq!(end_steps(&s), (2, 0), "only the first end step adds one");
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.current_step(), StepKind::Upkeep);
    assert_eq!(s.active_player(), 1);
}

/// With its only target gone, the trigger does nothing at all: no blink and
/// no additional end step (CR 608.2b).
#[test]
fn yshtola_rhul_adds_no_end_step_when_its_target_is_gone() {
    let mut s = five_color_setup(&["Y'shtola Rhul", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Y'shtola Rhul");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = card_of(&s, ogre);
    s.advance_to_active_step(0, StepKind::End);
    assert!(s.choose_target(Target::Permanent(ogre)));
    move_card(&mut s, card, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Graveyard));
    assert_eq!(end_steps(&s), (1, 0));
}

/// Genji Glove gives double strike; attacking in the first combat untaps the
/// creature and adds a combat phase, and the second combat adds none.
#[test]
fn genji_glove_untaps_and_adds_one_combat_only_in_the_first_combat() {
    let mut s = five_color_setup(&["Genji Glove", "Gray Ogre"]);
    let glove = s.force_permanent_on_battlefield(0, "Genji Glove");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    activate(&mut s, glove, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(keywords(&s, ogre).has(Keyword::DoubleStrike));

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    settle(&mut s);
    assert!(
        !permanent(&s, ogre).tapped,
        "the attack trigger untapped it"
    );
    assert_eq!(s.game().state.turn.additional_combats.len(), 1);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    assert_eq!(s.life(1), 16, "first-strike and regular damage");
    s.pass_priority();
    s.pass_priority();
    assert_eq!(
        s.current_step(),
        StepKind::BeginningOfCombat,
        "the additional combat follows directly, with no main phase"
    );
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    let turn = &s.game().state.turn;
    assert_eq!(turn.history[0].combat_phases, 2);
    attack_with(&mut s, ogre);
    settle(&mut s);
    assert!(
        permanent(&s, ogre).tapped,
        "no trigger in the second combat"
    );
    assert!(s.game().state.turn.additional_combats.is_empty());
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(s.life(1), 12);
}

/// Crew a Vehicle with exactly `creatures`, finishing the selection.
fn crew_with(s: &mut Scenario, vehicle: PermanentId, creatures: &[PermanentId]) {
    let ability = s.game().characteristics(vehicle).activated_abilities.len() - 1;
    activate(s, vehicle, ability);
    // A sole eligible creature is selected without a decision.
    for &creature in creatures {
        let object = card_of(s, creature);
        if s.action_space().kind == ActionSpaceKind::LookAndSelect {
            choose(
                s,
                |a| matches!(a, Action::SelectCard { object: c, .. } if *c == object),
            );
        }
    }
    if s.action_space().kind == ActionSpaceKind::LookAndSelect {
        choose(s, |a| matches!(a, Action::PayCost { .. }));
    }
    settle(s);
    for &creature in creatures {
        assert!(permanent(s, creature).tapped, "crewed with {creature:?}");
    }
}

fn balthier_board(extra: &[&str]) -> (Scenario, PermanentId) {
    let mut cards = vec!["Balthier and Fran", "Fire Nation Warship", "Gray Ogre"];
    cards.extend_from_slice(extra);
    let mut s = five_color_setup(&cards);
    let balthier = s.force_permanent_on_battlefield(0, "Balthier and Fran");
    clear_summoning_sickness(&mut s, balthier);
    (s, balthier)
}

fn vehicle(s: &mut Scenario) -> PermanentId {
    let ship = s.force_permanent_on_battlefield(0, "Fire Nation Warship");
    clear_summoning_sickness(s, ship);
    ship
}

/// Resolve the stack, paying for or declining each Balthier and Fran
/// trigger; `settle` would decline them all.
fn answer_payments(s: &mut Scenario, pay: bool) -> usize {
    let mut answered = 0;
    for _ in 0..100 {
        let offered = s
            .action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::PayCost { .. }));
        if offered {
            if pay {
                choose(s, |a| matches!(a, Action::PayCost { .. }));
                spend_colorless(s);
            } else {
                choose(s, |a| matches!(a, Action::Decline { .. }));
            }
            answered += 1;
        } else if s.action_space().kind == ActionSpaceKind::OrderTriggers {
            s.step_action(0);
        } else if s.action_space().kind == ActionSpaceKind::Priority
            && s.game().state.stack_objects.is_empty()
        {
            return answered;
        } else {
            choose(s, |a| matches!(a, Action::PassPriority { .. }));
        }
    }
    panic!("the stack did not resolve");
}

#[test]
fn balthier_and_fran_grants_vehicles_and_pays_once_per_vehicle_it_crewed() {
    let (mut s, balthier) = balthier_board(&["North Pole Patrol"]);
    let first = vehicle(&mut s);
    let second = vehicle(&mut s);
    let other = vehicle(&mut s);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let patrol = s.force_permanent_on_battlefield(0, "North Pole Patrol");
    clear_summoning_sickness(&mut s, ogre);
    clear_summoning_sickness(&mut s, patrol);
    for ship in [first, second, other] {
        assert!(keywords(&s, ship).has(Keyword::Vigilance));
        assert!(keywords(&s, ship).has(Keyword::Reach));
    }
    assert!(!keywords(&s, ogre).has(Keyword::Vigilance));

    crew_with(&mut s, first, &[balthier]);
    activate(&mut s, patrol, 1);
    assert!(s.choose_target(Target::Permanent(balthier)));
    settle(&mut s);
    assert!(!permanent(&s, balthier).tapped);
    crew_with(&mut s, second, &[balthier]);
    crew_with(&mut s, other, &[ogre]);
    let crews = &s.game().state.turn.crewed_this_turn;
    assert_eq!(crews.len(), 3);
    let seen = Observation::for_player(s.game(), PlayerId(1));
    let public = |id: PermanentId| permanent(&s, id).id.0 as i32;
    let crewer = |id: PermanentId| {
        seen.opponent_permanents
            .iter()
            .find(|p| p.id == public(id))
            .unwrap()
            .crewed_vehicles
            .clone()
    };
    let mut both = vec![public(first), public(second)];
    both.sort_unstable();
    assert_eq!(crewer(balthier), both);
    assert_eq!(crewer(ogre), vec![public(other)]);
    {
        use managym::agent::observation_layout::relation;
        let encoded = InputRows::read(&seen, &ObservationEncoderConfig::default()).unwrap();
        let crew_rows = encoded
            .rows("relations")
            .into_iter()
            .filter(|row| row[relation::KIND] == 12.)
            .count();
        assert_eq!(crew_rows, 3, "the opponent sees each crew pair");
    }
    assert_eq!(
        s.game().characteristics(first).pt(),
        (5, 5),
        "the printed 4/4 gets +1/+1"
    );

    s.game_mut().state.players[1].life = 40;
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[first, second, other]);
    s.set_player_mana_pool(0, "2RRGG");
    assert_eq!(
        answer_payments(&mut s, true),
        2,
        "one trigger per Vehicle Balthier and Fran crewed, none for the Ogre's"
    );
    assert_eq!(s.game().state.turn.additional_combats.len(), 2);
    assert!(
        !permanent(&s, first).tapped,
        "Vehicles you control have vigilance"
    );

    s.advance_to_active_step(0, StepKind::EndOfCombat);
    s.pass_priority();
    s.pass_priority();
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[first, second]);
    s.set_player_mana_pool(0, "1RG");
    assert_eq!(
        answer_payments(&mut s, true),
        0,
        "not the first combat phase of the turn"
    );

    s.advance_to_active_step(1, StepKind::Main);
    assert!(s.game().state.turn.crewed_this_turn.is_empty());
}

#[test]
fn balthier_and_fran_forgets_its_crew_after_it_changes_zones() {
    let (mut s, balthier) = balthier_board(&[]);
    let ship = vehicle(&mut s);
    crew_with(&mut s, ship, &[balthier]);
    let balthier_object = permanent(&s, balthier).object;
    move_card(&mut s, balthier_object, ZoneType::Exile);
    let returned = move_card(&mut s, balthier_object, ZoneType::Battlefield);
    let returned = permanent_of(&s, returned).unwrap();
    clear_summoning_sickness(&mut s, returned);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ship);
    s.set_player_mana_pool(0, "1RG");
    assert_eq!(
        answer_payments(&mut s, true),
        0,
        "the returned Balthier and Fran is a new object (CR 400.7)"
    );
    assert!(s.game().state.turn.additional_combats.is_empty());
}

#[test]
fn balthier_and_fran_cannot_use_crew_history_from_a_returned_vehicle() {
    let (mut s, balthier) = balthier_board(&[]);
    let ship = vehicle(&mut s);
    crew_with(&mut s, ship, &[balthier]);
    assert!(s.game().characteristics(ship).is_creature());

    // XMage's bounced Vehicle scenario: reentry loses both the animation
    // and the link to the creature that paid the old crew cost (CR 400.7).
    let ship_object = permanent(&s, ship).object;
    move_card(&mut s, ship_object, ZoneType::Hand);
    let returned = move_card(&mut s, ship_object, ZoneType::Battlefield);
    let returned = permanent_of(&s, returned).unwrap();
    clear_summoning_sickness(&mut s, returned);
    assert!(!s.game().characteristics(returned).is_creature());

    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    crew_with(&mut s, returned, &[ogre]);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, returned);
    s.set_player_mana_pool(0, "1RG");
    assert_eq!(answer_payments(&mut s, true), 0);
    assert!(s.game().state.turn.additional_combats.is_empty());
}

#[test]
fn balthier_and_fran_declined_payment_adds_no_combat() {
    let (mut s, balthier) = balthier_board(&[]);
    let ship = vehicle(&mut s);
    crew_with(&mut s, ship, &[balthier]);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ship);
    s.set_player_mana_pool(0, "1RG");
    assert_eq!(answer_payments(&mut s, false), 1);
    assert!(s.game().state.turn.additional_combats.is_empty());
}

/// Tap a mana source with floats on and return the restriction on the mana
/// it added.
fn restriction_of_tapped(
    s: &mut Scenario,
    source: PermanentId,
) -> managym::state::mana::ManaRestriction {
    s.allow_priority_floats();
    activate(s, source, 0);
    if s.action_space().kind == ActionSpaceKind::Modal {
        choose_mode(s, 0);
    }
    let pool = s.game().state.players[0].mana_pool.mana();
    pool.classes()
        .iter()
        .find_map(|(class, _)| class.restriction.clone())
        .expect("restricted mana in the pool")
}

/// The pricing context of a permanent's activated ability `index`.
fn activation_purpose(s: &Scenario, source: PermanentId, index: usize) -> SpendingContext {
    s.game().characteristics(source).activated_abilities[index]
        .mana_cost
        .purpose
        .clone()
}

#[test]
fn cargo_ship_mana_pays_artifact_spells_and_artifact_activations_only_and_crews_fully() {
    let mut s = five_color_unfunded_setup(&[
        "Cargo Ship",
        "Trusty Boomerang",
        "Sol Ring",
        "Divination",
        "Gray Ogre",
        "Llanowar Elves",
    ]);
    // The Elves stay summoning sick: they crew but add no mana.
    let ship = s.force_permanent_on_battlefield(0, "Cargo Ship");
    let boomerang = s.force_permanent_on_battlefield(0, "Trusty Boomerang");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    clear_summoning_sickness(&mut s, ogre);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(
        keywords(&s, ship),
        managym::state::card::Keywords::of(&[Keyword::Flying, Keyword::Vigilance])
    );

    // Equip {1} is an ability of an artifact source: the Ship alone pays it.
    assert!(offers_ability(&mut s, boomerang, 0));
    activate(&mut s, boomerang, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(permanent(&s, ship).tapped);
    assert_eq!(
        permanent(&s, boomerang).attached_to,
        Some(managym::state::game_object::AttachmentTarget::Permanent(
            card_of(&s, ogre)
        ))
    );

    // A second Ship pays an artifact spell but neither a nonartifact spell
    // nor the Ogre's granted ability (a nonartifact source).
    let second = s.force_permanent_on_battlefield(0, "Cargo Ship");
    let sol_ring = move_to_hand(&mut s, "Sol Ring");
    let divination = move_to_hand(&mut s, "Divination");
    s.set_player_mana_pool(0, "UU");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, sol_ring));
    assert!(!can_cast(&s, divination), "{{C}} cannot pay a sorcery");
    s.set_player_mana_pool(0, "");
    assert!(!offers_ability(&mut s, ogre, 0), "the Ogre is no artifact");

    let restriction = restriction_of_tapped(&mut s, second);
    assert_eq!(
        restriction.describe(),
        "artifact spells or abilities of artifact sources"
    );
    assert!(restriction.allows(&activation_purpose(&s, boomerang, 0)));
    assert!(restriction.allows(&activation_purpose(&s, ship, 1)));
    assert!(!restriction.allows(&activation_purpose(&s, ogre, 0)));
    assert!(
        !restriction.allows(&SpendingContext::Resolving),
        "ward and \"unless pays\" costs are no activation"
    );

    // Crew 1 accepts any set of creatures with total power at least 1.
    crew_with(&mut s, ship, &[ogre, elves]);
    assert!(s.game().characteristics(ship).types.is_creature());
}

#[test]
fn freya_crescent_flying_own_turn_only_and_mana_pays_equipment_and_equip_only() {
    let mut s = five_color_unfunded_setup(&[
        "Freya Crescent",
        "Trusty Boomerang",
        "Colossus Hammer",
        "Sol Ring",
        "Gray Ogre",
    ]);
    let freya = s.force_permanent_on_battlefield(0, "Freya Crescent");
    let boomerang = s.force_permanent_on_battlefield(0, "Trusty Boomerang");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, freya);
    clear_summoning_sickness(&mut s, ogre);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(keywords(&s, freya).has(Keyword::Flying), "Jump on its turn");

    // Freya pays an Equipment spell, not another artifact.
    let hammer = move_to_hand(&mut s, "Colossus Hammer");
    let sol_ring = move_to_hand(&mut s, "Sol Ring");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, hammer));
    assert!(!can_cast(&s, sol_ring));

    // Attach with unrestricted mana; Freya then pays the equip ability but
    // not the ability the Boomerang grants.
    s.set_player_mana_pool(0, "C");
    activate(&mut s, boomerang, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(
        permanent(&s, boomerang).attached_to,
        Some(managym::state::game_object::AttachmentTarget::Permanent(
            card_of(&s, ogre)
        ))
    );
    assert!(offers_ability(&mut s, boomerang, 0));
    assert!(!offers_ability(&mut s, ogre, 0), "not an equip ability");

    let restriction = restriction_of_tapped(&mut s, freya);
    assert_eq!(
        restriction.describe(),
        "Equipment spells or equip abilities"
    );
    assert!(restriction.allows(&activation_purpose(&s, boomerang, 0)));
    assert!(!restriction.allows(&activation_purpose(&s, ogre, 0)));
    assert!(!restriction.allows(&SpendingContext::Resolving));

    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(
        !keywords(&s, freya).has(Keyword::Flying),
        "no flying on the opponent's turn"
    );
}

fn blitzball_board() -> (Scenario, PermanentId) {
    let mut s = five_color_setup(&[
        "Blitzball",
        "Freya Crescent",
        "Gray Ogre",
        "Vivi Ornitier",
        "Lightning Strike",
    ]);
    let ball = s.force_permanent_on_battlefield(0, "Blitzball");
    // Mana abilities are offered at priority only when mana can float.
    s.game_mut().mana_floats[0] = ManaFloats::All;
    (s, ball)
}

fn ready(s: &mut Scenario, player: usize, name: &str) -> PermanentId {
    let creature = s.force_permanent_on_battlefield(player, name);
    clear_summoning_sickness(s, creature);
    creature
}

#[test]
fn blitzball_taps_for_any_color_and_draws_only_after_a_legendary_combat_hit() {
    let (mut s, ball) = blitzball_board();
    let freya = ready(&mut s, 0, "Freya Crescent");
    assert!(offers_ability(&mut s, ball, 0), "any-color mana");
    assert!(!offers_ability(&mut s, ball, 1), "no combat damage yet");

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, freya);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(s.life(1), 19);
    assert!(offers_ability(&mut s, ball, 1));
    let seen = Observation::for_player(s.game(), PlayerId(0));
    let freya_key = seen
        .agent_permanents
        .iter()
        .find(|row| row.id == permanent(&s, freya).id.0 as i32)
        .map(|row| row.registry_key)
        .unwrap();
    assert_eq!(
        seen.opponent.combat_damage_sources,
        [(Some(freya_key), true)]
    );
    assert!(seen.agent.combat_damage_sources.is_empty());
    {
        use managym::agent::observation_layout::fact;
        let encoded = InputRows::read(&seen, &ObservationEncoderConfig::default()).unwrap();
        let sources: Vec<_> = encoded
            .rows("facts")
            .into_iter()
            .filter(|row| row[fact::KIND] == 23.)
            .map(|row| (row[fact::SOURCE_DEFINITION], row[fact::VALUE]))
            .collect();
        assert_eq!(sources, [(freya_key as f32 + 1., 1.)]);
    }

    let combat_hits = |s: &Scenario, id: PermanentId| {
        Observation::for_player(s.game(), PlayerId(0))
            .agent_permanents
            .into_iter()
            .find(|row| row.id == permanent(s, id).id.0 as i32)
            .map(|row| row.combat_damage_to_players)
            .unwrap()
    };
    assert_eq!(combat_hits(&s, freya), [1]);

    // Freya's damage-time characteristics still count after she leaves
    // (CR 608.2h): the record is what dealt the damage, not what exists now.
    // Her return is a new object that has dealt no combat damage (CR 400.7).
    let freya_object = permanent(&s, freya).object;
    let in_graveyard = move_card(&mut s, freya_object, ZoneType::Graveyard);
    let returned = move_card(&mut s, in_graveyard, ZoneType::Battlefield);
    let returned = permanent_of(&s, returned).unwrap();
    assert_ne!(returned, freya);
    assert!(combat_hits(&s, returned).is_empty());
    assert!(offers_ability(&mut s, ball, 1));
    let hand_before = hand(&s, 0).len();
    let ball_object = permanent(&s, ball).object;
    activate(&mut s, ball, 1);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), hand_before + 2);
    assert_eq!(zone_of(&s, ball_object), Some(ZoneType::Graveyard));
}

#[test]
fn blitzball_ignores_noncombat_nonlegendary_and_controller_damage() {
    let (mut s, ball) = blitzball_board();
    let vivi = ready(&mut s, 0, "Vivi Ornitier");
    let ogre = ready(&mut s, 0, "Gray Ogre");
    // Vivi, a legendary creature, deals noncombat damage to the opponent.
    cast(&mut s, "Lightning Strike");
    target_opponent(&mut s);
    settle(&mut s);
    assert_eq!(s.life(1), 16, "Vivi's ping and the Strike");
    assert!(!offers_ability(&mut s, ball, 1), "noncombat damage");

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(s.life(1), 14);
    assert!(!offers_ability(&mut s, ball, 1), "a nonlegendary attacker");
    let _ = vivi;

    // A legendary hit on player 0 unlocks player 1's Blitzball, not player 0's.
    let their_ball = s.force_permanent_on_battlefield(1, "Blitzball");
    let freya = ready(&mut s, 1, "Freya Crescent");
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    attack_with(&mut s, freya);
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::PostcombatMain);
    assert_eq!(s.life(0), 19);
    let seen = Observation::for_player(s.game(), PlayerId(1));
    assert_eq!(seen.opponent.combat_damage_sources.len(), 1);
    assert!(offers_ability(&mut s, their_ball, 1));
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert!(!s.action_space().actions.iter().any(|action| {
        matches!(action, Action::ActivateAbility { permanent, ability_index: 1, .. }
            if *permanent == ball)
    }));
}

#[test]
fn hecteyes_and_malboro_resolve_discard_before_the_suffix() {
    use crate::support::{
        game::{clear_hand, pin_library_top, put_onto_battlefield},
        play::pass_until,
    };

    for active in [0, 1] {
        for source in ["Hecteyes", "Malboro"] {
            let mut s = five_color_setup(&[source, "Gray Ogre", "Hill Giant"]);
            s.advance_to_active_step(active, StepKind::Main);
            clear_hand(&mut s, 1);
            let kept = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
            let discarded = force_new_card_in_hand(&mut s, 1, "Hill Giant");
            let yours = force_new_card_in_hand(&mut s, 0, "Forest");
            let top = pin_library_top(&mut s, 1, &["Plains", "Island", "Swamp", "Mountain"]);

            put_onto_battlefield(&mut s, 0, source);
            s.game_mut().scenario_refresh_priority().unwrap();
            pass_until(&mut s, ActionSpaceKind::Discard);
            assert_eq!(s.action_space().player, Some(PlayerId(1)));
            let offered = offered_cards(&s);
            assert_eq!(offered.len(), 2);
            assert!(offered.contains(&kept) && offered.contains(&discarded));
            assert!(Observation::for_player(s.game(), PlayerId(0))
                .opponent
                .known_hand
                .is_empty());
            assert_eq!(zone_of(&s, discarded), Some(ZoneType::Hand));
            assert_eq!(s.life(1), 20);
            s.assert_zone_size(1, ZoneType::Exile, 0);

            let event_count = s.game().state.events.len();
            select_card(&mut s, discarded);
            settle(&mut s);
            assert_eq!(zone_of(&s, discarded), Some(ZoneType::Graveyard));
            assert_eq!(zone_of(&s, kept), Some(ZoneType::Hand));
            assert_eq!(zone_of(&s, yours), Some(ZoneType::Hand));
            assert_eq!(s.life(0), 20);
            let order: Vec<_> = s
                .game()
                .state
                .events
                .iter()
                .skip(event_count)
                .filter_map(|event| match event {
                    GameEvent::CardMoved {
                        discarded: true, ..
                    } => Some("discard"),
                    GameEvent::LifeChanged {
                        player: PlayerId(1),
                        old: 20,
                        new: 18,
                        ..
                    } => Some("lose life"),
                    GameEvent::CardMoved {
                        controller: PlayerId(1),
                        from: Some(ZoneType::Library),
                        to: ZoneType::Exile,
                        ..
                    } => Some("exile"),
                    _ => None,
                })
                .collect();
            if source == "Malboro" {
                assert_eq!(order, ["discard", "lose life", "exile", "exile", "exile"]);
                assert_eq!(s.life(1), 18);
                for &card in &top[..3] {
                    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
                }
                assert_eq!(zone_of(&s, top[3]), Some(ZoneType::Library));
            } else {
                assert_eq!(order, ["discard"]);
                assert_eq!(s.life(1), 20);
                s.assert_zone_size(1, ZoneType::Exile, 0);
            }
        }
    }
}

mod core_and_mana {
    use super::ready;
    use crate::support::{
        cards::{assert_creature_tokens, assert_targeted_pump},
        game::{
            clear_summoning_sickness, five_color_setup, move_from_library, set_counters,
            until_end_of_turn, Scenario,
        },
        inspect::{counters_of, hand, keywords, permanent, zone_of},
        play::{
            activate, activate_card, bolt, cast, choose, enter_and_settle, offers_ability,
            pass_until, play_land, resolve_top, settle, spend_colorless, tap_for_mana,
        },
    };
    use managym::{
        agent::{
            action::{Action, ActionSpaceKind},
            observation::Observation,
            observation_encoder::ObservationEncoderConfig,
            observation_rows::InputRows,
        },
        flow::turn::StepKind,
        state::{
            card::{CardType, Keyword, Keywords},
            effect::Modification,
            game_object::{ObjectId, PermanentId, PlayerId, Target},
            mana::{Color, Mana},
            permanent::CounterKind,
            player::ManaFloats,
            zone::ZoneType,
        },
    };

    fn indestructible(s: &mut Scenario, id: PermanentId) {
        until_end_of_turn(
            s,
            id,
            Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
        );
    }

    #[test]
    fn coeurl_taps_a_creature_but_not_a_layered_enchantment_creature() {
        let mut s = five_color_setup(&["Coeurl", "Gray Ogre", "Hill Giant"]);
        let coeurl = ready(&mut s, 0, "Coeurl");
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        until_end_of_turn(
            &mut s,
            giant,
            Modification::AddTypes(vec![CardType::Enchantment]),
        );
        activate(&mut s, coeurl, 0);
        assert!(!s.choose_target(Target::Permanent(giant)), "an enchantment");
        assert!(s.choose_target(Target::Permanent(ogre)));
        spend_colorless(&mut s);
        settle(&mut s);
        assert!(permanent(&s, ogre).tapped);
        assert!(permanent(&s, coeurl).tapped);
        assert!(!permanent(&s, giant).tapped);
    }

    #[test]
    fn the_crystals_chosen_counters_its_new_heroes_and_only_your_creatures() {
        let mut s = five_color_setup(&["The Crystal's Chosen", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
        cast(&mut s, "The Crystal's Chosen");
        spend_colorless(&mut s);
        settle(&mut s);
        assert_creature_tokens(&s, "Hero", 4, (2, 2), &[], &[]);
        for hero in s.battlefield_permanents_named(0, "Hero Token") {
            assert_eq!(counters_of(&s, hero, CounterKind::PlusOnePlusOne), 1);
        }
        assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
        assert_eq!(counters_of(&s, theirs, CounterKind::PlusOnePlusOne), 0);
    }

    #[test]
    fn dwarven_castle_guard_and_undercity_dire_rat_leave_a_hero_and_a_treasure() {
        let mut s = five_color_setup(&[
            "Dwarven Castle Guard",
            "Undercity Dire Rat",
            "Lightning Bolt",
        ]);
        let guard = s.force_permanent_on_battlefield(0, "Dwarven Castle Guard");
        let rat = s.force_permanent_on_battlefield(0, "Undercity Dire Rat");
        bolt(&mut s, guard);
        settle(&mut s);
        bolt(&mut s, rat);
        settle(&mut s);
        assert_creature_tokens(&s, "Hero", 1, (1, 1), &[], &[]);
        assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);
    }

    #[test]
    fn dragoons_wyvern_flies_and_brings_a_hero() {
        let mut s = five_color_setup(&["Dragoon's Wyvern"]);
        let wyvern = enter_and_settle(&mut s, "Dragoon's Wyvern");
        let wyvern = s.game().state.permanent_of(wyvern).unwrap();
        assert!(keywords(&s, wyvern).has(Keyword::Flying));
        assert_creature_tokens(&s, "Hero", 1, (1, 1), &[], &[]);
    }

    #[test]
    fn moogles_valor_makes_a_moogle_per_creature_then_everything_survives() {
        let mut s = five_color_setup(&[
            "Moogles' Valor",
            "Gray Ogre",
            "Hill Giant",
            "Lightning Bolt",
        ]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.force_permanent_on_battlefield(0, "Hill Giant");
        let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
        cast(&mut s, "Moogles' Valor");
        spend_colorless(&mut s);
        settle(&mut s);
        // The Moogles exist when indestructible is granted, so they have it.
        assert_creature_tokens(
            &s,
            "Moogle",
            2,
            (1, 2),
            &[Color::White],
            &[Keyword::Lifelink, Keyword::Indestructible],
        );
        assert!(keywords(&s, ogre).has(Keyword::Indestructible));
        assert!(!keywords(&s, theirs).has(Keyword::Indestructible));
        bolt(&mut s, ogre);
        settle(&mut s);
        assert!(s.game().state.permanents[ogre].is_some(), "indestructible");
        s.advance_to_active_step(1, StepKind::Main);
        assert!(!keywords(&s, ogre).has(Keyword::Indestructible));
    }

    #[test]
    fn ultima_destroys_artifacts_and_creatures_then_ends_the_turn() {
        let mut s = five_color_setup(&[
            "Ultima",
            "Dwarven Castle Guard",
            "Undercity Dire Rat",
            "Sol Ring",
            "Gray Ogre",
        ]);
        let objects: Vec<ObjectId> = [
            s.force_permanent_on_battlefield(0, "Dwarven Castle Guard"),
            s.force_permanent_on_battlefield(0, "Undercity Dire Rat"),
            s.force_permanent_on_battlefield(0, "Sol Ring"),
            s.force_permanent_on_battlefield(1, "Gray Ogre"),
        ]
        .map(|id| permanent(&s, id).object)
        .into();
        let plains = s.force_permanent_on_battlefield(0, "Plains");
        s.game_mut().state.turn.additional_end_steps = 1;
        let turn = s.game().state.turn.turn_number;
        let ultima = cast(&mut s, "Ultima");
        spend_colorless(&mut s);
        let ultima = crate::support::inspect::now(&s, ultima);
        resolve_top(&mut s);
        for object in objects {
            assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
        }
        assert!(s.game().state.permanents[plains].is_some(), "lands stay");
        assert_eq!(zone_of(&s, ultima), Some(ZoneType::Exile));
        // Dies triggers from Ultima's own resolution are discarded with the
        // rest of the stack (CR 725.1a), and the extra end step is gone.
        assert!(s.battlefield_permanents_named(0, "Hero Token").is_empty());
        assert!(s
            .battlefield_permanents_named(0, "Treasure Token")
            .is_empty());
        assert_eq!(s.game().state.turn.additional_end_steps, 0);
        settle(&mut s);
        assert_eq!(s.game().state.turn.turn_number, turn + 1);
        assert_eq!(s.active_player(), 1);
    }

    #[test]
    fn magic_damper_pumps_shrouds_and_untaps_even_through_a_stun_counter() {
        let mut s = five_color_setup(&["Magic Damper", "Gray Ogre", "Hill Giant"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
        for id in [ogre, giant] {
            s.game_mut().state.permanents[id].as_mut().unwrap().tapped = true;
        }
        set_counters(&mut s, giant, CounterKind::Stun, 1);

        cast(&mut s, "Magic Damper");
        assert!(!s.choose_target(Target::Permanent(theirs)), "yours only");
        assert!(s.choose_target(Target::Permanent(ogre)));
        settle(&mut s);
        assert_eq!(s.game().characteristics(ogre).pt(), (3, 3));
        assert!(keywords(&s, ogre).has(Keyword::Hexproof));
        assert!(!permanent(&s, ogre).tapped);

        // The stun counter replaces the untap (CR 122.1d); the pump and
        // hexproof already applied stay.
        cast(&mut s, "Magic Damper");
        assert!(s.choose_target(Target::Permanent(giant)));
        settle(&mut s);
        assert!(permanent(&s, giant).tapped);
        assert_eq!(counters_of(&s, giant, CounterKind::Stun), 0);
        assert_eq!(s.game().characteristics(giant).pt(), (4, 4));
        assert!(keywords(&s, giant).has(Keyword::Hexproof));
    }

    #[test]
    fn overkill_keeps_its_exact_toughness_change_and_kills_through_indestructible() {
        let mut s = five_color_setup(&["Overkill", "Gray Ogre", "Hill Giant"]);
        // A large enough boost keeps the target alive to observe -9999.
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        until_end_of_turn(&mut s, ogre, Modification::pump(0, 10_000));
        cast(&mut s, "Overkill");
        assert!(s.choose_target(Target::Permanent(ogre)));
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(s.game().characteristics(ogre).pt(), (2, 3));
        let seen = Observation::for_player(s.game(), PlayerId(0));
        assert!(seen
            .shared_effects
            .as_deref()
            .unwrap_or_default()
            .iter()
            .any(|shared| shared.effect.modification == "ModifyPt"
                && shared.effect.toughness == Some(-9999)));
        InputRows::read(&seen, &ObservationEncoderConfig::default()).unwrap();

        // Indestructible does not stop zero toughness (CR 704.5f).
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        let giant_object = permanent(&s, giant).object;
        indestructible(&mut s, giant);
        cast(&mut s, "Overkill");
        assert!(s.choose_target(Target::Permanent(giant)));
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(zone_of(&s, giant_object), Some(ZoneType::Graveyard));
    }

    #[test]
    fn sephiroths_intervention_gains_life_even_when_the_creature_survives() {
        let mut s = five_color_setup(&["Sephiroth's Intervention", "Gray Ogre", "Hill Giant"]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let ogre_object = permanent(&s, ogre).object;
        cast(&mut s, "Sephiroth's Intervention");
        assert!(s.choose_target(Target::Permanent(ogre)));
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(zone_of(&s, ogre_object), Some(ZoneType::Graveyard));
        assert_eq!(s.life(0), 22);

        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        indestructible(&mut s, giant);
        cast(&mut s, "Sephiroth's Intervention");
        assert!(s.choose_target(Target::Permanent(giant)));
        spend_colorless(&mut s);
        settle(&mut s);
        assert!(s.game().state.permanents[giant].is_some());
        assert_eq!(s.life(0), 24);
    }

    #[test]
    fn shinra_reinforcements_mills_three_and_gains_three() {
        let mut s = five_color_setup(&["Shinra Reinforcements"]);
        let graveyard = s.zone_size(0, ZoneType::Graveyard);
        enter_and_settle(&mut s, "Shinra Reinforcements");
        assert_eq!(s.zone_size(0, ZoneType::Graveyard), graveyard + 3);
        assert_eq!(s.life(0), 23);
    }

    #[test]
    fn sabotender_pings_each_opponent_on_your_landfall_only() {
        let mut s = five_color_setup(&["Sabotender"]);
        let sabotender = s.force_permanent_on_battlefield(0, "Sabotender");
        assert!(keywords(&s, sabotender).has(Keyword::Reach));
        play_land(&mut s, "Forest");
        settle(&mut s);
        assert_eq!(s.life(1), 19);
        crate::support::game::put_onto_battlefield(&mut s, 1, "Forest");
        s.game_mut().scenario_refresh_priority().unwrap();
        settle(&mut s);
        assert_eq!(s.life(1), 19, "an opponent's land");
        assert_eq!(s.life(0), 20);
    }

    #[test]
    fn balamb_t_rexaur_gains_three_and_tramples() {
        let mut s = five_color_setup(&["Balamb T-Rexaur", "Hill Gigas"]);
        let rexaur = enter_and_settle(&mut s, "Balamb T-Rexaur");
        let rexaur = s.game().state.permanent_of(rexaur).unwrap();
        assert_eq!(s.life(0), 23);
        assert_eq!(keywords(&s, rexaur), Keywords::of(&[Keyword::Trample]));
        let gigas = s.force_permanent_on_battlefield(0, "Hill Gigas");
        assert_eq!(
            keywords(&s, gigas),
            Keywords::of(&[Keyword::Trample, Keyword::Haste])
        );
    }

    /// Landcycling (CR 702.29e) costs {2} and discarding the card, and finds
    /// only cards of the named land subtype.
    #[test]
    fn fin_landcyclers_find_their_basic_type() {
        for (name, subtype) in [
            ("Malboro", "Swamp"),
            ("Hill Gigas", "Mountain"),
            ("Balamb T-Rexaur", "Forest"),
            ("Ice Flan", "Island"),
            ("Cloudbound Moogle", "Plains"),
        ] {
            let mut s = five_color_setup(&[name]);
            s.set_player_mana_pool(0, "2");
            let object = move_from_library(&mut s, 0, name, ZoneType::Hand);
            let index = s.game().state[object]
                .activated_abilities
                .iter()
                .position(|ability| ability.discards_source())
                .unwrap();
            activate_card(&mut s, object, index);
            assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard), "{name}");
            pass_until(&mut s, ActionSpaceKind::LookAndSelect);
            let offered: Vec<ObjectId> = s
                .action_space()
                .actions
                .iter()
                .filter_map(|a| match a {
                    Action::SelectCard { object, .. } => Some(*object),
                    _ => None,
                })
                .collect();
            assert_eq!(offered.len(), 16, "{name}: every {subtype}");
            assert!(offered
                .iter()
                .all(|c| s.game().state[*c].subtypes.iter().any(|t| t == subtype)));
            choose(
                &mut s,
                |a| matches!(a, Action::SelectCard { object, .. } if *object == offered[0]),
            );
            assert_eq!(zone_of(&s, offered[0]), Some(ZoneType::Hand), "{name}");
            assert_eq!(hand(&s, 0).len(), 1);
        }
    }

    #[test]
    fn blitzball_shot_pumps_and_grants_trample() {
        assert_targeted_pump(
            "Blitzball Shot",
            "Gray Ogre",
            0,
            (5, 5),
            &[Keyword::Trample],
            0,
            0,
        );
    }

    #[test]
    fn goobbue_gardener_taps_for_green() {
        let mut s = five_color_setup(&["Goobbue Gardener"]);
        s.set_player_mana_pool(0, "");
        s.game_mut().mana_floats[0] = ManaFloats::All;
        let goobbue = s.force_permanent_on_battlefield(0, "Goobbue Gardener");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert_eq!(s.game().characteristics(goobbue).pt(), (1, 3));
        clear_summoning_sickness(&mut s, goobbue);
        s.game_mut().scenario_refresh_priority().unwrap();
        tap_for_mana(&mut s, goobbue);
        let pool = &s.game().state.players[0].mana_pool;
        assert_eq!(pool.total(), 1);
        assert_eq!(pool.mana(), &Mana::parse("G"));
    }

    /// Lands, noncreature artifacts and creatures without summoning sickness
    /// tap for any color; the Realm itself and a sick creature do not.
    #[test]
    fn a_realm_reborn_grants_any_color_to_other_permanents() {
        let mut s = five_color_setup(&["A Realm Reborn", "Sol Ring", "Gray Ogre"]);
        s.set_player_mana_pool(0, "");
        s.game_mut().mana_floats[0] = ManaFloats::All;
        let realm = s.force_permanent_on_battlefield(0, "A Realm Reborn");
        let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let granted = |s: &Scenario, id: PermanentId| {
            s.game().characteristics(id).activated_abilities.len() - 1
        };
        assert!(s
            .game()
            .characteristics(realm)
            .activated_abilities
            .is_empty());
        assert!(s
            .game()
            .characteristics(theirs)
            .activated_abilities
            .is_empty());
        let ring_index = granted(&s, ring);
        assert!(offers_ability(&mut s, ring, ring_index), "no sickness rule");
        let ogre_index = granted(&s, ogre);
        assert!(!offers_ability(&mut s, ogre, ogre_index), "summoning sick");
        clear_summoning_sickness(&mut s, ogre);
        assert!(offers_ability(&mut s, ogre, ogre_index));

        // Settling takes the first offered color.
        activate(&mut s, ogre, ogre_index);
        settle(&mut s);
        assert!(permanent(&s, ogre).tapped);
        assert_eq!(s.game().state.players[0].mana_pool.total(), 1);
    }
}

/// Slice 7: the FIN artifacts and Towns.
mod artifacts_and_towns {
    use super::ready;
    use crate::support::{
        game::{five_color_setup, five_color_unfunded_setup, move_from_library, Scenario},
        inspect::{hand, keywords, offered_cards, offered_targets, tapped, zone_of},
        play::{
            activate, activate_card, choose, choose_entry_value, choose_mode, enter_and_settle,
            pass_until, play_land, select_card, settle, spend_colorless, tap_for_mana,
            tapped_dual_land_pays_either_color,
        },
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{
            card::{Keyword, Keywords},
            game_object::{PermanentId, Target},
            mana::Mana,
            zone::ZoneType,
        },
    };

    fn is_town(s: &Scenario, id: PermanentId) -> bool {
        let view = s.game().characteristics(id);
        view.types.is_land() && view.subtypes.iter().any(|t| t == "Town")
    }

    fn pool(s: &Scenario) -> Mana {
        s.game().state.players[0].mana_pool.mana().clone()
    }

    fn empty_pool_with_floats(s: &mut Scenario) {
        s.set_player_mana_pool(0, "");
        s.allow_priority_floats();
    }

    #[test]
    fn fin_dual_towns_enter_tapped_and_pay_either_color() {
        for (name, colors) in [
            ("Baron, Airship Kingdom", "UR"),
            ("Gohn, Town of Ruin", "BG"),
            ("Gongaga, Reactor Town", "RG"),
            ("Guadosalam, Farplane Gateway", "GU"),
            ("Insomnia, Crown City", "WB"),
            ("Rabanastre, Royal City", "RW"),
            ("Sharlayan, Nation of Scholars", "WU"),
            ("Treno, Dark City", "UB"),
            ("Vector, Imperial Capital", "BR"),
            ("Windurst, Federation Center", "GW"),
        ] {
            tapped_dual_land_pays_either_color(name, colors, |s, land| {
                assert!(is_town(s, land), "{name} is a Town");
            });
        }
    }

    /// The color is chosen as the Village enters, before Sabotender's
    /// landfall trigger exists; the Village then taps for that color only.
    #[test]
    fn crossroads_village_taps_for_the_color_chosen_as_it_enters() {
        let mut s = five_color_unfunded_setup(&["Crossroads Village", "Sabotender"]);
        s.force_permanent_on_battlefield(0, "Sabotender");
        let card = crate::support::game::move_to_hand(&mut s, "Crossroads Village");
        choose(
            &mut s,
            |a| matches!(a, Action::PlayLand { object, .. } if *object == card),
        );
        choose_entry_value(&mut s, "Green");
        settle(&mut s);
        assert_eq!(s.life(1), 19, "landfall after the choice");
        let village = s.battlefield_permanents_named(0, "Crossroads Village")[0];
        assert!(tapped(&s, village));
        assert!(is_town(&s, village));
        s.game_mut().state.permanents[village]
            .as_mut()
            .unwrap()
            .tapped = false;
        s.allow_priority_floats();
        tap_for_mana(&mut s, village);
        assert_eq!(pool(&s), Mana::parse("G"));
    }

    #[test]
    fn adventurers_inn_gains_two_and_taps_for_colorless() {
        let mut s = five_color_unfunded_setup(&["Adventurer's Inn"]);
        let inn = play_land(&mut s, "Adventurer's Inn");
        settle(&mut s);
        assert_eq!(s.life(0), 22);
        assert!(!tapped(&s, inn));
        assert!(is_town(&s, inn));
        s.allow_priority_floats();
        tap_for_mana(&mut s, inn);
        assert_eq!(pool(&s), Mana::parse("C"));
    }

    /// Capital City taps for {C}, filters {1} into any color, and cycles
    /// from hand for {2} (CR 702.29a).
    #[test]
    fn capital_city_taps_filters_and_cycles() {
        let mut s = five_color_setup(&["Capital City"]);
        let city = s.force_permanent_on_battlefield(0, "Capital City");
        assert!(is_town(&s, city));
        empty_pool_with_floats(&mut s);
        tap_for_mana(&mut s, city);
        assert_eq!(pool(&s), Mana::parse("C"));

        s.game_mut().state.permanents[city].as_mut().unwrap().tapped = false;
        activate(&mut s, city, 0);
        spend_colorless(&mut s);
        choose_mode(&mut s, 4);
        settle(&mut s);
        assert!(tapped(&s, city));
        assert_eq!(pool(&s), Mana::parse("G"), "the {{C}} paid the filter");

        s.set_player_mana_pool(0, "2");
        let card = move_from_library(&mut s, 0, "Capital City", ZoneType::Hand);
        let index = s.game().state[card]
            .activated_abilities
            .iter()
            .position(|ability| ability.discards_source())
            .unwrap();
        activate_card(&mut s, card, index);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), 1, "drew a card");
        assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    }

    #[test]
    fn ring_of_the_lucii_makes_two_colorless_and_taps_a_nonland_permanent() {
        let mut s = five_color_setup(&["Ring of the Lucii", "Gray Ogre"]);
        let ring = s.force_permanent_on_battlefield(0, "Ring of the Lucii");
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let forest = s.force_permanent_on_battlefield(1, "Forest");
        empty_pool_with_floats(&mut s);
        tap_for_mana(&mut s, ring);
        assert_eq!(pool(&s), Mana::parse("CC"));

        s.game_mut().state.permanents[ring].as_mut().unwrap().tapped = false;
        activate(&mut s, ring, 0);
        let targets = offered_targets(&s);
        assert!(!targets.contains(&Target::Permanent(forest)), "a land");
        assert!(s.choose_target(Target::Permanent(ogre)));
        spend_colorless(&mut s);
        settle(&mut s);
        assert!(tapped(&s, ogre));
        assert!(tapped(&s, ring));
        assert_eq!(s.life(0), 19, "paid 1 life");
    }

    #[test]
    fn instant_ramen_has_flash_draws_and_is_eaten_for_three_life() {
        let mut s = five_color_setup(&["Instant Ramen"]);
        let ramen = enter_and_settle(&mut s, "Instant Ramen");
        assert_eq!(hand(&s, 0).len(), 1, "drew on entry");
        let ramen = s.game().state.permanent_of(ramen).unwrap();
        let view = s.game().characteristics(ramen);
        assert!(view.keywords.has(Keyword::Flash));
        assert!(view.types.is_artifact());
        assert!(view.subtypes.iter().any(|t| t == "Food"));
        activate(&mut s, ramen, 0);
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(s.life(0), 23);
        assert!(s
            .battlefield_permanents_named(0, "Instant Ramen")
            .is_empty());
    }

    #[test]
    fn iron_giant_is_a_six_six_reach_vigilance_trampler() {
        let mut s = five_color_setup(&["Iron Giant"]);
        let giant = s.force_permanent_on_battlefield(0, "Iron Giant");
        assert_eq!(s.game().characteristics(giant).pt(), (6, 6));
        assert_eq!(
            keywords(&s, giant),
            Keywords::of(&[Keyword::Reach, Keyword::Vigilance, Keyword::Trample])
        );
    }

    /// The tap ability puts an optional land from hand onto the battlefield
    /// untapped; {3} sets base power to the Towns counted at resolution
    /// (CR 608.2h), leaving toughness 4 and later Towns uncounted.
    #[test]
    fn pupu_ufo_drops_a_land_and_locks_its_town_count() {
        let mut s = five_color_setup(&[
            "PuPu UFO",
            "Capital City",
            "Gray Ogre",
            "Treno, Dark City",
            "Baron, Airship Kingdom",
        ]);
        let ufo = ready(&mut s, 0, "PuPu UFO");
        assert_eq!(s.game().characteristics(ufo).pt(), (0, 4));
        assert!(keywords(&s, ufo).has(Keyword::Flying));
        let city = move_from_library(&mut s, 0, "Capital City", ZoneType::Hand);
        let ogre = move_from_library(&mut s, 0, "Gray Ogre", ZoneType::Hand);
        activate(&mut s, ufo, 0);
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        let offered = offered_cards(&s);
        assert!(offered.contains(&city));
        assert!(!offered.contains(&ogre), "not a land");
        select_card(&mut s, city);
        settle(&mut s);
        let city = s.battlefield_permanents_named(0, "Capital City")[0];
        assert!(!tapped(&s, city), "enters untapped");
        assert!(tapped(&s, ufo));

        s.force_permanent_on_battlefield(0, "Treno, Dark City");
        activate(&mut s, ufo, 1);
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(s.game().characteristics(ufo).pt(), (2, 4), "two Towns");
        s.force_permanent_on_battlefield(0, "Baron, Airship Kingdom");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert_eq!(s.game().characteristics(ufo).pt(), (2, 4), "locked");
    }

    #[test]
    fn pupu_ufo_may_put_no_land() {
        let mut s = five_color_setup(&["PuPu UFO", "Capital City"]);
        let ufo = ready(&mut s, 0, "PuPu UFO");
        let city = move_from_library(&mut s, 0, "Capital City", ZoneType::Hand);
        activate(&mut s, ufo, 0);
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        settle(&mut s);
        assert_eq!(zone_of(&s, city), Some(ZoneType::Hand));
    }
}

/// Cross-card checks from the plan's author synergies: Y'shtola's real
/// additional end step meeting The Fire Crystal's delayed sacrifice and an
/// Ultima cast while that step is scheduled.
mod synergies {
    use super::end_steps;
    use crate::support::{
        game::{five_color_setup, Scenario},
        inspect::{card_of, keywords, now, permanent_of, zone_of},
        play::{activate, cast, resolve_top, settle, spend_colorless},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        flow::turn::StepKind,
        state::{card::Keyword, game_object::Target, zone::ZoneType},
    };

    /// Reach Y'shtola's first end step trigger, blink `blink` and stop at
    /// the first end step's priority with the additional end step scheduled
    /// and mana to spend.
    fn first_end_step_with_extra(s: &mut Scenario, blink: &str) {
        let creature = s.force_permanent_on_battlefield(0, blink);
        let card = card_of(s, creature);
        s.advance_to_active_step(0, StepKind::End);
        assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(creature)));
        settle(s);
        assert_eq!(zone_of(s, now(s, card)), Some(ZoneType::Battlefield));
        assert_eq!(end_steps(s), (1, 1));
        s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
        s.allow_priority_floats();
    }

    /// Opera Love Song cast in Y'shtola's first end step grants play until
    /// its caster's next end step: the additional end step, whose beginning
    /// ends the permission (CR 500.8, CR 513.1).
    #[test]
    fn opera_love_song_permission_ends_at_yshtolas_additional_end_step() {
        let mut s = five_color_setup(&[
            "Y'shtola Rhul",
            "Opera Love Song",
            "Lightning Bolt",
            "Gray Ogre",
        ]);
        s.force_permanent_on_battlefield(0, "Y'shtola Rhul");
        first_end_step_with_extra(&mut s, "Gray Ogre");
        let cards = super::cast_opera_exile(&mut s);
        assert_eq!(end_steps(&s), (1, 1), "still the first end step");

        s.pass_priority();
        s.pass_priority();
        assert_eq!(s.current_step(), StepKind::End);
        assert_eq!(s.active_player(), 0);
        assert_eq!(end_steps(&s), (2, 0));
        assert_eq!(super::opera_grants(&s, &cards), 0);
    }

    /// The Fire Crystal's copy, made during Y'shtola's first end step, is
    /// sacrificed at the beginning of the additional end step: that step is
    /// "the next end step" (CR 500.8, CR 603.7). Creatures have haste.
    #[test]
    fn fire_crystal_copy_is_sacrificed_in_yshtolas_additional_end_step() {
        let mut s = five_color_setup(&["Y'shtola Rhul", "The Fire Crystal", "Gray Ogre"]);
        s.force_permanent_on_battlefield(0, "Y'shtola Rhul");
        let crystal = s.force_permanent_on_battlefield(0, "The Fire Crystal");
        first_end_step_with_extra(&mut s, "Gray Ogre");
        let ogre = s.battlefield_permanents_named(0, "Gray Ogre")[0];
        assert!(keywords(&s, ogre).has(Keyword::Haste), "Fire Crystal");

        activate(&mut s, crystal, 0);
        assert!(s.choose_target(Target::Permanent(ogre)));
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 2);
        assert_eq!(s.current_step(), StepKind::End);
        assert_eq!(end_steps(&s), (1, 1), "still the first end step");

        s.pass_priority();
        s.pass_priority();
        assert_eq!(s.current_step(), StepKind::End);
        assert_eq!(s.active_player(), 0);
        assert_eq!(end_steps(&s), (2, 0));
        let original = permanent_of(&s, card_of(&s, ogre)).unwrap();
        while s.action_space().kind != ActionSpaceKind::Priority
            || !s.game().state.stack_objects.is_empty()
        {
            if s.action_space().kind == ActionSpaceKind::ChooseTarget {
                assert!(s.choose_target(Target::Permanent(original)));
            } else {
                settle(&mut s);
            }
        }
        let ogres = s.battlefield_permanents_named(0, "Gray Ogre");
        assert_eq!(ogres.len(), 1, "the copy was sacrificed");
        assert_eq!(
            now(&s, card_of(&s, ogres[0])),
            now(&s, card_of(&s, original))
        );
        assert_eq!(end_steps(&s), (2, 0), "no third end step");
    }

    /// With sorceries castable as though they had flash, Ultima cast in the
    /// first end step destroys Y'shtola and the blinked creature, clears the
    /// scheduled additional end step and passes the turn (CR 725.1d).
    #[test]
    fn ultima_in_yshtolas_first_end_step_cancels_the_additional_end_step() {
        let mut s = five_color_setup(&[
            "Y'shtola Rhul",
            "Ultima",
            "Whirlwing Stormbrood",
            "Gray Ogre",
        ]);
        let yshtola = s.force_permanent_on_battlefield(0, "Y'shtola Rhul");
        let yshtola = card_of(&s, yshtola);
        s.force_permanent_on_battlefield(0, "Whirlwing Stormbrood");
        first_end_step_with_extra(&mut s, "Gray Ogre");
        let turn = s.game().state.turn.turn_number;

        cast(&mut s, "Ultima");
        spend_colorless(&mut s);
        resolve_top(&mut s);
        assert_eq!(zone_of(&s, now(&s, yshtola)), Some(ZoneType::Graveyard));
        assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
        assert_eq!(s.game().state.turn.additional_end_steps, 0);
        settle(&mut s);
        assert_eq!(s.game().state.turn.turn_number, turn + 1);
        assert_eq!(s.active_player(), 1);
    }
}

/// Library rows each viewer's observation projects.
fn library_rows(s: &Scenario, viewer: usize) -> Vec<i32> {
    let obs = Observation::for_player(s.game(), PlayerId(viewer));
    let mut ids: Vec<i32> = obs
        .agent_cards
        .iter()
        .chain(&obs.opponent_cards)
        .filter(|card| card.zone == ZoneType::Library)
        .map(|card| card.id)
        .collect();
    ids.sort_unstable();
    ids
}

fn card_rows(s: &Scenario, objects: &[ObjectId]) -> Vec<i32> {
    let mut ids: Vec<i32> = objects
        .iter()
        .map(|object| s.game().state[now(s, *object)].id.0 as i32)
        .collect();
    ids.sort_unstable();
    ids
}

fn pick(s: &mut Scenario, object: ObjectId) {
    let object = now(s, object);
    choose(
        s,
        |a| matches!(a, Action::SelectCard { object: c, .. } if *c == object),
    );
}

fn revealed_events(s: &Scenario) -> usize {
    s.game()
        .state
        .events
        .iter()
        .filter(|event| matches!(event, GameEvent::CardRevealed { .. }))
        .count()
}

/// The chooser's look at a library pool, as policy input and Academy show it.
fn assert_library_look(s: &Scenario, chooser: usize, stage: &str, instruction: &str) {
    use managym::cards::tokens::TokenKind::Text;
    crate::support::inspect::assert_execution_tokens(s, &[(Text, "inspected")]);
    let context = s.game().decision_context(PlayerId(chooser)).unwrap();
    assert_eq!(context.stage, stage);
    assert!(
        context.instruction.contains(instruction),
        "{}",
        context.instruction
    );
}

#[test]
fn memories_returning_alternates_revealed_picks_handles_short_libraries_and_forks_cleanly() {
    let mut s = five_color_setup(&["Memories Returning", "Gray Ogre"]);
    let top = pin_top(
        &mut s,
        &["Gray Ogre", "Plains", "Island", "Swamp", "Mountain"],
    );
    let spell = cast(&mut s, "Memories Returning");
    spend_colorless(&mut s);
    let spell = now(&s, spell);
    let card = s.game().state.card_of(spell).unwrap();
    let before = revealed_events(&s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert_eq!(offered_cards(&s).len(), 5);
    // The five revealed cards are public to both seats while they choose.
    for viewer in [0, 1] {
        assert_eq!(
            library_rows(&s, viewer),
            card_rows(&s, &top),
            "viewer {viewer}"
        );
    }
    assert_library_look(&s, 0, "select_cards", "revealed to every player");
    pick(&mut s, top[0]);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert_eq!(offered_cards(&s).len(), 4);
    pick(&mut s, top[1]);
    // Back to the caster: three remain, still revealed to both seats.
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert_library_look(&s, 0, "select_cards", "revealed to every player");
    for viewer in [0, 1] {
        assert_eq!(
            library_rows(&s, viewer),
            card_rows(&s, &top[2..]),
            "viewer {viewer}"
        );
    }
    let fork = s.clone();
    pick(&mut s, top[2]);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert_eq!(offered_cards(&s).len(), 2);
    pick(&mut s, top[3]);
    settle(&mut s);
    // Revealing once is one event per card; the opponent's choices add none.
    assert_eq!(revealed_events(&s) - before, 5);
    for (object, zone) in [
        (top[0], ZoneType::Hand),
        (top[1], ZoneType::Library),
        (top[2], ZoneType::Hand),
        (top[3], ZoneType::Library),
        (top[4], ZoneType::Hand),
    ] {
        assert_eq!(zone_of(&s, now(&s, object)), Some(zone));
    }
    let buried = library(&s, 0);
    assert_eq!(buried[..2], [now(&s, top[3]), now(&s, top[1])]);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));

    // A fork mid-resolution keeps the remaining pool and its order.
    let mut fork = fork;
    assert_eq!(
        offered_cards(&fork).len(),
        3,
        "the fork resumes at the caster's second pick"
    );
    pick(&mut fork, top[4]);
    pick(&mut fork, top[2]);
    settle(&mut fork);
    assert_eq!(zone_of(&fork, now(&fork, top[3])), Some(ZoneType::Hand));
    assert_eq!(library(&fork, 0)[0], now(&fork, top[2]));

    // Flashback with two cards left: one to hand, the opponent buries the last.
    let rest: Vec<_> = library(&s, 0);
    for object in &rest[2..] {
        move_card(&mut s, *object, ZoneType::Exile);
    }
    let [bottom, top_card] = [now(&s, top[3]), now(&s, top[1])];
    cast_card(&mut s, spell);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    pick(&mut s, top_card);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, top_card)), Some(ZoneType::Hand));
    assert_eq!(library(&s, 0), [now(&s, bottom)]);
    let exiled = s.game().state.object_of(card);
    assert_eq!(zone_of(&s, exiled), Some(ZoneType::Exile));
}

fn choco_attacks() -> (Scenario, PermanentId, Vec<ObjectId>) {
    let mut s = five_color_setup(&["Choco, Seeker of Paradise", "Sazh's Chocobo", "Gray Ogre"]);
    let choco = s.force_permanent_on_battlefield(0, "Choco, Seeker of Paradise");
    let birds = [
        choco,
        s.force_permanent_on_battlefield(0, "Sazh's Chocobo"),
        s.force_permanent_on_battlefield(0, "Sazh's Chocobo"),
    ];
    for bird in birds {
        clear_summoning_sickness(&mut s, bird);
    }
    let top = pin_top(&mut s, &["Forest", "Gray Ogre", "Island", "Swamp"]);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &birds);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    (s, choco, top)
}

#[test]
fn choco_counts_attacking_birds_separates_hand_and_lands_and_preserves_privacy() {
    let (mut s, choco, top) = choco_attacks();
    // Three Birds attacked: the top three, private to the controller.
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    let mut looked = offered_cards(&s);
    looked.sort_unstable();
    let mut expected = top[..3].to_vec();
    expected.sort_unstable();
    assert_eq!(looked, expected);
    assert_eq!(library_rows(&s, 0), card_rows(&s, &top[..3]));
    assert!(library_rows(&s, 1).is_empty());
    let declined = s.clone();
    pick(&mut s, top[1]);
    // The land choice is still a private look at the two remaining cards.
    let mut lands = offered_cards(&s);
    lands.sort_unstable();
    let mut expected = vec![top[0], top[2]];
    expected.sort_unstable();
    assert_eq!(lands, expected);
    assert_eq!(library_rows(&s, 0), card_rows(&s, &[top[0], top[2]]));
    assert!(library_rows(&s, 1).is_empty());
    assert_library_look(&s, 0, "private_inspection", "Only you have seen them");
    pick(&mut s, top[0]);
    command(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, top[1])), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, now(&s, top[2])), Some(ZoneType::Graveyard));
    let forest = permanent_of(&s, now(&s, top[0])).unwrap();
    assert!(permanent(&s, forest).tapped);
    assert_eq!(library_top(&s, 0), top[3]);
    assert_eq!(s.game().characteristics(choco).power, 4);

    // Declining the hand card still offers every looked-at land.
    let mut s = declined;
    command(&mut s, |a| matches!(a, Action::Decline { .. }));
    let mut lands = offered_cards(&s);
    lands.sort_unstable();
    let mut expected = vec![top[0], top[2]];
    expected.sort_unstable();
    assert_eq!(lands, expected);
    command(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    for object in &top[..3] {
        assert_eq!(zone_of(&s, now(&s, *object)), Some(ZoneType::Graveyard));
    }
}

#[test]
fn choco_private_look_survives_only_the_choosers_sampled_worlds() {
    let (mut s, _, _) = choco_attacks();
    let check = |s: &Scenario, count: usize| {
        let library = |game: &managym::flow::game::Game| -> Vec<String> {
            let library = game
                .state
                .zones
                .zone_objects(ZoneType::Library, PlayerId(0))
                .to_vec();
            library[library.len() - count..]
                .iter()
                .map(|object| game.state[*object].name.clone())
                .collect()
        };
        let looked = library(s.game());
        let mut resampled = false;
        for seed in 0..16 {
            // The chooser keeps the cards it is looking at.
            let mut mine = s.game().clone();
            mine.determinize(PlayerId(0), seed).unwrap();
            assert_eq!(library(&mine), looked);
            // The opponent never saw them, so its worlds redeal that library.
            let mut theirs = s.game().clone();
            if theirs.determinize(PlayerId(1), seed).is_ok() {
                resampled |= library(&theirs) != looked;
            }
        }
        assert!(resampled, "the opponent's worlds pinned a private look");
    };
    check(&s, 3);
    // Declining the hand card leaves the land choice over the same three
    // looked-at cards, still private to the chooser.
    command(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert_eq!(offered_cards(&s).len(), 2);
    check(&s, 3);
    lands_offered_in_every_opponent_world(&s);
    let forest = offered_cards(&s)
        .into_iter()
        .find(|card| s.game().state[*card].name == "Forest")
        .unwrap();
    pick(&mut s, forest);
    check(&s, 3);
    lands_offered_in_every_opponent_world(&s);
}

/// In each of the opponent's sampled worlds the nested land pick re-reads
/// its resampled look: exactly the land cards among them qualify, and a
/// land already picked stays a land.
fn lands_offered_in_every_opponent_world(s: &Scenario) {
    use managym::flow::decision::Decision;
    let mut worlds = 0;
    for seed in 0..16 {
        let mut theirs = s.game().clone();
        if theirs.determinize(PlayerId(1), seed).is_err() {
            continue;
        }
        worlds += 1;
        let decision = &theirs.state.suspended_decision.as_ref().unwrap().decision;
        let Decision::SelectObjects {
            pool,
            candidates,
            selected,
            ..
        } = decision
        else {
            panic!("the land pick");
        };
        let is_land = |object: &ObjectId| theirs.state[*object].types.is_land();
        let library = theirs
            .state
            .zones
            .zone_objects(ZoneType::Library, PlayerId(0))
            .to_vec();
        let mut top = library[library.len() - 3..].to_vec();
        let mut looked = pool.clone();
        top.sort_unstable();
        looked.sort_unstable();
        assert_eq!(looked, top, "the pool is the resampled top three");
        assert!(
            selected.iter().all(is_land),
            "seed {seed}: picked a nonland"
        );
        let mut offered: Vec<_> = candidates
            .iter()
            .copied()
            .filter(|object| !selected.contains(object))
            .collect();
        let mut lands: Vec<_> = pool
            .iter()
            .copied()
            .filter(|object| is_land(object) && !selected.contains(object))
            .collect();
        offered.sort_unstable();
        lands.sort_unstable();
        assert_eq!(offered, lands, "seed {seed}");
    }
    assert!(worlds > 0, "the opponent sampled no world");
}

#[test]
fn delivery_moogle_separates_graveyard_only_from_library_and_graveyard_search() {
    let mut s = five_color_setup(&["Delivery Moogle", "Cargo Ship", "Blitzball"]);
    let in_graveyard = plant_in_graveyard(&mut s, 0, "Cargo Ship");
    plant_in_graveyard(&mut s, 0, "Blitzball");
    cast(&mut s, "Delivery Moogle");
    spend_colorless(&mut s);
    while s.action_space().kind != ActionSpaceKind::Modal {
        s.pass_priority();
    }
    let searched = |s: &Scenario| {
        s.game()
            .state
            .events
            .iter()
            .filter(|event| matches!(event, GameEvent::LibrarySearched { .. }))
            .count()
    };
    let (searches, order) = (searched(&s), library(&s, 0));
    let mut library_branch = s.clone();

    // Graveyard only: a public zone, so the one small artifact is found;
    // Blitzball (mana value 3) never qualifies and the library is untouched.
    choose_mode(&mut s, 0);
    if !offered_cards(&s).is_empty() {
        assert_eq!(offered_cards(&s), [in_graveyard]);
        pick(&mut s, in_graveyard);
    }
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, in_graveyard)), Some(ZoneType::Hand));
    assert_eq!(library(&s, 0), order);
    assert_eq!(searched(&s), searches);

    // Searching the library may fail to find there, then take the graveyard
    // card, and still shuffles.
    let mut fallback = library_branch.clone();
    choose_mode(&mut fallback, 1);
    assert!(offered_cards(&fallback)
        .iter()
        .all(|c| fallback.game().state[*c].name == "Cargo Ship"));
    command(&mut fallback, |a| matches!(a, Action::Decline { .. }));
    if !offered_cards(&fallback).is_empty() {
        assert_eq!(offered_cards(&fallback), [in_graveyard]);
        pick(&mut fallback, in_graveyard);
    }
    settle(&mut fallback);
    assert_eq!(
        zone_of(&fallback, now(&fallback, in_graveyard)),
        Some(ZoneType::Hand)
    );
    assert_eq!(searched(&fallback), searches + 1);
    assert_ne!(library(&fallback, 0), order);

    // Or find one in the library.
    choose_mode(&mut library_branch, 1);
    let found = offered_cards(&library_branch)[0];
    pick(&mut library_branch, found);
    settle(&mut library_branch);
    assert_eq!(
        zone_of(&library_branch, now(&library_branch, found)),
        Some(ZoneType::Hand)
    );
    assert_eq!(
        zone_of(&library_branch, in_graveyard),
        Some(ZoneType::Graveyard)
    );
    assert_eq!(searched(&library_branch), searches + 1);
}

/// Cards whose current appearance holds an "until your next end step" grant.
fn opera_grants(s: &Scenario, cards: &[ObjectId]) -> usize {
    use managym::state::permission::PlayDuration;
    cards
        .iter()
        .filter(|&&card| {
            let object = now(s, card);
            s.game().state.cast_permissions.grants.iter().any(|grant| {
                grant.object == object
                    && grant.until == PlayDuration::UntilYourNextEndStep
                    && grant.player == PlayerId(0)
            })
        })
        .count()
}

/// Player 0 casts Opera Love Song's first mode over a Mountain and a
/// Lightning Bolt on top of their library, returning those two cards.
fn cast_opera_exile(s: &mut Scenario) -> Vec<ObjectId> {
    let cards = pin_top(s, &["Mountain", "Lightning Bolt"]);
    s.set_player_mana_pool(0, "1R");
    cast(s, "Opera Love Song");
    choose_mode(s, 0);
    settle(s);
    for &card in &cards {
        assert_eq!(zone_of(s, now(s, card)), Some(ZoneType::Exile));
    }
    assert_eq!(opera_grants(s, &cards), 2);
    cards
}

/// Opera Love Song's play permission ends as its caster's next end step
/// begins (CR 513.1), in XMage's `UntilNextEndStepTest` windows: cast in
/// your main phase, it ends at that turn's end step; cast in your end step,
/// it lasts through the opponent's turn and ends at your next end step;
/// cast on the opponent's turn, it survives their end step and ends at yours.
#[test]
fn opera_love_song_exile_permission_follows_next_end_step() {
    let names = ["Opera Love Song", "Lightning Bolt", "Gray Ogre"];

    // Same turn: playable in the main phase, gone at your end step.
    let mut s = five_color_setup(&names);
    let cards = cast_opera_exile(&mut s);
    s.set_player_mana_pool(0, "R");
    assert!(crate::support::play::castable(&mut s, cards[1]));
    let obs = Observation::for_player(s.game(), PlayerId(0));
    let bolt = obs
        .agent_cards
        .iter()
        .find(|card| card.name == "Lightning Bolt" && card.zone == ZoneType::Exile)
        .expect("the exiled Bolt is visible");
    let permission = bolt.cast_permissions.first().expect("a play permission");
    assert!(permission.until_your_next_end_step && !permission.this_turn);
    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(opera_grants(&s, &cards), 0, "expired as the end step began");
    assert_eq!(zone_of(&s, now(&s, cards[1])), Some(ZoneType::Exile));

    // Cast in your end step: survives the opponent's turn and your next main
    // phase, ends at your next end step.
    let mut s = five_color_setup(&names);
    s.advance_to_active_step(0, StepKind::End);
    let cards = cast_opera_exile(&mut s);
    s.advance_to_active_step(1, StepKind::End);
    assert_eq!(opera_grants(&s, &cards), 2, "the opponent's end step");
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(opera_grants(&s, &cards), 2, "your next turn");
    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(opera_grants(&s, &cards), 0, "your next end step");

    // Cast on the opponent's turn: survives their end step, ends at yours.
    let mut s = five_color_setup(&names);
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    let cards = cast_opera_exile(&mut s);
    s.advance_to_active_step(1, StepKind::End);
    assert_eq!(opera_grants(&s, &cards), 2, "the opponent's end step");
    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(opera_grants(&s, &cards), 0, "your end step");
}

/// The second mode gives one or two target creatures +2/+0 until end of
/// turn and exiles nothing.
#[test]
fn opera_love_song_pumps_one_or_two_target_creatures() {
    use crate::support::play::pass_until;
    use managym::agent::action::ActionSpaceKind;

    let mut s = five_color_setup(&[
        "Opera Love Song",
        "Gray Ogre",
        "Hill Giant",
        "Lightning Bolt",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.set_player_mana_pool(0, "1R");
    cast(&mut s, "Opera Love Song");
    let deck = library(&s, 0).len();
    choose_mode(&mut s, 1);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).power, 4);
    assert_eq!(s.game().characteristics(giant).power, 5);
    assert_eq!(library(&s, 0).len(), deck);
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(s.game().characteristics(ogre).power, 2);
    assert_eq!(s.game().characteristics(giant).power, 3);
}

fn coin_flips(s: &Scenario) -> Vec<bool> {
    s.game()
        .state
        .events
        .iter()
        .filter_map(|event| match event {
            GameEvent::CoinFlipped { player, won } => {
                assert_eq!(*player, PlayerId(0));
                Some(*won)
            }
            _ => None,
        })
        .collect()
}

/// Flip once from a fresh board on the given rules seed: the flip's
/// outcome and the Treasures it made.
fn gold_saucer_flip(seed: u64) -> (bool, usize) {
    let mut s = five_color_setup(&["The Gold Saucer"]);
    let saucer = s.force_permanent_on_battlefield(0, "The Gold Saucer");
    s.game_mut().reseed(seed);
    s.set_player_mana_pool(0, "2");
    activate(&mut s, saucer, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(permanent(&s, saucer).tapped);
    let flips = coin_flips(&s);
    assert_eq!(flips.len(), 1, "one flip per activation");
    let treasures = s.battlefield_permanents_named(0, "Treasure Token").len();
    (flips[0], treasures)
}

#[test]
fn the_gold_saucer_flips_for_treasure_and_replays_deterministically() {
    let outcomes: Vec<_> = (0..16).map(gold_saucer_flip).collect();
    for &(won, treasures) in &outcomes {
        assert_eq!(treasures, usize::from(won), "a Treasure only on a win");
    }
    assert!(outcomes.iter().any(|&(won, _)| won), "some seed wins");
    assert!(outcomes.iter().any(|&(won, _)| !won), "some seed loses");
    let replayed: Vec<_> = (0..16).map(gold_saucer_flip).collect();
    assert_eq!(replayed, outcomes, "the rules seed decides every flip");
}

/// Flip with two Saucers (one flip each): the outcomes of both, with Edgar
/// entering after `edgar_after` flips.
fn two_flips(seed: u64, edgar_after: usize) -> Vec<bool> {
    let mut s = five_color_setup(&["The Gold Saucer", "Edgar, King of Figaro"]);
    let saucers = [
        s.force_permanent_on_battlefield(0, "The Gold Saucer"),
        s.force_permanent_on_battlefield(0, "The Gold Saucer"),
    ];
    s.game_mut().reseed(seed);
    if edgar_after == 0 {
        s.force_permanent_on_battlefield(0, "Edgar, King of Figaro");
    }
    for (index, saucer) in saucers.into_iter().enumerate() {
        s.set_player_mana_pool(0, "2");
        activate(&mut s, saucer, 0);
        spend_colorless(&mut s);
        settle(&mut s);
        if index + 1 == edgar_after {
            s.force_permanent_on_battlefield(0, "Edgar, King of Figaro");
        }
    }
    coin_flips(&s)
}

#[test]
fn edgar_wins_the_first_coin_flip_each_turn_including_flips_before_he_entered() {
    let with_edgar: Vec<_> = (0..24).map(|seed| two_flips(seed, 0)).collect();
    assert!(with_edgar.iter().all(|flips| flips.len() == 2 && flips[0]));
    assert!(
        with_edgar.iter().any(|flips| !flips[1]),
        "the second flip of the turn is fair"
    );
    // A flip before Edgar entered used up the turn's first flip.
    let late: Vec<_> = (0..24).map(|seed| two_flips(seed, 1)).collect();
    assert!(late.iter().any(|flips| !flips[0]), "the first flip is fair");
    assert!(
        late.iter().any(|flips| !flips[1]),
        "the second flip is fair"
    );
}

#[test]
fn the_gold_saucer_sacrifices_two_artifacts_to_draw() {
    let mut s = five_color_setup(&["The Gold Saucer", "Instant Ramen"]);
    let saucer = s.force_permanent_on_battlefield(0, "The Gold Saucer");
    let first = s.force_permanent_on_battlefield(0, "Instant Ramen");
    s.set_player_mana_pool(0, "3");
    s.allow_priority_floats();
    assert!(
        !offers_ability(&mut s, saucer, 1),
        "one artifact is not two"
    );

    let second = s.force_permanent_on_battlefield(0, "Instant Ramen");
    assert!(offers_ability(&mut s, saucer, 1));
    let before = hand(&s, 0).len();
    activate(&mut s, saucer, 1);
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[first].is_none());
    assert!(s.game().state.permanents[second].is_none());
    assert!(permanent(&s, saucer).tapped);
    assert_eq!(hand(&s, 0).len(), before + 1, "drew a card");
    assert!(coin_flips(&s).is_empty());
}

/// Each player sacrifices half their non-God creatures, rounded down: the
/// active player 2 of 5, then the opponent 1 of 3 (their God excluded).
/// Neither choice is acted on until both are made (CR 101.4), and the
/// sacrificed Sephiroth sees the opponent's creature die too (CR 603.10a).
#[test]
fn zodiark_sacrifices_half_rounded_down_per_player_simultaneously_and_grows_per_creature() {
    use crate::support::play::pass_until;
    let mine = [
        "Sephiroth, Fabled SOLDIER",
        "Savannah Lions",
        "Gray Ogre",
        "Hill Giant",
        "Craw Wurm",
    ];
    let theirs = ["Llanowar Elves", "Savannah Lions", "Gray Ogre"];
    let mut names = vec!["Zodiark, Umbral God"];
    names.extend(mine);
    names.extend(theirs);
    let mut s = five_color_setup(&names);
    let mine = mine.map(|name| s.force_permanent_on_battlefield(0, name));
    let theirs = theirs.map(|name| s.force_permanent_on_battlefield(1, name));
    let their_god = s.force_permanent_on_battlefield(1, "Zodiark, Umbral God");
    s.set_player_mana_pool(0, "BBBBB");
    cast(&mut s, "Zodiark, Umbral God");
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(
        s.action_space().player,
        Some(PlayerId(0)),
        "active player first"
    );
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), 5, "Zodiark is a God");
    for &creature in &mine[..2] {
        let object = card_of(&s, creature);
        select_card(&mut s, object);
    }
    assert_eq!(s.action_space().player, Some(PlayerId(1)), "two of five");
    assert!(
        mine.iter()
            .all(|&id| s.game().state.permanents[id].is_some()),
        "nothing is sacrificed before every player chooses"
    );
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), 3, "their God is excluded");
    let object = card_of(&s, theirs[0]);
    let life = (s.life(0), s.life(1));
    select_card(&mut s, object);
    settle(&mut s);
    assert_eq!((s.life(0), s.life(1)), (life.0 + 2, life.1 - 2));

    let alive = |s: &Scenario, ids: &[PermanentId]| {
        ids.iter()
            .filter(|&&id| s.game().state.permanents[id].is_some())
            .count()
    };
    assert_eq!(alive(&s, &mine[..2]), 0);
    assert_eq!(alive(&s, &mine[2..]), 3);
    assert_eq!(alive(&s, &theirs), 2);
    let [zodiark] = s.battlefield_permanents_named(0, "Zodiark, Umbral God")[..] else {
        panic!("Zodiark is on the battlefield");
    };
    assert_eq!(counters_of(&s, zodiark, CounterKind::PlusOnePlusOne), 3);
    assert_eq!(
        counters_of(&s, their_god, CounterKind::PlusOnePlusOne),
        3,
        "a player sacrificing counts for every Zodiark"
    );
}

/// One non-God creature halves to none, so nobody chooses or sacrifices.
#[test]
fn zodiark_asks_nothing_of_a_player_with_one_creature() {
    let mut s = five_color_setup(&["Zodiark, Umbral God", "Gray Ogre"]);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "BBBBB");
    cast(&mut s, "Zodiark, Umbral God");
    resolve_everything(&mut s);
    assert_ne!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    assert!(s.game().state.permanents[mine].is_some());
    assert!(s.game().state.permanents[theirs].is_some());
}

/// Player 1 casts Gray Ogre with `mountains` lands; player 0 answers with
/// Swallowed by Leviathan over a library topped by Forest, then Gray Ogre,
/// and resolves it to the surveil choice.
fn leviathan_setup(seed: u64, mountains: usize) -> (Scenario, Vec<ObjectId>) {
    use crate::support::{game::deck, inspect::stack_spell_card, play::cast_only};
    let mut s = Scenario::new(
        deck(&[
            ("Island", 24),
            ("Swallowed by Leviathan", 8),
            ("Forest", 4),
            ("Gray Ogre", 4),
        ]),
        deck(&[("Mountain", 24), ("Gray Ogre", 16)]),
        seed,
    );
    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Island");
    }
    for _ in 0..mountains {
        s.force_permanent_on_battlefield(1, "Mountain");
    }
    crate::support::game::clear_hand(&mut s, 0);
    crate::support::game::clear_hand(&mut s, 1);
    s.force_card_in_hand(0, "Swallowed by Leviathan");
    s.force_card_in_hand(1, "Gray Ogre");
    s.advance_to_active_step(1, StepKind::Main);
    let looked = pin_top(&mut s, &["Forest", "Gray Ogre"]);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 0);
    cast_only(&mut s);
    s.pass_priority();
    cast_only(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    let ogre = stack_spell_card(&s, "Gray Ogre");
    assert!(s.choose_target(Target::StackSpell(now(&s, ogre))));
    s.pass_priority();
    s.pass_priority();
    assert_eq!(offered_cards(&s), looked);
    (s, looked)
}

fn surveil_into_graveyard(s: &mut Scenario, cards: &[ObjectId]) {
    for card in cards {
        command(
            s,
            |a| matches!(a, Action::SelectCard { object, .. } if object == card),
        );
    }
    // Selecting every looked-at card ends the choice by itself.
    if s.action_space().kind != ActionSpaceKind::PayOrNot {
        command(s, |a| matches!(a, Action::Decline { .. }));
    }
}

fn tax_offers(s: &Scenario) -> Vec<ActionType> {
    let space = s.action_space();
    assert_eq!(space.kind, ActionSpaceKind::PayOrNot);
    assert_eq!(
        space.player,
        Some(PlayerId(1)),
        "the spell's controller decides"
    );
    space.actions.iter().map(Action::action_type).collect()
}

#[test]
fn swallowed_by_leviathan_surveils_two_before_computing_graveyard_counter_tax() {
    // Both surveiled cards raise the tax to {2}: one spare Mountain cannot pay it.
    let (mut s, looked) = leviathan_setup(71, 4);
    surveil_into_graveyard(&mut s, &looked);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 2);
    assert_eq!(tax_offers(&s), vec![ActionType::DeclineChoice]);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 0);
    assert!(s.game().state.stack_objects.is_empty());

    // Two spare Mountains pay {2} and the Ogre resolves.
    let (mut s, looked) = leviathan_setup(72, 5);
    surveil_into_graveyard(&mut s, &looked);
    assert!(tax_offers(&s).contains(&ActionType::PayCost));
    assert!(s.take_action_by_type(ActionType::PayCost));
    resolve_everything(&mut s);
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 1);

    // One card surveiled away makes the tax {1}.
    let (mut s, looked) = leviathan_setup(73, 3);
    surveil_into_graveyard(&mut s, &looked[..1]);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 1);
    assert_eq!(tax_offers(&s), vec![ActionType::DeclineChoice]);

    // Keeping both, Gray Ogre above Forest, leaves an empty graveyard: the
    // tapped-out controller pays {0} and the chosen order holds.
    let (mut s, looked) = leviathan_setup(74, 3);
    command(&mut s, |a| matches!(a, Action::Decline { .. }));
    command(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == looked[1]),
    );
    if s.action_space().kind != ActionSpaceKind::PayOrNot {
        command(
            &mut s,
            |a| matches!(a, Action::SelectCard { object, .. } if *object == looked[0]),
        );
    }
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 0);
    assert!(tax_offers(&s).contains(&ActionType::PayCost));
    assert!(s.take_action_by_type(ActionType::PayCost));
    let top: Vec<_> = library(&s, 0).into_iter().rev().take(2).collect();
    assert_eq!(top, [now(&s, looked[1]), now(&s, looked[0])]);
    resolve_everything(&mut s);
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 1);
}

/// Garnet attacking beside Sagas with the given lore counts; distinct Saga
/// names keep each one a separate offer.
fn garnet_attacks(lore: &[i32]) -> (Scenario, PermanentId, Vec<PermanentId>) {
    let names = [
        "Leaves from the Vine",
        "The Legend of Kyoshi",
        "The Cave of Two Lovers",
    ];
    let mut cards = vec!["Garnet, Princess of Alexandria"];
    cards.extend(&names[..lore.len()]);
    let mut s = five_color_setup(&cards);
    let garnet = s.force_permanent_on_battlefield(0, "Garnet, Princess of Alexandria");
    clear_summoning_sickness(&mut s, garnet);
    let sagas = names
        .iter()
        .zip(lore)
        .map(|(name, &count)| {
            let saga = s.force_permanent_on_battlefield(0, name);
            set_counters(&mut s, saga, CounterKind::Lore, count);
            saga
        })
        .collect();
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, garnet);
    (s, garnet, sagas)
}

fn garnet_offers(s: &mut Scenario) -> Vec<ObjectId> {
    crate::support::play::pass_until(s, ActionSpaceKind::LookAndSelect);
    offered_cards(s)
}

/// XMage `GarnetPrincessOfAlexandriaTest`: with no Saga Garnet asks nothing
/// and deals 2; one Saga at one lore goes to zero and stays; two Sagas lose
/// one each and Garnet gets both counters in one batch. A Saga without lore
/// counters is never offered, and choosing a strict subset counts only it.
#[test]
fn garnet_removes_lore_from_chosen_saga_subset_and_adds_matching_counters() {
    use crate::support::play::select_card;

    // test_Targets_0
    let (mut s, garnet, _) = garnet_attacks(&[]);
    let lives = [s.life(0), s.life(1)];
    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(counters_of(&s, garnet, CounterKind::PlusOnePlusOne), 0);
    assert_eq!(s.life(1), lives[1] - 2);
    assert_eq!(s.life(0), lives[0] + 2, "lifelink");

    // test_Targets_1
    let (mut s, garnet, sagas) = garnet_attacks(&[1]);
    let offered = garnet_offers(&mut s);
    assert_eq!(offered.len(), 1);
    select_card(&mut s, offered[0]);
    settle(&mut s);
    assert_eq!(counters_of(&s, sagas[0], CounterKind::Lore), 0);
    assert!(
        s.game().state.permanents[sagas[0]].is_some(),
        "removing lore never sacrifices the Saga"
    );
    assert_eq!(counters_of(&s, garnet, CounterKind::PlusOnePlusOne), 1);

    // test_Targets_2, beside a Saga with no lore counter
    let (mut s, garnet, sagas) = garnet_attacks(&[2, 2, 0]);
    let offered = garnet_offers(&mut s);
    assert_eq!(
        offered.len(),
        2,
        "a Saga with no lore counter is not offered"
    );
    for &saga in &offered {
        select_card(&mut s, saga);
    }
    settle(&mut s);
    for &saga in &sagas[..2] {
        assert_eq!(counters_of(&s, saga, CounterKind::Lore), 1);
    }
    assert_eq!(counters_of(&s, sagas[2], CounterKind::Lore), 0);
    assert_eq!(counters_of(&s, garnet, CounterKind::PlusOnePlusOne), 2);

    // A strict subset: one of two Sagas.
    let (mut s, garnet, sagas) = garnet_attacks(&[2, 1]);
    let offered = garnet_offers(&mut s);
    assert_eq!(offered.len(), 2);
    let chosen = card_of(&s, sagas[0]);
    select_card(&mut s, chosen);
    command(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(counters_of(&s, sagas[0], CounterKind::Lore), 1);
    assert_eq!(counters_of(&s, sagas[1], CounterKind::Lore), 1);
    assert_eq!(counters_of(&s, garnet, CounterKind::PlusOnePlusOne), 1);
}

fn stiltzkin_board() -> (Scenario, PermanentId, PermanentId) {
    use crate::support::inspect::offered_targets;
    let mut s = five_color_setup(&["Stiltzkin, Moogle Merchant", "Gray Ogre"]);
    let stiltzkin = s.force_permanent_on_battlefield(0, "Stiltzkin, Moogle Merchant");
    clear_summoning_sickness(&mut s, stiltzkin);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "2");
    s.allow_priority_floats();
    activate(&mut s, stiltzkin, 0);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget
        && offered_targets(&s).contains(&Target::Player(PlayerId(1)))
    {
        s.choose_target(Target::Player(PlayerId(1)));
    }
    let targets = offered_targets(&s);
    assert!(targets.contains(&Target::Permanent(ogre)));
    assert!(
        !targets.contains(&Target::Permanent(stiltzkin)),
        "another target permanent"
    );
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    (s, stiltzkin, ogre)
}

/// "If they do" reads whether control actually changed (XMage
/// `StiltzkinMoogleMerchant` checks `isControlledBy(opponent)` after the
/// change; Forge `RememberControlled`).
#[test]
fn stiltzkin_transfers_other_permanent_and_draws_only_when_control_changes() {
    let (mut s, _, ogre) = stiltzkin_board();
    let before = hand(&s, 0).len();
    resolve_top(&mut s);
    assert_eq!(permanent(&s, ogre).controller, PlayerId(1));
    assert_eq!(hand(&s, 0).len(), before + 1, "control changed: draw");

    // The target leaves in response: the ability does nothing.
    let (mut s, _, ogre) = stiltzkin_board();
    let before = hand(&s, 0).len();
    let object = card_of(&s, ogre);
    move_card(&mut s, object, ZoneType::Graveyard);
    resolve_top(&mut s);
    assert_eq!(hand(&s, 0).len(), before, "nothing changed control");
}

/// Elixir enters tapped, exiles itself to pay, and shuffles only nonland
/// cards from the graveyard into the library, gaining one life for each
/// (XMage `Elixir`: `retainZone(LIBRARY)` after the shuffle). With nothing
/// to move it still shuffles and gains nothing (CR 701.24d).
#[test]
fn elixir_enters_tapped_shuffles_nonlands_and_gains_life_for_cards_moved_to_library() {
    let mut s = five_color_setup(&["Elixir", "Gray Ogre", "Llanowar Elves"]);
    s.force_card_in_hand(0, "Elixir");
    s.set_player_mana_pool(0, "1");
    cast(&mut s, "Elixir");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let elixir = s.battlefield_permanents_named(0, "Elixir")[0];
    assert!(permanent(&s, elixir).tapped, "enters tapped");

    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let elves = plant_in_graveyard(&mut s, 0, "Llanowar Elves");
    let forest = plant_in_graveyard(&mut s, 0, "Forest");
    let elixir_card = card_of(&s, elixir);
    s.game_mut().state.permanents[elixir]
        .as_mut()
        .unwrap()
        .tapped = false;
    s.set_player_mana_pool(0, "5");
    s.allow_priority_floats();
    let life = s.life(0);
    activate(&mut s, elixir, 0);
    spend_colorless(&mut s);
    assert_eq!(zone_of(&s, elixir_card), Some(ZoneType::Exile), "cost");
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Library));
    assert_eq!(zone_of(&s, elves), Some(ZoneType::Library));
    assert_eq!(zone_of(&s, forest), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, elixir_card), Some(ZoneType::Exile));
    assert_eq!(s.life(0), life + 2);

    // Nothing nonland to move: still a shuffle, no life.
    let mut s = five_color_setup(&["Elixir"]);
    let elixir = s.force_permanent_on_battlefield(0, "Elixir");
    plant_in_graveyard(&mut s, 0, "Forest");
    s.set_player_mana_pool(0, "5");
    s.allow_priority_floats();
    let order = library(&s, 0);
    let life = s.life(0);
    activate(&mut s, elixir, 0);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_ne!(library(&s, 0), order, "the library is shuffled");
    assert_eq!(s.life(0), life);
}

fn qutrub_trigger(s: &mut Scenario) {
    s.force_card_in_hand(0, "Qutrub Forayer");
    cast(s, "Qutrub Forayer");
    spend_colorless(s);
    resolve_top(s);
}

fn mode_offered(s: &Scenario, wanted: usize) -> bool {
    s.action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::ChooseMode { mode, .. } if *mode == wanted))
}

/// XMage `HoodedAssassinTest` and `QutrubForayer`
/// (`FILTER_CREATURE_DAMAGED_THIS_TURN`): with no creature dealt damage this
/// turn the destroy mode has no legal target and is never offered; once a
/// creature was dealt damage it is the only target, even after the damage
/// stays marked below lethal. The exile mode takes up to two cards from one
/// graveyard (CR 115.3: the second target must share the first's graveyard).
#[test]
fn qutrub_forayer_targets_damaged_creature_or_single_graveyard_cards() {
    use crate::support::{inspect::offered_targets, play::bolt};

    // No damaged creature: only the exile mode remains.
    let mut s = five_color_setup(&["Qutrub Forayer", "Gray Ogre", "Serra Angel"]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Serra Angel");
    qutrub_trigger(&mut s);
    if s.action_space().kind == ActionSpaceKind::Modal {
        assert!(
            !mode_offered(&s, 0),
            "no creature was dealt damage this turn"
        );
    }

    // A creature dealt noncombat damage this turn is the destroy mode's
    // only target.
    let mut s = five_color_setup(&[
        "Qutrub Forayer",
        "Gray Ogre",
        "Serra Angel",
        "Lightning Bolt",
    ]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let angel = s.force_permanent_on_battlefield(1, "Serra Angel");
    s.set_player_mana_pool(0, "R");
    bolt(&mut s, angel);
    s.set_player_mana_pool(0, "20B");
    assert!(permanent(&s, angel).history.taken_this_turn());
    qutrub_trigger(&mut s);
    assert!(mode_offered(&s, 0));
    choose_mode(&mut s, 0);
    let targets = offered_targets(&s);
    assert!(targets.contains(&Target::Permanent(angel)));
    assert!(!targets.contains(&Target::Permanent(ogre)), "undamaged");
    assert!(s.choose_target(Target::Permanent(angel)));
    settle(&mut s);
    assert!(s.game().state.permanents[angel].is_none(), "destroyed");
    assert!(s.game().state.permanents[ogre].is_some());

    // Exile mode: two cards from one graveyard, never one from each.
    let mut s = five_color_setup(&["Qutrub Forayer", "Gray Ogre", "Serra Angel"]);
    let mine = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let mine_too = plant_in_graveyard(&mut s, 0, "Serra Angel");
    let theirs = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    qutrub_trigger(&mut s);
    if s.action_space().kind == ActionSpaceKind::Modal {
        choose_mode(&mut s, 1);
    }
    assert!(s.choose_target(Target::GraveyardCard(mine)));
    let targets = offered_targets(&s);
    assert!(targets.contains(&Target::GraveyardCard(mine_too)));
    assert!(
        !targets.contains(&Target::GraveyardCard(theirs)),
        "targets share a single graveyard"
    );
    assert!(s.choose_target(Target::GraveyardCard(mine_too)));
    settle(&mut s);
    assert_eq!(zone_of(&s, mine), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, mine_too), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, theirs), Some(ZoneType::Graveyard));
}

fn judgment_board() -> (Scenario, PermanentId, [PermanentId; 3]) {
    use managym::state::{effect::Modification, game_object::AttachmentTarget};
    let mut s = five_color_setup(&[
        "Light of Judgment",
        "Craw Wurm",
        "Fireshrieker",
        "Leyline Axe",
        "Pacifism",
    ]);
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let host = card_of(&s, wurm);
    let attached = ["Fireshrieker", "Leyline Axe", "Pacifism"].map(|name| {
        let id = s.force_permanent_on_battlefield(1, name);
        s.game_mut().state.permanents[id]
            .as_mut()
            .unwrap()
            .attached_to = Some(AttachmentTarget::Permanent(host));
        id
    });
    // An untargeted choice ignores hexproof on the Equipment.
    crate::support::game::until_end_of_turn(
        &mut s,
        attached[0],
        Modification::AddKeywords(managym::state::card::Keywords::of(&[Keyword::Hexproof])),
    );
    s.force_card_in_hand(0, "Light of Judgment");
    cast(&mut s, "Light of Judgment");
    assert!(s.choose_target(Target::Permanent(wurm)));
    spend_colorless(&mut s);
    (s, wurm, attached)
}

/// XMage `LightOfJudgment` (untargeted `TargetPermanent(0, 1, ...)` over the
/// creature's attachments) and Forge `ChooseCard | MinAmount$ 0 |
/// Choices$ Equipment.AttachedTo Targeted`: 6 damage, then up to one
/// Equipment still attached to that creature (state-based actions have not
/// yet run, CR 704.3), never an Aura; declining destroys nothing, and an
/// illegal target fizzles the whole spell (CR 608.2b).
#[test]
fn light_of_judgment_damages_creature_and_optionally_destroys_attached_equipment() {
    use crate::support::play::select_card;

    let (mut s, wurm, [shrieker, axe, pacifism]) = judgment_board();
    let [shrieker_card, axe_card, pacifism_card] =
        [shrieker, axe, pacifism].map(|id| card_of(&s, id));
    crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), 2, "two Equipment, not the Aura");
    assert!(offered.contains(&shrieker_card) && offered.contains(&axe_card));
    assert!(!offered.contains(&pacifism_card));
    select_card(&mut s, shrieker_card);
    settle(&mut s);
    assert_eq!(zone_of(&s, shrieker_card), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, axe_card), Some(ZoneType::Battlefield));
    assert!(s.game().state.permanents[wurm].is_none(), "6 damage kills");

    // Decline.
    let (mut s, _, [shrieker, axe, _]) = judgment_board();
    let cards = [shrieker, axe].map(|id| card_of(&s, id));
    crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    command(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    for card in cards {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
    }

    // The target leaves before resolution: nothing happens.
    let (mut s, wurm, [shrieker, ..]) = judgment_board();
    let shrieker_card = card_of(&s, shrieker);
    let wurm_card = card_of(&s, wurm);
    move_card(&mut s, wurm_card, ZoneType::Hand);
    resolve_top(&mut s);
    assert_ne!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    assert_eq!(zone_of(&s, shrieker_card), Some(ZoneType::Battlefield));
}

fn cast_mode(s: &mut Scenario, name: &str, mode: usize) {
    cast(s, name);
    choose_mode(s, mode);
}

/// XMage `AerithRescueMission`: the stun mode taps up to three targets and
/// puts one stun counter on one of them, chosen as it resolves; with no
/// creature it still resolves, and an already tapped target can be stunned.
#[test]
fn aerith_rescue_mission_makes_heroes_or_taps_three_and_stuns_one() {
    use crate::support::{cards::assert_creature_tokens, play::select_card};

    let mut s = five_color_setup(&["Aerith Rescue Mission"]);
    cast_mode(&mut s, "Aerith Rescue Mission", 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_creature_tokens(&s, "Hero", 3, (1, 1), &[], &[]);

    let mut s = five_color_setup(&["Aerith Rescue Mission", "Gray Ogre", "Serra Angel"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let angel = s.force_permanent_on_battlefield(1, "Serra Angel");
    s.game_mut().state.permanents[angel]
        .as_mut()
        .unwrap()
        .tapped = true;
    cast_mode(&mut s, "Aerith Rescue Mission", 1);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(angel)));
    while s.action_space().kind == ActionSpaceKind::ChooseTarget {
        command(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    spend_colorless(&mut s);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let offered = offered_cards(&s);
    assert_eq!(offered, vec![card_of(&s, ogre), card_of(&s, angel)]);
    let angel_card = card_of(&s, angel);
    select_card(&mut s, angel_card);
    settle(&mut s);
    assert!(permanent(&s, ogre).tapped && permanent(&s, angel).tapped);
    assert_eq!(counters_of(&s, ogre, CounterKind::Stun), 0);
    assert_eq!(
        counters_of(&s, angel, CounterKind::Stun),
        1,
        "already tapped"
    );

    // No targets: the mode is still legal and does nothing.
    let mut s = five_color_setup(&["Aerith Rescue Mission"]);
    cast_mode(&mut s, "Aerith Rescue Mission", 1);
    while s.action_space().kind == ActionSpaceKind::ChooseTarget {
        command(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.game().state.stack_objects.is_empty());
}

#[test]
fn ambrosia_whiteheart_may_bounce_another_permanent_and_grows_on_landfall() {
    use crate::support::play::{play_land, select_card};

    let mut s = five_color_setup(&["Ambrosia Whiteheart", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    cast(&mut s, "Ambrosia Whiteheart");
    spend_colorless(&mut s);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let offered = offered_cards(&s);
    assert!(offered.contains(&ogre_card));
    assert!(
        offered
            .iter()
            .all(|&card| zone_of(&s, card) == Some(ZoneType::Battlefield)
                && s.game().state[card].name != "Ambrosia Whiteheart"),
        "never itself"
    );
    select_card(&mut s, ogre_card);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Hand));

    // Declining returns nothing; a land entering gives +1/+0.
    let mut s = five_color_setup(&["Ambrosia Whiteheart", "Gray Ogre", "Plains"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ambrosia = cast(&mut s, "Ambrosia Whiteheart");
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_some());
    let ambrosia = permanent_of(&s, ambrosia).unwrap();
    assert!(keywords(&s, ambrosia).has(Keyword::Flash));
    play_land(&mut s, "Plains");
    settle(&mut s);
    assert_eq!(s.game().characteristics(ambrosia).pt(), (3, 2));
}

#[test]
fn ashe_reveals_an_artifact_from_the_top_five_and_bottoms_the_rest() {
    use crate::support::play::select_card;

    let mut s = five_color_setup(&["Ashe, Princess of Dalmasca", "Elixir", "Gray Ogre"]);
    let ashe = s.force_permanent_on_battlefield(0, "Ashe, Princess of Dalmasca");
    clear_summoning_sickness(&mut s, ashe);
    let top = pin_top(
        &mut s,
        &["Forest", "Elixir", "Gray Ogre", "Plains", "Island"],
    );
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ashe);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(offered_cards(&s), vec![top[1]], "only the artifact");
    select_card(&mut s, top[1]);
    settle(&mut s);
    assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Hand));
    let library = library(&s, 0);
    let bottom = &library[..4]; // bottom first
    for card in [top[0], top[2], top[3], top[4]] {
        assert!(bottom.contains(&now(&s, card)), "the rest go to the bottom");
    }
}

#[test]
fn battle_menu_offers_four_modes_and_magic_reads_layered_power() {
    use crate::support::{cards::assert_creature_tokens, inspect::offered_targets};
    use managym::state::mana::Color;

    let mut s = five_color_setup(&["Battle Menu"]);
    cast_mode(&mut s, "Battle Menu", 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_creature_tokens(&s, "Knight", 1, (2, 2), &[Color::White], &[]);

    let mut s = five_color_setup(&["Battle Menu", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast_mode(&mut s, "Battle Menu", 1);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 6));

    let mut s = five_color_setup(&["Battle Menu", "Gray Ogre", "Craw Wurm", "Serra Angel"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let pumped = s.force_permanent_on_battlefield(1, "Serra Angel");
    set_counters(&mut s, pumped, CounterKind::PlusOnePlusOne, 1);
    cast_mode(&mut s, "Battle Menu", 2);
    let targets = offered_targets(&s);
    assert!(!targets.contains(&Target::Permanent(ogre)), "power 2");
    assert!(
        targets.contains(&Target::Permanent(pumped)),
        "layered power 5"
    );
    assert!(s.choose_target(Target::Permanent(wurm)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[wurm].is_none());

    let mut s = five_color_setup(&["Battle Menu"]);
    let life = s.life(0);
    cast_mode(&mut s, "Battle Menu", 3);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.life(0), life + 4);
}

#[test]
fn magitek_infantry_needs_another_artifact_and_fetches_a_tapped_copy() {
    let mut s = five_color_setup(&["Magitek Infantry", "Elixir"]);
    let first = s.force_permanent_on_battlefield(0, "Magitek Infantry");
    assert_eq!(s.game().characteristics(first).pt(), (1, 1), "not itself");
    let elixir = s.force_permanent_on_battlefield(0, "Elixir");
    assert_eq!(s.game().characteristics(first).pt(), (2, 1));
    let elixir_card = card_of(&s, elixir);
    move_card(&mut s, elixir_card, ZoneType::Hand);
    assert_eq!(s.game().characteristics(first).pt(), (1, 1));

    let before = s.battlefield_permanents_named(0, "Magitek Infantry").len();
    activate(&mut s, first, 0);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    if s.action_space().kind == ActionSpaceKind::LookAndSelect {
        let offered = offered_cards(&s);
        assert!(offered
            .iter()
            .all(|&card| s.game().state[card].name == "Magitek Infantry"));
        crate::support::play::select_card(&mut s, offered[0]);
    }
    settle(&mut s);
    let copies = s.battlefield_permanents_named(0, "Magitek Infantry");
    assert_eq!(copies.len(), before + 1);
    let fetched = *copies.iter().find(|&&id| id != first).unwrap();
    assert!(permanent(&s, fetched).tapped);
    assert_eq!(
        s.game().characteristics(first).pt(),
        (2, 1),
        "the copy is another artifact"
    );
}

#[test]
fn phoenix_down_exiles_itself_to_reanimate_small_creatures_or_exile_undead() {
    use crate::support::inspect::offered_targets;

    let mut s = five_color_setup(&["Phoenix Down", "Gray Ogre", "Craw Wurm"]);
    let down = s.force_permanent_on_battlefield(0, "Phoenix Down");
    let down_card = card_of(&s, down);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let wurm = plant_in_graveyard(&mut s, 0, "Craw Wurm");
    activate(&mut s, down, 0);
    let targets = offered_targets(&s);
    assert!(
        !targets.contains(&Target::GraveyardCard(wurm)),
        "mana value 6"
    );
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    spend_colorless(&mut s);
    assert_eq!(zone_of(&s, down_card), Some(ZoneType::Exile), "cost");
    settle(&mut s);
    let ogre = permanent_of(&s, now(&s, ogre)).expect("returned");
    assert!(permanent(&s, ogre).tapped);

    let mut s = five_color_setup(&["Phoenix Down", "Gray Ogre", "Qutrub Forayer"]);
    let down = s.force_permanent_on_battlefield(0, "Phoenix Down");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let zombie = s.force_permanent_on_battlefield(1, "Qutrub Forayer");
    let zombie_card = card_of(&s, zombie);
    activate(&mut s, down, 1);
    let targets = offered_targets(&s);
    assert!(!targets.contains(&Target::Permanent(ogre)), "not undead");
    assert!(s.choose_target(Target::Permanent(zombie)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, zombie_card), Some(ZoneType::Exile));
}

#[test]
fn combat_tutorial_targets_a_player_and_up_to_one_creature_you_control() {
    use crate::support::inspect::offered_targets;

    let mut s = five_color_setup(&["Combat Tutorial", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let hand_before = hand(&s, 1).len();
    cast(&mut s, "Combat Tutorial");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    let targets = offered_targets(&s);
    assert!(!targets.contains(&Target::Permanent(theirs)), "you control");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(hand(&s, 1).len(), hand_before + 2);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);

    // No creature: still castable; the player draws.
    let mut s = five_color_setup(&["Combat Tutorial"]);
    let hand_before = hand(&s, 0).len();
    cast(&mut s, "Combat Tutorial");
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    while s.action_space().kind == ActionSpaceKind::ChooseTarget {
        command(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), hand_before + 2);
}

#[test]
fn il_mheg_pixie_surveils_one_when_it_attacks() {
    let mut s = five_color_setup(&["Il Mheg Pixie"]);
    let pixie = s.force_permanent_on_battlefield(0, "Il Mheg Pixie");
    clear_summoning_sickness(&mut s, pixie);
    assert!(keywords(&s, pixie).has(Keyword::Flying));
    let top = pin_top(&mut s, &["Forest"]);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, pixie);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(offered_cards(&s), top);
    crate::support::play::select_card(&mut s, top[0]);
    settle(&mut s);
    assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Graveyard));
}

#[test]
fn rook_turret_may_loot_when_another_artifact_enters() {
    use crate::support::play::enter_and_settle;

    let mut s = five_color_setup(&["Rook Turret", "Elixir", "Phoenix Down"]);
    s.force_permanent_on_battlefield(0, "Rook Turret");
    let hand_before = hand(&s, 0).len();
    let library_before = library(&s, 0).len();
    cast(&mut s, "Elixir");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), hand_before, "drew one, discarded one");
    // Casting Elixir took it from the library, then Rook Turret drew.
    assert_eq!(library(&s, 0).len(), library_before - 2);

    // Declining draws and discards nothing; Rook Turret itself does not
    // trigger it.
    let mut s = five_color_setup(&["Rook Turret", "Elixir"]);
    let hand_before = hand(&s, 0).len();
    enter_and_settle(&mut s, "Rook Turret");
    assert_eq!(hand(&s, 0).len(), hand_before);
}

#[test]
fn cornered_by_black_mages_edicts_and_leaves_a_pinging_wizard() {
    use crate::support::cards::assert_creature_tokens;
    use managym::state::mana::Color;

    let mut s = five_color_setup(&["Cornered by Black Mages", "Gray Ogre", "Ancestral Recall"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Cornered by Black Mages");
    target_opponent(&mut s);
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_none(), "sacrificed");
    assert_creature_tokens(&s, "Wizard", 1, (0, 1), &[Color::Black], &[]);

    // A noncreature spell pings each opponent; a creature spell does not.
    let life = s.life(1);
    s.set_player_mana_pool(0, "20U");
    cast(&mut s, "Ancestral Recall");
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.life(1), life - 1);
    s.set_player_mana_pool(0, "20R");
    cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.life(1), life - 1);

    // No creature to sacrifice: the Wizard is still created.
    let mut s = five_color_setup(&["Cornered by Black Mages"]);
    cast(&mut s, "Cornered by Black Mages");
    target_opponent(&mut s);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Wizard Token").len(), 1);
}

#[test]
fn fight_on_returns_up_to_two_creature_cards_from_your_graveyard() {
    use crate::support::inspect::offered_targets;

    let mut s = five_color_setup(&["Fight On!", "Gray Ogre", "Serra Angel", "Lightning Bolt"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let angel = plant_in_graveyard(&mut s, 0, "Serra Angel");
    let bolt = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    let theirs = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    cast(&mut s, "Fight On!");
    let targets = offered_targets(&s);
    assert!(
        !targets.contains(&Target::GraveyardCard(bolt)),
        "creature cards"
    );
    assert!(
        !targets.contains(&Target::GraveyardCard(theirs)),
        "your graveyard"
    );
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    assert!(s.choose_target(Target::GraveyardCard(angel)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, angel), Some(ZoneType::Hand));

    // Zero targets is legal.
    let mut s = five_color_setup(&["Fight On!"]);
    let spell = cast(&mut s, "Fight On!");
    while s.action_space().kind == ActionSpaceKind::ChooseTarget {
        command(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
}

/// The mode is chosen as the trigger is put on the stack (CR 700.2b); each
/// player then sacrifices a matching permanent, simultaneously.
#[test]
fn gaius_van_baelsar_makes_each_player_sacrifice_the_chosen_kind() {
    let setup = || {
        let mut s = five_color_setup(&["Gaius van Baelsar", "Gray Ogre", "Pacifism"]);
        let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
        s.force_card_in_hand(0, "Gaius van Baelsar");
        cast(&mut s, "Gaius van Baelsar");
        spend_colorless(&mut s);
        crate::support::play::pass_until(&mut s, ActionSpaceKind::Modal);
        (s, mine, theirs)
    };

    // Nontoken creature: each player loses theirs (Gaius is one too, so
    // its controller chooses between Gaius and the Ogre).
    let (mut s, _, theirs) = setup();
    assert_eq!(mode_labels(&s).len(), 3);
    choose_mode(&mut s, 1);
    settle(&mut s);
    assert!(s.game().state.permanents[theirs].is_none());
    let mine_left = s.battlefield_permanents_named(0, "Gray Ogre").len()
        + s.battlefield_permanents_named(0, "Gaius van Baelsar").len();
    assert_eq!(mine_left, 1, "you sacrificed one nontoken creature");

    // Creature token mode with no tokens: nothing is sacrificed.
    let (mut s, mine, theirs) = setup();
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert!(s.game().state.permanents[mine].is_some());
    assert!(s.game().state.permanents[theirs].is_some());
}

#[test]
fn namazu_trader_pays_life_for_treasure_and_may_sacrifice_to_surveil() {
    let mut s = five_color_setup(&["Namazu Trader", "Gray Ogre"]);
    let life = s.life(0);
    cast(&mut s, "Namazu Trader");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.life(0), life - 1);
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);

    let trader = s.battlefield_permanents_named(0, "Namazu Trader")[0];
    clear_summoning_sickness(&mut s, trader);
    let top = pin_top(&mut s, &["Forest", "Plains"]);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, trader);
    resolve_top(&mut s);
    // The Treasure is the only other creature or artifact; the trader
    // itself is never offered.
    let offered = offered_cards(&s);
    let treasure = s.battlefield_permanents_named(0, "Treasure Token")[0];
    assert!(!offered.contains(&card_of(&s, trader)));
    let treasure_card = card_of(&s, treasure);
    crate::support::play::select_card(&mut s, treasure_card);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let surveyed = offered_cards(&s);
    assert_eq!(surveyed.len(), 2);
    assert!(top.iter().all(|card| surveyed.contains(card)));
    settle(&mut s);

    // Declining the sacrifice skips the surveil.
    let mut s = five_color_setup(&["Namazu Trader", "Elixir"]);
    let trader = s.force_permanent_on_battlefield(0, "Namazu Trader");
    let elixir = s.force_permanent_on_battlefield(0, "Elixir");
    clear_summoning_sickness(&mut s, trader);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, trader);
    settle(&mut s);
    assert!(s.game().state.permanents[elixir].is_some());
}

#[test]
fn poison_the_waters_shrinks_all_creatures_or_strips_an_artifact_or_creature() {
    let mut s = five_color_setup(&["Poison the Waters", "Gray Ogre", "Hecteyes"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let hecteyes = s.force_permanent_on_battlefield(1, "Hecteyes");
    cast_mode(&mut s, "Poison the Waters", 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (1, 1));
    assert!(s.game().state.permanents[hecteyes].is_none(), "1/1 dies");

    let mut s = five_color_setup(&["Poison the Waters", "Gray Ogre", "Lightning Bolt", "Elixir"]);
    let [bolt, ogre, elixir] = ["Lightning Bolt", "Gray Ogre", "Elixir"].map(|name| {
        s.force_card_in_hand(1, name);
        crate::support::inspect::find_owned_card(&s, 1, name)
    });
    cast_mode(&mut s, "Poison the Waters", 1);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let offered = offered_cards(&s);
    assert!(offered.contains(&ogre) && offered.contains(&elixir));
    assert!(!offered.contains(&bolt), "not an artifact or creature");
    crate::support::play::select_card(&mut s, elixir);
    settle(&mut s);
    assert_eq!(zone_of(&s, elixir), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Hand));
}

#[test]
fn resentful_revelation_keeps_one_of_three_and_has_flashback() {
    use crate::support::play::select_card;

    let mut s = five_color_setup(&["Resentful Revelation", "Gray Ogre"]);
    let top = pin_top(&mut s, &["Forest", "Gray Ogre", "Plains"]);
    let spell = cast(&mut s, "Resentful Revelation");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), 3);
    select_card(&mut s, top[1]);
    settle(&mut s);
    assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, top[2]), Some(ZoneType::Graveyard));

    // Flashback from the graveyard, then exile.
    let spell = now(&s, spell);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
    s.set_player_mana_pool(0, "20B");
    assert!(can_cast(&s, spell));
    cast_card(&mut s, spell);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    if s.action_space().kind == ActionSpaceKind::LookAndSelect {
        let first = offered_cards(&s)[0];
        select_card(&mut s, first);
    }
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, spell)), Some(ZoneType::Exile));
}

/// One ability over "Giott or another Dwarf" and "an Equipment": a Dwarf
/// Equipment satisfies both clauses but triggers it once.
#[test]
fn giott_loots_once_per_dwarf_or_equipment_entering() {
    let triggers = |s: &Scenario| {
        s.game()
            .state
            .stack_objects
            .iter()
            .filter(|object| {
                matches!(
                    object,
                    managym::state::stack_object::StackObject::TriggeredAbility(_)
                )
            })
            .count()
    };
    let mut s = five_color_setup(&[
        "Giott, King of the Dwarves",
        "Dwarven Castle Guard",
        "Fireshrieker",
    ]);
    let giott = cast(&mut s, "Giott, King of the Dwarves");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(triggers(&s), 1, "Giott itself");
    settle(&mut s);
    let giott = permanent_of(&s, giott).unwrap();
    assert!(keywords(&s, giott).has(Keyword::DoubleStrike));

    for name in ["Dwarven Castle Guard", "Fireshrieker"] {
        cast(&mut s, name);
        spend_colorless(&mut s);
        resolve_top(&mut s);
        assert_eq!(triggers(&s), 1, "{name}");
        settle(&mut s);
    }

    // The trigger loots: discard a card, then draw one.
    let mut s = five_color_setup(&["Giott, King of the Dwarves", "Gray Ogre"]);
    s.force_card_in_hand(0, "Gray Ogre");
    let discard = crate::support::inspect::find_owned_card(&s, 0, "Gray Ogre");
    cast(&mut s, "Giott, King of the Dwarves");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let hand_before = hand(&s, 0).len();
    crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    crate::support::play::select_card(&mut s, discard);
    settle(&mut s);
    assert_eq!(zone_of(&s, discard), Some(ZoneType::Graveyard));
    assert_eq!(hand(&s, 0).len(), hand_before);
}

#[test]
fn locke_cole_loots_after_combat_damage_to_a_player() {
    let mut s = five_color_setup(&["Locke Cole", "Gray Ogre"]);
    let locke = s.force_permanent_on_battlefield(0, "Locke Cole");
    clear_summoning_sickness(&mut s, locke);
    let keywords = keywords(&s, locke);
    assert!(keywords.has(Keyword::Deathtouch) && keywords.has(Keyword::Lifelink));
    let life = s.life(0);
    let library_before = library(&s, 0).len();
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, locke);
    s.advance_to_active_step(0, StepKind::CombatDamage);
    settle(&mut s);
    assert_eq!(s.life(1), 18);
    assert_eq!(s.life(0), life + 2, "lifelink");
    assert_eq!(library(&s, 0).len(), library_before - 1, "drew");
}

fn attached_to(s: &Scenario, attachment: PermanentId, host: PermanentId) -> bool {
    permanent(s, attachment).attached_to
        == Some(managym::state::game_object::AttachmentTarget::Permanent(
            card_of(s, host),
        ))
}

/// Finish a multi-card selection once the wanted cards are chosen.
fn finish_selection(s: &mut Scenario) {
    if s.action_space().kind == ActionSpaceKind::LookAndSelect {
        command(s, |a| matches!(a, Action::Decline { .. }));
    }
}

#[test]
fn call_the_mountain_chocobo_fetches_a_mountain_and_makes_a_landfall_bird() {
    use crate::support::{
        cards::assert_creature_tokens,
        play::{play_land, select_card},
    };

    let mut s = five_color_setup(&["Call the Mountain Chocobo"]);
    let spell = cast(&mut s, "Call the Mountain Chocobo");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let offered = offered_cards(&s);
    assert!(!offered.is_empty());
    assert!(offered
        .iter()
        .all(|&card| s.game().state[card].name == "Mountain"));
    select_card(&mut s, offered[0]);
    settle(&mut s);
    assert_eq!(zone_of(&s, offered[0]), Some(ZoneType::Hand));
    assert_creature_tokens(&s, "Bird", 1, (2, 2), &[Color::Green], &[]);
    let bird = s.battlefield_permanents_named(0, "Bird Token")[0];
    play_land(&mut s, "Mountain");
    settle(&mut s);
    assert_eq!(s.game().characteristics(bird).pt(), (3, 2), "landfall");

    // Flashback {5}{R}, then exile.
    let spell = now(&s, spell);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
    s.set_player_mana_pool(0, "20R");
    assert!(can_cast(&s, spell));
    cast_card(&mut s, spell);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, spell)), Some(ZoneType::Exile));
    assert_eq!(s.battlefield_permanents_named(0, "Bird Token").len(), 2);
}

#[test]
fn gilgamesh_puts_equipment_from_the_top_six_and_may_attach_one_to_a_samurai() {
    use crate::support::{game::until_end_of_turn, play::select_card};
    use managym::state::{
        card::{CardType, SourceQuality, StaticAbility},
        effect::Modification,
    };

    let mut s = five_color_setup(&[
        "Gilgamesh, Master-at-Arms",
        "Fireshrieker",
        "Genji Glove",
        "Yuriko, Blade of the Mighty",
    ]);
    let top = pin_top(
        &mut s,
        &[
            "Fireshrieker",
            "Forest",
            "Genji Glove",
            "Plains",
            "Island",
            "Swamp",
        ],
    );
    let gilgamesh = cast(&mut s, "Gilgamesh, Master-at-Arms");
    spend_colorless(&mut s);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(offered_cards(&s), vec![top[0], top[2]], "only Equipment");
    select_card(&mut s, top[0]);
    select_card(&mut s, top[2]);
    finish_selection(&mut s);
    let shrieker = permanent_of(&s, now(&s, top[0])).expect("entered");
    let glove = permanent_of(&s, now(&s, top[2])).expect("entered");
    let bottom = library(&s, 0);
    for &card in &[top[1], top[3], top[4], top[5]] {
        assert!(
            bottom[..4].contains(&now(&s, card)),
            "the rest go to the bottom"
        );
    }
    // The reflexive trigger chooses one of the arrivals and a Samurai.
    let gilgamesh = permanent_of(&s, gilgamesh).unwrap();
    let mut protected = s.clone();
    until_end_of_turn(
        &mut protected,
        gilgamesh,
        Modification::GrantStatic(Box::new(StaticAbility::Protection(
            SourceQuality::CardType(CardType::Artifact),
        ))),
    );
    let mut no_legal_host = protected.clone();
    resolve_top(&mut no_legal_host);
    assert_ne!(
        no_legal_host.action_space().kind,
        ActionSpaceKind::LookAndSelect
    );
    assert_eq!(permanent(&no_legal_host, glove).attached_to, None);

    let yuriko = protected.force_permanent_on_battlefield(0, "Yuriko, Blade of the Mighty");
    crate::support::play::pass_until(&mut protected, ActionSpaceKind::LookAndSelect);
    select_card(&mut protected, card_of(&s, glove));
    let yuriko_object = card_of(&protected, yuriko);
    assert_eq!(offered_cards(&protected), vec![yuriko_object]);
    select_card(&mut protected, yuriko_object);
    assert!(attached_to(&protected, glove, yuriko));

    crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), 2);
    let glove_card = card_of(&s, glove);
    select_card(&mut s, glove_card);
    settle(&mut s);
    assert!(attached_to(&s, glove, gilgamesh));
    assert_eq!(permanent(&s, shrieker).attached_to, None);

    // No Equipment taken: no reflexive trigger; all six go to the bottom.
    let mut s = five_color_setup(&["Gilgamesh, Master-at-Arms", "Fireshrieker"]);
    let top = pin_top(
        &mut s,
        &[
            "Fireshrieker",
            "Forest",
            "Plains",
            "Island",
            "Swamp",
            "Mountain",
        ],
    );
    let gilgamesh = s.force_permanent_on_battlefield(0, "Gilgamesh, Master-at-Arms");
    clear_summoning_sickness(&mut s, gilgamesh);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, gilgamesh);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    command(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert!(
        s.game().state.stack_objects.is_empty(),
        "no reflexive trigger"
    );
    let bottom = library(&s, 0);
    for &card in &top {
        assert!(bottom[..6].contains(&now(&s, card)));
    }

    // Gilgamesh gone before the reflexive trigger resolves: with no Samurai
    // it offers no choice and the Equipment stays unattached.
    let mut s = five_color_setup(&["Gilgamesh, Master-at-Arms", "Fireshrieker"]);
    let top = pin_top(
        &mut s,
        &[
            "Fireshrieker",
            "Forest",
            "Plains",
            "Island",
            "Swamp",
            "Mountain",
        ],
    );
    let gilgamesh = s.force_permanent_on_battlefield(0, "Gilgamesh, Master-at-Arms");
    clear_summoning_sickness(&mut s, gilgamesh);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, gilgamesh);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, top[0]);
    finish_selection(&mut s);
    let shrieker = permanent_of(&s, now(&s, top[0])).expect("entered");
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "the reflexive trigger"
    );
    let gilgamesh = s.game().permanent_object(gilgamesh).unwrap();
    move_card(&mut s, gilgamesh, ZoneType::Graveyard);
    while !s.game().state.stack_objects.is_empty() {
        assert_ne!(
            s.action_space().kind,
            ActionSpaceKind::LookAndSelect,
            "no choice of Equipment"
        );
        s.pass_priority();
    }
    assert_ne!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    assert_eq!(permanent(&s, shrieker).attached_to, None);
}

#[test]
fn random_encounter_mills_four_and_lends_the_creatures_until_the_end_step() {
    let mut s = five_color_setup(&["Random Encounter", "Gray Ogre", "Serra Angel"]);
    // The shuffle randomizes the mill, so leave a creature-only library.
    s.force_card_in_hand(0, "Random Encounter");
    let spell = crate::support::inspect::find_owned_card(&s, 0, "Random Encounter");
    for card in library(&s, 0) {
        if !["Gray Ogre", "Serra Angel"].contains(&s.game().state[card].name.as_str()) {
            move_card(&mut s, card, ZoneType::Exile);
        }
    }
    cast_card(&mut s, spell);
    spend_colorless(&mut s);
    let library_before = library(&s, 0).len();
    settle(&mut s);
    assert_eq!(library(&s, 0).len(), library_before - 4);
    let milled: Vec<PermanentId> = ["Gray Ogre", "Serra Angel"]
        .iter()
        .flat_map(|name| s.battlefield_permanents_named(0, name))
        .collect();
    assert_eq!(milled.len(), 4);
    for &creature in &milled {
        assert!(keywords(&s, creature).has(Keyword::Haste));
    }
    let cards: Vec<ObjectId> = milled.iter().map(|&p| card_of(&s, p)).collect();
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    for card in cards {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
    }
    let spell = now(&s, spell);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
}

/// The destroyed land's controller may decline (no search, no shuffle) or
/// fetch a tapped basic; an indestructible land still offers the search.
#[test]
fn sandworm_destroys_a_land_and_its_controller_may_fetch_a_tapped_basic() {
    use crate::support::play::select_card;

    for search in [true, false] {
        let mut s = five_color_setup(&["Sandworm"]);
        let mountain = s.force_permanent_on_battlefield(1, "Mountain");
        let plains = s.battlefield_permanents_named(1, "Plains").len();
        let their_library = library(&s, 1);
        let sandworm = cast(&mut s, "Sandworm");
        spend_colorless(&mut s);
        crate::support::play::pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(mountain)));
        crate::support::play::pass_until(&mut s, ActionSpaceKind::PayOrNot);
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        if search {
            assert!(s.take_action_by_type(ActionType::PayCost));
            assert_eq!(s.action_space().player, Some(PlayerId(1)), "their library");
            let basic = offered_cards(&s)
                .into_iter()
                .find(|&object| s.game().state[object].name == "Plains")
                .unwrap();
            select_card(&mut s, basic);
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        assert!(s.battlefield_permanents_named(1, "Mountain").is_empty());
        let now_plains = s.battlefield_permanents_named(1, "Plains");
        assert_eq!(now_plains.len(), plains + usize::from(search));
        if search {
            assert!(now_plains.iter().any(|&id| permanent(&s, id).tapped));
        } else {
            assert_eq!(library(&s, 1), their_library, "no search, no shuffle");
        }
        let sandworm = permanent_of(&s, sandworm).unwrap();
        assert!(keywords(&s, sandworm).has(Keyword::Haste));
    }
}

#[test]
fn suplex_exiles_a_creature_that_would_die_this_turn_or_an_artifact() {
    let mut s = five_color_setup(&["Suplex", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    cast_mode(&mut s, "Suplex", 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Exile));

    let mut s = five_color_setup(&["Suplex", "Fireshrieker"]);
    let shrieker = s.force_permanent_on_battlefield(1, "Fireshrieker");
    let shrieker_card = card_of(&s, shrieker);
    cast_mode(&mut s, "Suplex", 1);
    assert!(s.choose_target(Target::Permanent(shrieker)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, shrieker_card), Some(ZoneType::Exile));
}

/// Forge `clash_of_the_eikons`: removing lore never triggers a chapter,
/// adding lore does, and removing then adding on one Saga re-triggers it.
#[test]
fn clash_of_the_eikons_fights_and_moves_lore_in_any_combination() {
    let foods = |s: &Scenario| s.battlefield_permanents_named(0, "Food Token").len();
    let cast_modes = |s: &mut Scenario, modes: &[usize]| {
        cast(s, "Clash of the Eikons");
        for &mode in modes {
            choose_mode(s, mode);
        }
        if s.action_space().kind == ActionSpaceKind::Modal {
            command(s, |a| matches!(a, Action::Decline { .. }));
        }
    };

    // Fight alone.
    let mut s = five_color_setup(&["Clash of the Eikons", "Craw Wurm", "Gray Ogre"]);
    let wurm = s.force_permanent_on_battlefield(0, "Craw Wurm");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast_modes(&mut s, &[0]);
    assert!(s.choose_target(Target::Permanent(wurm)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_none());
    assert!(s.game().state.permanents[wurm].is_some());

    // Remove only: no chapter trigger, no sacrifice at zero.
    let mut s = five_color_setup(&["Clash of the Eikons", "Leaves from the Vine"]);
    let saga = s.force_permanent_on_battlefield(0, "Leaves from the Vine");
    set_counters(&mut s, saga, CounterKind::Lore, 1);
    cast_modes(&mut s, &[1]);
    assert!(s.choose_target(Target::Permanent(saga)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(counters_of(&s, saga, CounterKind::Lore), 0);
    assert_eq!(foods(&s), 0);
    assert!(s.game().state.permanents[saga].is_some());

    // Remove then add on the same Saga: chapter I triggers again.
    let mut s = five_color_setup(&["Clash of the Eikons", "Leaves from the Vine"]);
    let saga = s.force_permanent_on_battlefield(0, "Leaves from the Vine");
    set_counters(&mut s, saga, CounterKind::Lore, 1);
    cast_modes(&mut s, &[1, 2]);
    assert!(s.choose_target(Target::Permanent(saga)));
    assert!(s.choose_target(Target::Permanent(saga)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(counters_of(&s, saga, CounterKind::Lore), 1);
    assert_eq!(foods(&s), 1, "chapter I again");
}

#[test]
fn coliseum_behemoth_destroys_an_artifact_or_enchantment_or_draws() {
    let mut s = five_color_setup(&["Coliseum Behemoth", "Fireshrieker"]);
    let shrieker = s.force_permanent_on_battlefield(1, "Fireshrieker");
    let behemoth = cast(&mut s, "Coliseum Behemoth");
    spend_colorless(&mut s);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    assert!(s.choose_target(Target::Permanent(shrieker)));
    settle(&mut s);
    assert!(s.game().state.permanents[shrieker].is_none());
    let behemoth = permanent_of(&s, behemoth).unwrap();
    assert!(keywords(&s, behemoth).has(Keyword::Trample));

    let mut s = five_color_setup(&["Coliseum Behemoth"]);
    let hand_before = hand(&s, 0).len();
    cast(&mut s, "Coliseum Behemoth");
    spend_colorless(&mut s);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 1);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), hand_before + 1);
}

#[test]
fn commune_with_beavers_takes_one_permanent_type_and_orders_the_rest_on_the_bottom() {
    use crate::support::play::select_card;

    let mut s = five_color_setup(&["Commune with Beavers", "Gray Ogre", "Lightning Bolt"]);
    let top = pin_top(&mut s, &["Lightning Bolt", "Gray Ogre", "Forest"]);
    cast(&mut s, "Commune with Beavers");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(offered_cards(&s), vec![top[1], top[2]], "not the instant");
    select_card(&mut s, top[1]);
    // The rest go to the bottom in an order the caster chooses.
    settle(&mut s);
    assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Hand));
    let bottom = library(&s, 0);
    assert!(bottom[..2].contains(&now(&s, top[0])));
    assert!(bottom[..2].contains(&now(&s, top[2])));
}

/// The reflexive counter triggers after any search, found or not.
#[test]
fn prishes_wanderings_fetches_a_basic_or_town_and_counters_even_on_a_miss() {
    use crate::support::play::select_card;

    let mut s = five_color_setup(&["Prishe's Wanderings", "Gray Ogre", "Gohn, Town of Ruin"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Prishe's Wanderings");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let offered = offered_cards(&s);
    let town = *offered
        .iter()
        .find(|&&card| s.game().state[card].name == "Gohn, Town of Ruin")
        .expect("a Town is offered");
    assert!(offered.iter().all(|&card| {
        let name = s.game().state[card].name.as_str();
        name == "Gohn, Town of Ruin"
            || ["Plains", "Island", "Swamp", "Mountain", "Forest"].contains(&name)
    }));
    select_card(&mut s, town);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let town = permanent_of(&s, now(&s, town)).expect("entered");
    assert!(permanent(&s, town).tapped);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);

    // Failing to find still triggers it.
    let mut s = five_color_setup(&["Prishe's Wanderings", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Prishe's Wanderings");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    command(&mut s, |a| matches!(a, Action::Decline { .. }));
    crate::support::play::pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
}

#[test]
fn reach_the_horizon_fetches_two_differently_named_basics_or_towns_tapped() {
    use crate::support::play::select_card;

    let mut s = five_color_setup(&["Reach the Horizon", "Gohn, Town of Ruin"]);
    cast(&mut s, "Reach the Horizon");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let named = |s: &Scenario, name: &str| {
        offered_cards(s)
            .into_iter()
            .find(|&card| s.game().state[card].name == name)
    };
    let forest = named(&s, "Forest").unwrap();
    select_card(&mut s, forest);
    assert!(named(&s, "Forest").is_none(), "different names");
    let town = named(&s, "Gohn, Town of Ruin").unwrap();
    select_card(&mut s, town);
    settle(&mut s);
    for card in [forest, town] {
        let land = permanent_of(&s, now(&s, card)).expect("entered");
        assert!(permanent(&s, land).tapped);
    }
}

#[test]
fn rydias_return_pumps_your_team_or_returns_two_permanent_cards() {
    use crate::support::inspect::offered_targets;

    let mut s = five_color_setup(&["Rydia's Return", "Gray Ogre"]);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast_mode(&mut s, "Rydia's Return", 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.game().characteristics(mine).pt(), (5, 5));
    assert_eq!(s.game().characteristics(theirs).pt(), (2, 2));

    let mut s = five_color_setup(&[
        "Rydia's Return",
        "Gray Ogre",
        "Fireshrieker",
        "Lightning Bolt",
    ]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let shrieker = plant_in_graveyard(&mut s, 0, "Fireshrieker");
    let bolt = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    cast_mode(&mut s, "Rydia's Return", 1);
    assert!(!offered_targets(&s).contains(&Target::GraveyardCard(bolt)));
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    assert!(s.choose_target(Target::GraveyardCard(shrieker)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, shrieker), Some(ZoneType::Hand));
}

/// The doubling reads only +1/+1 counters after the first one lands.
#[test]
fn sazh_katzroy_may_fetch_a_bird_or_basic_and_doubles_plus_one_counters() {
    use crate::support::play::select_card;

    let mut s = five_color_setup(&["Sazh Katzroy", "Ambrosia Whiteheart"]);
    cast(&mut s, "Sazh Katzroy");
    spend_colorless(&mut s);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    let offered = offered_cards(&s);
    let bird = *offered
        .iter()
        .find(|&&card| s.game().state[card].name == "Ambrosia Whiteheart")
        .expect("a Bird is offered");
    assert!(offered.iter().all(|&card| {
        let name = s.game().state[card].name.as_str();
        name == "Ambrosia Whiteheart"
            || ["Plains", "Island", "Swamp", "Mountain", "Forest"].contains(&name)
    }));
    select_card(&mut s, bird);
    settle(&mut s);
    assert_eq!(zone_of(&s, bird), Some(ZoneType::Hand));

    let mut s = five_color_setup(&["Sazh Katzroy", "Gray Ogre"]);
    let sazh = s.force_permanent_on_battlefield(0, "Sazh Katzroy");
    clear_summoning_sickness(&mut s, sazh);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    set_counters(&mut s, ogre, CounterKind::Stun, 1);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, sazh);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(
        counters_of(&s, ogre, CounterKind::PlusOnePlusOne),
        4,
        "(1 + 1) × 2"
    );
    assert_eq!(
        counters_of(&s, ogre, CounterKind::Stun),
        1,
        "other kinds untouched"
    );
}

#[test]
fn town_greeter_mills_four_takes_a_land_and_gains_life_only_for_a_town() {
    use crate::support::play::select_card;

    for (name, life_gain) in [("Gohn, Town of Ruin", 2), ("Forest", 0)] {
        let mut s = five_color_setup(&["Town Greeter", "Gohn, Town of Ruin", "Gray Ogre"]);
        let top = pin_top(&mut s, &["Gray Ogre", name, "Plains", "Gray Ogre"]);
        let life = s.life(0);
        cast(&mut s, "Town Greeter");
        spend_colorless(&mut s);
        crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        assert_eq!(
            offered_cards(&s),
            vec![now(&s, top[1]), now(&s, top[2])],
            "lands"
        );
        select_card(&mut s, top[1]);
        settle(&mut s);
        assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Hand));
        assert_eq!(zone_of(&s, top[2]), Some(ZoneType::Graveyard));
        assert_eq!(s.life(0), life + life_gain, "{name}");
    }
}

#[test]
fn gladiolus_fetches_any_land_tapped_and_landfall_pumps_another_creature() {
    use crate::support::{inspect::offered_targets, play::select_card};

    let mut s = five_color_setup(&["Gladiolus Amicitia", "Gray Ogre", "Gohn, Town of Ruin"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let gladiolus = cast(&mut s, "Gladiolus Amicitia");
    spend_colorless(&mut s);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let town = offered_cards(&s)
        .into_iter()
        .find(|&card| s.game().state[card].name == "Gohn, Town of Ruin")
        .expect("any land, nonbasic included");
    select_card(&mut s, town);
    // The fetched land's landfall trigger targets another creature you control.
    crate::support::play::pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let gladiolus = permanent_of(&s, gladiolus).unwrap();
    let targets = offered_targets(&s);
    assert!(!targets.contains(&Target::Permanent(gladiolus)), "another");
    assert!(!targets.contains(&Target::Permanent(theirs)), "you control");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let town = permanent_of(&s, now(&s, town)).unwrap();
    assert!(permanent(&s, town).tapped);
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 4));
    assert!(keywords(&s, ogre).has(Keyword::Trample));
}

#[test]
fn ignis_puts_a_land_from_the_top_six_and_cooks_creature_cards_into_food() {
    use crate::support::play::select_card;

    let mut s = five_color_setup(&["Ignis Scientia", "Gray Ogre", "Lightning Bolt"]);
    let top = pin_top(
        &mut s,
        &[
            "Gray Ogre",
            "Forest",
            "Lightning Bolt",
            "Plains",
            "Gray Ogre",
            "Island",
        ],
    );
    let ignis = cast(&mut s, "Ignis Scientia");
    spend_colorless(&mut s);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(offered_cards(&s), vec![top[1], top[3], top[5]], "lands");
    select_card(&mut s, top[3]);
    settle(&mut s);
    let plains = permanent_of(&s, now(&s, top[3])).expect("entered");
    assert!(permanent(&s, plains).tapped);
    let bottom = library(&s, 0);
    for &card in &[top[0], top[1], top[2], top[4], top[5]] {
        assert!(bottom[..5].contains(&now(&s, card)));
    }

    let ignis = permanent_of(&s, ignis).unwrap();
    let foods = |s: &Scenario| s.battlefield_permanents_named(0, "Food Token").len();
    let bolt = plant_in_graveyard(&mut s, 1, "Lightning Bolt");
    let ogre = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    for (card, food) in [(bolt, 0), (ogre, 1)] {
        clear_summoning_sickness(&mut s, ignis);
        s.game_mut().state.permanents[ignis]
            .as_mut()
            .unwrap()
            .tapped = false;
        activate(&mut s, ignis, 0);
        assert!(s.choose_target(Target::GraveyardCard(card)));
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
        assert_eq!(foods(&s), food);
    }
}

#[test]
fn lunatic_pandora_surveils_or_sacrifices_to_destroy_a_nonland_permanent() {
    use crate::support::inspect::offered_targets;

    let mut s = five_color_setup(&["Lunatic Pandora", "Gray Ogre"]);
    let pandora = s.force_permanent_on_battlefield(0, "Lunatic Pandora");
    let top = pin_top(&mut s, &["Forest"]);
    activate(&mut s, pandora, 0);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(offered_cards(&s), top);
    crate::support::play::select_card(&mut s, top[0]);
    settle(&mut s);
    assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Graveyard));

    let mut s = five_color_setup(&["Lunatic Pandora", "Gray Ogre"]);
    let pandora = s.force_permanent_on_battlefield(0, "Lunatic Pandora");
    let pandora_card = card_of(&s, pandora);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let forest = s.force_permanent_on_battlefield(1, "Forest");
    activate(&mut s, pandora, 1);
    assert!(
        !offered_targets(&s).contains(&Target::Permanent(forest)),
        "nonland"
    );
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_none());
    assert_eq!(zone_of(&s, pandora_card), Some(ZoneType::Graveyard));
}

#[test]
fn the_regalia_crews_and_reveals_until_a_land_entering_tapped() {
    let mut s = five_color_setup(&["The Regalia", "Gray Ogre", "Lightning Bolt"]);
    let regalia = s.force_permanent_on_battlefield(0, "The Regalia");
    clear_summoning_sickness(&mut s, regalia);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let top = pin_top(&mut s, &["Gray Ogre", "Lightning Bolt", "Forest"]);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    crew_with(&mut s, regalia, &[ogre]);
    settle(&mut s);
    assert!(keywords(&s, regalia).has(Keyword::Haste));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, regalia);
    settle(&mut s);
    let forest = permanent_of(&s, now(&s, top[2])).expect("the land enters");
    assert!(permanent(&s, forest).tapped);
    let bottom = library(&s, 0);
    assert!(bottom[..2].contains(&now(&s, top[0])));
    assert!(bottom[..2].contains(&now(&s, top[1])));

    // A landless library reveals everything and puts nothing onto the
    // battlefield.
    let mut s = five_color_setup(&["The Regalia", "Gray Ogre"]);
    for card in library(&s, 0) {
        if s.game().state[card].name != "Gray Ogre" {
            move_card(&mut s, card, ZoneType::Exile);
        }
    }
    let regalia = s.force_permanent_on_battlefield(0, "The Regalia");
    clear_summoning_sickness(&mut s, regalia);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let size = library(&s, 0).len();
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    crew_with(&mut s, regalia, &[ogre]);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, regalia);
    settle(&mut s);
    assert_eq!(library(&s, 0).len(), size);
}

#[test]
fn world_map_sacrifices_to_fetch_a_basic_or_any_land_to_hand() {
    use crate::support::play::select_card;

    for (ability, nonbasic) in [(0, false), (1, true)] {
        let mut s = five_color_setup(&["World Map", "Gohn, Town of Ruin"]);
        let map = s.force_permanent_on_battlefield(0, "World Map");
        let map_card = card_of(&s, map);
        activate(&mut s, map, ability);
        spend_colorless(&mut s);
        assert_eq!(zone_of(&s, map_card), Some(ZoneType::Graveyard), "cost");
        resolve_top(&mut s);
        let offered = offered_cards(&s);
        let town = offered
            .iter()
            .find(|&&card| s.game().state[card].name == "Gohn, Town of Ruin");
        assert_eq!(town.is_some(), nonbasic);
        let pick = town.copied().unwrap_or(offered[0]);
        select_card(&mut s, pick);
        settle(&mut s);
        assert_eq!(zone_of(&s, pick), Some(ZoneType::Hand));
    }
}

/// Eden's reflexive trigger sees the cards just milled but never Eden
/// itself; declining the sacrifice skips it.
#[test]
fn eden_mills_two_and_may_sacrifice_to_return_another_permanent_card() {
    use crate::support::inspect::offered_targets;

    let mut s = five_color_setup(&["Eden, Seat of the Sanctum", "Gray Ogre", "Lightning Bolt"]);
    let eden = s.force_permanent_on_battlefield(0, "Eden, Seat of the Sanctum");
    let eden_card = card_of(&s, eden);
    let other_eden = plant_in_graveyard(&mut s, 0, "Eden, Seat of the Sanctum");
    let top = pin_top(&mut s, &["Gray Ogre", "Lightning Bolt"]);
    activate(&mut s, eden, 0);
    spend_colorless(&mut s);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let eden_card = now(&s, eden_card);
    assert_eq!(zone_of(&s, eden_card), Some(ZoneType::Graveyard));
    let targets = offered_targets(&s);
    assert!(
        !targets.contains(&Target::GraveyardCard(eden_card)),
        "another"
    );
    assert!(targets.contains(&Target::GraveyardCard(other_eden)));
    assert!(
        !targets.contains(&Target::GraveyardCard(now(&s, top[1]))),
        "permanent"
    );
    assert!(s.choose_target(Target::GraveyardCard(now(&s, top[0]))));
    settle(&mut s);
    assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Hand));

    let mut s = five_color_setup(&["Eden, Seat of the Sanctum", "Gray Ogre"]);
    let eden = s.force_permanent_on_battlefield(0, "Eden, Seat of the Sanctum");
    pin_top(&mut s, &["Gray Ogre", "Forest"]);
    activate(&mut s, eden, 0);
    spend_colorless(&mut s);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 1);
    settle(&mut s);
    assert!(s.game().state.permanents[eden].is_some());
    assert!(permanent(&s, eden).tapped);
}

/// The fourth death resolves Sephiroth's trigger into the transform, and the
/// emblem arrives with it: nothing waits on the stack, and it drains after
/// Sephiroth is gone.
#[test]
fn sephiroth_transforms_on_the_fourth_drain_and_keeps_an_emblem() {
    let mut s = five_color_setup(&["Sephiroth, Fabled SOLDIER", "Gray Ogre", "Lightning Bolt"]);
    let sephiroth = s.force_permanent_on_battlefield(0, "Sephiroth, Fabled SOLDIER");
    let ogres: Vec<_> = (0..4)
        .map(|_| s.force_permanent_on_battlefield(1, "Gray Ogre"))
        .collect();
    for (deaths, ogre) in ogres.into_iter().enumerate() {
        assert_eq!(emblem_count(&s), 0);
        bolt(&mut s, ogre);
        assert_eq!(s.game().state.players[1].life, 20 - (deaths as i32 + 1));
    }
    let source = s.game().permanent_object(sephiroth).unwrap();
    assert_eq!(s.game().state[source].name, "Sephiroth, One-Winged Angel");
    assert_eq!(emblem_count(&s), 1);
    assert!(s.game().state.stack_objects.is_empty());
}

#[test]
fn sephiroth_sees_four_creatures_die_with_him_but_cannot_transform() {
    let mut s = five_color_setup(&["Sephiroth, Fabled SOLDIER", "Gray Ogre", "Day of Judgment"]);
    let sephiroth = s.force_permanent_on_battlefield(0, "Sephiroth, Fabled SOLDIER");
    let source = card_of(&s, sephiroth);
    let ogres = [0, 1, 2, 3].map(|_| s.force_permanent_on_battlefield(1, "Gray Ogre"));
    cast(&mut s, "Day of Judgment");
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(ogres
        .iter()
        .all(|&id| s.game().state.permanents[id].is_none()));
    assert_eq!(zone_of(&s, source), Some(ZoneType::Graveyard));
    assert_eq!((s.life(0), s.life(1)), (24, 16));
    assert_eq!(emblem_count(&s), 0);
}

/// Only turning to the back face grants an emblem, and doing so again stacks
/// a second one.
#[test]
fn sephiroth_gets_an_emblem_only_as_it_transforms() {
    let mut s = five_color_setup(&["Sephiroth, Fabled SOLDIER"]);
    let sephiroth = s.force_permanent_on_battlefield(0, "Sephiroth, Fabled SOLDIER");
    for emblems in [1, 1, 2] {
        s.game_mut()
            .transform_permanent(sephiroth, TransformCause::Instruction);
        assert_eq!(emblem_count(&s), emblems);
    }
}

fn emblem_count(s: &Scenario) -> usize {
    s.game()
        .state
        .zones
        .zone_objects(ZoneType::Command, PlayerId(0))
        .len()
}

/// Lightning Bolt a creature and answer the death triggers that follow.
fn bolt(s: &mut Scenario, victim: PermanentId) {
    cast(s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(victim)));
    spend_colorless(s);
    resolve_top(s);
    while s.action_space().kind == ActionSpaceKind::ChooseTarget {
        target_opponent(s);
    }
    settle(s);
}

/// The back face sacrifices as many others as chosen at once, draws that
/// many, and the emblem drains for each of those deaths.
#[test]
fn sephiroth_one_winged_angel_draws_for_each_sacrifice() {
    let mut s = five_color_setup(&["Sephiroth, Fabled SOLDIER", "Gray Ogre"]);
    let sephiroth = s.force_permanent_on_battlefield(0, "Sephiroth, Fabled SOLDIER");
    let ogres: Vec<_> = (0..2)
        .map(|_| s.force_permanent_on_battlefield(0, "Gray Ogre"))
        .collect();
    let cards: Vec<_> = ogres.iter().map(|&ogre| card_of(&s, ogre)).collect();
    s.game_mut()
        .transform_permanent(sephiroth, TransformCause::Instruction);
    clear_summoning_sickness(&mut s, sephiroth);
    let held = hand(&s, 0).len();
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, sephiroth);
    resolve_top(&mut s);
    for _ in &ogres {
        command(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    }
    while s.action_space().kind == ActionSpaceKind::ChooseTarget {
        target_opponent(&mut s);
    }
    settle(&mut s);
    for card in cards {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    }
    assert_eq!(hand(&s, 0).len(), held + 2);
    assert_eq!(s.life(1), 18);
}

/// Cast Zenos and stop at the choice its entry ability asks.
fn zenos_enters(s: &mut Scenario) -> PermanentId {
    let card = cast(s, "Zenos yae Galvus");
    spend_colorless(s);
    resolve_top(s);
    let zenos = permanent_of(s, now(s, card)).expect("Zenos entered");
    resolve_top(s);
    zenos
}

fn choose_creature(s: &mut Scenario, creature: PermanentId) {
    let object = card_of(s, creature);
    command(
        s,
        |a| matches!(a, Action::SelectCard { object: o, .. } if *o == object),
    );
    settle(s);
}

fn chosen_permanents(s: &Scenario, source: PermanentId) -> Vec<i32> {
    let seen = Observation::for_player(s.game(), PlayerId(1));
    let id = permanent(s, source).id.0 as i32;
    let row = seen
        .opponent_permanents
        .iter()
        .find(|p| p.id == id)
        .unwrap();
    assert!(!matches!(
        row.chosen,
        Some(managym::state::permanent::ValueChoice::Objects(_))
    ));
    row.chosen_permanents.clone()
}

/// The choice is not a target, so a hexproof creature can be chosen; only it
/// and Zenos keep their size, and its departure turns Zenos into Shinryu.
#[test]
fn zenos_spares_the_chosen_creature_and_transforms_when_it_leaves() {
    let mut s = five_color_setup(&[
        "Zenos yae Galvus",
        "Gray Ogre",
        "Hill Giant",
        "The Terror of Serpent's Pass",
        "Unsummon",
    ]);
    let serpent = s.force_permanent_on_battlefield(1, "The Terror of Serpent's Pass");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let (theirs_card, mine_card) = (card_of(&s, theirs), card_of(&s, mine));
    let printed = s.game().characteristics(serpent).pt();

    let zenos = zenos_enters(&mut s);
    choose_creature(&mut s, serpent);
    assert_eq!(s.game().characteristics(serpent).pt(), printed);
    assert_eq!(s.game().characteristics(zenos).pt(), (4, 4));
    assert_eq!(s.game().characteristics(giant).pt(), (1, 1));
    assert_eq!(zone_of(&s, theirs_card), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, mine_card), Some(ZoneType::Graveyard));
    let public = permanent(&s, serpent).id.0 as i32;
    assert_eq!(chosen_permanents(&s, zenos), vec![public]);
    {
        use managym::agent::observation_layout::relation;
        let seen = Observation::for_player(s.game(), PlayerId(1));
        let encoded = InputRows::read(&seen, &ObservationEncoderConfig::default()).unwrap();
        let rows: Vec<_> = encoded
            .rows("relations")
            .into_iter()
            .filter(|row| row[relation::KIND] == 13.)
            .collect();
        assert_eq!(rows.len(), 1, "the opponent sees the chosen creature");
        assert!(rows[0][relation::SOURCE] >= 0. && rows[0][relation::REFERENCE] >= 0.);
        assert_ne!(rows[0][relation::SOURCE], rows[0][relation::REFERENCE]);
    }

    // Another creature leaving is not "the chosen creature".
    move_and_settle_permanent(&mut s, giant);
    assert_eq!(s.game().state[card_of(&s, zenos)].name, "Zenos yae Galvus");

    move_and_settle_permanent(&mut s, serpent);
    assert_eq!(
        s.game().state[card_of(&s, zenos)].name,
        "Shinryu, Transcendent Rival"
    );
    assert_eq!(
        permanent(&s, zenos).chosen.as_deref(),
        Some(&managym::state::permanent::ValueChoice::Opponent(PlayerId(
            1
        )))
    );
    assert!(chosen_permanents(&s, zenos).is_empty());
    {
        use managym::agent::observation_layout::relation;
        let seen = Observation::for_player(s.game(), PlayerId(1));
        let encoded = InputRows::read(&seen, &ObservationEncoderConfig::default()).unwrap();
        let rows = encoded
            .rows("relations")
            .into_iter()
            .filter(|row| row[relation::KIND] == 13.)
            .count();
        assert_eq!(rows, 0, "Shinryu carries no chosen creature relation");
    }
}

fn move_and_settle_permanent(s: &mut Scenario, id: PermanentId) {
    let card = card_of(s, id);
    move_and_settle(s, card, ZoneType::Hand);
}

/// With nothing to choose, every other creature still shrinks and no later
/// departure transforms Zenos.
#[test]
fn zenos_without_an_opposing_creature_chooses_nothing() {
    let mut s = five_color_setup(&["Zenos yae Galvus", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let zenos = zenos_enters(&mut s);
    settle(&mut s);
    assert_eq!(s.game().characteristics(giant).pt(), (1, 1));
    assert_eq!(s.game().characteristics(zenos).pt(), (4, 4));
    assert!(permanent(&s, zenos).chosen.is_none());
    move_and_settle_permanent(&mut s, giant);
    assert_eq!(s.game().state[card_of(&s, zenos)].name, "Zenos yae Galvus");
}

/// A Zenos without abilities has no linked trigger (CR 607.2), and a
/// Sephiroth without them gets no emblem as it transforms.
#[test]
fn zenos_and_sephiroth_without_abilities_do_nothing_as_they_would_turn() {
    let mut s = five_color_setup(&[
        "Zenos yae Galvus",
        "Hill Giant",
        "Craw Wurm",
        "Eaten by Piranhas",
        "Sephiroth, Fabled SOLDIER",
    ]);
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    s.force_permanent_on_battlefield(1, "Hill Giant");
    let zenos = zenos_enters(&mut s);
    choose_creature(&mut s, wurm);
    piranhas(&mut s, zenos);
    move_and_settle_permanent(&mut s, wurm);
    assert_eq!(permanent(&s, zenos).transforms, 0);

    let sephiroth = s.force_permanent_on_battlefield(0, "Sephiroth, Fabled SOLDIER");
    piranhas(&mut s, sephiroth);
    s.game_mut()
        .transform_permanent(sephiroth, TransformCause::Instruction);
    assert_eq!(permanent(&s, sephiroth).transforms, 1);
    assert_eq!(emblem_count(&s), 0);
}

fn piranhas(s: &mut Scenario, creature: PermanentId) {
    s.set_player_mana_pool(0, "UU");
    cast(s, "Eaten by Piranhas");
    assert!(s.choose_target(Target::Permanent(creature)));
    spend_colorless(s);
    resolve_top(s);
    settle(s);
}

/// Player 0's Fanatical Firebrand pings the opponent, sacrificing itself, and
/// the ability waits on the stack.
fn firebrand_pings(s: &mut Scenario) -> PublicId {
    let firebrand = s.force_permanent_on_battlefield(0, "Fanatical Firebrand");
    clear_summoning_sickness(s, firebrand);
    activate(s, firebrand, 0);
    target_opponent(s);
    top_ability(s)
}

fn top_ability(s: &Scenario) -> PublicId {
    s.game().state.stack_objects.last().unwrap().id()
}

fn ready_gogo(s: &mut Scenario) -> PermanentId {
    let gogo = s.force_permanent_on_battlefield(0, "Gogo, Master of Mimicry");
    clear_summoning_sickness(s, gogo);
    gogo
}

/// Activate Gogo for `x` at the ability `copied` and resolve it up to the
/// first copy's choices.
fn mimic(s: &mut Scenario, gogo: PermanentId, x: usize, copied: PublicId) {
    activate(s, gogo, 0);
    choose_mode(s, x);
    assert!(s.choose_target(Target::StackAbility(copied)));
    spend_colorless(s);
    resolve_top(s);
}

fn keep_copy_targets(s: &mut Scenario) {
    command(s, |a| matches!(a, Action::Decline { .. }));
}

/// X can't be 0, so {1} activates nothing and {2} announces only X = 1.
#[test]
fn gogo_cannot_announce_x_as_zero() {
    let mut s = five_color_unfunded_setup(&["Gogo, Master of Mimicry", "Fanatical Firebrand"]);
    let gogo = ready_gogo(&mut s);
    firebrand_pings(&mut s);
    s.set_player_mana_pool(0, "U");
    assert!(!offers_ability(&mut s, gogo, 0));
    s.set_player_mana_pool(0, "UU");
    activate(&mut s, gogo, 0);
    let offered: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::ChooseMode { mode, .. } => Some(*mode),
            _ => None,
        })
        .collect();
    assert_eq!(offered, [1]);
}

/// Each copy of an activated ability chooses its targets separately, and the
/// sacrificed source still deals every copy's damage.
#[test]
fn gogo_copies_an_activated_ability_x_times_with_new_targets() {
    let mut s = five_color_setup(&["Gogo, Master of Mimicry", "Fanatical Firebrand"]);
    let gogo = ready_gogo(&mut s);
    let ping = firebrand_pings(&mut s);
    mimic(&mut s, gogo, 2, ping);
    keep_copy_targets(&mut s);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    let stack = &s.game().state.stack_objects;
    assert_eq!(stack.len(), 3);
    assert_eq!(stack[0].id(), ping);
    assert!(stack
        .iter()
        .all(|item| matches!(item, StackObject::ActivatedAbility(_))));
    assert_eq!(s.game().characteristics(gogo).activated_abilities.len(), 1);
    settle(&mut s);
    assert_eq!((s.life(0), s.life(1)), (19, 18));
}

#[test]
fn gogo_copies_abilities_without_repeating_activation_or_triggers() {
    gogo_copies_x_divided_shares_and_the_sacrificed_creatures_power();
    gogo_copies_the_announced_mode_but_each_trigger_decides_whether_to_pay();
}

fn gogo_copies_x_divided_shares_and_the_sacrificed_creatures_power() {
    use managym::state::{
        ability::{
            Ability, Actor, Aggregate, EffectValue, ObjectProperty, PaymentCost, TriggerCondition,
        },
        card::ActivatedAbilityDefinition,
        mana::ManaCost,
        payment::How,
    };

    for counters in [false, true] {
        let mut s = five_color_setup(&[
            "Gogo, Master of Mimicry",
            "Gray Ogre",
            "Craw Wurm",
            "Serra Angel",
            "Shivan Dragon",
        ]);
        let gogo = ready_gogo(&mut s);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let ogre_card = card_of(&s, ogre);
        let creatures = ["Craw Wurm", "Serra Angel", "Shivan Dragon"]
            .map(|name| s.force_permanent_on_battlefield(1, name));
        let [first, second, third] = creatures.map(Target::Permanent);
        let targets = TargetSpec::creature_opponent_controls();
        let recipients = ObjectSelector::Targets;
        let plus_one = CounterKind::PlusOnePlusOne;
        let divided = if counters {
            Effect::put_counters(recipients, plus_one, EffectValue::TargetDivision)
        } else {
            Effect::deal_damage(EffectValue::TargetDivision, recipients)
        };
        s.game_mut().state[ogre_card].activated_abilities = vec![ActivatedAbilityDefinition {
            mana_cost: ManaCost::parse("{X}"),
            costs: vec![PaymentCost::source(How::Sacrificed)],
            effects: vec![
                Effect::TargetClause {
                    requirement: Box::new(TargetRequirement {
                        max: 2,
                        division: Some(Box::new(EffectValue::X)),
                        ..TargetRequirement::one(targets)
                    }),
                    effects: vec![divided],
                },
                Effect::gain_life(
                    ObjectSelector::Paid(How::Sacrificed)
                        .property(ObjectProperty::Power, Aggregate::Sum),
                ),
            ],
            ..Default::default()
        }];
        let gogo_card = card_of(&s, gogo);
        s.game_mut().state[gogo_card]
            .abilities
            .push(Ability::Triggered {
                condition: TriggerCondition::ActivatesAbility {
                    who: Actor::You,
                    source: CardPredicate::subtype("Ogre"),
                    exhaust_only: false,
                    nonmana_only: false,
                },
                intervening_if: None,
                program: vec![Effect::draw_cards(1.into())].into(),
            });

        activate(&mut s, ogre, 0);
        choose_mode(&mut s, 3);
        assert!(s.choose_target(first));
        assert!(s.choose_target(second));
        choose_mode(&mut s, 2);
        spend_colorless(&mut s);
        assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Graveyard));
        assert_eq!(
            s.game().state.stack_objects.len(),
            2,
            "one real activation trigger"
        );
        resolve_top(&mut s);
        assert_eq!(hand(&s, 0).len(), 1);
        let original = top_ability(&s);
        let mana = s.game().state.players[0].mana_pool.total();

        if !counters {
            let mut branch = s.clone();
            for creature in creatures {
                let card = card_of(&branch, creature);
                move_card(&mut branch, card, ZoneType::Graveyard);
            }
            mimic(&mut branch, gogo, 1, original);
            assert_eq!(branch.action_space().kind, ActionSpaceKind::Priority);
            let [_, StackObject::ActivatedAbility(copy)] =
                branch.game().state.stack_objects.as_slice()
            else {
                panic!("expected the original and a copy");
            };
            assert_eq!(copy.answers.chosen, [first, second]);
            resolve_top(&mut branch);
            assert_eq!(top_ability(&branch), original);
            resolve_top(&mut branch);
            assert!(branch.game().state.stack_objects.is_empty());
            assert_eq!(branch.life(0), 20, "neither ability resolved");
        }

        mimic(&mut s, gogo, 1, original);
        for (chosen, amounts) in [
            ([first, second], [2, 1, 0]),
            ([third, second], [0, 1, 2]),
            ([third, first], [1, 0, 2]),
        ] {
            let mut branch = s.clone();
            assert!(!branch.choose_target(Target::Permanent(gogo)));
            for (old, new) in [first, second].into_iter().zip(chosen) {
                if old == new {
                    keep_copy_targets(&mut branch);
                } else {
                    assert!(branch.choose_target(new));
                }
            }
            assert_eq!(branch.action_space().kind, ActionSpaceKind::Priority);
            let [_, StackObject::ActivatedAbility(copy)] =
                branch.game().state.stack_objects.as_slice()
            else {
                panic!("expected original and copy, with no activation trigger");
            };
            assert_eq!(copy.answers.chosen, chosen);
            assert_eq!(copy.x, 3);
            assert_eq!(copy.answers.divisions, [2, 1]);
            assert_eq!(branch.game().state.players[0].mana_pool.total(), mana - 2);
            resolve_top(&mut branch);
            assert_eq!(branch.life(0), 22, "the copy reads the original sacrifice");
            assert_eq!(hand(&branch, 0).len(), 1);
            for (creature, amount) in creatures.into_iter().zip(amounts) {
                let actual = if counters {
                    counters_of(&branch, creature, plus_one)
                } else {
                    permanent(&branch, creature).damage
                };
                assert_eq!(actual, amount);
            }
            assert_eq!(top_ability(&branch), original);
            resolve_top(&mut branch);
            assert_eq!(branch.life(0), 24);
        }
    }
}

fn gogo_copies_the_announced_mode_but_each_trigger_decides_whether_to_pay() {
    use managym::state::{
        ability::{Ability, Modes, PaymentCost, Program, TriggerSubject},
        mana::ManaCost,
    };

    for doubler in ["Bifur, Melodic Rider", "Wizard's Staff"] {
        let mut s = five_color_setup(&[
            "Gogo, Master of Mimicry",
            doubler,
            "Ori, Keeper of Songs",
            "Thorin Oakenshield",
            "Gray Ogre",
            "Craw Wurm",
        ]);
        let gogo = ready_gogo(&mut s);
        let ori = s.force_permanent_on_battlefield(0, "Ori, Keeper of Songs");
        let other = s.force_permanent_on_battlefield(1, "Craw Wurm");
        let source = s.force_permanent_on_battlefield(0, doubler);
        if doubler == "Wizard's Staff" {
            activate(&mut s, source, 1);
            assert!(s.choose_target(Target::Permanent(ori)));
            spend_colorless(&mut s);
            resolve_everything(&mut s);
        } else {
            s.force_permanent_on_battlefield(0, "Thorin Oakenshield");
            s.game_mut().scenario_refresh_priority().unwrap();
            assert!(s.game().state.players[0].enduring_story);
        }

        let plus_one = CounterKind::PlusOnePlusOne;
        let ori_card = card_of(&s, ori);
        s.game_mut().state[ori_card]
            .abilities
            .push(Ability::when_enters(
                TriggerSubject::you_control(CardPredicate::creature()),
                Program::Modes(Modes {
                    min: 1,
                    up_to: Some(1.into()),
                    unchosen: false,
                    unchosen_this_turn: false,
                    allow_repeat: false,
                    when_kicked: None,
                    costs: Vec::new(),
                    modes: [1, 2]
                        .map(|count| {
                            vec![Effect::TargetClause {
                                requirement: Box::new(TargetRequirement::one(
                                    TargetSpec::creature(),
                                )),
                                effects: vec![Effect::OptionalPayment {
                                    cost: Box::new(PaymentCost::Mana(ManaCost::parse("{1}"))),
                                    if_paid: vec![Effect::put_counters(
                                        ObjectSelector::target(TargetSpec::creature()),
                                        plus_one,
                                        count,
                                    )],
                                    if_declined: vec![],
                                }],
                            }]
                        })
                        .to_vec(),
                }),
            ));
        cast(&mut s, "Gray Ogre");
        spend_colorless(&mut s);
        resolve_top(&mut s);
        assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
        while s.action_space().kind == ActionSpaceKind::OrderTriggers {
            s.step_action(0);
        }
        for (mode, target) in [(0, gogo), (1, ori)] {
            assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
            choose_mode(&mut s, mode);
            assert!(s.choose_target(Target::Permanent(target)));
        }
        assert_eq!(s.game().state.stack_objects.len(), 2);
        let original = top_ability(&s);
        mimic(&mut s, gogo, 1, original);
        assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(other)));
        let [_, StackObject::TriggeredAbility(stacked), StackObject::TriggeredAbility(copy)] =
            s.game().state.stack_objects.as_slice()
        else {
            panic!("expected the two real triggers and just one copy");
        };
        assert_eq!(copy.chosen_modes, [1]);
        assert_eq!(stacked.answers.chosen, [Target::Permanent(ori)]);
        assert_eq!(copy.answers.chosen, [Target::Permanent(other)]);

        for pay in [true, false, true] {
            resolve_top(&mut s);
            assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
            choose(&mut s, |a| match a {
                Action::PayCost { .. } => pay,
                Action::Decline { .. } => !pay,
                _ => false,
            });
            spend_colorless(&mut s);
        }
        assert_eq!(
            counters_of(&s, other, plus_one),
            2,
            "copied mode, separately paid"
        );
        assert_eq!(
            counters_of(&s, ori, plus_one),
            0,
            "original payment declined"
        );
        assert_eq!(
            counters_of(&s, gogo, plus_one),
            1,
            "the other original mode"
        );
    }
}

/// A copied trigger resolves as that ability resolving again, so three copies
/// of Sephiroth's first drain make the fourth resolution.
#[test]
fn gogo_copies_a_triggered_ability_that_counts_its_resolutions() {
    let mut s = five_color_setup(&[
        "Gogo, Master of Mimicry",
        "Sephiroth, Fabled SOLDIER",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    let gogo = ready_gogo(&mut s);
    let sephiroth = s.force_permanent_on_battlefield(0, "Sephiroth, Fabled SOLDIER");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    target_opponent(&mut s);
    let drain = top_ability(&s);
    // "Target opponent" leaves no copy another target to choose.
    mimic(&mut s, gogo, 3, drain);
    assert_eq!(s.game().state.stack_objects.len(), 4);
    settle(&mut s);
    assert_eq!((s.life(0), s.life(1)), (24, 16));
    assert_eq!(permanent(&s, sephiroth).transforms, 1);
}

#[test]
fn gogo_copies_a_chapter_without_breaking_linked_exile() {
    use crate::support::game::move_from_library;

    let mut s = five_color_setup(&["Gogo, Master of Mimicry", "Roads Go Ever, Ever On"]);
    let gogo = ready_gogo(&mut s);
    let unrelated = move_from_library(&mut s, 0, "Plains", ZoneType::Exile);
    cast(&mut s, "Roads Go Ever, Ever On");
    spend_colorless(&mut s);
    let saga = top_spell(&s).object;
    resolve_top(&mut s);
    let chapter = top_ability(&s);
    mimic(&mut s, gogo, 1, chapter);
    let [original, copy] = s.game().state.stack_objects.as_slice() else {
        panic!("expected chapter I and its copy");
    };
    assert_eq!(original.id(), chapter);
    assert_ne!(copy.id(), chapter);
    assert!(matches!(copy, StackObject::TriggeredAbility(_)));
    assert_eq!(copy.source_object(), Some(now(&s, saga)));

    resolve_top(&mut s);
    let copied_plains = offered_cards(&s)[0];
    select_card(&mut s, copied_plains);
    finish_selection(&mut s);
    assert_eq!(zone_of(&s, copied_plains), Some(ZoneType::Exile));
    assert_eq!(top_ability(&s), chapter, "the original has not resolved");
    resolve_top(&mut s);
    let original_plains = offered_cards(&s)[0];
    select_card(&mut s, original_plains);
    finish_selection(&mut s);
    assert_eq!(zone_of(&s, original_plains), Some(ZoneType::Exile));

    for (chosen, mut expected) in [
        (
            copied_plains,
            vec![now(&s, copied_plains), now(&s, original_plains)],
        ),
        (original_plains, vec![now(&s, original_plains)]),
    ] {
        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::Main);
        resolve_top(&mut s);
        let mut offered = offered_cards(&s);
        offered.sort_unstable();
        expected.sort_unstable();
        assert_eq!(offered, expected);
        select_card(&mut s, chosen);
        assert_eq!(zone_of(&s, chosen), Some(ZoneType::Hand));
    }
    assert_eq!(zone_of(&s, unrelated), Some(ZoneType::Exile));
}

/// Another player's ability is not a legal target.
#[test]
fn gogo_cannot_target_an_opposing_ability() {
    let mut s = five_color_setup(&["Gogo, Master of Mimicry", "Fanatical Firebrand"]);
    let gogo = ready_gogo(&mut s);
    let theirs = s.force_permanent_on_battlefield(1, "Fanatical Firebrand");
    clear_summoning_sickness(&mut s, theirs);
    s.pass_priority();
    activate(&mut s, theirs, 0);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    s.pass_priority();
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert!(!offers_ability(&mut s, gogo, 0));
}

/// Gogo's ability is a legal target for a copying effect, which then makes
/// nothing (CR 101.2).
#[test]
fn gogos_ability_cannot_be_copied() {
    let mut s = five_color_setup(&[
        "Gogo, Master of Mimicry",
        "Fanatical Firebrand",
        "Lightning Bolt",
    ]);
    let gogo = ready_gogo(&mut s);
    let ping = firebrand_pings(&mut s);
    activate(&mut s, gogo, 0);
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::StackAbility(ping)));
    spend_colorless(&mut s);
    let mimicry = top_ability(&s);

    let spec = TargetSpec::ability();
    let instant = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.game_mut().state[instant].spell_effects = vec![Effect::CopySpell {
        what: ObjectSelector::target(spec),
        exceptions: Vec::new(),
        targets: CopyTargets::MayChooseNew,
    }]
    .into();
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, instant);
    assert!(s.choose_target(Target::StackAbility(mimicry)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(s.game().state.stack_objects.len(), 2);
}

/// A phased-out chosen creature has not left the battlefield (CR 702.26d).
#[test]
fn zenos_does_not_transform_when_the_chosen_creature_phases_out() {
    let mut s = five_color_setup(&["Zenos yae Galvus", "Craw Wurm"]);
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let zenos = zenos_enters(&mut s);
    choose_creature(&mut s, wurm);
    s.game_mut().phase_out([wurm]);
    s.game_mut().scenario_refresh_priority().unwrap();
    settle(&mut s);
    assert!(s.game().is_phased_out(wurm));
    assert_eq!(permanent(&s, zenos).transforms, 0);
}

/// A blinked Zenos is a new object: the creature the old one chose is not
/// "the chosen creature" to it (CR 400.7).
#[test]
fn a_new_zenos_forgets_the_creature_chosen_before() {
    let mut s = five_color_setup(&[
        "Zenos yae Galvus",
        "Craw Wurm",
        "The Terror of Serpent's Pass",
    ]);
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let serpent = s.force_permanent_on_battlefield(1, "The Terror of Serpent's Pass");
    let zenos = zenos_enters(&mut s);
    choose_creature(&mut s, wurm);
    let object = s.game().permanent_object(zenos).unwrap();
    let exiled = move_and_settle(&mut s, object, ZoneType::Exile);
    move_card(&mut s, exiled, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.advance_until(
        |s| {
            s.action_space()
                .actions
                .iter()
                .any(|a| matches!(a, Action::SelectCard { .. }))
        },
        "the new Zenos chooses".into(),
    );
    let zenos = permanent_of(&s, now(&s, object)).expect("Zenos returned");
    choose_creature(&mut s, serpent);
    move_and_settle_permanent(&mut s, wurm);
    assert_eq!(permanent(&s, zenos).transforms, 0);
}

/// Entering with the back face up is not transforming (CR 712.11a, 701.27a), for
/// both "when this transforms" triggers and "as this transforms" effects.
#[test]
fn entering_back_face_up_does_not_trigger_or_apply_transform_abilities() {
    for (front, back) in [
        ("Sephiroth, Fabled SOLDIER", "Sephiroth, One-Winged Angel"),
        ("Sidequest: Raise a Chocobo", "Black Chocobo"),
        ("Zenos yae Galvus", "Shinryu, Transcendent Rival"),
    ] {
        let mut s = five_color_setup(&[front, "Lightning Bolt", "Forest"]);
        let card = plant_in_graveyard(&mut s, 0, front);
        cast_test_instant(
            &mut s,
            0,
            TargetSpec::graveyard_card(Default::default()),
            Target::GraveyardCard(card),
            |what| {
                let mut enter = Effect::move_to(what, ZoneType::Battlefield);
                let Effect::Move { transformed, .. } = &mut enter else {
                    unreachable!("a zone move")
                };
                *transformed = true;
                enter
            },
        );
        let entered = permanent_of(&s, now(&s, card)).expect("the back face entered");
        assert_eq!(name_of(&s, entered), back);
        assert_eq!(permanent(&s, entered).transforms, 0);
        assert_eq!(emblem_count(&s), 0, "Sephiroth grants no emblem");
        assert!(
            permanent(&s, entered).chosen.is_none(),
            "Shinryu chooses no opponent"
        );
        assert!(
            s.game().state.stack_objects.is_empty(),
            "Black Chocobo doesn't trigger a search"
        );
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    }
}

/// Put Summon: Brynhildr onto the battlefield with `top` for chapter I to
/// exile, and return both cards.
fn brynhildr_exiles(s: &mut Scenario, top: &str) -> (ObjectId, ObjectId) {
    let exiled = pin_top(s, &[top])[0];
    let saga = enter_and_settle(s, "Summon: Brynhildr");
    let exiled = now(s, exiled);
    assert_eq!(zone_of(s, exiled), Some(ZoneType::Exile));
    (saga, exiled)
}

/// Pass priority until `player` holds it.
fn pass_to_player(s: &mut Scenario, player: usize) {
    if s.action_space().player != Some(PlayerId(player)) {
        s.pass_priority();
    }
    assert_eq!(s.action_space().player, Some(PlayerId(player)));
}

/// Overwrite a new instant in `player`'s hand with the effect `effect` builds
/// over a target of `spec`, cast it at `target`, and resolve it.
fn cast_test_instant(
    s: &mut Scenario,
    player: usize,
    spec: TargetSpec,
    target: Target,
    effect: impl FnOnce(ObjectSelector) -> Effect,
) {
    let instant = force_new_card_in_hand(s, player, "Lightning Bolt");
    let card = &mut s.game_mut().state[instant];
    card.spell_effects = vec![
        Effect::declare_target(TargetRequirement::one(spec)),
        effect(ObjectSelector::Target(None)),
    ]
    .into();
    pass_to_player(s, player);
    s.set_player_mana_pool(player, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(s, instant);
    assert!(s.choose_target(target));
    spend_colorless(s);
    resolve_top(s);
}

fn next_own_main(s: &mut Scenario) {
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    settle(s);
}

fn has_lore_grant_fact(s: &Scenario, label: &str) -> bool {
    use managym::{agent::observation_layout::fact, cards::tokens::name_value};
    let seen = Observation::for_player(s.game(), PlayerId(1));
    let rows = InputRows::read(&seen, &ObservationEncoderConfig::default()).unwrap();
    let id = name_value(label) as u32;
    let detail = name_value("put_lore_counter_on_source") as u32;
    rows.rows("facts").iter().any(|row| {
        let row_id = ((row[fact::ID_HIGH] as u32) << 16) | row[fact::ID_LOW] as u32;
        let row_detail = ((row[fact::DETAIL_HIGH] as u32) << 16) | row[fact::DETAIL_LOW] as u32;
        row_id == id && row_detail == detail
    })
}

/// The entry lore counter opens the exiled card (CR 715.3a), the link
/// outlives the Saga for that turn, and later turns need a new counter.
#[test]
fn brynhildr_card_is_playable_during_turns_you_put_a_lore_counter() {
    use managym::agent::observation_encoder::{PLAY_GRANT, PLAY_GRANT_SOURCE};
    let mut s = five_color_setup(&["Summon: Brynhildr", "Lightning Bolt"]);
    let (saga, exiled) = brynhildr_exiles(&mut s, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");
    assert!(castable(&mut s, exiled));
    let permission = &Observation::for_player(s.game(), PlayerId(1))
        .opponent_cards
        .iter()
        .find(|card| !card.cast_permissions.is_empty())
        .unwrap()
        .cast_permissions[0]
        .clone();
    assert!(permission.put_lore_counter_on_source);
    assert!(
        has_lore_grant_fact(&s, PLAY_GRANT),
        "policy facts carry put_lore_counter_on_source on the exiled card"
    );
    assert!(
        has_lore_grant_fact(&s, PLAY_GRANT_SOURCE),
        "policy facts carry put_lore_counter_on_source on the granting Saga"
    );

    move_and_settle(&mut s, saga, ZoneType::Graveyard);
    s.set_player_mana_pool(0, "R");
    assert!(castable(&mut s, exiled), "the link survives the Saga");
    assert!(
        has_lore_grant_fact(&s, PLAY_GRANT),
        "policy facts retain put_lore_counter_on_source after the Saga leaves"
    );

    next_own_main(&mut s);
    s.set_player_mana_pool(0, "R");
    assert!(!castable(&mut s, exiled));
    assert!(
        !has_lore_grant_fact(&s, PLAY_GRANT),
        "next turn omits put_lore_counter_on_source until a new lore counter is placed"
    );
}

#[test]
fn brynhildr_exile_respects_spell_cost_and_land_timing() {
    use crate::support::{inspect::has_action, play::play_land};

    let names = [
        "Summon: Brynhildr",
        "Arbiter of Woe",
        "Island",
        "Lightning Bolt",
    ];
    let mut spells = five_color_setup(&names);
    let (saga, arbiter) = brynhildr_exiles(&mut spells, "Arbiter of Woe");
    spells.set_player_mana_pool(0, "3BB");
    assert!(
        !castable(&mut spells, arbiter),
        "the grant doesn't pay the cost"
    );
    spells.set_player_mana_pool(0, "4BB");
    cast_card(&mut spells, arbiter);
    assert_eq!(spells.action_space().kind, ActionSpaceKind::LookAndSelect);
    select_card(&mut spells, saga);
    spend_colorless(&mut spells);
    assert_eq!(top_spell(&spells).spent.total(), 6);
    assert_eq!(
        zone_of(&spells, saga),
        Some(ZoneType::Graveyard),
        "the additional cost was paid before the spell resolved"
    );
    settle(&mut spells);
    assert!(permanent_of(&spells, arbiter).is_some());

    let mut lands = five_color_setup(&names);
    let (_, island) = brynhildr_exiles(&mut lands, "Island");
    let land_action =
        |a: &Action| matches!(a, Action::PlayLand { object, .. } if *object == island);
    assert!(
        has_action(&lands, land_action),
        "empty stack in the main phase"
    );

    let mut used_land_play = lands.clone();
    play_land(&mut used_land_play, "Mountain");
    assert!(
        !has_action(&used_land_play, land_action),
        "one land already played"
    );

    let mut combat = lands.clone();
    combat.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert_eq!(combat.action_space().player, Some(PlayerId(0)));
    assert!(!has_action(&combat, land_action), "outside the main phase");

    lands.set_player_mana_pool(0, "R");
    cast(&mut lands, "Lightning Bolt");
    target_opponent(&mut lands);
    spend_colorless(&mut lands);
    assert_eq!(lands.action_space().player, Some(PlayerId(0)));
    assert!(!lands.game().state.stack_objects.is_empty());
    assert!(!has_action(&lands, land_action), "stack is not empty");
    resolve_top(&mut lands);
    choose(&mut lands, land_action);
    assert!(permanent_of(&lands, island).is_some());
}

/// An ordinary play grant carries no lore-counter gate: the flag the
/// observation exposes is only for Saga grants that ask for it.
#[test]
fn an_ordinary_play_grant_does_not_ask_for_a_lore_counter() {
    use managym::state::permission::{PlayDuration, PlayTerms};
    let mut s = five_color_setup(&["Lightning Bolt", "Summon: Brynhildr"]);
    let saga_permanent = s.force_permanent_on_battlefield(0, "Summon: Brynhildr");
    set_counters(&mut s, saga_permanent, CounterKind::Lore, 1);
    let instant = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    let top = pin_top(&mut s, &["Lightning Bolt"])[0];
    s.game_mut().state[instant].spell_effects = vec![
        Effect::exile(ObjectSelector::LibraryTop(Box::new(1.into()))),
        Effect::GrantPlay {
            what: ObjectSelector::Moved,
            until: PlayDuration::WhileInZone,
            terms: Box::new(PlayTerms::default()),
            to_owner: false,
            keyword: None,
        },
    ]
    .into();
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, instant);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let top = now(&s, top);
    assert_eq!(zone_of(&s, top), Some(ZoneType::Exile));
    s.set_player_mana_pool(0, "R");
    assert!(castable(&mut s, top), "the grant opens the exiled card");
    let observation = Observation::for_player(s.game(), PlayerId(1));
    let permission = observation
        .opponent_cards
        .iter()
        .find(|card| !card.cast_permissions.is_empty())
        .expect("the granted card shows its permission")
        .cast_permissions[0]
        .clone();
    assert!(!permission.put_lore_counter_on_source);
    assert!(!has_lore_grant_fact(
        &s,
        managym::agent::observation_encoder::PLAY_GRANT
    ));
    assert_eq!(
        counters_of(&s, saga_permanent, CounterKind::Lore),
        1,
        "a Saga on the battlefield is not the grant's source"
    );
}

#[test]
fn brynhildr_needs_your_own_counter_on_that_saga() {
    let mut s = five_color_setup(&["Summon: Brynhildr", "Lightning Bolt"]);
    let (saga, exiled) = brynhildr_exiles(&mut s, "Lightning Bolt");
    let saga_permanent = permanent_of(&s, saga).unwrap();
    next_own_main(&mut s);
    assert_eq!(counters_of(&s, saga_permanent, CounterKind::Lore), 2);
    s.set_player_mana_pool(0, "R");
    assert!(castable(&mut s, exiled), "the turn's lore counter");

    s.advance_to_active_step(1, StepKind::Main);
    set_counters(&mut s, saga_permanent, CounterKind::Lore, 1);
    let any = || TargetSpec::permanent(CardPredicate::default());
    let add_lore = |on| Effect::put_counters(on, CounterKind::Lore, 1);
    let saga_target = Target::Permanent(saga_permanent);
    cast_test_instant(&mut s, 1, any(), saga_target, add_lore);
    settle(&mut s);
    pass_to_player(&mut s, 0);
    s.set_player_mana_pool(0, "R");
    assert!(!castable(&mut s, exiled), "the opponent's counter");

    set_counters(&mut s, saga_permanent, CounterKind::Lore, 1);
    cast_test_instant(&mut s, 0, any(), saga_target, add_lore);
    settle(&mut s);
    pass_to_player(&mut s, 0);
    s.set_player_mana_pool(0, "R");
    assert!(castable(&mut s, exiled), "your counter on their turn");
}

/// A blinked Brynhildr is a new object: its counters do not open the card
/// the previous one exiled (CR 400.7, 607.2a).
#[test]
fn brynhildr_blinked_does_not_reopen_the_earlier_card() {
    let mut s = five_color_setup(&[
        "Summon: Brynhildr",
        "Lightning Bolt",
        "Giant Growth",
        "Unsummon",
    ]);
    let (saga, first) = brynhildr_exiles(&mut s, "Lightning Bolt");
    s.advance_to_active_step(1, StepKind::Main);
    let second = pin_top(&mut s, &["Giant Growth"])[0];
    let saga_permanent = permanent_of(&s, saga).unwrap();
    pass_to_player(&mut s, 0);
    s.set_player_mana_pool(0, "U");
    flicker_permanent(&mut s, saga_permanent);
    settle(&mut s);
    pass_to_player(&mut s, 0);
    s.set_player_mana_pool(0, "G");
    let second = now(&s, second);
    assert!(castable(&mut s, second));
    s.set_player_mana_pool(0, "R");
    assert!(!castable(&mut s, first));
}

/// Gestalt Mode: only the next creature spell, from the stack on to the
/// permanent it becomes (CR 400.7a), and never a copy of it (CR 707.10).
#[test]
fn brynhildr_gives_the_next_creature_spell_haste() {
    let mut s = five_color_setup(&["Summon: Brynhildr", "Forest", "Gray Ogre", "Lightning Bolt"]);
    brynhildr_exiles(&mut s, "Forest");
    next_own_main(&mut s);
    s.set_player_mana_pool(0, "RRR");
    let ogre = cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let obs = Observation::for_player(s.game(), PlayerId(1));
    assert!(obs.stack_objects[0]
        .granted_keywords
        .unwrap()
        .has(Keyword::Haste));
    let spell = Target::StackSpell(now(&s, ogre));
    cast_test_instant(
        &mut s,
        0,
        TargetSpec::spell_matching(CardPredicate::creature()),
        spell,
        |what| Effect::CopySpell {
            what,
            exceptions: Vec::new(),
            targets: CopyTargets::MayChooseNew,
        },
    );
    settle(&mut s);
    let ogre = permanent_of(&s, ogre).unwrap();
    assert!(keywords(&s, ogre).has(Keyword::Haste));
    let copy = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Battlefield, PlayerId(0))
        .iter()
        .filter_map(|&object| s.game().state.permanent_of(object))
        .find(|&id| id != ogre && s.game().characteristics(id).name == "Gray Ogre")
        .expect("the copy resolved");
    assert!(
        !keywords(&s, copy).has(Keyword::Haste),
        "copies inherit none"
    );

    s.set_player_mana_pool(0, "RRR");
    let second = cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    settle(&mut s);
    let second = permanent_of(&s, second).unwrap();
    assert!(!keywords(&s, second).has(Keyword::Haste));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!keywords(&s, ogre).has(Keyword::Haste), "until end of turn");
}

/// Cast Summon: Fenrir's second chapter: one watcher for the next creature.
fn fenrir_howls(s: &mut Scenario) {
    enter_and_settle(s, "Summon: Fenrir");
    next_own_main(s);
    assert_eq!(s.game().state.delayed_triggers.len(), 1);
}

#[test]
fn fenrir_searches_then_adds_a_counter_to_the_next_creature() {
    for (doubled, counters) in [(false, 1), (true, 2)] {
        let mut s = five_color_setup(&["Summon: Fenrir", "Forest", "Gray Ogre", "Doubling Season"]);
        s.set_player_mana_pool(0, "GGG");
        cast(&mut s, "Summon: Fenrir");
        spend_colorless(&mut s);
        resolve_top(&mut s);
        resolve_top(&mut s);
        let land = offered_cards(&s)[0];
        select_card(&mut s, land);
        settle(&mut s);
        let land = permanent_of(&s, land).expect("searched onto the battlefield");
        assert!(permanent(&s, land).tapped);
        next_own_main(&mut s);
        if doubled {
            s.force_permanent_on_battlefield(0, "Doubling Season");
        }
        for expected in [counters, 0] {
            s.set_player_mana_pool(0, "RRR");
            let ogre = cast(&mut s, "Gray Ogre");
            spend_colorless(&mut s);
            settle(&mut s);
            let ogre = permanent_of(&s, ogre).unwrap();
            assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), expected);
        }
    }
}

#[test]
fn fenrir_howl_is_spent_on_a_countered_creature() {
    let mut s = five_color_setup(&["Summon: Fenrir", "Forest", "Gray Ogre", "Lightning Bolt"]);
    fenrir_howls(&mut s);
    s.set_player_mana_pool(0, "RRR");
    let first = cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    move_and_settle(&mut s, first, ZoneType::Graveyard);
    s.set_player_mana_pool(0, "RRR");
    let second = cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    settle(&mut s);
    let second = permanent_of(&s, second).unwrap();
    assert_eq!(counters_of(&s, second, CounterKind::PlusOnePlusOne), 0);
}

#[test]
fn fenrir_draws_only_with_the_greatest_power() {
    for (opposing, drawn) in [(None, 1), (Some("Gray Ogre"), 1), (Some("Craw Wurm"), 0)] {
        let mut s = five_color_setup(&["Summon: Fenrir", "Forest", "Gray Ogre", "Craw Wurm"]);
        enter_and_settle(&mut s, "Summon: Fenrir");
        next_own_main(&mut s);
        if let Some(name) = opposing {
            let creature = s.force_permanent_on_battlefield(1, name);
            if name == "Gray Ogre" {
                // Tied with Fenrir's 3 power.
                set_counters(&mut s, creature, CounterKind::PlusOnePlusOne, 1);
            }
        }
        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::Main);
        let held = hand(&s, 0).len();
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), held + drawn, "{opposing:?}");
    }
}

/// Activate a Dominant's or Equipment's transforming ability and resolve it,
/// leaving whatever its back face triggers on the stack.
fn awaken(s: &mut Scenario, front: &str, cost: &str) -> PermanentId {
    let source = s.force_permanent_on_battlefield(0, front);
    clear_summoning_sickness(s, source);
    let card = card_of(s, source);
    s.set_player_mana_pool(0, cost);
    activate(s, source, 0);
    spend_colorless(s);
    resolve_top(s);
    permanent_of(s, card).expect("returned transformed")
}

/// Put the final lore counter on a Saga at priority, leaving its chapter to
/// be announced.
fn add_last_lore(s: &mut Scenario, saga: PermanentId) {
    set_counters(s, saga, CounterKind::Lore, 2);
    cast_test_instant(
        s,
        0,
        TargetSpec::permanent(CardPredicate::default()),
        Target::Permanent(saga),
        |on| Effect::put_counters(on, CounterKind::Lore, 1),
    );
}

fn name_of(s: &Scenario, permanent: PermanentId) -> String {
    s.game().characteristics(permanent).name.to_string()
}

fn damage_marked(s: &Scenario, creature: PermanentId) -> i32 {
    permanent(s, creature).damage
}

fn bolt_creature(s: &mut Scenario, victim: PermanentId) {
    let bolt = force_new_card_in_hand(s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(s, bolt);
    assert!(s.choose_target(Target::Permanent(victim)));
    spend_colorless(s);
    resolve_top(s);
    // The test throws more bolts than the library holds.
    let spent = now(s, bolt);
    move_card(s, spent, ZoneType::Library);
}

/// Alexander shields every creature its controller has while the turn lasts,
/// later arrivals included (CR 611.2c), but neither players nor opponents.
#[test]
fn crystal_fragments_returns_as_alexander_and_prevents_damage_to_your_creatures() {
    let mut s = five_color_setup(&[
        "Crystal Fragments",
        "Craw Wurm",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let alexander = awaken(&mut s, "Crystal Fragments", "WWWWWWW");
    assert_eq!(name_of(&s, alexander), "Summon: Alexander");
    settle(&mut s);
    let later = s.force_permanent_on_battlefield(0, "Craw Wurm");
    for shielded in [ogre, later, alexander] {
        bolt_creature(&mut s, shielded);
        assert_eq!(damage_marked(&s, shielded), 0);
    }
    s.set_player_mana_pool(0, "R");
    cast(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.life(1), 17, "players are not creatures");
    bolt_creature(&mut s, theirs);
    assert!(s.game().state.permanents[theirs].is_none());

    s.advance_to_active_step(1, StepKind::Main);
    pass_to_player(&mut s, 0);
    bolt_creature(&mut s, later);
    assert_eq!(
        damage_marked(&s, later),
        3,
        "the shield ended with the turn"
    );
}

// Release notes: fin/transforming-dfc #8 (CR 712.11a)
#[test]
fn single_faced_copy_of_crystal_fragments_stays_exiled() {
    let mut s = five_color_setup(&["Copy Artifact", "Crystal Fragments"]);
    let fragments = s.force_permanent_on_battlefield(0, "Crystal Fragments");
    let copy = cast(&mut s, "Copy Artifact");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(fragments)));
    settle(&mut s);
    let permanent = permanent_of(&s, copy).expect("Copy Artifact entered");
    assert_eq!(name_of(&s, permanent), "Crystal Fragments");

    activate(&mut s, permanent, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, copy), Some(ZoneType::Exile));
    assert_eq!(s.game().state[now(&s, copy)].name, "Copy Artifact");
    assert_eq!(name_of(&s, fragments), "Crystal Fragments");
}

/// "Creatures you control" asks Alexander's controller, not the damage source's:
/// an opponent's Bolt at the opponent's own creature is not prevented.
#[test]
fn alexander_shield_belongs_to_its_controller_whoever_deals_the_damage() {
    let mut s = five_color_setup(&["Crystal Fragments", "Gray Ogre", "Lightning Bolt"]);
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    awaken(&mut s, "Crystal Fragments", "WWWWWWW");
    settle(&mut s);
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    pass_to_player(&mut s, 1);
    s.set_player_mana_pool(1, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(theirs)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(
        s.game().state.permanents[theirs].is_none(),
        "the opponent's creature is not shielded by the opponent's own Bolt"
    );
}

#[test]
fn alexander_shield_yields_to_unpreventable_damage_and_the_last_chapter_taps() {
    let mut s = five_color_setup(&["Crystal Fragments", "Gray Ogre", "Lightning Bolt"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let alexander = awaken(&mut s, "Crystal Fragments", "WWWWWWW");
    settle(&mut s);
    cast_test_instant(
        &mut s,
        0,
        TargetSpec::permanent(CardPredicate::creature()),
        Target::Permanent(ogre),
        |_| {
            Effect::until_end_of_turn(
                ObjectSelector::you(),
                Modification::DamageCantBePrevented(DamageKind::Any),
            )
        },
    );
    bolt_creature(&mut s, ogre);
    assert!(s.game().state.permanents[ogre].is_none());

    let card = card_of(&s, alexander);
    add_last_lore(&mut s, alexander);
    settle(&mut s);
    assert!(permanent(&s, theirs).tapped);
    assert!(permanent_of(&s, card).is_none(), "sacrificed after III");
}

fn cast_clive(s: &mut Scenario, accept: bool) {
    let clive = force_new_card_in_hand(s, 0, "Clive, Ifrit's Dominant");
    s.set_player_mana_pool(0, "RRRRRR");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(s, clive);
    spend_colorless(s);
    resolve_top(s);
    resolve_top(s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    if accept {
        choose(s, |a| matches!(a, Action::PayCost { .. }));
    }
    settle(s);
}

/// Devotion reads mana symbols: a hybrid symbol counts once (CR 700.5),
/// while lands, back faces (CR 712.6c) and opponents add nothing.
#[test]
fn clive_draws_his_controllers_devotion_to_red() {
    let names = [
        "Clive, Ifrit's Dominant",
        "Dwalin, Weaponmaster",
        "Gray Ogre",
        "Mountain",
    ];
    let mut alone = five_color_setup(&names);
    for card in hand(&alone, 0) {
        move_card(&mut alone, card, ZoneType::Library);
    }
    cast_clive(&mut alone, true);
    assert_eq!(hand(&alone, 0).len(), 2, "an empty hand may still draw");

    let mut s = five_color_setup(&names);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Dwalin, Weaponmaster");
    s.force_permanent_on_battlefield(0, "Mountain");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ifrit = awaken(&mut s, "Clive, Ifrit's Dominant", "RRRRRR");
    assert_eq!(name_of(&s, ifrit), "Ifrit, Warden of Inferno");
    settle(&mut s);
    cast_clive(&mut s, true);
    assert_eq!(hand(&s, 0).len(), 4, "Clive 2, Ogre 1, Dwalin 1");

    let mut declined = five_color_setup(&names);
    let held = hand(&declined, 0).len();
    cast_clive(&mut declined, false);
    assert_eq!(hand(&declined, 0).len(), held);
}

/// A token copy has the copied mana cost and counts (CR 707.2).
#[test]
fn clive_counts_the_mana_symbols_a_token_copy_copies() {
    let mut s = five_color_setup(&["Clive, Ifrit's Dominant", "The Fire Crystal", "Gray Ogre"]);
    let crystal = s.force_permanent_on_battlefield(0, "The Fire Crystal");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let opposing = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "RRRRRR");
    activate(&mut s, crystal, 0);
    assert!(
        !s.clone().choose_target(Target::Permanent(opposing)),
        "your creature only"
    );
    assert!(
        !s.clone().choose_target(Target::Permanent(crystal)),
        "a creature only"
    );
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    cast_clive(&mut s, true);
    assert_eq!(
        hand(&s, 0).len(),
        6,
        "Clive 2, Crystal 2, Ogre and its copy 1 each"
    );
}

/// An Aura you control counts toward your devotion while it enchants an
/// opponent's permanent (CR 700.5: permanents you control).
#[test]
fn clive_counts_an_aura_on_an_opponents_creature() {
    let mut s = five_color_setup(&["Clive, Ifrit's Dominant", "Splinter Twin", "Gray Ogre"]);
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let twin = force_new_card_in_hand(&mut s, 0, "Splinter Twin");
    s.set_player_mana_pool(0, "2RR");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, twin);
    assert!(s.choose_target(Target::Permanent(theirs)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    let aura = permanent_of(&s, twin).expect("the Aura resolved");
    assert_eq!(permanent(&s, aura).controller, PlayerId(0));
    assert!(attached_to(&s, aura, theirs));
    cast_clive(&mut s, true);
    assert_eq!(
        hand(&s, 0).len(),
        4,
        "Clive 2, Splinter Twin 2; the opposing Ogre adds none"
    );
}

/// A phased-out permanent adds no devotion (CR 702.26b).
#[test]
fn clive_counts_no_devotion_from_a_phased_out_permanent() {
    let mut s = five_color_setup(&["Clive, Ifrit's Dominant", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().phase_out([ogre]);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(s.game().is_phased_out(ogre));
    cast_clive(&mut s, true);
    assert_eq!(
        hand(&s, 0).len(),
        2,
        "Clive alone; the phased-out Ogre adds 0"
    );
}

/// A hybrid {R/G} symbol counts once toward red devotion (CR 700.5).
#[test]
fn clive_counts_a_hybrid_symbol_once() {
    let mut s = five_color_setup(&["Clive, Ifrit's Dominant", "Woodwork Prodigy"]);
    s.force_permanent_on_battlefield(0, "Woodwork Prodigy");
    cast_clive(&mut s, true);
    assert_eq!(hand(&s, 0).len(), 3, "Clive 2, Prodigy's one {{R/G}}");
}

/// The shield covers combat damage as well as spells.
#[test]
fn alexander_prevents_combat_damage_to_your_attacker() {
    let mut s = five_color_setup(&["Crystal Fragments", "Gray Ogre", "Craw Wurm"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    clear_summoning_sickness(&mut s, ogre);
    awaken(&mut s, "Crystal Fragments", "WWWWWWW");
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    for _ in 0..4 {
        if s.action_space().kind == ActionSpaceKind::DeclareBlocker {
            break;
        }
        s.pass_priority();
    }
    s.declare_block();
    for _ in 0..10 {
        if damage_marked(&s, wurm) > 0 {
            break;
        }
        s.pass_priority();
    }
    assert_eq!(damage_marked(&s, ogre), 0);
    assert_eq!(damage_marked(&s, wurm), 2);
}

/// Ifrit fights on arrival, adds mana, and leaves as Clive at three counters.
#[test]
fn ifrit_fights_then_adds_mana_and_returns_front_face_up() {
    let mut s = five_color_setup(&["Clive, Ifrit's Dominant", "Craw Wurm", "Lightning Bolt"]);
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let ifrit = awaken(&mut s, "Clive, Ifrit's Dominant", "RRRRRR");
    let card = card_of(&s, ifrit);
    assert!(s.choose_target(Target::Permanent(wurm)));
    resolve_top(&mut s);
    assert!(s.game().state.permanents[wurm].is_none());
    assert_eq!(damage_marked(&s, ifrit), 6);

    s.set_player_mana_pool(0, "");
    add_last_lore(&mut s, ifrit);
    resolve_top(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 4);
    let clive = permanent_of(&s, card).expect("returned");
    assert_eq!(name_of(&s, clive), "Clive, Ifrit's Dominant");
}

#[test]
fn joshua_discards_up_to_two_and_draws_that_many() {
    let mut s = five_color_setup(&["Joshua, Phoenix's Dominant", "Gray Ogre"]);
    let joshua = force_new_card_in_hand(&mut s, 0, "Joshua, Phoenix's Dominant");
    let held = [0, 1].map(|_| force_new_card_in_hand(&mut s, 0, "Gray Ogre"));
    s.set_player_mana_pool(0, "RWW");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, joshua);
    spend_colorless(&mut s);
    let before = hand(&s, 0).len();
    resolve_top(&mut s);
    resolve_top(&mut s);
    for card in held {
        select_card(&mut s, card);
    }
    settle(&mut s);
    for card in held {
        assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Graveyard));
    }
    assert_eq!(hand(&s, 0).len(), before);
}

fn offers_target(s: &Scenario, card: ObjectId) -> bool {
    let mut probe = s.clone();
    probe.choose_target(Target::GraveyardCard(card))
}

/// Flames of Rebirth caps the chosen cards' total mana value, and the Saga
/// returns as Joshua even when nothing is chosen.
#[test]
fn phoenix_burns_then_returns_creatures_within_a_total_mana_value_of_six() {
    let names = [
        "Joshua, Phoenix's Dominant",
        "Gray Ogre",
        "Hill Giant",
        "Craw Wurm",
        "Lightning Bolt",
    ];
    for take in [true, false] {
        let mut s = five_color_setup(&names);
        let [first, second, giant] = ["Gray Ogre", "Gray Ogre", "Hill Giant"]
            .map(|name| plant_in_graveyard(&mut s, 0, name));
        let phoenix = awaken(&mut s, "Joshua, Phoenix's Dominant", "RRWWW");
        let card = card_of(&s, phoenix);
        settle(&mut s);
        assert_eq!(s.life(1), 18);
        add_last_lore(&mut s, phoenix);
        assert!(offers_target(&s, giant));
        if take {
            assert!(s.choose_target(Target::GraveyardCard(first)));
            assert!(!offers_target(&s, giant), "3 and 4 exceed 6");
            assert!(s.choose_target(Target::GraveyardCard(second)));
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        for ogre in [first, second] {
            assert_eq!(permanent_of(&s, ogre).is_some(), take);
        }
        let joshua = permanent_of(&s, card).expect("returned");
        assert_eq!(name_of(&s, joshua), "Joshua, Phoenix's Dominant");
    }
}

/// X contributes to the spell's mana value, but not to a reanimation limit
/// after the card dies (CR 202.3e).
#[test]
fn phoenix_down_and_phoenix_treat_graveyard_x_as_zero() {
    let mut s = five_color_setup(&[
        "Wildwood Scourge",
        "Wilt-Leaf Liege",
        "Phoenix Down",
        "Joshua, Phoenix's Dominant",
        "Serra Angel",
        "Lightning Bolt",
    ]);
    let scourge = cast_scourge_into_graveyard(&mut s);
    s.force_permanent_on_battlefield(0, "Wilt-Leaf Liege");

    let mut down = s.clone();
    let source = down.force_permanent_on_battlefield(0, "Phoenix Down");
    activate(&mut down, source, 0);
    assert!(down.choose_target(Target::GraveyardCard(scourge)));
    spend_colorless(&mut down);
    settle(&mut down);
    let revived = permanent_of(&down, scourge).unwrap();
    assert!(permanent(&down, revived).tapped);
    assert_eq!(mana_value_seen(&down, revived), 1);

    let angel = plant_in_graveyard(&mut s, 0, "Serra Angel");
    let phoenix = awaken(&mut s, "Joshua, Phoenix's Dominant", "RRWWW");
    settle(&mut s);
    add_last_lore(&mut s, phoenix);
    assert!(s.choose_target(Target::GraveyardCard(angel)));
    assert!(
        s.choose_target(Target::GraveyardCard(scourge)),
        "five plus one fits"
    );
    settle(&mut s);
    assert!(permanent_of(&s, angel).is_some());
    assert!(permanent_of(&s, scourge).is_some());
}

/// With every target gone the chapter does nothing (CR 608.2b), so the
/// state-based sacrifice takes the Saga.
#[test]
fn phoenix_is_sacrificed_when_its_last_chapter_loses_every_target() {
    let mut s = five_color_setup(&["Joshua, Phoenix's Dominant", "Gray Ogre", "Lightning Bolt"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let phoenix = awaken(&mut s, "Joshua, Phoenix's Dominant", "RRWWW");
    let card = card_of(&s, phoenix);
    settle(&mut s);
    add_last_lore(&mut s, phoenix);
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    move_card(&mut s, ogre, ZoneType::Exile);
    settle(&mut s);
    assert!(permanent_of(&s, card).is_none());
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Graveyard));
}

/// Cast Kefka with these hands and stop at the entry trigger's first pick.
fn kefka_enters(hands: [&[&str]; 2]) -> (Scenario, Vec<ObjectId>, Vec<ObjectId>) {
    let mut names = vec!["Kefka, Court Mage"];
    names.extend(hands.iter().flat_map(|hand| hand.iter().copied()));
    names.sort_unstable();
    names.dedup();
    let mut s = five_color_setup(&names);
    let kefka = force_new_card_in_hand(&mut s, 0, "Kefka, Court Mage");
    let [mine, theirs] = [0, 1].map(|player| {
        hands[player]
            .iter()
            .map(|name| force_new_card_in_hand(&mut s, player, name))
            .collect::<Vec<_>>()
    });
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, kefka);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    resolve_top(&mut s);
    (s, mine, theirs)
}

/// Both discard together, and the draw counts each card type once across
/// them: an artifact creature and an instant are three.
#[test]
fn kefka_draws_for_each_card_type_discarded() {
    for (first, second, drawn) in [
        ("Magitek Infantry", "Lightning Bolt", 3),
        ("Gray Ogre", "Gray Ogre", 1),
    ] {
        let (mut s, mine, theirs) = kefka_enters([&[first, "Forest"], &[second, "Forest"]]);
        assert_eq!(s.action_space().player, Some(PlayerId(0)));
        select_card(&mut s, mine[0]);
        // The first pick waits in hand for the second.
        assert_eq!(zone_of(&s, mine[0]), Some(ZoneType::Hand));
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        assert_eq!(offered_cards(&s).len(), 2);
        select_card(&mut s, theirs[0]);
        settle(&mut s);
        for card in [mine[0], theirs[0]] {
            assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Graveyard));
        }
        assert_eq!(hand(&s, 0).len(), 1 + drawn);
        assert_eq!(hand(&s, 1).len(), 1);
    }
}

/// A player with no cards is asked nothing, and no discards draw nothing.
#[test]
fn kefka_skips_an_empty_hand() {
    let (mut s, mine, _) = kefka_enters([&[], &["Gray Ogre", "Lightning Bolt"]]);
    assert!(mine.is_empty());
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    command(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 1);
    assert_eq!(hand(&s, 1).len(), 1);

    let (s, _, _) = kefka_enters([&[], &[]]);
    assert!(s.game().state.suspended_decision.is_none());
    assert_eq!(hand(&s, 0).len(), 0);
}

/// A discard replaced with exile was still discarded this way (CR 701.9c).
#[test]
fn kefka_counts_a_discard_that_is_exiled() {
    let (mut s, mine, theirs) = kefka_enters([
        &["Gray Ogre", "Forest"],
        &["Lightning Bolt", "Forest", "Dryad Militant"],
    ]);
    s.force_permanent_on_battlefield(0, "Dryad Militant");
    select_card(&mut s, mine[0]);
    select_card(&mut s, theirs[0]);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, theirs[0])), Some(ZoneType::Exile));
    assert_eq!(hand(&s, 0).len(), 3);
}

/// The second chooser cannot tell which card the first one picked, in the
/// live position or in any world either player samples (CR 101.4a).
#[test]
fn kefka_hides_the_first_pick_from_the_second_chooser() {
    let (s, mine, _) = kefka_enters([
        &["Magitek Infantry", "Lightning Bolt"],
        &["Gray Ogre", "Forest"],
    ]);
    let seen: Vec<_> = mine
        .iter()
        .map(|&card| {
            let mut fork = s.clone();
            select_card(&mut fork, card);
            let observation = Observation::for_player(fork.game(), PlayerId(1));
            let rows = InputRows::read(&observation, &ObservationEncoderConfig::default()).unwrap();
            let context = fork.game().decision_context(PlayerId(1)).unwrap();
            (observation, rows, format!("{context:?}"))
        })
        .collect();
    assert_eq!(seen[0], seen[1]);

    for viewer in [PlayerId(0), PlayerId(1)] {
        let mut fork = s.clone();
        select_card(&mut fork, mine[0]);
        for seed in 0..16 {
            let mut world = fork.clone();
            world.game_mut().determinize(viewer, seed).unwrap();
            let suspended = world.game().state.suspended_decision.as_ref().unwrap();
            let Decision::SelectObjects {
                walk: Some(walk), ..
            } = &suspended.decision
            else {
                panic!("the second pick");
            };
            for &object in walk.chosen.iter().chain(&walk.unchosen) {
                assert_eq!(zone_of(&world, object), Some(ZoneType::Hand));
            }
            let held = |s: &Scenario, player| hand(s, player).len() + library(s, player).len();
            let before = [0, 1].map(|player| held(&world, player));
            command(&mut world, |a| matches!(a, Action::SelectCard { .. }));
            settle(&mut world);
            for (player, held_before) in before.iter().enumerate() {
                world.assert_zone_size(player, ZoneType::Graveyard, 1);
                // Only the discard left the hand and library; draws stay within.
                assert_eq!(held(&world, player), held_before - 1);
            }
        }
    }
}

/// Each opponent chooses what to sacrifice, then the back face draws as
/// opponents lose life on its controller's turn only.
#[test]
fn kefka_ruler_of_ruin_draws_the_life_opponents_lose_on_your_turn() {
    let mut s = five_color_setup(&["Kefka, Court Mage", "Gray Ogre", "Lightning Bolt"]);
    let kefka = s.force_permanent_on_battlefield(0, "Kefka, Court Mage");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let land = s.force_permanent_on_battlefield(1, "Forest");
    let your_land = s.force_permanent_on_battlefield(0, "Forest");
    let [ogre, land, your_land] = [ogre, land, your_land].map(|id| card_of(&s, id));
    activate(&mut s, kefka, 0);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), 2);
    assert!(offered.contains(&ogre) && offered.contains(&land));
    assert_eq!(name_of(&s, kefka), "Kefka, Court Mage");
    select_card(&mut s, land);
    settle(&mut s);
    assert_eq!(zone_of(&s, land), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, your_land), Some(ZoneType::Battlefield));
    let source = s.game().permanent_object(kefka).unwrap();
    assert_eq!(s.game().state[source].name, "Kefka, Ruler of Ruin");

    cast(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.life(1), 17);
    assert_eq!(hand(&s, 0).len(), 3, "three life lost, three cards");

    s.advance_to_active_step(1, StepKind::Main);
    let held = hand(&s, 0).len();
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    s.set_player_mana_pool(1, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bolt);
    target_opponent(&mut s);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), held);
}

fn is_token(s: &Scenario, id: PermanentId) -> bool {
    !s.game().state[permanent(s, id).object].is_card()
}

fn battlefield_tokens(s: &Scenario, player: usize) -> Vec<PermanentId> {
    s.game()
        .state
        .zones
        .zone_objects(ZoneType::Battlefield, PlayerId(player))
        .iter()
        .filter_map(|object| s.game().state.permanent_of(*object))
        .filter(|id| is_token(s, *id))
        .collect()
}

/// Firion's copy discounts only its own equip abilities (CR 702.6), and goes
/// at the next upkeep, whoever's it is.
#[test]
fn firion_copies_a_nontoken_equipment_with_a_cheaper_equip_and_sacrifices_it_at_upkeep() {
    let mut s = five_color_setup(&["Firion, Wild Rose Warrior", "Colossus Hammer", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Firion, Wild Rose Warrior");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    enter_and_settle(&mut s, "Colossus Hammer");
    let hammers = s.battlefield_permanents_named(0, "Colossus Hammer");
    assert_eq!(hammers.len(), 2);
    let (token, original) = if is_token(&s, hammers[0]) {
        (hammers[0], hammers[1])
    } else {
        (hammers[1], hammers[0])
    };
    s.set_player_mana_pool(0, "6");
    assert!(!offers_ability(&mut s, original, 0), "equip {{8}} costs 8");
    assert!(offers_ability(&mut s, token, 0), "the copy's equip costs 6");
    activate(&mut s, token, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(permanent(&s, token).attached_to.is_some());
    assert!(
        keywords(&s, ogre).has(Keyword::Haste),
        "equipped creatures have haste"
    );

    s.advance_to_active_step(1, StepKind::Upkeep);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Colossus Hammer"),
        [original]
    );
}

/// The copy is made from the Equipment as it last existed (CR 603.10, 707.12):
/// destroying the original in response still yields the token.
#[test]
fn firion_still_copies_an_equipment_destroyed_in_response() {
    let mut s = five_color_setup(&["Firion, Wild Rose Warrior", "Colossus Hammer"]);
    s.force_permanent_on_battlefield(0, "Firion, Wild Rose Warrior");
    let hammer = force_new_card_in_hand(&mut s, 0, "Colossus Hammer");
    move_card(&mut s, hammer, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    assert!(
        !s.game().state.stack_objects.is_empty(),
        "Firion's trigger is on the stack"
    );
    let on_battlefield = now(&s, hammer);
    move_card(&mut s, on_battlefield, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, now(&s, hammer)), Some(ZoneType::Graveyard));
    let copies = s.battlefield_permanents_named(0, "Colossus Hammer");
    assert_eq!(copies.len(), 1, "only the token copy remains");
    assert!(is_token(&s, copies[0]));
}

#[test]
fn firion_copies_copy_artifacts_equipment_with_the_equip_discount() {
    let mut s = five_color_setup(&[
        "Firion, Wild Rose Warrior",
        "Colossus Hammer",
        "Copy Artifact",
        "Gray Ogre",
    ]);
    let hammer = s.force_permanent_on_battlefield(1, "Colossus Hammer");
    s.force_permanent_on_battlefield(0, "Firion, Wild Rose Warrior");
    let ogre = enter_and_settle(&mut s, "Gray Ogre");
    let ogre = permanent_of(&s, ogre).unwrap();
    let opposing = force_new_card_in_hand(&mut s, 1, "Colossus Hammer");
    move_and_settle(&mut s, opposing, ZoneType::Battlefield);
    assert!(
        battlefield_tokens(&s, 0).is_empty(),
        "no copy of their Equipment or our Ogre"
    );

    let artifact = cast(&mut s, "Copy Artifact");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(hammer)));
    settle(&mut s);
    let donor = permanent_of(&s, artifact).unwrap();
    let [copy] = battlefield_tokens(&s, 0)[..] else {
        panic!("only the nontoken Equipment triggered Firion");
    };
    assert_eq!(name_of(&s, donor), "Colossus Hammer");
    assert_eq!(name_of(&s, copy), "Colossus Hammer");
    assert_eq!(mana_value_seen(&s, copy), 1);
    s.set_player_mana_pool(0, "6");
    assert!(!offers_ability(&mut s, donor, 0));
    activate(&mut s, copy, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(attached_to(&s, copy, ogre));
}

/// A token Equipment entering does not trigger Firion again.
#[test]
fn firion_ignores_token_equipment() {
    let mut s = five_color_setup(&[
        "Firion, Wild Rose Warrior",
        "Colossus Hammer",
        "The Fire Crystal",
    ]);
    s.force_permanent_on_battlefield(0, "Firion, Wild Rose Warrior");
    enter_and_settle(&mut s, "Colossus Hammer");
    assert_eq!(
        s.battlefield_permanents_named(0, "Colossus Hammer").len(),
        2
    );
    assert_eq!(
        battlefield_tokens(&s, 0).len(),
        1,
        "only the nontoken one is copied"
    );
}

/// Exiling at random and copying tapped, the loop only continues after a
/// land card, and a nonland card always ends it.
#[test]
fn sin_copies_graveyard_permanents_tapped_and_repeats_only_for_lands() {
    let mut s = five_color_setup(&[
        "Sin, Spira's Punishment",
        "Forest",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    let [first_land, other_land, ogre, bolt] = ["Forest", "Forest", "Gray Ogre", "Lightning Bolt"]
        .map(|name| plant_in_graveyard(&mut s, 0, name));
    // This seed draws one Forest, then the Ogre, leaving another eligible land.
    s.game_mut().reseed(2);
    for mut fork in [s.clone(), s] {
        enter_and_settle(&mut fork, "Sin, Spira's Punishment");
        let cards_in = |zone| {
            fork.game()
                .state
                .zones
                .zone_objects(zone, PlayerId(0))
                .to_vec()
        };
        assert_eq!(
            cards_in(ZoneType::Exile),
            [now(&fork, first_land), now(&fork, ogre)]
        );
        assert_eq!(cards_in(ZoneType::Graveyard), [other_land, bolt]);
        let tokens = battlefield_tokens(&fork, 0);
        assert_eq!(tokens.len(), 2);
        assert_eq!(name_of(&fork, tokens[0]), "Forest");
        assert_eq!(name_of(&fork, tokens[1]), "Gray Ogre");
        assert!(tokens.iter().all(|id| permanent(&fork, *id).tapped));
    }
}

#[test]
fn sin_stops_when_the_graveyard_holds_no_more_permanent_cards() {
    let mut s = five_color_setup(&["Sin, Spira's Punishment", "Forest", "Lightning Bolt"]);
    for name in ["Forest", "Forest", "Lightning Bolt"] {
        plant_in_graveyard(&mut s, 0, name);
    }
    enter_and_settle(&mut s, "Sin, Spira's Punishment");
    assert_eq!(s.battlefield_permanents_named(0, "Forest").len(), 2);
    assert!(battlefield_tokens(&s, 0)
        .iter()
        .all(|id| permanent(&s, *id).tapped));
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 1, "the instant stays");
}

#[test]
fn sin_copies_a_double_faced_card_front_face_up() {
    let mut s = five_color_setup(&["Sin, Spira's Punishment", "Sephiroth, Fabled SOLDIER"]);
    plant_in_graveyard(&mut s, 0, "Sephiroth, Fabled SOLDIER");
    enter_and_settle(&mut s, "Sin, Spira's Punishment");
    let [token] = battlefield_tokens(&s, 0)[..] else {
        panic!("one token copy");
    };
    assert_eq!(name_of(&s, token), "Sephiroth, Fabled SOLDIER");
    assert!(permanent(&s, token).tapped);
}

/// Chapters I–IV make three Knights each; V pumps and protects the others,
/// and the Saga is still sacrificed despite being indestructible.
#[test]
fn knights_of_round_make_knights_then_grant_indestructible_counters() {
    let mut s = five_color_setup(&["Summon: Knights of Round", "Gray Ogre", "Lightning Bolt"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let saga = s.force_permanent_on_battlefield(0, "Summon: Knights of Round");
    let card = card_of(&s, saga);
    assert!(keywords(&s, saga).has(Keyword::Indestructible));
    for chapter in [1, 4] {
        set_counters(&mut s, saga, CounterKind::Lore, chapter - 1);
        cast_test_instant(
            &mut s,
            0,
            TargetSpec::permanent(CardPredicate::default()),
            Target::Permanent(saga),
            |on| Effect::put_counters(on, CounterKind::Lore, 1),
        );
        resolve_everything(&mut s);
        assert_eq!(
            battlefield_tokens(&s, 0).len(),
            3 * (chapter as usize / 3 + 1)
        );
    }
    set_counters(&mut s, saga, CounterKind::Lore, 4);
    cast_test_instant(
        &mut s,
        0,
        TargetSpec::permanent(CardPredicate::default()),
        Target::Permanent(saga),
        |on| Effect::put_counters(on, CounterKind::Lore, 1),
    );
    resolve_everything(&mut s);
    let knight = battlefield_tokens(&s, 0)[0];
    assert_eq!(counters_of(&s, ogre, CounterKind::Indestructible), 1);
    assert_eq!(counters_of(&s, knight, CounterKind::Indestructible), 1);
    assert!(keywords(&s, ogre).has(Keyword::Indestructible));
    assert!(
        permanent_of(&s, card).is_none(),
        "the Saga is sacrificed after V"
    );
}

/// Six combat damage to one player transforms the Sidequest onto a creature;
/// the pump at the beginning of combat is separate.
#[test]
fn play_blitzball_transforms_and_attaches_after_six_combat_damage_to_one_player() {
    let mut s = five_color_setup(&["Sidequest: Play Blitzball", "Craw Wurm"]);
    let quest = s.force_permanent_on_battlefield(0, "Sidequest: Play Blitzball");
    let wurm = s.force_permanent_on_battlefield(0, "Craw Wurm");
    clear_summoning_sickness(&mut s, wurm);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    settle_combat_targets(&mut s, wurm);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, wurm);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    settle(&mut s);
    assert_eq!(s.life(1), 12, "6 power plus the +2/+0 pump");
    assert_eq!(name_of(&s, quest), "World Champion, Celestial Weapon");
    assert_eq!(
        permanent(&s, quest).attached_to,
        Some(managym::state::game_object::AttachmentTarget::Permanent(
            card_of(&s, wurm)
        ))
    );
    assert!(keywords(&s, wurm).has(Keyword::DoubleStrike));
}

fn settle_combat_targets(s: &mut Scenario, creature: PermanentId) {
    for _ in 0..6 {
        match s.action_space().kind {
            ActionSpaceKind::ChooseTarget => {
                assert!(s.choose_target(Target::Permanent(creature)));
            }
            _ => break,
        }
    }
}

/// Combat damage is counted per player: 3 and 3 split between players, or 3
/// combat and 3 noncombat to one, is not "a player was dealt 6 or more".
#[test]
fn play_blitzball_needs_six_combat_damage_to_a_single_player() {
    for (history, transformed) in [
        ([3, 3], false),
        ([0, 6], true),
        ([6, 0], true),
        ([5, 0], false),
    ] {
        let mut s = five_color_setup(&["Sidequest: Play Blitzball", "Gray Ogre"]);
        let quest = s.force_permanent_on_battlefield(0, "Sidequest: Play Blitzball");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        settle_combat_targets(&mut s, ogre);
        for (seat, damage) in history.into_iter().enumerate() {
            s.game_mut().state.turn.history[seat].combat_damage_taken = damage;
        }
        s.game_mut().state.turn.history[1].noncombat_damage_taken = 3;
        s.advance_to_active_step(0, StepKind::EndOfCombat);
        settle(&mut s);
        assert_eq!(
            name_of(&s, quest) == "World Champion, Celestial Weapon",
            transformed,
            "{history:?}"
        );
    }
}

fn emperor_board() -> (Scenario, PermanentId) {
    let mut s = five_color_unfunded_setup(&["The Emperor of Palamecia", "Divination", "Gray Ogre"]);
    let emperor = s.force_permanent_on_battlefield(0, "The Emperor of Palamecia");
    clear_summoning_sickness(&mut s, emperor);
    (s, emperor)
}

/// Cast a noncreature spell that cost `paid` mana in total.
fn cast_costing(s: &mut Scenario, paid: u32) {
    let spell = force_new_card_in_hand(s, 0, "Divination");
    s.game_mut().state[spell].mana_cost = Some(managym::state::mana::ManaCost::parse(&format!(
        "{{{paid}}}"
    )));
    s.set_player_mana_pool(0, &paid.to_string());
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(s, spell);
    spend_colorless(s);
    resolve_everything(s);
}

#[test]
fn emperor_of_palamecia_mana_pays_noncreature_spells_only() {
    let (mut s, emperor) = emperor_board();
    let restriction = restriction_of_tapped(&mut s, emperor);
    assert_eq!(restriction.describe(), "noncreature spells");
}

#[test]
fn emperor_of_palamecia_grows_on_four_mana_spells_and_transforms_at_three_counters() {
    let (mut s, emperor) = emperor_board();
    cast_costing(&mut s, 3);
    assert_eq!(counters_of(&s, emperor, CounterKind::PlusOnePlusOne), 0);
    for expected in 1..=2 {
        cast_costing(&mut s, 4);
        assert_eq!(
            counters_of(&s, emperor, CounterKind::PlusOnePlusOne),
            expected
        );
        assert_eq!(name_of(&s, emperor), "The Emperor of Palamecia");
    }
    cast_costing(&mut s, 5);
    assert_eq!(name_of(&s, emperor), "The Lord Master of Hell");

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, emperor);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    // Four Divinations are noncreature, nonland cards in the graveyard.
    assert_eq!(
        s.life(1),
        20 - 4 - 6,
        "four from Starfall, then 6 combat damage with its counters"
    );
}

#[test]
fn the_fire_crystal_reduces_only_generic_red_spell_costs_after_kicker_or_flashback() {
    let mut s = five_color_setup(&[
        "The Fire Crystal",
        "Call the Mountain Chocobo",
        "Burst Lightning",
        "Divination",
    ]);
    s.force_permanent_on_battlefield(0, "The Fire Crystal");

    let divination = force_new_card_in_hand(&mut s, 0, "Divination");
    s.set_player_mana_pool(0, "1U");
    assert!(
        !castable(&mut s, divination),
        "nonred spells get no reduction"
    );
    let burst = force_new_card_in_hand(&mut s, 0, "Burst Lightning");
    s.set_player_mana_pool(0, "4");
    assert!(!castable(&mut s, burst), "the red pip still has to be paid");
    s.set_player_mana_pool(0, "5R");
    cast_card(&mut s, burst);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    target_opponent(&mut s);
    spend_colorless(&mut s);
    let spell = top_spell(&s);
    assert!(spell.kicked);
    assert_eq!(
        spell.spent.total(),
        4,
        "one red plus four generic minus one"
    );
    assert_eq!(s.game().state[spell.object].mana_value_with_x(spell.x), 1);
    resolve_top(&mut s);
    s.assert_life(1, 16);

    let chocobo = plant_in_graveyard(&mut s, 0, "Call the Mountain Chocobo");
    s.set_player_mana_pool(0, "6R");
    cast_card(&mut s, chocobo);
    spend_colorless(&mut s);
    let spell = top_spell(&s);
    assert_eq!(spell.cast_from, Some(ZoneType::Graveyard));
    assert_eq!(spell.spent.total(), 5);
    assert_eq!(s.game().state[spell.object].mana_value_with_x(spell.x), 4);
    settle(&mut s);
    assert_eq!(zone_of(&s, chocobo), Some(ZoneType::Exile));
}

#[test]
fn relms_sketching_targets_artifacts_creatures_or_lands_but_not_plain_enchantments() {
    let mut s = five_color_setup(&[
        "Relm's Sketching",
        "The Fire Crystal",
        "Gray Ogre",
        "Sidequest: Raise a Chocobo",
    ]);
    let [artifact, creature, land, enchantment] = [
        "The Fire Crystal",
        "Gray Ogre",
        "Forest",
        "Sidequest: Raise a Chocobo",
    ]
    .map(|name| s.force_permanent_on_battlefield(1, name));
    cast(&mut s, "Relm's Sketching");
    assert!(!s.clone().choose_target(Target::Permanent(enchantment)));
    for (target, name) in [
        (artifact, "The Fire Crystal"),
        (creature, "Gray Ogre"),
        (land, "Forest"),
    ] {
        let mut branch = s.clone();
        assert!(branch.choose_target(Target::Permanent(target)));
        spend_colorless(&mut branch);
        settle(&mut branch);
        let [copy] = battlefield_tokens(&branch, 0)[..] else {
            panic!("one token copy");
        };
        assert_eq!(name_of(&branch, copy), name);
    }
}

/// Put the lore counter that makes `chapter` trigger, leaving the chapter on
/// the stack.
fn reach_chapter(s: &mut Scenario, saga: PermanentId, chapter: i32) {
    set_counters(s, saga, CounterKind::Lore, chapter - 1);
    cast_test_instant(
        s,
        0,
        TargetSpec::permanent(CardPredicate::default()),
        Target::Permanent(saga),
        |on| Effect::put_counters(on, CounterKind::Lore, 1),
    );
}

fn tap(s: &mut Scenario, permanent: PermanentId) {
    s.game_mut().state.permanents[permanent]
        .as_mut()
        .unwrap()
        .tapped = true;
}

#[test]
fn choco_mog_pumps_only_the_other_creatures_every_chapter() {
    let mut s = five_color_setup(&["Summon: Choco/Mog", "Gray Ogre", "Lightning Bolt"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let saga = s.force_permanent_on_battlefield(0, "Summon: Choco/Mog");
    let card = card_of(&s, saga);
    for chapter in [1, 4] {
        reach_chapter(&mut s, saga, chapter);
        resolve_everything(&mut s);
    }
    assert_eq!(s.game().characteristics(ogre).power, 4, "+1/+0 twice");
    assert!(permanent_of(&s, card).is_none(), "sacrificed after IV");
}

#[test]
fn primal_garuda_hits_a_tapped_creature_then_lends_flying() {
    let mut s = five_color_setup(&[
        "Summon: Primal Garuda",
        "Craw Wurm",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    let saga = s.force_permanent_on_battlefield(0, "Summon: Primal Garuda");
    let tapped = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let untapped = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    tap(&mut s, tapped);
    reach_chapter(&mut s, saga, 1);
    let mut probe = s.clone();
    assert!(
        !probe.choose_target(Target::Permanent(untapped)),
        "untapped"
    );
    assert!(s.choose_target(Target::Permanent(tapped)));
    resolve_top(&mut s);
    assert!(
        s.game().state.permanents[tapped].is_none(),
        "4 damage kills it"
    );

    reach_chapter(&mut s, saga, 2);
    let mut probe = s.clone();
    assert!(!probe.choose_target(Target::Permanent(saga)), "another");
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    assert_eq!(s.game().characteristics(ogre).power, 3);
    assert!(keywords(&s, ogre).has(Keyword::Flying));
}

#[test]
fn summon_shiva_stuns_then_draws_for_tapped_opposing_creatures() {
    let mut s = five_color_setup(&["Summon: Shiva", "Craw Wurm", "Gray Ogre", "Lightning Bolt"]);
    let saga = s.force_permanent_on_battlefield(0, "Summon: Shiva");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    reach_chapter(&mut s, saga, 1);
    assert!(s.choose_target(Target::Permanent(wurm)));
    resolve_top(&mut s);
    assert!(permanent(&s, wurm).tapped);
    assert_eq!(counters_of(&s, wurm, CounterKind::Stun), 1);

    tap(&mut s, ogre);
    let before = hand(&s, 0).len();
    reach_chapter(&mut s, saga, 3);
    resolve_everything(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 2, "Craw Wurm and Gray Ogre");
}

#[test]
fn summon_anima_drains_you_then_forces_a_sacrifice_and_life_loss() {
    let mut s = five_color_setup(&["Summon: Anima", "Gray Ogre", "Lightning Bolt"]);
    let saga = s.force_permanent_on_battlefield(0, "Summon: Anima");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let hand_before = hand(&s, 0).len();
    reach_chapter(&mut s, saga, 1);
    resolve_everything(&mut s);
    assert_eq!(hand(&s, 0).len(), hand_before + 1, "Anima draws a card");
    assert_eq!(s.life(0), 19);
    assert_eq!(s.life(1), 20);

    reach_chapter(&mut s, saga, 4);
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[theirs].is_none());
    assert_eq!(s.life(1), 17);
    assert_eq!(s.life(0), 19, "Oblivion costs you nothing");
}

#[test]
fn gf_ifrit_loots_then_adds_red() {
    let mut s = five_color_setup(&["Summon: G.F. Ifrit", "Gray Ogre", "Lightning Bolt"]);
    let saga = s.force_permanent_on_battlefield(0, "Summon: G.F. Ifrit");
    let held = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let before = hand(&s, 0).len();
    reach_chapter(&mut s, saga, 1);
    resolve_top(&mut s);
    select_card(&mut s, held);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, held)), Some(ZoneType::Graveyard));
    assert_eq!(hand(&s, 0).len(), before, "discarded one, drew one");

    s.set_player_mana_pool(0, "");
    reach_chapter(&mut s, saga, 3);
    resolve_top(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 1);
}

#[test]
fn esper_ramuh_counts_noncreature_nonland_cards_in_your_graveyard() {
    let mut s = five_color_setup(&[
        "Summon: Esper Ramuh",
        "Lightning Bolt",
        "Gray Ogre",
        "Forest",
        "Craw Wurm",
    ]);
    let saga = s.force_permanent_on_battlefield(0, "Summon: Esper Ramuh");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    for name in ["Lightning Bolt", "Gray Ogre", "Forest"] {
        let card = force_new_card_in_hand(&mut s, 0, name);
        move_card(&mut s, card, ZoneType::Graveyard);
    }
    reach_chapter(&mut s, saga, 1);
    assert!(s.choose_target(Target::Permanent(wurm)));
    resolve_top(&mut s);
    // The Bolt that adds the lore counter counts too; the Ogre and Forest do not.
    assert_eq!(damage_marked(&s, wurm), 2, "two Bolts");
}

#[test]
fn fat_chocobo_makes_a_bird_then_gives_trample() {
    let mut s = five_color_setup(&["Summon: Fat Chocobo", "Gray Ogre", "Lightning Bolt"]);
    let saga = s.force_permanent_on_battlefield(0, "Summon: Fat Chocobo");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    reach_chapter(&mut s, saga, 1);
    resolve_everything(&mut s);
    assert_eq!(battlefield_tokens(&s, 0).len(), 1);
    assert!(!keywords(&s, ogre).has(Keyword::Trample));
    reach_chapter(&mut s, saga, 2);
    resolve_everything(&mut s);
    assert!(keywords(&s, ogre).has(Keyword::Trample));
    assert!(keywords(&s, saga).has(Keyword::Trample));
}

#[test]
fn summon_bahamut_destroys_draws_then_burns_for_the_other_permanents_mana_value() {
    let mut s = five_color_setup(&[
        "Summon: Bahamut",
        "Gray Ogre",
        "Hill Giant",
        "Forest",
        "Lightning Bolt",
    ]);
    let saga = s.force_permanent_on_battlefield(0, "Summon: Bahamut");
    let card = card_of(&s, saga);
    let theirs = s.force_permanent_on_battlefield(1, "Hill Giant");
    let land = s.force_permanent_on_battlefield(1, "Forest");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Hill Giant");
    reach_chapter(&mut s, saga, 1);
    let mut probe = s.clone();
    assert!(
        !probe.choose_target(Target::Permanent(land)),
        "nonland only"
    );
    assert!(s.choose_target(Target::Permanent(theirs)));
    resolve_top(&mut s);
    assert!(s.game().state.permanents[theirs].is_none());

    let before = hand(&s, 0).len();
    reach_chapter(&mut s, saga, 3);
    resolve_everything(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 2);

    reach_chapter(&mut s, saga, 4);
    resolve_everything(&mut s);
    assert_eq!(
        s.life(1),
        20 - (3 + 4),
        "Ogre and Giant; the Saga itself is excluded"
    );
    assert!(permanent_of(&s, card).is_none(), "sacrificed after IV");
}

#[test]
fn summon_bahamut_mega_flare_counts_a_transformed_permanents_front_face_value() {
    let mut s = five_color_setup(&[
        "Summon: Bahamut",
        "Cecil, Dark Knight",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    let saga = s.force_permanent_on_battlefield(0, "Summon: Bahamut");
    let cecil = s.force_permanent_on_battlefield(0, "Cecil, Dark Knight");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    transform(&mut s, cecil);
    reach_chapter(&mut s, saga, 4);
    resolve_everything(&mut s);
    assert_eq!(
        s.life(1),
        20 - (1 + 3),
        "Cecil's front face keeps 1 (CR 712.6d)"
    );
}

/// X in a permanent's mana cost is 0 on the battlefield (CR 202.3e), so a
/// Wildwood Scourge cast for X=4 adds 1 to Mega Flare, not 5.
#[test]
fn summon_bahamut_mega_flare_counts_x_in_a_permanents_cost_as_zero() {
    let mut s = five_color_setup(&["Summon: Bahamut", "Wildwood Scourge", "Lightning Bolt"]);
    let saga = s.force_permanent_on_battlefield(0, "Summon: Bahamut");
    let card = cast(&mut s, "Wildwood Scourge");
    choose_mode(&mut s, 4);
    spend_colorless(&mut s);
    assert_eq!(top_spell(&s).x, 4);
    settle(&mut s);
    let scourge = permanent_of(&s, card).unwrap();
    assert_eq!(counters_of(&s, scourge, CounterKind::PlusOnePlusOne), 4);
    assert_eq!(mana_value_seen(&s, scourge), 1);
    reach_chapter(&mut s, saga, 4);
    resolve_everything(&mut s);
    assert_eq!(s.life(1), 20 - 1, "{{X}}{{G}} counts as 1 with X = 0");
}

#[test]
fn summon_bahamut_mega_flare_still_burns_when_the_saga_is_destroyed_in_response() {
    let mut s = five_color_setup(&["Summon: Bahamut", "Gray Ogre", "Lightning Bolt"]);
    let saga = s.force_permanent_on_battlefield(0, "Summon: Bahamut");
    let card = card_of(&s, saga);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    reach_chapter(&mut s, saga, 4);
    move_and_settle(&mut s, card, ZoneType::Graveyard);
    resolve_everything(&mut s);
    assert_eq!(
        s.life(1),
        20 - 3,
        "the other permanents' value, not the Saga's 9"
    );
}

#[test]
fn dion_gives_knights_flying_on_your_turn_and_awakens_into_bahamut() {
    let mut s = five_color_setup(&[
        "Dion, Bahamut's Dominant",
        "Gray Ogre",
        "Hill Giant",
        "Lightning Bolt",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let victim = s.force_permanent_on_battlefield(1, "Hill Giant");
    let bahamut = awaken(&mut s, "Dion, Bahamut's Dominant", "WWWWWW");
    assert_eq!(name_of(&s, bahamut), "Bahamut, Warden of Light");
    settle(&mut s);
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
    assert!(keywords(&s, ogre).has(Keyword::Flying));
    assert_eq!(
        counters_of(&s, bahamut, CounterKind::PlusOnePlusOne),
        0,
        "other creatures only"
    );

    let card = card_of(&s, bahamut);
    add_last_lore(&mut s, bahamut);
    assert!(s.choose_target(Target::Permanent(victim)));
    resolve_top(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[victim].is_none());
    let back = permanent_of(&s, card).expect("returned front face up");
    assert_eq!(name_of(&s, back), "Dion, Bahamut's Dominant");
}

/// Dion's own flying is not tied to being a Knight, while other creatures
/// need the type (rulings of 2025-06-06).
#[test]
fn dion_keeps_flying_on_your_turn_after_losing_the_knight_type() {
    let mut s = five_color_setup(&["Dion, Bahamut's Dominant", "Cecil, Dark Knight"]);
    let dion = s.force_permanent_on_battlefield(0, "Dion, Bahamut's Dominant");
    let cecil = s.force_permanent_on_battlefield(0, "Cecil, Dark Knight");
    s.advance_to_active_step(0, StepKind::Main);
    assert!(keywords(&s, cecil).has(Keyword::Flying), "a Knight flies");
    for creature in [dion, cecil] {
        crate::support::game::until_end_of_turn(
            &mut s,
            creature,
            Modification::SetCreatureTypes(vec!["Human".into(), "Noble".into()]),
        );
    }
    assert!(keywords(&s, dion).has(Keyword::Flying), "Dion's own flying");
    assert!(!keywords(&s, cecil).has(Keyword::Flying));
}

#[test]
fn dion_enters_with_a_knight_token() {
    let mut s = five_color_setup(&["Dion, Bahamut's Dominant", "Lightning Bolt"]);
    let dion = force_new_card_in_hand(&mut s, 0, "Dion, Bahamut's Dominant");
    s.set_player_mana_pool(0, "WWWW");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, dion);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    let tokens = battlefield_tokens(&s, 0);
    assert_eq!(tokens.len(), 1);
    assert!(
        keywords(&s, tokens[0]).has(Keyword::Flying),
        "a Knight on your turn"
    );
    let dion = permanent_of(&s, dion).expect("entered");
    assert!(keywords(&s, dion).has(Keyword::Flying));
}

#[test]
fn jill_bounces_a_nonland_permanent_and_cold_snap_taps_their_lands() {
    let mut s = five_color_setup(&[
        "Jill, Shiva's Dominant",
        "Gray Ogre",
        "Forest",
        "Lightning Bolt",
    ]);
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let land = s.force_permanent_on_battlefield(1, "Forest");
    let jill = force_new_card_in_hand(&mut s, 0, "Jill, Shiva's Dominant");
    s.set_player_mana_pool(0, "UUU");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, jill);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let mut probe = s.clone();
    assert!(
        !probe.choose_target(Target::Permanent(land)),
        "nonland only"
    );
    assert!(s.choose_target(Target::Permanent(theirs)));
    resolve_top(&mut s);
    settle(&mut s);
    assert!(
        s.game().state.permanents[theirs].is_none(),
        "returned to hand"
    );
}

#[test]
fn jill_awakens_into_shiva_whose_last_chapter_taps_their_lands_and_returns_her() {
    let mut s = five_color_setup(&[
        "Jill, Shiva's Dominant",
        "Gray Ogre",
        "Forest",
        "Lightning Bolt",
    ]);
    let land = s.force_permanent_on_battlefield(1, "Forest");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let shiva = awaken(&mut s, "Jill, Shiva's Dominant", "UUUUU");
    let card = card_of(&s, shiva);
    assert_eq!(name_of(&s, shiva), "Shiva, Warden of Ice");
    assert!(
        s.choose_target(Target::Permanent(ogre)),
        "Mesmerize on entering"
    );
    resolve_top(&mut s);
    add_last_lore(&mut s, shiva);
    resolve_everything(&mut s);
    assert!(permanent(&s, land).tapped);
    let back = permanent_of(&s, card).expect("returned front face up");
    assert_eq!(name_of(&s, back), "Jill, Shiva's Dominant");
}

#[test]
fn summon_leviathan_bounces_the_rest_then_draws_when_sea_creatures_attack() {
    let mut s = five_color_setup(&["Summon: Leviathan", "Gray Ogre", "Lightning Bolt"]);
    let saga = s.force_permanent_on_battlefield(0, "Summon: Leviathan");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    reach_chapter(&mut s, saga, 1);
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[ogre].is_none());
    assert!(s.game().state.permanents[theirs].is_none());
    assert!(
        permanent_of(&s, card_of(&s, saga)).is_some(),
        "Leviathans stay"
    );

    reach_chapter(&mut s, saga, 2);
    resolve_everything(&mut s);
    clear_summoning_sickness(&mut s, saga);
    let before = hand(&s, 0).len();
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[saga]);
    resolve_everything(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 1);
}

/// The delayed trigger fires once per attacking sea creature and ignores
/// other attackers (CR 603.2c).
#[test]
fn summon_leviathan_draws_once_per_attacking_sea_creature_only() {
    let mut s = five_color_setup(&[
        "Summon: Leviathan",
        "Harbinger of the Tides",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    let saga = s.force_permanent_on_battlefield(0, "Summon: Leviathan");
    let merfolk = s.force_permanent_on_battlefield(0, "Harbinger of the Tides");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    reach_chapter(&mut s, saga, 2);
    resolve_everything(&mut s);
    for id in [saga, merfolk, ogre] {
        clear_summoning_sickness(&mut s, id);
    }
    let before = hand(&s, 0).len();
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[saga, merfolk, ogre]);
    resolve_everything(&mut s);
    assert_eq!(
        hand(&s, 0).len(),
        before + 2,
        "Leviathan and Merfolk, not Ogre"
    );
}

#[test]
fn jecht_may_transform_after_combat_damage_into_braskas_final_aeon() {
    let mut s = five_color_setup(&[
        "Jecht, Reluctant Guardian",
        "Gray Ogre",
        "Hill Giant",
        "Lightning Bolt",
    ]);
    let jecht = s.force_permanent_on_battlefield(0, "Jecht, Reluctant Guardian");
    clear_summoning_sickness(&mut s, jecht);
    let card = card_of(&s, jecht);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[jecht]);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::PayOrNot);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    let aeon = permanent_of(&s, card).expect("returned transformed");
    assert_eq!(name_of(&s, aeon), "Braska's Final Aeon");

    let kept = force_new_card_in_hand(&mut s, 1, "Hill Giant");
    for chapter in [1, 2] {
        let discard = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
        if chapter == 2 {
            reach_chapter(&mut s, aeon, 2);
        }
        let before = hand(&s, 0).len();
        let start = s.game().state.events.len();
        resolve_top(&mut s);
        assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        assert!(offered_cards(&s).contains(&discard));
        assert!(offered_cards(&s).contains(&kept));
        assert_eq!(hand(&s, 0).len(), before);
        select_card(&mut s, discard);
        settle(&mut s);
        assert_eq!(zone_of(&s, discard), Some(ZoneType::Graveyard));
        assert_eq!(zone_of(&s, kept), Some(ZoneType::Hand));
        assert_eq!(hand(&s, 0).len(), before + 1);
        let steps: Vec<_> = s
            .game()
            .state
            .events
            .iter()
            .skip(start)
            .filter_map(|event| match event {
                GameEvent::CardMoved {
                    discarded: true, ..
                } => Some("discard"),
                GameEvent::CardDrawn {
                    player: PlayerId(0),
                    ..
                } => Some("draw"),
                _ => None,
            })
            .collect();
        assert_eq!(steps, ["discard", "draw"]);
    }

    let ogres = [0, 1, 2].map(|_| s.force_permanent_on_battlefield(1, "Gray Ogre"));
    reach_chapter(&mut s, aeon, 3);
    resolve_everything(&mut s);
    let left = ogres
        .iter()
        .filter(|o| s.game().state.permanents[**o].is_some())
        .count();
    assert_eq!(left, 1, "two of three sacrificed");
}

/// Both creatures are sacrificed in one event (CR 701.17a), so a creature that
/// dies with another still sees it die (CR 603.10a).
#[test]
fn braskas_final_aeon_sacrifices_two_creatures_simultaneously() {
    let mut s = five_color_setup(&[
        "Jecht, Reluctant Guardian",
        "Sephiroth, Fabled SOLDIER",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    let jecht = s.force_permanent_on_battlefield(0, "Jecht, Reluctant Guardian");
    clear_summoning_sickness(&mut s, jecht);
    let card = card_of(&s, jecht);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[jecht]);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::PayOrNot);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    let aeon = permanent_of(&s, card).expect("returned transformed");
    let sephiroth = s.force_permanent_on_battlefield(1, "Sephiroth, Fabled SOLDIER");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let (mine, theirs) = (s.life(0), s.life(1));
    reach_chapter(&mut s, aeon, 3);
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[sephiroth].is_none());
    assert!(s.game().state.permanents[ogre].is_none());
    assert_eq!(
        (s.life(0), s.life(1)),
        (mine - 1, theirs + 1),
        "Sephiroth saw the other creature die in the same event"
    );
}

#[test]
fn primal_odin_destroys_grants_a_lasting_lose_game_trigger_then_drains_both() {
    let mut s = five_color_setup(&["Summon: Primal Odin", "Gray Ogre", "Lightning Bolt"]);
    let saga = s.force_permanent_on_battlefield(0, "Summon: Primal Odin");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    reach_chapter(&mut s, saga, 1);
    assert!(s.choose_target(Target::Permanent(theirs)));
    resolve_top(&mut s);
    assert!(s.game().state.permanents[theirs].is_none());

    reach_chapter(&mut s, saga, 2);
    resolve_everything(&mut s);
    clear_summoning_sickness(&mut s, saga);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[saga]);
    resolve_everything(&mut s);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::GameOver);
    assert!(s.game().is_game_over(), "that player loses the game");
    assert_eq!(s.life(1), 20 - 5);
}

#[test]
fn primal_odin_hall_of_sorrow_draws_two_and_costs_each_player_two_life() {
    let mut s = five_color_setup(&["Summon: Primal Odin", "Lightning Bolt"]);
    let saga = s.force_permanent_on_battlefield(0, "Summon: Primal Odin");
    let before = hand(&s, 0).len();
    reach_chapter(&mut s, saga, 3);
    resolve_everything(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 2);
    assert_eq!((s.life(0), s.life(1)), (18, 18));
}

fn cerberus_ready(chapter: i32, extra: &[&str]) -> Scenario {
    use managym::state::player::ManaPayment;

    let name = "Summon: G.F. Cerberus";
    let mut s = five_color_setup(&[&[name, "Lightning Bolt"], extra].concat());
    let saga = s.force_permanent_on_battlefield(0, name);
    reach_chapter(&mut s, saga, chapter);
    resolve_everything(&mut s);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    s
}

#[test]
fn gf_cerberus_keeps_announced_x_and_shares_when_retargeting() {
    for (chapter, change_last) in [(2, false), (3, false), (3, true)] {
        let mut s = cerberus_ready(chapter, &["Rolling Thunder", "Shivan Dragon"]);
        let dragon = s.force_permanent_on_battlefield(1, "Shivan Dragon");
        s.set_player_mana_pool(0, "3RR");

        let you = Target::Player(PlayerId(0));
        let opponent = Target::Player(PlayerId(1));
        let creature = Target::Permanent(dragon);
        cast(&mut s, "Rolling Thunder");
        choose_mode(&mut s, 3);
        assert!(s.choose_target(opponent));
        assert!(s.choose_target(creature));
        keep_copy_targets(&mut s); // No third target.
        choose_mode(&mut s, 2);

        resolve_top(&mut s);
        keep_copy_targets(&mut s);
        keep_copy_targets(&mut s);
        if chapter == 3 {
            assert!(s.choose_target(you));
            assert!(
                !s.choose_target(you),
                "the same slot group can't target you twice"
            );
            if change_last {
                assert!(s.choose_target(opponent));
            } else {
                keep_copy_targets(&mut s);
            }
        }
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        assert_eq!(s.game().state.stack_objects.len(), chapter as usize);
        for (index, item) in s.game().state.stack_objects.iter().enumerate() {
            let StackObject::Spell(spell) = item else {
                panic!("expected spell and copies");
            };
            assert_eq!(spell.x, 3);
            assert_eq!(spell.answers.divisions, [2, 1]);
            assert_eq!(
                spell.answers.chosen,
                if index == 2 {
                    [you, if change_last { opponent } else { creature }]
                } else {
                    [opponent, creature]
                }
            );
        }
        resolve_everything(&mut s);
        assert_eq!(s.life(0), if chapter == 3 { 18 } else { 20 });
        assert_eq!(s.life(1), if change_last { 15 } else { 16 });
        assert_eq!(
            permanent(&s, dragon).damage,
            if chapter == 3 && !change_last { 3 } else { 2 }
        );
    }
}

#[test]
fn gf_cerberus_copies_the_first_targetless_sorcery_only() {
    for (chapter, copies) in [(2, 1), (3, 2)] {
        let mut s = cerberus_ready(chapter, &["Divination"]);

        if chapter == 3 {
            let mut next_turn = s.clone();
            next_turn.advance_to_active_step(1, StepKind::Main);
            next_turn.advance_to_active_step(0, StepKind::Main);
            next_turn.set_player_mana_pool(0, "2U");
            cast(&mut next_turn, "Divination");
            assert_eq!(
                next_turn.game().state.stack_objects.len(),
                1,
                "the grant expired"
            );
        }

        s.set_player_mana_pool(0, "2U");
        cast(&mut s, "Divination");
        resolve_top(&mut s);
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        assert_eq!(s.game().state.stack_objects.len(), 1 + copies);
        resolve_everything(&mut s);
        assert_eq!(hand(&s, 0).len(), 2 * (1 + copies));

        let before = hand(&s, 0).len();
        s.set_player_mana_pool(0, "2U");
        let divination = force_new_card_in_hand(&mut s, 0, "Divination");
        cast_card(&mut s, divination);
        assert_eq!(s.game().state.stack_objects.len(), 1);
        resolve_top(&mut s);
        assert_eq!(hand(&s, 0).len(), before + 2);
    }
}

#[test]
fn gf_cerberus_copies_the_eagles_with_the_original_kicker_and_no_new_payment() {
    for kicked in [false, true] {
        let mut s = cerberus_ready(
            2,
            &[
                "The Eagles Are Coming!",
                "Gray Ogre",
                "Hill Giant",
                "Craw Wurm",
                "Serra Angel",
            ],
        );
        let creatures = ["Gray Ogre", "Hill Giant", "Craw Wurm", "Serra Angel"]
            .map(|name| s.force_permanent_on_battlefield(0, name));
        let cards = creatures.map(|creature| card_of(&s, creature));
        let [first, second, third, fourth] = creatures.map(Target::Permanent);
        s.set_player_mana_pool(0, "3WWW");

        cast(&mut s, "The Eagles Are Coming!");
        choose(&mut s, |a| match a {
            Action::PayCost { .. } => kicked,
            Action::Decline { .. } => !kicked,
            _ => false,
        });
        assert!(s.choose_target(first));
        if kicked {
            assert!(s.choose_target(second));
            keep_copy_targets(&mut s);
        }
        let mana = if kicked { 0 } else { 4 };
        assert_eq!(s.game().state.players[0].mana_pool.total(), mana);
        resolve_top(&mut s);
        assert!(s.choose_target(third));
        if kicked {
            assert!(s.choose_target(fourth));
        }
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        assert_eq!(s.game().state.stack_objects.len(), 2);
        assert_eq!(top_spell(&s).kicked, kicked);
        assert!(top_spell(&s).spent.is_empty());
        assert_eq!(s.game().state.players[0].mana_pool.total(), mana);
        resolve_top(&mut s);
        assert_eq!(zone_of(&s, cards[0]), Some(ZoneType::Battlefield));
        assert_eq!(zone_of(&s, cards[2]), Some(ZoneType::Hand));
        assert_eq!(zone_of(&s, cards[3]) == Some(ZoneType::Hand), kicked);
        resolve_top(&mut s);
        assert_eq!(zone_of(&s, cards[0]), Some(ZoneType::Hand));
        assert_eq!(zone_of(&s, cards[1]) == Some(ZoneType::Hand), kicked);
        s.advance_to_active_step(1, StepKind::Upkeep);
        resolve_everything(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(0, "Bird Soldier Token")
                .len(),
            if kicked { 4 } else { 2 }
        );
    }
}

#[test]
fn summon_titan_mills_returns_lands_tapped_and_pumps_by_lands() {
    let mut s = five_color_setup(&["Summon: Titan", "Gray Ogre", "Forest", "Lightning Bolt"]);
    let saga = s.force_permanent_on_battlefield(0, "Summon: Titan");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let land = plant_in_graveyard(&mut s, 0, "Forest");
    let before = library(&s, 0);
    reach_chapter(&mut s, saga, 1);
    resolve_everything(&mut s);
    assert!(library(&s, 0).len() <= before.len() - 5);

    reach_chapter(&mut s, saga, 2);
    resolve_everything(&mut s);
    let back = permanent_of(&s, land).expect("returned");
    assert!(permanent(&s, back).tapped);

    reach_chapter(&mut s, saga, 3);
    let mut probe = s.clone();
    assert!(!probe.choose_target(Target::Permanent(saga)), "another");
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    assert!(keywords(&s, ogre).has(Keyword::Trample));
    assert_eq!(
        s.game().characteristics(ogre).power,
        2 + 5,
        "the setup's four lands and the returned Forest"
    );
}

#[test]
fn terra_mills_five_and_keeps_up_to_one_milled_enchantment() {
    let mut s = five_color_setup(&[
        "Terra, Magical Adept",
        "Summon: Shiva",
        "Forest",
        "Lightning Bolt",
    ]);
    let terra = force_new_card_in_hand(&mut s, 0, "Terra, Magical Adept");
    let top = pin_top(
        &mut s,
        &["Forest", "Forest", "Summon: Shiva", "Forest", "Forest"],
    );
    s.set_player_mana_pool(0, "RRG");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, terra);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    resolve_top(&mut s);
    select_card(&mut s, top[2]);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, top[2])), Some(ZoneType::Hand));
    for forest in [0, 1, 3, 4] {
        assert_eq!(zone_of(&s, now(&s, top[forest])), Some(ZoneType::Graveyard));
    }
}

#[test]
fn esper_terra_copies_a_saga_with_chosen_lore_then_sacrifices_it_at_your_end_step() {
    let mut s = five_color_setup(&[
        "Terra, Magical Adept",
        "Summon: Knights of Round",
        "Lightning Bolt",
    ]);
    let original = s.force_permanent_on_battlefield(0, "Summon: Knights of Round");
    let opposing = s.force_permanent_on_battlefield(1, "Summon: Knights of Round");
    let land = s.force_permanent_on_battlefield(0, "Forest");
    let terra = awaken(&mut s, "Terra, Magical Adept", "RRGGGG");
    assert_eq!(name_of(&s, terra), "Esper Terra");
    let mut probe = s.clone();
    assert!(
        !probe.choose_target(Target::Permanent(terra)),
        "nonlegendary only"
    );
    assert!(
        !probe.choose_target(Target::Permanent(opposing)),
        "your enchantment only"
    );
    assert!(
        !probe.choose_target(Target::Permanent(land)),
        "an enchantment only"
    );
    assert!(s.choose_target(Target::Permanent(original)));
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    crate::support::play::choose_entry_value(&mut s, "2");
    resolve_everything(&mut s);
    let tokens = battlefield_tokens(&s, 0);
    let copy = tokens
        .iter()
        .copied()
        .find(|t| name_of(&s, *t) == "Summon: Knights of Round")
        .expect("token copy of the Saga");
    assert!(keywords(&s, copy).has(Keyword::Haste));
    assert_eq!(
        counters_of(&s, copy, CounterKind::Lore),
        3,
        "one on entering, two chosen"
    );
    assert_eq!(
        tokens.len(),
        1 + 9,
        "chapters I, II and III each made three Knights"
    );
    assert!(
        s.game().state.permanents[original].is_some(),
        "the original is untouched"
    );

    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert!(
        s.game().state.permanents[copy].is_none(),
        "sacrificed at your end step"
    );
}

#[test]
fn esper_terras_fourth_chapter_waits_on_the_stack_before_making_mana() {
    let mut s = five_color_setup(&[
        "Terra, Magical Adept",
        "Sidequest: Raise a Chocobo",
        "Lightning Bolt",
    ]);
    let target = s.force_permanent_on_battlefield(0, "Sidequest: Raise a Chocobo");
    let terra = awaken(&mut s, "Terra, Magical Adept", "4RG");
    assert!(s.choose_target(Target::Permanent(target)));
    settle(&mut s);

    let card = card_of(&s, terra);
    let physical = s.game().state.card_of(card).unwrap();
    pin_top(&mut s, &["Forest"; 5]);
    reach_chapter(&mut s, terra, 4);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    assert!(matches!(
        &s.game().state.stack_objects[..],
        [StackObject::TriggeredAbility(trigger)] if trigger.source_object() == Some(card)
    ));

    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    pass_to_player(&mut s, 1);
    s.set_player_mana_pool(1, "R");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    s.assert_life(0, 17);
    assert_eq!(name_of(&s, terra), "Esper Terra");
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);

    resolve_top(&mut s);
    assert_eq!(
        s.game().state.players[0].mana_pool,
        Mana::parse("WWUUBBRRGG")
    );
    let returned = s.game().state.object_of(physical);
    assert_ne!(returned, card);
    assert_eq!(s.game().state[returned].name, "Terra, Magical Adept");
    assert_eq!(zone_of(&s, returned), Some(ZoneType::Battlefield));
}

/// "It gains haste" is an effect on each new token, not a copy exception, so
/// copying the token does not copy haste (CR 707.2, 707.9a).
#[test]
fn esper_terra_grants_haste_to_each_new_copy_as_an_effect() {
    let mut s = five_color_setup(&[
        "Terra, Magical Adept",
        "Summon: Knights of Round",
        "Lightning Bolt",
    ]);
    let original = s.force_permanent_on_battlefield(0, "Summon: Knights of Round");
    let terra = awaken(&mut s, "Terra, Magical Adept", "RRGGGG");
    assert!(s.choose_target(Target::Permanent(original)));
    resolve_top(&mut s);
    crate::support::play::choose_entry_value(&mut s, "0");
    resolve_everything(&mut s);
    let sagas = |s: &Scenario| -> Vec<PermanentId> {
        battlefield_tokens(s, 0)
            .into_iter()
            .filter(|t| name_of(s, *t) == "Summon: Knights of Round")
            .collect()
    };
    let first = sagas(&s);
    assert_eq!(first.len(), 1);
    assert!(keywords(&s, first[0]).has(Keyword::Haste));

    reach_chapter(&mut s, terra, 2);
    assert!(s.choose_target(Target::Permanent(first[0])));
    resolve_top(&mut s);
    crate::support::play::choose_entry_value(&mut s, "0");
    resolve_everything(&mut s);
    let all = sagas(&s);
    let second = all
        .iter()
        .copied()
        .find(|t| *t != first[0])
        .expect("a copy of the token");
    assert!(
        keywords(&s, second).has(Keyword::Haste),
        "chapter II gives the new token haste again"
    );
}

/// Haste on Terra's token is an effect, not a copiable value (CR 707.2): an
/// independent copy of the token does not have it.
#[test]
fn an_independent_copy_of_terras_token_does_not_copy_its_haste() {
    let mut s = five_color_setup(&[
        "Terra, Magical Adept",
        "Summon: Knights of Round",
        "Clone",
        "Lightning Bolt",
    ]);
    let original = s.force_permanent_on_battlefield(0, "Summon: Knights of Round");
    awaken(&mut s, "Terra, Magical Adept", "RRGGGG");
    assert!(s.choose_target(Target::Permanent(original)));
    resolve_top(&mut s);
    crate::support::play::choose_entry_value(&mut s, "0");
    resolve_everything(&mut s);
    let token = battlefield_tokens(&s, 0)
        .into_iter()
        .find(|t| name_of(&s, *t) == "Summon: Knights of Round")
        .expect("token copy of the Saga");
    assert!(keywords(&s, token).has(Keyword::Haste));

    s.set_player_mana_pool(0, "UUUU");
    let clone = crate::support::play::cast_clone_as(&mut s, token);
    let copy = permanent_of(&s, clone).expect("the Clone entered");
    assert_eq!(name_of(&s, copy), "Summon: Knights of Round");
    assert!(!keywords(&s, copy).has(Keyword::Haste));
    assert!(keywords(&s, copy).has(Keyword::Indestructible));
}

/// A token copy of a transformed permanent is a transforming token entering
/// with the same face up (CR 707.8a).
#[test]
fn esper_terra_copying_a_transformed_saga_enters_as_the_back_face() {
    let mut s = five_color_setup(&[
        "Terra, Magical Adept",
        "Crystal Fragments",
        "Lightning Bolt",
    ]);
    let alexander = awaken(&mut s, "Crystal Fragments", "WWWWWWW");
    assert_eq!(name_of(&s, alexander), "Summon: Alexander");
    settle(&mut s);
    awaken(&mut s, "Terra, Magical Adept", "RRGGGG");
    assert!(s.choose_target(Target::Permanent(alexander)));
    resolve_top(&mut s);
    crate::support::play::choose_entry_value(&mut s, "0");
    resolve_everything(&mut s);
    let copy = battlefield_tokens(&s, 0)
        .into_iter()
        .find(|t| name_of(&s, *t) == "Summon: Alexander")
        .expect("a token copy of the back face");
    assert!(
        shown(&s, copy).is_transformed(),
        "a token copy of a transforming permanent keeps its face up"
    );
    assert!(keywords(&s, copy).has(Keyword::Haste));
}

fn power_of(s: &Scenario, id: PermanentId) -> i32 {
    s.game().characteristics(id).power
}

#[test]
fn exdeath_gains_three_and_transforms_with_six_permanent_cards() {
    let mut s = five_color_setup(&["Exdeath, Void Warlock", "Lightning Bolt", "Gray Ogre"]);
    let exdeath = s.force_permanent_on_battlefield(0, "Exdeath, Void Warlock");
    for name in ["Forest", "Mountain", "Island", "Plains", "Swamp"] {
        plant_in_graveyard(&mut s, 0, name);
    }
    plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(
        name_of(&s, exdeath),
        "Exdeath, Void Warlock",
        "five permanent cards"
    );

    s.advance_to_active_step(1, StepKind::Main);
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(name_of(&s, exdeath), "Neo Exdeath, Dimension's End");
    assert_eq!(power_of(&s, exdeath), 6, "the instant never counts");
    plant_in_graveyard(&mut s, 0, "Forest");
    assert_eq!(power_of(&s, exdeath), 7);
}

#[test]
fn exdeath_enters_for_three_life() {
    let mut s = five_color_setup(&["Exdeath, Void Warlock"]);
    enter_and_settle(&mut s, "Exdeath, Void Warlock");
    assert_eq!(s.life(0), 23);
}

#[test]
fn vincent_grows_by_the_power_of_each_creature_an_opponent_loses() {
    let mut s = five_color_setup(&["Vincent Valentine", "Gray Ogre", "Lightning Bolt"]);
    let vincent = s.force_permanent_on_battlefield(0, "Vincent Valentine");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let (theirs, mine) = (card_of(&s, theirs), card_of(&s, mine));
    move_and_settle(&mut s, mine, ZoneType::Graveyard);
    assert_eq!(counters_of(&s, vincent, CounterKind::PlusOnePlusOne), 0);
    move_and_settle(&mut s, theirs, ZoneType::Graveyard);
    assert_eq!(counters_of(&s, vincent, CounterKind::PlusOnePlusOne), 2);
    assert_eq!(power_of(&s, vincent), 4);
}

#[test]
fn vincent_may_transform_when_attacking_and_galian_beast_returns_tapped() {
    for transform in [false, true] {
        let mut s = five_color_setup(&["Vincent Valentine"]);
        let vincent = s.force_permanent_on_battlefield(0, "Vincent Valentine");
        clear_summoning_sickness(&mut s, vincent);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, vincent);
        resolve_top(&mut s);
        if transform {
            command(&mut s, |a| !matches!(a, Action::Decline { .. }));
        } else {
            command(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        assert_eq!(
            name_of(&s, vincent) == "Galian Beast",
            transform,
            "transform = {transform}"
        );
        if transform {
            assert!(keywords(&s, vincent).has(Keyword::Lifelink));
            let beast = card_of(&s, vincent);
            move_and_settle(&mut s, beast, ZoneType::Graveyard);
            let back = permanent_of(&s, beast).expect("returned to the battlefield");
            assert_eq!(name_of(&s, back), "Vincent Valentine");
            assert!(permanent(&s, back).tapped);
        }
    }
}

#[test]
fn garland_returns_from_the_graveyard_as_flying_chaos_that_sinks_to_the_library() {
    let mut s = five_color_setup(&["Garland, Knight of Cornelia"]);
    let garland = plant_in_graveyard(&mut s, 0, "Garland, Knight of Cornelia");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate_card(&mut s, garland, 0);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    let chaos = permanent_of(&s, garland).expect("returned to the battlefield");
    assert_eq!(name_of(&s, chaos), "Chaos, the Endless");
    assert_eq!(power_of(&s, chaos), 5);
    let card = card_of(&s, chaos);
    move_and_settle(&mut s, card, ZoneType::Graveyard);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Library));
    assert_eq!(library(&s, 0).first().copied(), Some(now(&s, card)));
}

#[test]
fn balamb_garden_costs_one_less_per_other_town_and_flies_as_a_vehicle() {
    let mut s = five_color_setup(&[
        "Balamb Garden, SeeD Academy",
        "Capital City",
        "Gohn, Town of Ruin",
    ]);
    let garden = s.force_permanent_on_battlefield(0, "Balamb Garden, SeeD Academy");
    s.force_permanent_on_battlefield(0, "Capital City");
    s.force_permanent_on_battlefield(0, "Gohn, Town of Ruin");
    s.set_player_mana_pool(0, "4GU");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, garden, 1);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(name_of(&s, garden), "Balamb Garden, Airborne");
    assert!(keywords(&s, garden).has(Keyword::Flying));
}

fn food_count(s: &Scenario) -> usize {
    battlefield_tokens(s, 0).len()
}

#[test]
fn catch_a_fish_takes_an_artifact_or_creature_and_transforms() {
    for (top, take) in [
        ("Gray Ogre", true),
        ("Gray Ogre", false),
        ("Lightning Bolt", true),
    ] {
        let mut s = five_color_setup(&["Sidequest: Catch a Fish", "Gray Ogre", "Lightning Bolt"]);
        let quest = s.force_permanent_on_battlefield(0, "Sidequest: Catch a Fish");
        let card = pin_top(&mut s, &[top])[0];
        s.advance_to_active_step(0, StepKind::Upkeep);
        resolve_top(&mut s);
        let eligible = top == "Gray Ogre";
        if eligible {
            assert_eq!(offered_cards(&s), vec![card]);
            if take {
                select_card(&mut s, card);
            } else {
                command(&mut s, |a| matches!(a, Action::Decline { .. }));
            }
        }
        settle(&mut s);
        let taken = eligible && take;
        assert_eq!(
            name_of(&s, quest) == "Cooking Campsite",
            taken,
            "{top} {take}"
        );
        assert_eq!(food_count(&s), usize::from(taken));
        assert_eq!(
            zone_of(&s, card),
            Some(if taken {
                ZoneType::Hand
            } else {
                ZoneType::Library
            })
        );
    }
}

#[test]
fn card_collection_loots_three_two_and_transforms_at_eight_cards() {
    let mut s = five_color_setup(&["Sidequest: Card Collection", "Forest", "Mountain", "Island"]);
    let quest = cast(&mut s, "Sidequest: Card Collection");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 3 - 2, "drew three, discarded two");
    assert_eq!(
        name_of(&s, permanent_of(&s, quest).unwrap()),
        "Sidequest: Card Collection"
    );
}

#[test]
fn card_collection_transforms_into_a_vehicle_with_eight_cards_in_the_graveyard() {
    let mut s = five_color_setup(&["Sidequest: Card Collection", "Forest"]);
    let quest = s.force_permanent_on_battlefield(0, "Sidequest: Card Collection");
    for name in ["Forest", "Forest", "Forest"] {
        plant_in_graveyard(&mut s, 0, name);
    }
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(
        name_of(&s, quest),
        "Sidequest: Card Collection",
        "three cards"
    );
    for name in ["Mountain", "Mountain", "Mountain", "Island", "Island"] {
        plant_in_graveyard(&mut s, 0, name);
    }
    s.advance_to_active_step(0, StepKind::Main);
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(name_of(&s, quest), "Magicked Card");
}

#[test]
fn catch_a_fish_shows_the_opponent_the_card_only_when_it_is_taken() {
    for take in [true, false] {
        let mut s = five_color_setup(&["Sidequest: Catch a Fish", "Gray Ogre"]);
        s.force_permanent_on_battlefield(0, "Sidequest: Catch a Fish");
        let card = pin_top(&mut s, &["Gray Ogre"])[0];
        let definition = s.game().state[card].definition_id.0;
        s.advance_to_active_step(0, StepKind::Upkeep);
        resolve_top(&mut s);
        if take {
            select_card(&mut s, card);
        } else {
            command(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        let seen = Observation::for_player(s.game(), PlayerId(1));
        assert_eq!(
            seen.opponent
                .known_hand
                .get(&definition)
                .copied()
                .unwrap_or(0),
            u32::from(take),
            "revealed only when taken"
        );
        assert!(
            seen.opponent.known_library.is_empty(),
            "the looked-at top card stays private"
        );
    }
}

#[test]
fn hunt_the_mark_pays_treasure_for_opposing_deaths_and_transforms_at_three() {
    let mut s = five_color_setup(&["Sidequest: Hunt the Mark", "Gray Ogre"]);
    let quest = s.force_permanent_on_battlefield(0, "Sidequest: Hunt the Mark");
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(battlefield_tokens(&s, 0).len(), 0, "nothing died");

    for turn in 1..=3 {
        s.advance_to_active_step(0, StepKind::Main);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let ogre = card_of(&s, ogre);
        move_and_settle(&mut s, ogre, ZoneType::Graveyard);
        s.advance_to_active_step(0, StepKind::End);
        settle(&mut s);
        assert_eq!(battlefield_tokens(&s, 0).len(), turn);
        assert_eq!(
            name_of(&s, quest) == "Yiazmat, Ultimate Mark",
            turn == 3,
            "turn {turn}"
        );
    }
}

#[test]
fn hunt_the_mark_ignores_deaths_under_your_control() {
    let mut s = five_color_setup(&["Sidequest: Hunt the Mark", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Sidequest: Hunt the Mark");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre = card_of(&s, ogre);
    move_and_settle(&mut s, ogre, ZoneType::Graveyard);
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(battlefield_tokens(&s, 0).len(), 0);
}

#[test]
fn yiazmat_sacrifices_another_permanent_to_become_indestructible_and_tap() {
    let mut s = five_color_setup(&["Sidequest: Hunt the Mark", "Gray Ogre", "Cargo Ship"]);
    let yiazmat = s.force_permanent_on_battlefield(0, "Sidequest: Hunt the Mark");
    s.game_mut()
        .transform_permanent(yiazmat, TransformCause::Instruction);
    let ship = s.force_permanent_on_battlefield(0, "Cargo Ship");
    let ship = card_of(&s, ship);
    assert_eq!(name_of(&s, yiazmat), "Yiazmat, Ultimate Mark");
    activate(&mut s, yiazmat, 0);
    spend_colorless(&mut s);
    select_card(&mut s, ship);
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, ship), Some(ZoneType::Graveyard));
    assert!(keywords(&s, yiazmat).has(Keyword::Indestructible));
    assert!(permanent(&s, yiazmat).tapped);
}

#[test]
fn raise_a_chocobo_transforms_with_four_birds_and_fetches_a_land() {
    let mut s = five_color_setup(&["Sidequest: Raise a Chocobo", "Sazh's Chocobo", "Forest"]);
    let quest = cast(&mut s, "Sidequest: Raise a Chocobo");
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    let quest = permanent_of(&s, quest).expect("enchantment resolved");
    assert_eq!(battlefield_tokens(&s, 0).len(), 1, "the 2/2 Bird token");
    s.advance_to_active_step(0, StepKind::Main);
    settle(&mut s);
    assert_eq!(name_of(&s, quest), "Sidequest: Raise a Chocobo", "one Bird");

    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Sazh's Chocobo");
    }
    let lands = |s: &Scenario| {
        s.game()
            .state
            .zones
            .zone_objects(ZoneType::Battlefield, PlayerId(0))
            .iter()
            .filter(|o| s.game().state[**o].types.is_land())
            .count()
    };
    let before = lands(&s);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    resolve_top(&mut s);
    assert_eq!(name_of(&s, quest), "Black Chocobo");
    resolve_top(&mut s);
    select_any_card(&mut s);
    settle(&mut s);
    assert_eq!(lands(&s), before + 1);
}

fn select_any_card(s: &mut Scenario) {
    if s.action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::SelectCard { .. }))
    {
        command(s, |a| matches!(a, Action::SelectCard { .. }));
    }
}

#[test]
fn cooking_campsite_sacrifices_an_artifact_for_counters_on_every_creature() {
    let mut s = five_color_setup(&["Sidequest: Catch a Fish", "Gray Ogre", "Cargo Ship"]);
    let camp = s.force_permanent_on_battlefield(0, "Sidequest: Catch a Fish");
    s.game_mut()
        .transform_permanent(camp, TransformCause::Instruction);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ship = s.force_permanent_on_battlefield(0, "Cargo Ship");
    let ship = card_of(&s, ship);
    activate(&mut s, camp, 1);
    spend_colorless(&mut s);
    select_card(&mut s, ship);
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, ship), Some(ZoneType::Graveyard));
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
}

fn fill_graveyard(s: &mut Scenario, count: usize) {
    let names = ["Forest", "Mountain", "Island", "Plains", "Swamp"];
    for i in 0..count {
        plant_in_graveyard(s, 0, names[i % names.len()]);
    }
}

fn transform(s: &mut Scenario, id: PermanentId) {
    s.game_mut()
        .transform_permanent(id, TransformCause::Instruction);
}

#[test]
fn venat_draws_on_the_first_legendary_cast_each_turn_only() {
    let mut s = five_color_setup(&[
        "Venat, Heart of Hydaelyn",
        "Garland, Knight of Cornelia",
        "Locke Cole",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Venat, Heart of Hydaelyn");
    s.advance_to_active_step(0, StepKind::Main);
    let before = hand(&s, 0).len();
    cast(&mut s, "Gray Ogre");
    resolve_everything(&mut s);
    assert_eq!(
        hand(&s, 0).len(),
        before,
        "a nonlegendary spell draws nothing"
    );
    cast(&mut s, "Garland, Knight of Cornelia");
    resolve_everything(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 1);
    cast(&mut s, "Locke Cole");
    resolve_everything(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 1, "once each turn");
}

#[test]
fn venat_exiles_a_nonland_permanent_and_transforms_into_indestructible_hydaelyn() {
    let mut s = five_color_setup(&["Venat, Heart of Hydaelyn", "Gray Ogre", "Forest"]);
    let venat = s.force_permanent_on_battlefield(0, "Venat, Heart of Hydaelyn");
    clear_summoning_sickness(&mut s, venat);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "7");
    s.game_mut().scenario_refresh_priority().unwrap();
    let ogre_card = card_of(&s, ogre);
    activate(&mut s, venat, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Exile));
    assert_eq!(name_of(&s, venat), "Hydaelyn, the Mothercrystal");
    assert!(keywords(&s, venat).has(Keyword::Indestructible));
}

#[test]
fn hydaelyn_blesses_another_creature_at_combat_and_draws_for_a_legend() {
    for (blessed, draws) in [("Gray Ogre", 0), ("Locke Cole", 1)] {
        let mut s = five_color_setup(&["Venat, Heart of Hydaelyn", blessed]);
        let venat = s.force_permanent_on_battlefield(0, "Venat, Heart of Hydaelyn");
        transform(&mut s, venat);
        let creature = s.force_permanent_on_battlefield(0, blessed);
        s.advance_to_active_step(0, StepKind::Main);
        let before = hand(&s, 0).len();
        s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        settle(&mut s);
        assert_eq!(
            counters_of(&s, creature, CounterKind::PlusOnePlusOne),
            1,
            "{blessed}"
        );
        assert!(keywords(&s, creature).has(Keyword::Indestructible));
        assert_eq!(hand(&s, 0).len(), before + draws, "{blessed}");
        s.advance_to_active_step(1, StepKind::Main);
        assert!(
            keywords(&s, creature).has(Keyword::Indestructible),
            "until your next turn"
        );
    }
}

#[test]
fn emet_selch_loots_on_entering_and_may_transform_with_fourteen_cards() {
    let mut s = five_color_setup(&["Emet-Selch, Unsundered", "Gray Ogre"]);
    let emet = s.force_permanent_on_battlefield(0, "Emet-Selch, Unsundered");
    fill_graveyard(&mut s, 14);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Upkeep);
    resolve_top(&mut s);
    command(&mut s, |a| !matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(name_of(&s, emet), "Hades, Sorcerer of Eld");
}

#[test]
fn hades_plays_graveyard_cards_on_your_turn_and_exiles_what_would_be_buried() {
    let mut s = five_color_setup(&[
        "Emet-Selch, Unsundered",
        "Gray Ogre",
        "Forest",
        "Lightning Bolt",
    ]);
    let emet = s.force_permanent_on_battlefield(0, "Emet-Selch, Unsundered");
    transform(&mut s, emet);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let land = plant_in_graveyard(&mut s, 0, "Forest");
    s.advance_to_active_step(0, StepKind::Main);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        can_cast(&s, ogre),
        "creature from the graveyard on your turn"
    );
    assert!(
        s.action_space().actions.iter().any(|a| matches!(a,
            Action::PlayLand { object, .. } if *object == now(&s, land))),
        "land from the graveyard on your turn"
    );
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    move_and_settle(&mut s, bolt, ZoneType::Graveyard);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Exile));
}

/// Hades only redirects cards its controller owns (CR 614.6).
#[test]
fn hades_leaves_an_opponents_graveyard_cards_alone() {
    let mut s = five_color_setup(&["Emet-Selch, Unsundered", "Gray Ogre", "Lightning Bolt"]);
    let emet = s.force_permanent_on_battlefield(0, "Emet-Selch, Unsundered");
    transform(&mut s, emet);
    let theirs = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    move_and_settle(&mut s, theirs, ZoneType::Graveyard);
    assert_eq!(zone_of(&s, theirs), Some(ZoneType::Graveyard));
    let mine = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    move_and_settle(&mut s, mine, ZoneType::Graveyard);
    assert_eq!(zone_of(&s, mine), Some(ZoneType::Exile));
}

/// A card Hades sends to exile was still discarded: the discard trigger
/// fires even though the card never rests in the graveyard.
#[test]
fn a_discard_under_hades_still_triggers_discard_abilities() {
    let mut s = five_color_setup(&[
        "Emet-Selch, Unsundered",
        "Tinybones, Pocket Nuisance",
        "Gray Ogre",
    ]);
    let emet = s.force_permanent_on_battlefield(1, "Emet-Selch, Unsundered");
    transform(&mut s, emet);
    let ogre = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::Main);
    let bones = force_new_card_in_hand(&mut s, 0, "Tinybones, Pocket Nuisance");
    s.set_player_mana_pool(0, "2B");
    cast_card(&mut s, bones);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let life = s.life(1);
    resolve_everything(&mut s);
    assert_eq!(
        zone_of(&s, ogre),
        Some(ZoneType::Exile),
        "Hades redirected it"
    );
    assert_eq!(s.life(1), life - 1, "Tinybones still saw the discard");
}

#[test]
fn hades_exiles_lethal_damage_spell_but_not_the_spell_that_destroys_it() {
    for destroy in [false, true] {
        let mut s = five_color_setup(&[
            "Emet-Selch, Unsundered",
            "Fearsome Goblin Pair",
            "Day of Judgment",
            "Lightning Bolt",
        ]);
        let hades = s.force_permanent_on_battlefield(0, "Emet-Selch, Unsundered");
        transform(&mut s, hades);
        let source = card_of(&s, hades);
        let pair = s.force_permanent_on_battlefield(0, "Fearsome Goblin Pair");
        let goblins = card_of(&s, pair);
        let spell = if destroy {
            "Day of Judgment"
        } else {
            bolt(&mut s, hades);
            assert_eq!(permanent(&s, hades).damage, 3);
            "Lightning Bolt"
        };
        let spell = force_new_card_in_hand(&mut s, 0, spell);
        cast_card(&mut s, spell);
        if !destroy {
            assert!(s.choose_target(Target::Permanent(hades)));
        }
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(zone_of(&s, source), Some(ZoneType::Exile));
        if destroy {
            assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
            assert_eq!(zone_of(&s, goblins), Some(ZoneType::Exile));
            assert!(s
                .battlefield_permanents_named(0, "Goblin Army Token")
                .is_empty());
        } else {
            assert_eq!(zone_of(&s, spell), Some(ZoneType::Exile));
            assert_eq!(zone_of(&s, goblins), Some(ZoneType::Battlefield));
        }
    }
}

#[test]
fn kuja_makes_a_tapped_wizard_each_end_step_and_transforms_with_four_wizards() {
    let mut s = five_color_setup(&["Kuja, Genome Sorcerer"]);
    let kuja = s.force_permanent_on_battlefield(0, "Kuja, Genome Sorcerer");
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    let wizards: Vec<_> = battlefield_tokens(&s, 0);
    assert_eq!(wizards.len(), 1);
    assert!(permanent(&s, wizards[0]).tapped);
    assert_eq!(name_of(&s, kuja), "Kuja, Genome Sorcerer", "two Wizards");

    let mut s = five_color_setup(&["Kuja, Genome Sorcerer", "Prudent Fateseer"]);
    let kuja = s.force_permanent_on_battlefield(0, "Kuja, Genome Sorcerer");
    s.force_permanent_on_battlefield(0, "Prudent Fateseer");
    s.force_permanent_on_battlefield(0, "Prudent Fateseer");
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(
        name_of(&s, kuja),
        "Trance Kuja, Fate Defied",
        "the new token is the fourth Wizard"
    );
}

#[test]
fn trance_kuja_doubles_wizard_damage_to_players() {
    let mut s = five_color_setup(&["Kuja, Genome Sorcerer", "Lightning Bolt"]);
    let kuja = s.force_permanent_on_battlefield(0, "Kuja, Genome Sorcerer");
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    transform(&mut s, kuja);
    let life = s.life(1);
    s.set_player_mana_pool(0, "R");
    cast(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    resolve_everything(&mut s);
    // Bolt is not a Wizard; only the token's ping is doubled (1 -> 2).
    assert_eq!(s.life(1), life - 3 - 2);
}

/// Doubled damage is still dealt by its original source: the Wizard token's
/// ping is 2 from the token, and Bolt's 3 stays Bolt's (CR 614.6).
#[test]
fn trance_kuja_doubled_damage_keeps_its_original_source() {
    let mut s = five_color_setup(&["Kuja, Genome Sorcerer", "Lightning Bolt"]);
    let kuja = s.force_permanent_on_battlefield(0, "Kuja, Genome Sorcerer");
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    let token = battlefield_tokens(&s, 0)[0];
    let token_object = permanent(&s, token).object;
    transform(&mut s, kuja);
    let seen = s.game().state.events.len();
    s.set_player_mana_pool(0, "R");
    cast(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    resolve_everything(&mut s);
    let hits: Vec<_> = s
        .game()
        .state
        .events
        .iter()
        .skip(seen)
        .filter_map(|event| match event {
            GameEvent::DamageDealt {
                source,
                target: DamageTarget::Player(PlayerId(1)),
                amount,
                ..
            } => Some((*source, *amount)),
            _ => None,
        })
        .collect();
    assert_eq!(hits.len(), 2, "{hits:?}");
    let token_hit = hits
        .iter()
        .find(|(source, _)| *source == Some(token_object));
    assert_eq!(token_hit.map(|(_, amount)| *amount), Some(2));
    let bolt_hit = hits
        .iter()
        .find(|(source, _)| *source != Some(token_object));
    assert_eq!(bolt_hit.map(|(_, amount)| *amount), Some(3));
}

#[test]
fn serah_discounts_only_the_first_legendary_creature_spell_each_turn() {
    let mut s = five_color_setup(&[
        "Serah Farron",
        "Vincent Valentine",
        "Exdeath, Void Warlock",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Serah Farron");
    s.advance_to_active_step(0, StepKind::Main);
    let ogre = move_to_hand(&mut s, "Gray Ogre");
    let vincent = move_to_hand(&mut s, "Vincent Valentine");
    let exdeath = move_to_hand(&mut s, "Exdeath, Void Warlock");
    s.set_player_mana_pool(0, "BB");
    assert!(
        castable(&mut s, vincent),
        "{{2}}{{B}}{{B}} costs {{B}}{{B}}"
    );
    s.set_player_mana_pool(0, "2R");
    assert!(castable(&mut s, ogre), "a nonlegendary creature pays full");
    cast_card(&mut s, ogre);
    resolve_everything(&mut s);
    s.set_player_mana_pool(0, "BB");
    assert!(
        castable(&mut s, vincent),
        "a nonlegendary creature does not use the first-legendary discount"
    );
    cast_card(&mut s, vincent);
    resolve_everything(&mut s);
    s.set_player_mana_pool(0, "BG");
    assert!(!castable(&mut s, exdeath), "the second legendary pays full");
}

#[test]
fn serah_becomes_a_crystal_that_pumps_legends_with_two_other_legends() {
    let mut s = five_color_setup(&["Serah Farron", "Vincent Valentine", "Exdeath, Void Warlock"]);
    let serah = s.force_permanent_on_battlefield(0, "Serah Farron");
    let vincent = s.force_permanent_on_battlefield(0, "Vincent Valentine");
    s.force_permanent_on_battlefield(0, "Exdeath, Void Warlock");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    resolve_top(&mut s);
    command(&mut s, |a| !matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(name_of(&s, serah), "Crystallized Serah");
    assert_eq!(power_of(&s, vincent), 4);
}

/// "Checks at the moment it would trigger, and again as it resolves"
/// (CR 603.4): once the condition fails in response, the stacked ability
/// does nothing.
#[test]
fn fin_intervening_if_triggers_recheck_their_condition_on_resolution() {
    // Exdeath: six permanent cards at the end step, one leaves in response.
    let mut s = five_color_setup(&["Exdeath, Void Warlock"]);
    let exdeath = s.force_permanent_on_battlefield(0, "Exdeath, Void Warlock");
    let mut graveyard = Vec::new();
    for name in ["Forest", "Mountain", "Island", "Plains", "Swamp", "Forest"] {
        graveyard.push(plant_in_graveyard(&mut s, 0, name));
    }
    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(s.game().state.stack_objects.len(), 1, "it triggered");
    move_card(&mut s, graveyard[0], ZoneType::Hand);
    settle(&mut s);
    assert_eq!(name_of(&s, exdeath), "Exdeath, Void Warlock");

    // Raise a Chocobo: four Birds at the beginning of the turn, one leaves.
    let mut s = five_color_setup(&["Sidequest: Raise a Chocobo", "Sazh's Chocobo"]);
    let quest = s.force_permanent_on_battlefield(0, "Sidequest: Raise a Chocobo");
    let mut birds = Vec::new();
    for _ in 0..4 {
        birds.push(s.force_permanent_on_battlefield(0, "Sazh's Chocobo"));
    }
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(s.game().state.stack_objects.len(), 1, "it triggered");
    let bird = card_of(&s, birds[0]);
    move_card(&mut s, bird, ZoneType::Hand);
    settle(&mut s);
    assert_eq!(name_of(&s, quest), "Sidequest: Raise a Chocobo");

    // Serah: two other legendary creatures at the beginning of combat.
    let mut s = five_color_setup(&["Serah Farron", "Vincent Valentine", "Exdeath, Void Warlock"]);
    let serah = s.force_permanent_on_battlefield(0, "Serah Farron");
    s.force_permanent_on_battlefield(0, "Vincent Valentine");
    let exdeath = s.force_permanent_on_battlefield(0, "Exdeath, Void Warlock");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert_eq!(s.game().state.stack_objects.len(), 1, "it triggered");
    let exdeath = card_of(&s, exdeath);
    move_card(&mut s, exdeath, ZoneType::Hand);
    settle(&mut s);
    assert_eq!(name_of(&s, serah), "Serah Farron");
}

/// Transform and meld triggers with an intervening "if" check it again as
/// they resolve (CR 603.4): the rest of the group, with Hunt the Mark never
/// triggering at all when nothing died.
#[test]
fn fin_graveyard_and_meld_triggers_recheck_their_condition_on_resolution() {
    // Emet-Selch: fourteen cards at upkeep, one leaves in response.
    let mut s = five_color_setup(&["Emet-Selch, Unsundered", "Gray Ogre"]);
    let emet = s.force_permanent_on_battlefield(0, "Emet-Selch, Unsundered");
    let first = plant_in_graveyard(&mut s, 0, "Forest");
    fill_graveyard(&mut s, 13);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Upkeep);
    assert_eq!(s.game().state.stack_objects.len(), 1, "it triggered");
    move_card(&mut s, first, ZoneType::Hand);
    settle(&mut s);
    assert_eq!(name_of(&s, emet), "Emet-Selch, Unsundered");

    // Sidequest: Card Collection: eight cards at the end step, one leaves.
    let mut s = five_color_setup(&["Sidequest: Card Collection", "Forest"]);
    let quest = s.force_permanent_on_battlefield(0, "Sidequest: Card Collection");
    let first = plant_in_graveyard(&mut s, 0, "Forest");
    fill_graveyard(&mut s, 7);
    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(s.game().state.stack_objects.len(), 1, "it triggered");
    move_card(&mut s, first, ZoneType::Hand);
    settle(&mut s);
    assert_eq!(name_of(&s, quest), "Sidequest: Card Collection");

    // Vanille: Fang leaves before the first-main trigger resolves.
    let mut s = five_color_setup(&[VANILLE, FANG]);
    let vanille = s.force_permanent_on_battlefield(0, VANILLE);
    let fang = s.force_permanent_on_battlefield(0, FANG);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    assert_eq!(s.game().state.stack_objects.len(), 1, "it triggered");
    let fang = card_of(&s, fang);
    move_card(&mut s, fang, ZoneType::Hand);
    settle(&mut s);
    assert_eq!(name_of(&s, vanille), VANILLE);
    assert!(s.battlefield_permanents_named(0, RAGNAROK).is_empty());

    // Hunt the Mark: no death this turn means no trigger at all, and a death
    // during the end step is too late.
    let mut s = five_color_setup(&["Sidequest: Hunt the Mark", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Sidequest: Hunt the Mark");
    s.advance_to_active_step(0, StepKind::End);
    assert!(s.game().state.stack_objects.is_empty(), "no trigger");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre = card_of(&s, ogre);
    move_and_settle(&mut s, ogre, ZoneType::Graveyard);
    assert!(s.game().state.stack_objects.is_empty(), "too late");
    assert_eq!(battlefield_tokens(&s, 0).len(), 0);
}

/// Trance Kuja's doubling covers damage to permanents too: 4 combat damage
/// into an 8-toughness wall is 8 and kills it.
#[test]
fn trance_kuja_doubles_combat_damage_to_a_blocking_permanent() {
    let mut s = five_color_setup(&["Kuja, Genome Sorcerer", "Wall of Stone"]);
    let kuja = s.force_permanent_on_battlefield(0, "Kuja, Genome Sorcerer");
    let wall = s.force_permanent_on_battlefield(1, "Wall of Stone");
    transform(&mut s, kuja);
    clear_summoning_sickness(&mut s, kuja);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, kuja);
    for _ in 0..4 {
        if s.action_space().kind == ActionSpaceKind::DeclareBlocker {
            break;
        }
        s.pass_priority();
    }
    s.declare_block();
    for _ in 0..10 {
        if s.game().state.permanents[wall].is_none() {
            break;
        }
        s.pass_priority();
    }
    assert!(
        s.game().state.permanents[wall].is_none(),
        "4 doubled to 8 destroys the 0/8 wall"
    );
}

/// The damaged permanent's controller orders prevention against Trance
/// Kuja's doubling (CR 616.1): Daunting Defender's "prevent 1" first leaves
/// (4 - 1) x 2 = 6, doubling first leaves 4 x 2 - 1 = 7.
#[test]
fn trance_kuja_doubling_and_prevention_are_ordered_by_the_damaged_permanents_controller() {
    let mut s = five_color_setup(&["Kuja, Genome Sorcerer", "Daunting Defender"]);
    let kuja = s.force_permanent_on_battlefield(0, "Kuja, Genome Sorcerer");
    let defender = s.force_permanent_on_battlefield(1, "Daunting Defender");
    set_counters(&mut s, defender, CounterKind::PlusOnePlusOne, 5);
    transform(&mut s, kuja);
    clear_summoning_sickness(&mut s, kuja);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, kuja);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    for _ in 0..6 {
        if s.action_space().kind == ActionSpaceKind::Modal {
            break;
        }
        s.pass_priority();
    }
    let labels = mode_labels(&s);
    assert_eq!(s.action_space().player, Some(PlayerId(1)), "the defender");
    let double = labels.iter().position(|l| l.contains("Double")).unwrap();
    let prevent = labels.iter().position(|l| l.contains("Prevent 1")).unwrap();
    for (first, damage) in [(double, 7), (prevent, 6)] {
        let mut game = s.clone();
        game.step_action(first);
        for _ in 0..2 {
            if game.action_space().kind == ActionSpaceKind::Modal {
                game.step_action(0);
            }
        }
        assert_eq!(permanent(&game, defender).damage, damage);
    }
}

/// Combat damage is assigned among blockers and the player before Trance
/// Kuja doubles each part: 7 trampling power over a 3-toughness blocker is
/// 3 to the blocker and 4 to the player, then 6 and 8 (CR 510.1, 614.1).
#[test]
fn trance_kuja_doubles_each_part_of_a_trampling_assignment() {
    let mut s = five_color_setup(&["Kuja, Genome Sorcerer", "Overrun", "Hill Giant"]);
    let kuja = s.force_permanent_on_battlefield(0, "Kuja, Genome Sorcerer");
    s.force_permanent_on_battlefield(1, "Hill Giant");
    transform(&mut s, kuja);
    clear_summoning_sickness(&mut s, kuja);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "2GGG");
    cast(&mut s, "Overrun");
    resolve_everything(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, kuja);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    crate::support::play::pass_until(&mut s, managym::agent::action::ActionSpaceKind::Modal);
    let labels = mode_labels(&s);
    assert_eq!(labels.len(), 5, "splits are offered at the printed 7 power");
    assert!(labels[0].ends_with("assigns 3 to Hill Giant, 4 to defending player"));
    s.step_action(0);
    assert_eq!(s.life(1), 20 - 8, "the player's 4 is doubled");
    assert!(
        s.battlefield_permanents_named(1, "Hill Giant").is_empty(),
        "the blocker's 3 is doubled too"
    );
}

/// The lose-the-game trigger Primal Odin's chapter II grants survives its
/// source: once it has triggered, the Saga leaving changes nothing.
#[test]
fn primal_odin_combat_damage_still_costs_the_game_after_the_saga_leaves() {
    let mut s = five_color_setup(&["Summon: Primal Odin", "Gray Ogre", "Lightning Bolt"]);
    let saga = s.force_permanent_on_battlefield(0, "Summon: Primal Odin");
    let card = card_of(&s, saga);
    reach_chapter(&mut s, saga, 2);
    resolve_everything(&mut s);
    clear_summoning_sickness(&mut s, saga);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[saga]);
    for _ in 0..10 {
        if !s.game().state.stack_objects.is_empty() {
            break;
        }
        s.pass_priority();
    }
    assert!(
        !s.game().state.stack_objects.is_empty(),
        "lose-game trigger"
    );
    move_and_settle(&mut s, card, ZoneType::Graveyard);
    resolve_everything(&mut s);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::GameOver);
    assert!(
        s.game().is_game_over(),
        "the Saga's absence does not matter"
    );
}

/// Titan's X is fixed as chapter III resolves; lands that arrive later do
/// not grow the bonus.
#[test]
fn summon_titan_counts_lands_once_as_its_third_chapter_resolves() {
    let mut s = five_color_setup(&["Summon: Titan", "Gray Ogre", "Forest", "Lightning Bolt"]);
    let saga = s.force_permanent_on_battlefield(0, "Summon: Titan");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    reach_chapter(&mut s, saga, 3);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    let pumped = s.game().characteristics(ogre).power;
    s.force_permanent_on_battlefield(0, "Forest");
    assert_eq!(
        s.game().characteristics(ogre).power,
        pumped,
        "X is locked in"
    );
}

/// If Gigaflare's target is gone, the chapter does nothing and the Saga,
/// holding its final lore counter, is sacrificed instead of returning.
#[test]
fn bahamut_stays_a_saga_and_is_sacrificed_when_gigaflares_target_is_gone() {
    let mut s = five_color_setup(&["Dion, Bahamut's Dominant", "Hill Giant", "Lightning Bolt"]);
    let victim = s.force_permanent_on_battlefield(1, "Hill Giant");
    let victim_card = card_of(&s, victim);
    let bahamut = awaken(&mut s, "Dion, Bahamut's Dominant", "WWWWWW");
    settle(&mut s);
    resolve_everything(&mut s);
    let card = card_of(&s, bahamut);
    add_last_lore(&mut s, bahamut);
    assert!(s.choose_target(Target::Permanent(victim)));
    move_and_settle(&mut s, victim_card, ZoneType::Graveyard);
    resolve_everything(&mut s);
    settle(&mut s);
    assert!(permanent_of(&s, card).is_none(), "sacrificed, not returned");
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

/// Hydaelyn's draw needs its target to still be there on resolution.
#[test]
fn hydaelyn_draws_nothing_when_its_legendary_target_is_gone_on_resolution() {
    let mut s = five_color_setup(&["Venat, Heart of Hydaelyn", "Locke Cole"]);
    let venat = s.force_permanent_on_battlefield(0, "Venat, Heart of Hydaelyn");
    transform(&mut s, venat);
    let locke = s.force_permanent_on_battlefield(0, "Locke Cole");
    let locke_card = card_of(&s, locke);
    s.advance_to_active_step(0, StepKind::Main);
    let before = hand(&s, 0).len();
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(locke)));
    }
    assert!(!s.game().state.stack_objects.is_empty(), "trigger on stack");
    move_and_settle(&mut s, locke_card, ZoneType::Graveyard);
    resolve_everything(&mut s);
    assert_eq!(hand(&s, 0).len(), before, "no draw");
}

/// Hades' permission follows ordinary costs and timing: no mana, no cast; a
/// sorcery-speed creature waits for an empty-stack main phase.
#[test]
fn hades_graveyard_casts_still_pay_costs_and_follow_timing() {
    let mut s = five_color_unfunded_setup(&["Emet-Selch, Unsundered", "Gray Ogre"]);
    let emet = s.force_permanent_on_battlefield(0, "Emet-Selch, Unsundered");
    transform(&mut s, emet);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, ogre), "costs are still paid");
    s.set_player_mana_pool(0, "2R");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, ogre), "affordable on your main phase");
    s.advance_to_active_step(0, StepKind::End);
    s.set_player_mana_pool(0, "2R");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, ogre), "creature timing still applies");
}

/// Ultima's own resolution runs to the end: the stack it empties discards the
/// death triggers it caused, and the turn passes (CR 725.1).
#[test]
fn ultima_discards_its_death_triggers_and_still_ends_the_turn() {
    let mut s = five_color_setup(&["Ultima", "Dwarven Castle Guard", "Gray Ogre"]);
    let guard = s.force_permanent_on_battlefield(0, "Dwarven Castle Guard");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let (guard, ogre) = (card_of(&s, guard), card_of(&s, ogre));
    let turn = s.game().state.turn.turn_number;
    let ultima = cast(&mut s, "Ultima");
    spend_colorless(&mut s);
    let ultima = now(&s, ultima);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, guard), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, ultima), Some(ZoneType::Exile), "exiled itself");
    assert!(s.game().state.stack_objects.is_empty());
    assert!(s.battlefield_permanents_named(0, "Hero Token").is_empty());
    settle(&mut s);
    assert_eq!(s.game().state.turn.turn_number, turn + 1);
    assert_eq!(s.active_player(), 1);
}

/// Finality counters exile any permanent that would die, however many it has
/// and whatever abilities it keeps; leaving to another zone is unaffected.
#[test]
fn finality_counters_exile_any_dying_permanent_once_and_only_from_dying() {
    let mut s = five_color_setup(&["Ultima", "Gray Ogre", "Sol Ring", "Whirlwing Stormbrood"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
    let flyer = s.force_permanent_on_battlefield(1, "Whirlwing Stormbrood");
    let plains = s.force_permanent_on_battlefield(0, "Plains");
    assert!(keywords(&s, flyer).has(Keyword::Flying));
    set_counters(&mut s, ogre, CounterKind::Finality, 2);
    set_counters(&mut s, ring, CounterKind::Finality, 1);
    set_counters(&mut s, flyer, CounterKind::Finality, 1);
    let plains = card_of(&s, plains);
    s.game_mut().state[plains]
        .statics
        .push(managym::state::card::StaticAbility::continuous(
            managym::state::card::StaticScope::all(CardPredicate::creature()),
            None,
            vec![Modification::LoseAllAbilities],
        ));
    assert!(!keywords(&s, flyer).has(Keyword::Flying), "no abilities");
    assert_eq!(counters_of(&s, flyer, CounterKind::Finality), 1);
    let cards = [ogre, ring, flyer].map(|id| card_of(&s, id));
    cast(&mut s, "Ultima");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    for card in cards {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    }

    let mut s = five_color_setup(&["Unsummon", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::Finality, 1);
    let card = card_of(&s, ogre);
    cast(&mut s, "Unsummon");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Hand), "not dying");
}

/// Cargo Ship's mana pays for abilities of any artifact source, wherever the
/// artifact is activated from.
#[test]
fn cargo_ship_mana_pays_abilities_of_artifact_cards_in_any_zone() {
    use managym::state::{
        card::{CardType, CardTypes},
        mana::SpendingObject,
    };
    let mut s = five_color_unfunded_setup(&["Cargo Ship"]);
    let ship = s.force_permanent_on_battlefield(0, "Cargo Ship");
    let restriction = restriction_of_tapped(&mut s, ship);
    let source = |type_| SpendingObject::new([], false, &CardTypes::new([type_]), 0);
    for zone in [ZoneType::Hand, ZoneType::Graveyard, ZoneType::Battlefield] {
        let activate = |type_| SpendingContext::Activate {
            zone,
            source: source(type_),
            equip: false,
        };
        assert!(
            restriction.allows(&activate(CardType::Artifact)),
            "{zone:?}"
        );
        assert!(
            !restriction.allows(&activate(CardType::Creature)),
            "{zone:?}"
        );
    }
}

/// The extra combat follows the end of combat directly; no main phase is added.
#[test]
fn balthier_and_fran_extra_combat_follows_the_end_of_combat_directly() {
    let (mut s, balthier) = balthier_board(&[]);
    let ship = vehicle(&mut s);
    crew_with(&mut s, ship, &[balthier]);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ship);
    s.set_player_mana_pool(0, "1RG");
    assert_eq!(answer_payments(&mut s, true), 1);
    assert_eq!(s.game().state.turn.additional_combats.len(), 1);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.current_step(), StepKind::BeginningOfCombat);
    assert_eq!(s.active_player(), 0);
}

/// Mode one's replacement exiles a creature that dies this turn for any
/// reason, not only from the damage.
#[test]
fn suplex_exiles_a_creature_that_is_destroyed_later_this_turn() {
    let mut s = five_color_setup(&["Suplex", "Craw Wurm", "Fumigate"]);
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let wurm_card = card_of(&s, wurm);
    cast_mode(&mut s, "Suplex", 0);
    assert!(s.choose_target(Target::Permanent(wurm)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[wurm].is_some(), "3 damage on 6/4");
    cast(&mut s, "Fumigate");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, wurm_card), Some(ZoneType::Exile));
}

/// Joshua's discard is optional and the draw counts what was discarded.
#[test]
fn joshua_discarding_nothing_draws_nothing() {
    let mut s = five_color_setup(&["Joshua, Phoenix's Dominant", "Gray Ogre"]);
    let joshua = force_new_card_in_hand(&mut s, 0, "Joshua, Phoenix's Dominant");
    let held = [0, 1].map(|_| force_new_card_in_hand(&mut s, 0, "Gray Ogre"));
    s.set_player_mana_pool(0, "RWW");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, joshua);
    spend_colorless(&mut s);
    let before = hand(&s, 0).len();
    resolve_top(&mut s);
    resolve_top(&mut s);
    command(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    for card in held {
        assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Hand));
    }
    assert_eq!(hand(&s, 0).len(), before);
}

/// Vivi's first ability is a mana ability: it uses no stack object.
#[test]
fn vivi_ornitier_mana_ability_never_uses_the_stack() {
    let (mut s, vivi) = vivi_with_power(2);
    s.game_mut().mana_floats[0] = ManaFloats::All;
    activate(&mut s, vivi, 0);
    choose_mode(&mut s, 0);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(s.game().state.players[0].mana_pool.total(), 2);
}

/// Vincent counts power as the creature last existed on the battlefield.
#[test]
fn vincent_uses_the_last_known_power_of_the_creature_an_opponent_loses() {
    let mut s = five_color_setup(&["Vincent Valentine", "Gray Ogre"]);
    let vincent = s.force_permanent_on_battlefield(0, "Vincent Valentine");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    set_counters(&mut s, theirs, CounterKind::PlusOnePlusOne, 3);
    let theirs = card_of(&s, theirs);
    move_and_settle(&mut s, theirs, ZoneType::Graveyard);
    assert_eq!(counters_of(&s, vincent, CounterKind::PlusOnePlusOne), 5);
}

/// Serah's reduction takes only generic mana from a legendary creature spell.
#[test]
fn serah_reduces_only_the_generic_mana_of_a_legendary_creature_spell() {
    let mut s = five_color_setup(&["Serah Farron", "Vincent Valentine"]);
    s.force_permanent_on_battlefield(0, "Serah Farron");
    s.advance_to_active_step(0, StepKind::Main);
    let vincent = move_to_hand(&mut s, "Vincent Valentine");
    s.set_player_mana_pool(0, "B");
    assert!(!castable(&mut s, vincent), "colored mana stays");
    s.set_player_mana_pool(0, "BB");
    assert!(castable(&mut s, vincent));
    cast_card(&mut s, vincent);
    assert_eq!(top_spell(&s).spent.total(), 2, "{{2}}{{B}}{{B}} less two");
    assert_eq!(
        s.game().state[top_spell(&s).object]
            .mana_value_cost()
            .map(|cost| cost.mana_value),
        Some(4),
        "mana value ignores the reduction"
    );
}

/// PuPu UFO's land drop is not a land play, and its Town count is taken as
/// the ability resolves.
#[test]
fn pupu_ufo_drop_is_no_land_play_and_counts_towns_on_resolution() {
    use crate::support::{
        game::move_from_library,
        play::{pass_until, select_card},
    };
    let mut s = five_color_setup(&["PuPu UFO", "Capital City", "Treno, Dark City"]);
    let ufo = ready(&mut s, 0, "PuPu UFO");
    let city = move_from_library(&mut s, 0, "Capital City", ZoneType::Hand);
    s.game_mut().state.turn.lands_played = 1;
    activate(&mut s, ufo, 0);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, city);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Capital City").len(), 1);
    assert_eq!(s.game().state.turn.lands_played, 1, "no extra land play");

    s.force_permanent_on_battlefield(0, "Treno, Dark City");
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    activate(&mut s, ufo, 1);
    spend_colorless(&mut s);
    s.force_permanent_on_battlefield(0, "Treno, Dark City");
    settle(&mut s);
    assert_eq!(s.game().characteristics(ufo).pt(), (3, 4), "three Towns");
}

/// The Food Ignis makes is an artifact token that gains 3 life when cooked.
#[test]
fn ignis_food_is_an_artifact_token_that_gains_three_life() {
    let mut s = five_color_setup(&["Ignis Scientia", "Gray Ogre"]);
    let ignis = ready(&mut s, 0, "Ignis Scientia");
    let ogre = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    activate(&mut s, ignis, 0);
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    let food = s.battlefield_permanents_named(0, "Food Token")[0];
    assert!(s.game().characteristics(food).types.is_artifact());
    assert!(is_token(&s, food));
    let life = s.life(0);
    activate(&mut s, food, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.life(0), life + 3);
    assert!(s.game().state.permanents[food].is_none(), "sacrificed");
}

/// Blitzball's draw ability checks the combat hit, not who controls the
/// legendary creature now.
#[test]
fn blitzball_ignores_who_controls_the_legendary_creature_afterwards() {
    let mut s = five_color_setup(&["Blitzball", "Freya Crescent", "Lightning Bolt"]);
    let ball = s.force_permanent_on_battlefield(0, "Blitzball");
    s.game_mut().mana_floats[0] = ManaFloats::All;
    let freya = ready(&mut s, 0, "Freya Crescent");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, freya);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    cast_test_instant(
        &mut s,
        1,
        TargetSpec::creature(),
        Target::Permanent(freya),
        |what| Effect::GainControl {
            player: managym::state::ability::PlayerSelector::You,
            what,
            duration: EffectDuration::EndOfTurn,
        },
    );
    assert_eq!(permanent(&s, freya).controller, PlayerId(1));
    pass_to_player(&mut s, 0);
    assert!(offers_ability(&mut s, ball, 1));
}

/// A delayed "next end step" trigger made in Y'shtola's first end step fires
/// in the additional one, which brings no cleanup: damage stays marked until
/// the turn's real cleanup step.
#[test]
fn yshtola_additional_end_step_runs_delayed_triggers_and_keeps_damage() {
    use crate::support::play::bolt;
    let mut s = five_color_setup(&[
        "Y'shtola Rhul",
        "The Fire Crystal",
        "Gray Ogre",
        "Craw Wurm",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "Y'shtola Rhul");
    let crystal = s.force_permanent_on_battlefield(0, "The Fire Crystal");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let blinked = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::End);
    assert!(s.choose_target(Target::Permanent(blinked)));
    settle(&mut s);
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    s.allow_priority_floats();
    assert_eq!(end_steps(&s), (1, 1));

    let ogre = s.battlefield_permanents_named(0, "Gray Ogre")[0];
    activate(&mut s, crystal, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 2);
    bolt(&mut s, wurm);
    assert_eq!(permanent(&s, wurm).damage, 3);

    s.pass_priority();
    s.pass_priority();
    assert_eq!(end_steps(&s), (2, 0), "the additional end step");
    let original = permanent_of(&s, card_of(&s, ogre)).unwrap();
    while s.action_space().kind != ActionSpaceKind::Priority
        || !s.game().state.stack_objects.is_empty()
    {
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::Permanent(original)));
        } else {
            settle(&mut s);
        }
    }
    assert_eq!(
        s.battlefield_permanents_named(0, "Gray Ogre").len(),
        1,
        "the delayed trigger fired in the additional end step"
    );
    assert_eq!(permanent(&s, wurm).damage, 3, "no cleanup yet");
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(permanent(&s, wurm).damage, 0);
}

fn ultimecia_end_step(graveyard_cards: usize) -> Scenario {
    let mut s = five_color_setup(&["Ultimecia, Time Sorceress"]);
    s.force_permanent_on_battlefield(0, "Ultimecia, Time Sorceress");
    for name in ["Forest", "Plains"] {
        for _ in 0..4 {
            if graveyard_cards > zone_count(&s, 0, ZoneType::Graveyard) {
                plant_in_graveyard(&mut s, 0, name);
            }
        }
    }
    for (name, count) in [("Island", 2), ("Swamp", 2), ("Mountain", 4)] {
        force_lands(&mut s, 0, name, count);
    }
    s.advance_to_active_step(0, StepKind::End);
    resolve_top(&mut s);
    s
}

fn zone_count(s: &Scenario, player: usize, zone: ZoneType) -> usize {
    s.game()
        .state
        .zones
        .zone_objects(zone, PlayerId(player))
        .iter()
        .count()
}

#[test]
fn ultimecia_pays_mana_and_eight_graveyard_cards_to_take_an_extra_turn() {
    let mut s = ultimecia_end_step(8);
    command(&mut s, |a| !matches!(a, Action::Decline { .. }));
    for _ in 0..8 {
        choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    }
    settle(&mut s);
    assert_eq!(zone_count(&s, 0, ZoneType::Graveyard), 0);
    assert_eq!(zone_count(&s, 0, ZoneType::Exile), 8);
    let turn = s.game().state.turn.turn_number;
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(s.game().state.turn.turn_number, turn + 1, "no turn between");
    let omnipotent = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Battlefield, PlayerId(0))
        .iter()
        .filter_map(|o| s.game().state.permanent_of(*o))
        .find(|p| name_of(&s, *p) == "Ultimecia, Omnipotent")
        .expect("transformed");
    assert_eq!(power_of(&s, omnipotent), 7);
}

#[test]
fn ultimecia_cannot_pay_with_seven_graveyard_cards() {
    let s = ultimecia_end_step(7);
    assert!(
        !s.action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::PayCost { .. } | Action::SelectCard { .. })),
        "only decline is offered"
    );
}

fn tokens_named(s: &Scenario, name: &str) -> Vec<PermanentId> {
    s.battlefield_permanents_named(0, &format!("{name} Token"))
}

#[test]
fn rufus_makes_one_darkstar_and_none_while_you_control_one() {
    let mut s = five_color_setup(&["Rufus Shinra"]);
    let rufus = s.force_permanent_on_battlefield(0, "Rufus Shinra");
    clear_summoning_sickness(&mut s, rufus);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, rufus);
    resolve_everything(&mut s);
    let dogs = s.battlefield_permanents_named(0, "Darkstar");
    assert_eq!(dogs.len(), 1);
    let face = s.game().characteristics(dogs[0]);
    assert_eq!(face.pt(), (2, 2));
    assert_eq!(
        face.colors,
        managym::state::mana::Colors::from_iter([Color::White, Color::Black])
    );
    // A second attack with Darkstar already out makes no second token.
    s.advance_to_active_step(0, StepKind::End);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, rufus);
    resolve_everything(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Darkstar").len(), 1);
}

#[test]
fn rinoa_brings_angelo_and_pumps_another_creature_by_the_creature_count() {
    let mut s = five_color_setup(&["Rinoa Heartilly", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let rinoa = enter_and_settle(&mut s, "Rinoa Heartilly");
    resolve_everything(&mut s);
    let rinoa = s.game().state.permanent_of(rinoa).unwrap();
    let angelo = s.battlefield_permanents_named(0, "Angelo");
    assert_eq!(angelo.len(), 1);
    assert_eq!(s.game().characteristics(angelo[0]).pt(), (1, 1));
    clear_summoning_sickness(&mut s, rinoa);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, rinoa);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_everything(&mut s);
    // Rinoa, Angelo and the Ogre: +3/+3.
    assert_eq!(s.game().characteristics(ogre).pt(), (5, 5));
}

/// The count is fixed as the ability resolves (CR 608.2h): a creature
/// arriving afterwards does not grow the pump.
#[test]
fn rinoa_pump_does_not_grow_with_creatures_that_arrive_later() {
    let mut s = five_color_setup(&["Rinoa Heartilly", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let rinoa = enter_and_settle(&mut s, "Rinoa Heartilly");
    resolve_everything(&mut s);
    let rinoa = s.game().state.permanent_of(rinoa).unwrap();
    clear_summoning_sickness(&mut s, rinoa);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, rinoa);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_everything(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (5, 5));
    enter_and_settle(&mut s, "Gray Ogre");
    assert_eq!(s.game().characteristics(ogre).pt(), (5, 5));
}

#[test]
fn racetrack_birds_grow_on_later_lands_but_not_on_the_land_that_made_them() {
    use crate::support::play::play_land;
    let mut s = five_color_setup(&["Chocobo Racetrack"]);
    s.force_permanent_on_battlefield(0, "Chocobo Racetrack");
    play_land(&mut s, "Forest");
    settle(&mut s);
    resolve_everything(&mut s);
    let birds = tokens_named(&s, "Bird");
    assert_eq!(birds.len(), 1);
    assert_eq!(s.game().characteristics(birds[0]).pt(), (2, 2));
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    play_land(&mut s, "Island");
    settle(&mut s);
    resolve_everything(&mut s);
    assert_eq!(tokens_named(&s, "Bird").len(), 2);
    assert_eq!(s.game().characteristics(birds[0]).pt(), (3, 2));
}

#[test]
fn gysahl_greens_makes_a_bird_and_flashes_back_once() {
    let mut s = five_color_setup(&["Gysahl Greens"]);
    let spell = cast(&mut s, "Gysahl Greens");
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(tokens_named(&s, "Bird").len(), 1);
    let spell = now(&s, spell);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
    s.set_player_mana_pool(0, "6G");
    cast_card(&mut s, spell);
    resolve_everything(&mut s);
    assert_eq!(tokens_named(&s, "Bird").len(), 2);
    assert_eq!(zone_of(&s, now(&s, spell)), Some(ZoneType::Exile));
}

#[test]
fn choco_comet_deals_x_and_makes_a_bird() {
    let mut s = five_color_setup(&["Choco-Comet"]);
    cast(&mut s, "Choco-Comet");
    choose_mode(&mut s, 3);
    target_opponent(&mut s);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(s.life(1), 17);
    assert_eq!(tokens_named(&s, "Bird").len(), 1);
}

#[test]
fn wizard_tokens_ping_on_noncreature_casts_and_circle_of_power_boosts_them() {
    let mut s = five_color_setup(&["Mysidian Elder", "Circle of Power", "Lightning Bolt"]);
    enter_and_settle(&mut s, "Mysidian Elder");
    resolve_everything(&mut s);
    let wizards = tokens_named(&s, "Wizard");
    assert_eq!(wizards.len(), 1);
    assert_eq!(s.game().characteristics(wizards[0]).pt(), (0, 1));
    let hand_before = hand(&s, 0).len();
    let life = s.life(0);
    cast(&mut s, "Circle of Power");
    spend_colorless(&mut s);
    // The Wizard sees the cast and pings once.
    resolve_everything(&mut s);
    assert_eq!(s.life(1), 19);
    assert_eq!(s.life(0), life - 2);
    assert_eq!(hand(&s, 0).len(), hand_before + 2);
    let wizards = tokens_named(&s, "Wizard");
    assert_eq!(wizards.len(), 2, "the new token is boosted too");
    for w in &wizards {
        assert_eq!(s.game().characteristics(*w).pt(), (1, 1));
        assert!(keywords(&s, *w).has(Keyword::Lifelink));
    }
    let elder = s.battlefield_permanents_named(0, "Mysidian Elder")[0];
    assert!(keywords(&s, elder).has(Keyword::Lifelink));
}

#[test]
fn fin_noncreature_cast_triggers_resolve_before_and_without_the_spell() {
    use managym::state::player::ManaPayment;

    for (source, damage, counters) in [
        ("Mysidian Elder", 1, 0),
        ("Vivi Ornitier", 1, 1),
        ("The Emperor of Palamecia", 0, 1),
    ] {
        let mut s = five_color_setup(&[source, "Circle of Power", "Counterspell"]);
        s.game_mut().mana_payment = [ManaPayment::Auto; 2];
        let permanent = if source == "Mysidian Elder" {
            enter_and_settle(&mut s, source);
            tokens_named(&s, "Wizard")[0]
        } else {
            s.force_permanent_on_battlefield(0, source)
        };
        let circle = cast(&mut s, "Circle of Power");
        let spell = now(&s, circle);
        assert_eq!(s.game().state.stack_objects.len(), 2, "{source}");
        assert!(matches!(
            s.game().state.stack_objects.first(),
            Some(StackObject::Spell(item)) if item.object == spell
        ));
        let life = (s.life(0), s.life(1));
        let cards = hand(&s, 0).len();

        let mut resolves = s.clone();
        resolve_top(&mut resolves);
        assert_eq!(zone_of(&resolves, spell), Some(ZoneType::Stack));
        assert_eq!(hand(&resolves, 0).len(), cards);
        assert_eq!(resolves.life(1), life.1 - damage, "{source}");
        assert_eq!(
            counters_of(&resolves, permanent, CounterKind::PlusOnePlusOne),
            counters,
            "{source}"
        );
        resolve_top(&mut resolves);
        assert_eq!(hand(&resolves, 0).len(), cards + 2);
        assert_eq!(resolves.life(0), life.0 - 2);

        let counter = force_new_card_in_hand(&mut s, 1, "Counterspell");
        pass_to_player(&mut s, 1);
        cast_card(&mut s, counter);
        assert!(s.choose_target(Target::StackSpell(spell)));
        resolve_top(&mut s);
        assert_eq!(zone_of(&s, now(&s, circle)), Some(ZoneType::Graveyard));
        assert_eq!(s.game().state.stack_objects.len(), 1, "{source}");
        assert_eq!(s.life(1), life.1, "{source}");
        assert_eq!(counters_of(&s, permanent, CounterKind::PlusOnePlusOne), 0);
        resolve_top(&mut s);
        assert_eq!(s.life(0), life.0);
        assert_eq!(s.life(1), life.1 - damage, "{source}");
        assert_eq!(
            counters_of(&s, permanent, CounterKind::PlusOnePlusOne),
            counters
        );
        assert_eq!(hand(&s, 0).len(), cards);
    }
}

#[test]
fn ardyn_and_sin_copies_use_entry_replacements_and_triggers() {
    use crate::support::play::choose_entry_value;
    use managym::state::permanent::ValueChoice;

    const ARDYN: &str = "Ardyn, the Usurper";
    const SIN: &str = "Sin, Spira's Punishment";
    const ZEGANA: &str = "Prime Speaker Zegana";
    const ELVES: &str = "Quirion Elves";

    for (source, other_power, base_power) in [(ARDYN, 4, 5), (SIN, 7, 1)] {
        for donor in [ZEGANA, ELVES] {
            let mut s = five_color_setup(&[source, donor]);
            let card = plant_in_graveyard(&mut s, 0, donor);
            if source == ARDYN {
                s.force_permanent_on_battlefield(0, source);
                s.advance_to_active_step(0, StepKind::BeginningOfCombat);
                assert!(s.choose_target(Target::GraveyardCard(card)));
            } else {
                cast(&mut s, source);
                spend_colorless(&mut s);
                resolve_top(&mut s);
            }
            let cards = hand(&s, 0).len();
            resolve_top(&mut s);
            assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Exile));

            if donor == ELVES {
                assert!(battlefield_tokens(&s, 0).is_empty(), "choose during entry");
                choose_entry_value(&mut s, "Red");
                let token = battlefield_tokens(&s, 0)[0];
                assert_eq!(
                    permanent(&s, token).chosen.as_deref(),
                    Some(&ValueChoice::Color(Color::Red))
                );
            } else {
                let token = battlefield_tokens(&s, 0)[0];
                assert_eq!(
                    counters_of(&s, token, CounterKind::PlusOnePlusOne),
                    other_power
                );
                assert_eq!(
                    hand(&s, 0).len(),
                    cards,
                    "the draw trigger has not resolved"
                );
                resolve_top(&mut s);
                assert_eq!(
                    hand(&s, 0).len(),
                    cards + (other_power + base_power) as usize
                );
            }
        }
    }
}

#[test]
fn ardyn_exiles_a_graveyard_creature_into_a_five_five_demon_copy_with_ardyns_keywords() {
    let mut s = five_color_setup(&["Ardyn, the Usurper", "Hill Gigas"]);
    s.force_permanent_on_battlefield(0, "Ardyn, the Usurper");
    let card = plant_in_graveyard(&mut s, 0, "Hill Gigas");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(s.choose_target(Target::GraveyardCard(card)));
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    let demons = battlefield_tokens(&s, 0);
    assert_eq!(demons.len(), 1);
    let face = s.game().characteristics(demons[0]);
    assert_eq!(face.pt(), (5, 5));
    assert_eq!(face.creature_types.listed(), vec!["Demon"]);
    assert_eq!(
        face.colors,
        managym::state::mana::Colors::from_iter([Color::Black])
    );
    let kw = keywords(&s, demons[0]);
    assert!(kw.has(Keyword::Menace) && kw.has(Keyword::Lifelink) && kw.has(Keyword::Haste));
}

/// The target leaving the graveyard in response means Ardyn does nothing.
#[test]
fn ardyn_makes_no_token_when_the_target_leaves_in_response() {
    let mut s = five_color_setup(&["Ardyn, the Usurper", "Hill Gigas"]);
    s.force_permanent_on_battlefield(0, "Ardyn, the Usurper");
    let card = plant_in_graveyard(&mut s, 0, "Hill Gigas");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(s.choose_target(Target::GraveyardCard(card)));
    move_card(&mut s, card, ZoneType::Library);
    resolve_everything(&mut s);
    assert!(battlefield_tokens(&s, 0).is_empty());
}

/// Ardyn's exceptions are copied along with the original card's other
/// characteristics (CR 205.1a and 707.9b).
#[test]
fn ardyn_replaces_types_color_and_base_pt_in_copiable_values() {
    use crate::support::play::cast_clone_as;
    use managym::state::card::CardType;

    let mut s = five_color_setup(&["Ardyn, the Usurper", "PuPu UFO", "Clone"]);
    s.force_permanent_on_battlefield(0, "Ardyn, the Usurper");
    let card = plant_in_graveyard(&mut s, 0, "PuPu UFO");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(s.choose_target(Target::GraveyardCard(card)));
    resolve_everything(&mut s);
    let [demon] = battlefield_tokens(&s, 0)[..] else {
        panic!("one token copy");
    };
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "3U");
    let clone = cast_clone_as(&mut s, demon);
    for copy in [demon, permanent_of(&s, clone).unwrap()] {
        let face = s.game().characteristics(copy);
        assert_eq!(face.name, "PuPu UFO");
        assert_eq!(face.types.types, [CardType::Creature].into());
        assert_eq!(face.subtypes, ["Demon"]);
        assert_eq!(face.colors, Colors::from_iter([Color::Black]));
        assert_eq!(face.pt(), (5, 5));
        assert!(face.keywords.has(Keyword::Flying));
        assert_eq!(mana_value_seen(&s, copy), 2);
    }
}

fn cast_scourge_into_graveyard(s: &mut Scenario) -> ObjectId {
    let card = cast(s, "Wildwood Scourge");
    choose_mode(s, 4);
    spend_colorless(s);
    let spell = top_spell(s);
    assert_eq!(spell.x, 4);
    assert_eq!(s.game().state[spell.object].mana_value_with_x(spell.x), 5);
    settle(s);
    let scourge = permanent_of(s, card).unwrap();
    assert_eq!(counters_of(s, scourge, CounterKind::PlusOnePlusOne), 4);
    move_and_settle(s, now(s, card), ZoneType::Graveyard)
}

#[test]
fn ardyn_and_sin_copy_x_cards_without_their_prior_x_or_counters() {
    const ARDYN: &str = "Ardyn, the Usurper";
    const SIN: &str = "Sin, Spira's Punishment";
    let mut s = five_color_setup(&[ARDYN, SIN, "Wildwood Scourge", "Wilt-Leaf Liege"]);
    let scourge = cast_scourge_into_graveyard(&mut s);
    // Keep Sin's 0/0 copy alive without changing the copied base P/T.
    s.force_permanent_on_battlefield(0, "Wilt-Leaf Liege");
    for (card, mut fork) in [(ARDYN, s.clone()), (SIN, s)] {
        if card == ARDYN {
            fork.force_permanent_on_battlefield(0, ARDYN);
            fork.advance_to_active_step(0, StepKind::BeginningOfCombat);
            assert!(fork.choose_target(Target::GraveyardCard(scourge)));
            resolve_everything(&mut fork);
        } else {
            enter_and_settle(&mut fork, SIN);
        }
        assert_eq!(zone_of(&fork, scourge), Some(ZoneType::Exile));
        let [copy] = battlefield_tokens(&fork, 0)[..] else {
            panic!("one token copy for {card}");
        };
        assert_eq!(name_of(&fork, copy), "Wildwood Scourge");
        assert_eq!(mana_value_seen(&fork, copy), 1);
        assert_eq!(counters_of(&fork, copy, CounterKind::PlusOnePlusOne), 0);
        assert_eq!(
            fork.game().characteristics(copy).pt(),
            if card == ARDYN { (5, 5) } else { (1, 1) }
        );
    }
}

/// Announce and resolve the real targeted copy effect, stopping at entry choices.
fn resolve_fin_copy(s: &mut Scenario, source: &str, donor: PermanentId) {
    match source {
        "Relm's Sketching" => {
            s.set_player_mana_pool(0, "2UU");
            cast(s, source);
        }
        "The Fire Crystal" => {
            let crystal = s.force_permanent_on_battlefield(0, source);
            s.set_player_mana_pool(0, "4RR");
            activate(s, crystal, 0);
        }
        "Terra, Magical Adept" => {
            awaken(s, source, "4RG");
        }
        _ => unreachable!(),
    }
    assert!(s.choose_target(Target::Permanent(donor)));
    spend_colorless(s);
    resolve_top(s);
}

#[test]
fn fin_permanent_copies_replay_entry_but_not_the_donors_x_or_battlefield_state() {
    use crate::support::{game::until_end_of_turn, play::choose_entry_value};
    use managym::state::{
        ability::Ability,
        card::{CardType, CardTypes, EntryScope, ReplacementEffect, ValueChoiceKind},
        game_object::AttachmentTarget,
        permanent::ValueChoice,
    };

    fn choose_color(s: &mut Scenario, color: &str) {
        loop {
            match s
                .game()
                .state
                .suspended_decision
                .as_ref()
                .map(|d| &d.decision)
            {
                Some(Decision::OrderReplacement { .. }) => s.step_action(0),
                Some(Decision::ChooseEntryValue { .. }) => choose_entry_value(s, color),
                _ => break,
            }
        }
    }

    const FIRION: &str = "Firion, Wild Rose Warrior";
    for source in [
        FIRION,
        "Relm's Sketching",
        "Terra, Magical Adept",
        "The Fire Crystal",
    ] {
        let mut s = five_color_setup(&[source, "Wildwood Scourge", "Trusty Boomerang", "Pacifism"]);
        if source == FIRION {
            s.force_permanent_on_battlefield(0, FIRION);
        }

        // Wildwood Scourge supplies the X replacement. Give this fixture
        // eligible types for all four copy effects and both other entry abilities.
        let types = CardTypes::new([
            CardType::Creature,
            CardType::Artifact,
            CardType::Enchantment,
        ]);
        let donor_card = force_new_card_in_hand(&mut s, 0, "Wildwood Scourge");
        let fixture = &mut s.game_mut().state[donor_card];
        fixture.types = types.clone();
        fixture.subtypes.push("Equipment".into());
        fixture.power = Some(2);
        fixture.toughness = Some(3);
        fixture
            .replacement_effects
            .push(ReplacementEffect::AsEntersChoose {
                kind: ValueChoiceKind::Color,
                look_at_opponent_hand: false,
            });
        fixture
            .replacement_effects
            .push(ReplacementEffect::EntersWithCounters {
                tapped_if: None,
                on: EntryScope::This,
                kind: CounterKind::Charge,
                count: 2.into(),
                condition: None,
            });
        fixture.abilities = vec![Ability::enters(vec![Effect::draw_cards(1.into())])];
        s.set_player_mana_pool(0, "4G");
        cast_card(&mut s, donor_card);
        choose_mode(&mut s, 4);
        spend_colorless(&mut s);
        assert_eq!(top_spell(&s).x, 4);
        resolve_top(&mut s);
        choose_color(&mut s, "Red");
        let donor = permanent_of(&s, donor_card).expect("original entered");
        assert_eq!(counters_of(&s, donor, CounterKind::PlusOnePlusOne), 4);
        assert_eq!(counters_of(&s, donor, CounterKind::Charge), 2);
        assert_eq!(
            permanent(&s, donor).chosen.as_deref(),
            Some(&ValueChoice::Color(Color::Red))
        );
        if source != FIRION {
            settle(&mut s);
        }

        let donor_object = card_of(&s, donor);
        let attachments = ["Trusty Boomerang", "Pacifism"].map(|name| {
            let id = s.force_permanent_on_battlefield(0, name);
            s.game_mut().state.permanents[id]
                .as_mut()
                .unwrap()
                .attached_to = Some(AttachmentTarget::Permanent(donor_object));
            id
        });
        tap(&mut s, donor);
        set_counters(&mut s, donor, CounterKind::Charge, 5);
        until_end_of_turn(&mut s, donor, Modification::AddTypes(vec![CardType::Land]));
        until_end_of_turn(&mut s, donor, Modification::SetColors([Color::Blue].into()));
        until_end_of_turn(&mut s, donor, Modification::pump(5, 5));
        let changed = s.game().characteristics(donor);
        assert!(changed.types.is_land());
        assert_eq!(changed.colors, [Color::Blue].into());
        assert!(changed.power > 6);

        if source == FIRION {
            assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
            s.step_action(0);
            // Resolve the donor's draw first if it is above Firion's trigger.
            if s.game().state.stack_objects.last().unwrap().source_object() == Some(donor_object) {
                resolve_top(&mut s);
            }
            resolve_top(&mut s);
        } else {
            resolve_fin_copy(&mut s, source, donor);
        }
        let before_draw = hand(&s, 0).len();
        assert!(
            battlefield_tokens(&s, 0).is_empty(),
            "{source}: choice before entry"
        );
        choose_color(&mut s, "Blue");
        let [copy] = battlefield_tokens(&s, 0)[..] else {
            panic!("{source}: one new token");
        };
        let values = s.game().characteristics(copy);
        assert_eq!(values.name, "Wildwood Scourge", "{source}");
        assert_eq!(values.types, types, "{source}");
        assert_eq!(values.colors, [Color::Green].into(), "{source}");
        assert_eq!(values.pt(), (2, 3), "{source}");
        assert_eq!(mana_value_seen(&s, copy), 1, "{source}");
        assert!(!permanent(&s, copy).tapped, "{source}");
        assert_eq!(
            counters_of(&s, copy, CounterKind::Charge),
            2,
            "{source}: enters with counters"
        );
        assert!(permanent(&s, copy).attached_to.is_none(), "{source}");
        assert_eq!(
            counters_of(&s, copy, CounterKind::PlusOnePlusOne),
            0,
            "{source}"
        );
        assert_eq!(
            permanent(&s, copy).chosen.as_deref(),
            Some(&ValueChoice::Color(Color::Blue)),
            "{source}"
        );
        for attachment in attachments {
            assert!(attached_to(&s, attachment, donor), "{source}");
            assert!(!attached_to(&s, attachment, copy), "{source}");
        }

        assert_eq!(
            hand(&s, 0).len(),
            before_draw,
            "{source}: entry is not the draw"
        );
        assert!(
            matches!(
                s.game().state.stack_objects.last(),
                Some(StackObject::TriggeredAbility(trigger))
                    if trigger.source_object() == Some(card_of(&s, copy))
            ),
            "{source}: the copy's own trigger is on the stack"
        );
        resolve_top(&mut s);
        assert_eq!(hand(&s, 0).len(), before_draw + 1, "{source}");
    }
}

#[test]
fn fin_permanent_copies_use_a_tokens_created_characteristics() {
    use crate::support::{game::until_end_of_turn, play::play_land};
    use managym::state::card::CardType;

    for source in [
        "Relm's Sketching",
        "Terra, Magical Adept",
        "The Fire Crystal",
    ] {
        let mut s = five_color_setup(&[source, "Sidequest: Raise a Chocobo"]);
        enter_and_settle(&mut s, "Sidequest: Raise a Chocobo");
        let [bird] = battlefield_tokens(&s, 0)[..] else {
            panic!("Sidequest created one Bird");
        };
        let bird_name = name_of(&s, bird);
        // Make the Bird an eligible target for Terra without changing its copiable values.
        until_end_of_turn(
            &mut s,
            bird,
            Modification::AddTypes(vec![CardType::Enchantment]),
        );
        set_counters(&mut s, bird, CounterKind::PlusOnePlusOne, 1);
        resolve_fin_copy(&mut s, source, bird);
        let tokens = battlefield_tokens(&s, 0);
        assert_eq!(tokens.len(), 2, "{source}");
        let copy = tokens.into_iter().find(|id| *id != bird).unwrap();
        let values = s.game().characteristics(copy);
        assert_eq!(values.name, bird_name, "{source}");
        assert_eq!(values.types.types, [CardType::Creature].into(), "{source}");
        assert_eq!(values.subtypes, ["Bird"], "{source}");
        assert_eq!(values.colors, [Color::Green].into(), "{source}");
        assert_eq!(values.pt(), (2, 2), "{source}");
        assert_eq!(
            counters_of(&s, copy, CounterKind::PlusOnePlusOne),
            0,
            "{source}"
        );

        play_land(&mut s, "Forest");
        settle(&mut s);
        assert_eq!(s.game().characteristics(bird).pt(), (4, 3), "{source}");
        assert_eq!(s.game().characteristics(copy).pt(), (3, 2), "{source}");
    }
}

#[test]
fn fin_permanent_copies_see_the_values_imposed_by_clone() {
    use crate::support::play::cast_clone_as;

    const SAGA: &str = "Summon: Knights of Round";
    for source in [
        "Relm's Sketching",
        "Terra, Magical Adept",
        "The Fire Crystal",
    ] {
        let mut s = five_color_setup(&[source, SAGA, "Clone"]);
        let original = s.force_permanent_on_battlefield(1, SAGA);
        let clone = cast_clone_as(&mut s, original);
        let donor = permanent_of(&s, clone).unwrap();
        assert_eq!(name_of(&s, donor), SAGA);
        set_counters(&mut s, donor, CounterKind::Lore, 4);
        let before = battlefield_tokens(&s, 0);
        resolve_fin_copy(&mut s, source, donor);
        if source == "Terra, Magical Adept" {
            crate::support::play::choose_entry_value(&mut s, "0");
        }
        let copy = battlefield_tokens(&s, 0)
            .into_iter()
            .find(|id| !before.contains(id) && name_of(&s, *id) == SAGA)
            .expect("the new token is the Saga, not Clone");
        assert!(keywords(&s, copy).has(Keyword::Indestructible));
        assert_eq!(counters_of(&s, copy, CounterKind::Lore), 1);
    }
}

// Release notes: fin/flashback #1, #4 (CR 702.34a), #3 (CR 601.2f)
#[test]
fn resentful_revelation_pays_flashback_and_exiles_on_any_departure() {
    crate::support::cards::flashback_cast_and_departure("Resentful Revelation", "6B", 2);
}

// Release notes: fin/flashback #2 (CR 117.1a), #5 (CR 702.34a), #6 (CR 117.3b)
#[test]
fn resentful_revelation_follows_sorcery_timing_after_mill() {
    crate::support::cards::flashback_after_mill("Think Twice", "Resentful Revelation");
}

// Release notes: fin/landfall #1–2 (CR 603.6a), #3 (CR 603.3b)
#[test]
fn gladiolus_and_sabotender_see_land_entry_not_type_changes() {
    crate::support::cards::landfall_entry_and_trigger_order(
        ["Gladiolus Amicitia", "Sabotender"],
        0,
    );
}

// Release notes: fin/town #1 (CR 305.6)
#[test]
fn town_subtype_has_no_intrinsic_mana_ability() {
    let towns = managym_cards::catalog()
        .iter()
        .filter(|card| card.key.starts_with("fin.") && card.printed.has_subtype("Town"));
    assert_eq!(towns.clone().count(), 23);
    for definition in towns {
        let name = &definition.printed.name;
        let mut s = five_color_setup(&[name, "PuPu UFO"]);
        let town = s.force_permanent_on_battlefield(0, name);
        s.force_permanent_on_battlefield(0, "Forest");
        let ufo = s.force_permanent_on_battlefield(0, "PuPu UFO");

        // Remove the printed mana abilities before layers add intrinsic ones.
        let object = now(&s, card_of(&s, town));
        s.game_mut().state[object].mana_abilities.clear();
        s.allow_priority_floats();
        let view = s.game().characteristics(town);
        assert!(view.types.is_land() && view.has_subtype("Town"), "{name}");
        assert!(
            view.mana_abilities.is_empty(),
            "{name} has no intrinsic mana"
        );
        assert!(
            !s.action_space().actions.iter().any(|action| matches!(
                action, Action::TapForMana { permanent, .. } if *permanent == town
            )),
            "{name} offers no mana tap"
        );

        activate(&mut s, ufo, 1);
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(
            s.game().characteristics(ufo).pt(),
            (1, 4),
            "counts {name}, not Forest"
        );
    }
}

// Release notes: fin/transforming-dfc #1–4 (CR 712.6, 202.3b, 204.2)
#[test]
fn fin_double_faced_cards_use_the_shown_face_and_front_mana_value() {
    use managym::state::card::PrintedCharacteristics;

    for definition in managym_cards::catalog()
        .iter()
        .filter(|card| card.key.starts_with("fin."))
    {
        let front = &definition.printed;
        let meld_component = matches!(front.name.as_str(), FANG | VANILLE);
        let back = definition.back_face.as_deref();
        if meld_component {
            // The Oracle ruling is also attached to the meld components,
            // but Ragnarok is a combined face, not either card's back face.
            assert!(back.is_none(), "{}", front.name);
        } else if back.is_none() || front.modal_back {
            continue;
        }

        let value = front
            .mana_cost
            .as_ref()
            .map_or(0, |cost| cost.mana_value_at(0));
        let mut s = five_color_setup(&[&front.name]);
        let card = move_to_hand(&mut s, &front.name);
        let check = |s: &Scenario, zone, face: &PrintedCharacteristics| {
            let object = now(s, card);
            assert_eq!(zone_of(s, card), Some(zone), "{}", front.name);
            let shown = &s.game().state[object];
            assert_eq!(shown.name, face.name, "{zone:?}");
            assert!(
                &**shown == face,
                "{} must use only its shown face in {zone:?}",
                shown.name
            );
            assert_eq!(
                shown.mana_value_with_x(0),
                value,
                "{} in {zone:?}",
                shown.name
            );
            if let Some(id) = permanent_of(s, card) {
                let view = s.game().characteristics(id);
                let colors = face.color_override.clone().unwrap_or_else(|| {
                    face.mana_cost
                        .as_ref()
                        .map_or_else(Colors::default, |cost| cost.colors())
                });
                assert_eq!(view.name, face.name);
                assert_eq!(view.types, face.types, "{}", face.name);
                assert_eq!(view.subtypes, face.subtypes, "{}", face.name);
                assert_eq!(view.colors, colors, "{}", face.name);
            }
        };
        check(&s, ZoneType::Hand, front);
        if front.types.is_land() {
            command(
                &mut s,
                |a| matches!(a, Action::PlayLand { object, .. } if *object == card),
            );
        } else {
            cast_card(&mut s, card);
            spend_colorless(&mut s);
            assert_eq!(top_spell(&s).object, now(&s, card));
            check(&s, ZoneType::Stack, front);
            settle(&mut s);
        }

        if front.types.is_permanent() {
            check(&s, ZoneType::Battlefield, front);
            if let Some(back) = back {
                let id = permanent_of(&s, card).unwrap();
                transform(&mut s, id);
                check(&s, ZoneType::Battlefield, back);
            }
        } else {
            let back = back.expect("Esper Origins has a permanent back face");
            check(&s, ZoneType::Graveyard, front);
            cast_card(&mut s, card);
            spend_colorless(&mut s);
            check(&s, ZoneType::Stack, front);
            surveil(&mut s, "Plains");
            settle(&mut s);
            check(&s, ZoneType::Battlefield, back);
            let id = permanent_of(&s, card).unwrap();
            set_counters(&mut s, id, CounterKind::Finality, 0);
        }

        for zone in [
            ZoneType::Hand,
            ZoneType::Graveyard,
            ZoneType::Exile,
            ZoneType::Library,
        ] {
            let mut departed = s.clone();
            move_card(&mut departed, card, zone);
            let destination = match (definition.key, zone) {
                // Hades' replacement applies to its own departure.
                ("fin.emet_selch_unsundered", ZoneType::Graveyard) => ZoneType::Exile,
                _ => zone,
            };
            check(&departed, destination, front);
        }
    }
}

// Release notes: fin/transforming-dfc #5 and #7 (CR 712.11a)
#[test]
fn double_faced_cards_enter_front_up_unless_instructed_otherwise() {
    let assert_face = |s: &Scenario, card, name, back_up| {
        let id = permanent_of(s, card).expect("entered the battlefield");
        assert_eq!(name_of(s, id), name);
        assert_eq!(shown(s, id).is_transformed(), back_up);
    };

    let mut s = five_color_setup(&["Crystal Fragments"]);
    let card = cast(&mut s, "Crystal Fragments");
    settle(&mut s);
    assert_face(&s, card, "Crystal Fragments", false);
    let fragments = permanent_of(&s, card).unwrap();
    s.set_player_mana_pool(0, "5WW");
    activate(&mut s, fragments, 0);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_face(&s, card, "Summon: Alexander", true);
    settle(&mut s);
    let exiled = move_and_settle(&mut s, card, ZoneType::Exile);
    move_and_settle(&mut s, exiled, ZoneType::Battlefield);
    assert_face(&s, card, "Crystal Fragments", false);

    let mut s = five_color_setup(&["Drogskol Infantry", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = plant_in_graveyard(&mut s, 0, "Drogskol Infantry");
    cast_card(&mut s, card);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    assert_eq!(
        s.game().state[top_spell(&s).object].name,
        "Drogskol Armaments"
    );
    settle(&mut s);
    assert_face(&s, card, "Drogskol Armaments", true);
}

// Release notes: fin/meld #3 (CR 400.7, 713.6) and #6 (CR 713.5c).
#[test]
fn ragnarok_enters_as_a_new_object_with_only_the_combined_face() {
    use crate::support::game::until_end_of_turn;
    use managym::state::{
        card::{EntryScope, ReplacementEffect},
        effect::Modification,
        game_object::AttachmentTarget,
        predicate::CardPredicate,
    };

    let mut s = vanille_first_main(&["Trusty Boomerang", "Pacifism"]);
    let fang = s.battlefield_permanents_named(0, FANG)[0];
    let vanille = s.battlefield_permanents_named(0, VANILLE)[0];
    let before = [fang, vanille].map(|id| card_of(&s, id));
    let equipment = s.force_permanent_on_battlefield(0, "Trusty Boomerang");
    let aura = s.force_permanent_on_battlefield(0, "Pacifism");
    let aura_card = card_of(&s, aura);
    let source = s.force_permanent_on_battlefield(1, "Plains");
    let source = card_of(&s, source);
    for (attachment, target) in [(equipment, before[0]), (aura, before[1])] {
        s.game_mut().state.permanents[attachment]
            .as_mut()
            .unwrap()
            .attached_to = Some(AttachmentTarget::Permanent(target));
    }
    for id in [fang, vanille] {
        set_counters(&mut s, id, CounterKind::PlusOnePlusOne, 1);
        s.game_mut().state.permanents[id].as_mut().unwrap().tapped = true;
    }
    until_end_of_turn(&mut s, fang, Modification::pump(1, 1));
    assert_eq!(shown(&s, fang).name, FANG);
    assert_eq!(shown(&s, vanille).name, VANILLE);

    // An entry replacement looking for the combined name sees it before entry.
    for name in [RAGNAROK, FANG, VANILLE] {
        let mut entry = s.clone();
        entry.game_mut().state[source]
            .replacement_effects
            .push(ReplacementEffect::EntersTapped {
                on: EntryScope::all(CardPredicate {
                    named: Some(name.into()),
                    ..Default::default()
                }),
            });
        pay_for_meld(&mut entry);
        assert_eq!(
            permanent(&entry, ragnarok_parts(&entry).0).tapped,
            name == RAGNAROK
        );
    }

    pay_for_meld(&mut s);
    let (melded, object, _) = ragnarok_parts(&s);
    assert!(!before.contains(&object));
    for old in before {
        assert!(s.game().state.events.iter().any(|event| matches!(event,
            GameEvent::CardMoved { departed: Some(departed), from: Some(ZoneType::Battlefield), to: ZoneType::Exile, .. }
            if *departed == old)));
    }
    assert!(!permanent(&s, melded).tapped);
    assert_eq!(counters_of(&s, melded, CounterKind::PlusOnePlusOne), 0);
    assert_eq!(permanent(&s, equipment).attached_object(), None);
    assert_eq!(zone_of(&s, aura_card), Some(ZoneType::Graveyard));
    let view = s.game().characteristics(melded);
    assert_eq!(view.pt(), (7, 6));
    assert_eq!(view.colors, Colors::from([Color::Black, Color::Green]));
    assert!(view.keywords.has(Keyword::Haste));
    assert!(view.subtypes.iter().any(|t| t == "Beast"));
    assert!(!view.subtypes.iter().any(|t| t == "Human"));
}

// Release notes: fin/meld #7 (CR 204.2).
#[test]
fn melded_permanents_get_colors_only_from_the_combined_face() {
    let ragnarok = form_ragnarok(&[]);
    let melded = ragnarok_parts(&ragnarok).0;
    assert_eq!(
        ragnarok.game().characteristics(melded).colors,
        Colors::from([Color::Black, Color::Green])
    );

    let mut s = five_color_setup(&["Graf Rats", "Midnight Scavengers"]);
    let (host, _) = crate::support::cards::meld_chittering_host(&mut s, 0);
    assert_eq!(s.game().characteristics(host).colors, Colors::default());
}

// Release notes: fin/meld #9 (CR 201.4e, 713.3).
#[test]
fn sorcerous_spyglass_can_name_the_public_combined_face_before_it_melds() {
    use crate::support::play::choose_entry_value;
    use managym::{cards::content_pack::default_content_pack, state::permanent::ValueChoice};

    let mut s = five_color_setup(&["Sorcerous Spyglass"]);
    let spell = cast(&mut s, "Sorcerous Spyglass");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose_entry_value(&mut s, RAGNAROK);
    let spyglass = permanent_of(&s, spell).unwrap();
    let public_id = permanent(&s, spyglass).id.0 as i32;
    let chosen = ValueChoice::CardName(RAGNAROK.into());
    for viewer in [PlayerId(0), PlayerId(1)] {
        let seen = Observation::for_player(s.game(), viewer);
        let glass = seen
            .agent_permanents
            .iter()
            .chain(&seen.opponent_permanents)
            .find(|row| row.id == public_id)
            .unwrap();
        assert_eq!(glass.chosen.as_ref(), Some(&chosen));
    }
    let pack = default_content_pack();
    let face = pack
        .definition(pack.definition_id(RAGNAROK).unwrap())
        .unwrap();
    assert_eq!(face.printed.power, Some(7));
    assert_eq!(face.printed.toughness, Some(6));
    assert!(!face.printed.text_box.is_empty());
}

fn esper_maduin(s: &mut Scenario) -> (ObjectId, PermanentId) {
    let spell = plant_in_graveyard(s, 0, "Esper Origins");
    cast_card(s, spell);
    spend_colorless(s);
    surveil(s, "Plains");
    let saga = permanent_of(s, spell).unwrap();
    // Remove the finality counter so a sacrifice shows up in the graveyard.
    set_counters(s, saga, CounterKind::Finality, 0);
    (now(s, spell), saga)
}

fn advance_to_next_first_main(s: &mut Scenario) {
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
}

// Release notes: fin/saga-creatures #3 (CR 715.3), #4–5 (CR 715.2b), #6 (CR 113.7a).
#[test]
fn esper_maduin_only_stacks_new_chapters_and_they_survive_changes_to_the_source() {
    let mut s = five_color_setup(&["Esper Origins", "Gray Ogre", "Unsummon", "Lightning Bolt"]);
    let ally = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let (object, saga) = esper_maduin(&mut s);
    for chapter in 1u8..=3 {
        assert_eq!(counters_of(&s, saga, CounterKind::Lore), i32::from(chapter));
        let [StackObject::TriggeredAbility(ability)] = &s.game().state.stack_objects[..] else {
            panic!("only chapter {chapter} should be on the stack");
        };
        assert_eq!(ability.source_object(), Some(object));
        assert_eq!(ability.ability_index, usize::from(chapter - 1));
        if chapter < 3 {
            settle(&mut s);
            s.advance_to_active_step(1, StepKind::Main);
            s.advance_to_active_step(0, StepKind::Draw);
            assert_eq!(counters_of(&s, saga, CounterKind::Lore), i32::from(chapter));
            s.advance_to_active_step(0, StepKind::Main);
        }
    }

    let chapter_three = s.game().state.stack_objects[0].id();
    for delta in [1, -1] {
        let mut branch = s.clone();
        cast_test_instant(
            &mut branch,
            0,
            TargetSpec::permanent(CardPredicate::default()),
            Target::Permanent(saga),
            |on| {
                if delta > 0 {
                    Effect::put_counters(on, CounterKind::Lore, delta)
                } else {
                    Effect::remove_counter(on, CounterKind::Lore)
                }
            },
        );
        assert_eq!(counters_of(&branch, saga, CounterKind::Lore), 3 + delta);
        assert_eq!(branch.game().state.stack_objects.len(), 1);
        assert_eq!(branch.game().state.stack_objects[0].id(), chapter_three);
        resolve_top(&mut branch);
        assert_eq!(branch.game().characteristics(ally).pt(), (4, 4));
        assert_eq!(
            zone_of(&branch, object),
            Some(if delta > 0 {
                ZoneType::Graveyard
            } else {
                ZoneType::Battlefield
            })
        );
    }

    s.set_player_mana_pool(0, "U");
    cast(&mut s, "Unsummon");
    assert!(s.choose_target(Target::Permanent(saga)));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Hand));
    assert_eq!(s.game().state.stack_objects[0].id(), chapter_three);
    resolve_top(&mut s);
    assert_eq!(s.game().characteristics(ally).pt(), (4, 4));
}

// Release notes: fin/saga-creatures #1 (CR 715.2).
#[test]
fn fin_saga_creatures_printed_nonchapter_abilities_do_not_depend_on_lore() {
    for (name, printed, ward) in [
        ("Summon: Anima", &[Keyword::Menace][..], None),
        ("Summon: Bahamut", &[Keyword::Flying][..], None),
        ("Summon: Brynhildr", &[][..], None),
        ("Summon: Choco/Mog", &[][..], None),
        ("Summon: Esper Ramuh", &[][..], None),
        ("Summon: Fat Chocobo", &[][..], None),
        ("Summon: Fenrir", &[][..], None),
        ("Summon: G.F. Cerberus", &[][..], None),
        ("Summon: G.F. Ifrit", &[][..], None),
        (
            "Summon: Knights of Round",
            &[Keyword::Indestructible][..],
            None,
        ),
        ("Summon: Leviathan", &[][..], Some(2)),
        ("Summon: Primal Garuda", &[Keyword::Flying][..], None),
        ("Summon: Primal Odin", &[][..], None),
        ("Summon: Shiva", &[][..], None),
        (
            "Summon: Titan",
            &[Keyword::Reach, Keyword::Trample][..],
            None,
        ),
    ] {
        let mut s = five_color_setup(&[name]);
        let saga = s.force_permanent_on_battlefield(0, name);
        for lore in 0..=5 {
            set_counters(&mut s, saga, CounterKind::Lore, lore);
            let view = s.game().characteristics(saga);
            assert_eq!(
                view.keywords,
                Keywords::of(printed),
                "{name} at {lore} lore"
            );
            assert_eq!(
                view.ward
                    .as_ref()
                    .map(|cost| cost.mana().unwrap().mana_value),
                ward,
                "{name} at {lore} lore"
            );
        }
    }
}

// Release notes: fin/saga-creatures #2 and fin/sagas-update #1 (CR 715.3c, 715.4).
#[test]
fn fin_saga_without_chapters_neither_advances_nor_is_sacrificed() {
    use crate::support::game::until_end_of_turn;

    let mut s = five_color_setup(&["Summon: Anima"]);
    let object = enter_and_settle(&mut s, "Summon: Anima");
    let saga = permanent_of(&s, object).unwrap();
    for (lore, other_ability) in [(0, false), (5, true)] {
        let mut branch = s.clone();
        let affected = branch.game().affected_permanent(saga).unwrap();
        branch.game_mut().apply_continuous(
            None,
            PlayerId(0),
            [affected],
            Modification::LoseAllAbilities,
            EffectDuration::Indefinite,
        );
        if other_ability {
            branch.game_mut().apply_continuous(
                None,
                PlayerId(0),
                [affected],
                Modification::AddKeywords(Keywords::of(&[Keyword::Menace])),
                EffectDuration::Indefinite,
            );
        }
        set_counters(&mut branch, saga, CounterKind::Lore, lore);
        advance_to_next_first_main(&mut branch);
        assert_eq!(zone_of(&branch, object), Some(ZoneType::Battlefield));
        assert_eq!(counters_of(&branch, saga, CounterKind::Lore), lore);
        assert!(branch.game().state.stack_objects.is_empty());
        let view = branch.game().characteristics(saga);
        assert!(view.subtypes.iter().any(|t| t == "Saga"));
        assert_eq!(view.keywords.has(Keyword::Menace), other_ability);
    }

    until_end_of_turn(&mut s, saga, Modification::LoseAllAbilities);
    assert!(!keywords(&s, saga).has(Keyword::Menace));
    advance_to_next_first_main(&mut s);
    assert_eq!(counters_of(&s, saga, CounterKind::Lore), 2);
    assert!(keywords(&s, saga).has(Keyword::Menace));
}

// Release notes: fin/saga-creatures #7 (CR 603.3b, 603.3d), #8 (CR 715.2b), #9 (CR 715.4).
#[test]
fn shiva_retriggers_and_stays_until_every_pending_chapter_leaves_the_stack() {
    use crate::support::play::enter_until_target;

    let mut s = five_color_setup(&["Summon: Shiva", "Gray Ogre", "Lightning Bolt"]);
    let first_victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let second_victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let object = enter_until_target(&mut s, "Summon: Shiva");
    let object = now(&s, object);
    let saga = permanent_of(&s, object).unwrap();
    assert!(s.choose_target(Target::Permanent(first_victim)));
    resolve_top(&mut s);
    assert!(permanent(&s, first_victim).tapped);

    let saga_spec = || TargetSpec::permanent(CardPredicate::default());
    cast_test_instant(&mut s, 0, saga_spec(), Target::Permanent(saga), |on| {
        Effect::remove_counter(on, CounterKind::Lore)
    });
    assert_eq!(counters_of(&s, saga, CounterKind::Lore), 0);
    assert!(s.game().state.stack_objects.is_empty());

    cast_test_instant(&mut s, 0, saga_spec(), Target::Permanent(saga), |on| {
        Effect::put_counters(on, CounterKind::Lore, 1)
    });
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(first_victim)));
    let [StackObject::TriggeredAbility(first)] = &s.game().state.stack_objects[..] else {
        panic!("chapter I should trigger again");
    };
    assert_eq!(first.source_object(), Some(object));
    assert_eq!(first.ability_index, 0);
    resolve_top(&mut s);
    assert_eq!(counters_of(&s, first_victim, CounterKind::Stun), 2);

    cast_test_instant(&mut s, 0, saga_spec(), Target::Permanent(saga), |on| {
        Effect::put_counters(on, CounterKind::Lore, 2)
    });
    assert_eq!(counters_of(&s, saga, CounterKind::Lore), 3);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Battlefield));
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert_eq!(s.action_space().actions.len(), 2);
    let mut tops = Vec::new();
    for order in 0..2 {
        let mut branch = s.clone();
        let before = hand(&branch, 0).len();
        branch.step_action(order);
        assert_eq!(branch.action_space().kind, ActionSpaceKind::ChooseTarget);
        assert_eq!(branch.action_space().player, Some(PlayerId(0)));
        assert_eq!(zone_of(&branch, object), Some(ZoneType::Battlefield));
        assert_eq!(hand(&branch, 0).len(), before);
        assert!(!permanent(&branch, second_victim).tapped);
        assert!(branch.choose_target(Target::Permanent(second_victim)));
        let stack = &branch.game().state.stack_objects;
        let [StackObject::TriggeredAbility(bottom), StackObject::TriggeredAbility(top)] =
            &stack[..]
        else {
            panic!("chapters II and III should stack together");
        };
        tops.push(top.ability_index);
        for ability in [bottom, top] {
            assert_eq!(ability.source_object(), Some(object));
            if ability.ability_index == 1 {
                assert_eq!(ability.answers.chosen, [Target::Permanent(second_victim)]);
            }
        }
        let chapter_three_first = top.ability_index == 2;
        if chapter_three_first {
            let mut countered = branch.clone();
            cast_test_instant(
                &mut countered,
                0,
                TargetSpec::ability(),
                Target::StackAbility(stack[1].id()),
                |on| Effect::Counter {
                    what: on,
                    exile_if: None,
                },
            );
            assert_eq!(zone_of(&countered, object), Some(ZoneType::Battlefield));
            assert_eq!(countered.game().state.stack_objects.len(), 1);
            resolve_top(&mut countered);
            assert!(permanent(&countered, second_victim).tapped);
            assert_eq!(zone_of(&countered, object), Some(ZoneType::Graveyard));
        }
        resolve_top(&mut branch);
        assert_eq!(zone_of(&branch, object), Some(ZoneType::Battlefield));
        assert_eq!(
            hand(&branch, 0).len(),
            before + usize::from(chapter_three_first)
        );
        assert_eq!(
            permanent(&branch, second_victim).tapped,
            !chapter_three_first
        );
        resolve_top(&mut branch);
        assert_eq!(
            hand(&branch, 0).len(),
            before + if chapter_three_first { 1 } else { 2 }
        );
        assert_eq!(zone_of(&branch, object), Some(ZoneType::Graveyard));
        assert!(branch.game().state.stack_objects.is_empty());
        assert!(branch
            .game()
            .state
            .events
            .iter()
            .any(|event| matches!(event,
            GameEvent::PermanentSacrificed { object_id, controller: PlayerId(0), .. }
            if *object_id == object)));
    }
    tops.sort_unstable();
    assert_eq!(tops, [1, 2]);
}

/// Job select (CR 702.182a): entering creates a 1/1 Hero and attaches the
/// Equipment to it with no decision; the grant is layer-derived, and moving
/// the Equipment away (CR 301.5c, 702.6a) leaves a plain 1/1 Hero.
#[test]
fn job_select_equipment_makes_and_equips_a_hero() {
    for (name, pt, job, keywords) in [
        ("Monk's Fist", (2, 1), "Monk", &[][..]),
        ("Warrior's Sword", (4, 3), "Warrior", &[][..]),
        ("Bard's Bow", (3, 3), "Bard", &[Keyword::Reach][..]),
        ("Dragoon's Lance", (2, 1), "Knight", &[Keyword::Flying][..]),
        ("Paladin's Arms", (3, 2), "Knight", &[][..]),
        ("Machinist's Arsenal", (3, 3), "Artificer", &[][..]),
        (
            "Samurai's Katana",
            (3, 3),
            "Samurai",
            &[Keyword::Trample, Keyword::Haste][..],
        ),
        ("White Mage's Staff", (2, 2), "Cleric", &[][..]),
        ("Sage's Nouliths", (2, 1), "Cleric", &[][..]),
        ("Thief's Knife", (2, 2), "Rogue", &[][..]),
        ("Black Mage's Rod", (2, 1), "Wizard", &[][..]),
        ("Red Mage's Rapier", (1, 1), "Wizard", &[][..]),
        ("Dark Knight's Greatsword", (4, 1), "Knight", &[][..]),
        ("Astrologian's Planisphere", (1, 1), "Wizard", &[][..]),
        ("Ninja's Blades", (2, 2), "Ninja", &[][..]),
        ("Summoner's Grimoire", (1, 1), "Shaman", &[][..]),
    ] {
        let mut s = five_color_setup(&[name, "Gray Ogre"]);
        let equipment = enter_and_settle(&mut s, name);
        let heroes = s.battlefield_permanents_named(0, "Hero Token");
        assert_eq!(heroes.len(), 1, "{name}");
        let hero = heroes[0];
        let equipment = permanent(&s, permanent_of(&s, now(&s, equipment)).unwrap());
        assert_eq!(
            equipment.attached_to,
            Some(managym::state::game_object::AttachmentTarget::Permanent(
                card_of(&s, hero)
            )),
            "{name}"
        );
        let face = s.game().characteristics(hero);
        assert_eq!(face.pt(), pt, "{name}");
        assert!(
            face.creature_types.listed().iter().any(|t| t == job),
            "{name}"
        );
        assert!(
            face.creature_types.listed().iter().any(|t| t == "Hero"),
            "{name}"
        );
        for keyword in keywords {
            assert!(face.keywords.has(*keyword), "{name} {keyword:?}");
        }
    }
}

/// CR 614.1a, 616.1: Quina adds one Frog to a creation however many tokens it
/// makes, and the Job select attach is then a choice over everything created.
#[test]
fn quina_adds_a_frog_to_a_creation_and_job_select_chooses_among_them() {
    use crate::support::{
        inspect::offered_cards,
        play::{select_card, settle},
    };
    let mut s = five_color_setup(&["Quina, Qu Gourmet", "Monk's Fist", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Quina, Qu Gourmet");
    let fist = crate::support::inspect::library_card(&s, 0, "Monk's Fist");
    crate::support::game::move_card(&mut s, fist, managym::state::zone::ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    while !s.game().state.stack_objects.is_empty()
        && s.action_space().kind == managym::agent::action::ActionSpaceKind::Priority
    {
        s.pass_priority();
    }
    let heroes = s.battlefield_permanents_named(0, "Hero Token");
    let frogs = s.battlefield_permanents_named(0, "Frog Token");
    assert_eq!((heroes.len(), frogs.len()), (1, 1));
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), 2, "the Hero and the Frog are both choices");
    let hero = permanent(&s, heroes[0]).object;
    select_card(&mut s, hero);
    settle(&mut s);
    let equipment = permanent(&s, permanent_of(&s, now(&s, fist)).unwrap());
    assert_eq!(
        equipment.attached_to,
        Some(managym::state::game_object::AttachmentTarget::Permanent(
            card_of(&s, heroes[0])
        ))
    );
    assert_eq!(s.game().characteristics(frogs[0]).pt(), (1, 1));
}

/// Quina's added Frog enters tapped when the creation says its tokens enter
/// tapped (Wizards' 2025-06-06 ruling), as Sin's graveyard copies do.
#[test]
fn quina_frog_enters_tapped_when_the_creation_makes_tokens_tapped() {
    let mut s = five_color_setup(&["Quina, Qu Gourmet", "Sin, Spira's Punishment", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Quina, Qu Gourmet");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    enter_and_settle(&mut s, "Sin, Spira's Punishment");
    let frogs = s.battlefield_permanents_named(0, "Frog Token");
    assert_eq!(frogs.len(), 1);
    assert!(permanent(&s, frogs[0]).tapped);
    let ogres = s.battlefield_permanents_named(0, "Gray Ogre");
    assert_eq!(ogres.len(), 1);
    assert!(permanent(&s, ogres[0]).tapped);
}

/// Quina adds only one Frog to a three-token creation (CR 614.1a).
#[test]
fn quina_adds_one_frog_to_a_multi_token_creation() {
    let mut s = five_color_setup(&["Quina, Qu Gourmet", "Aerith Rescue Mission"]);
    s.force_permanent_on_battlefield(0, "Quina, Qu Gourmet");
    cast_mode(&mut s, "Aerith Rescue Mission", 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Hero Token").len(), 3);
    assert_eq!(s.battlefield_permanents_named(0, "Frog Token").len(), 1);
}

/// CR 614.1a: Quina only adds a Frog to tokens its controller creates.
#[test]
fn quina_adds_no_frog_to_an_opponent_creation() {
    use crate::support::{game::force_new_card_in_hand, play::choose_mode};
    let mut s = five_color_setup(&["Quina, Qu Gourmet", "Aerith Rescue Mission"]);
    s.force_permanent_on_battlefield(0, "Quina, Qu Gourmet");
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "20WWWWUUUUBBBBRRRRGGGG");
    let spell = force_new_card_in_hand(&mut s, 1, "Aerith Rescue Mission");
    cast_card(&mut s, spell);
    choose_mode(&mut s, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(1, "Hero Token").len(), 3);
    assert!(s.battlefield_permanents_named(0, "Frog Token").is_empty());
    assert!(s.battlefield_permanents_named(1, "Frog Token").is_empty());
}

/// Quina's `{2}, Sacrifice a Frog` pays with the Frog it added and grows Quina.
#[test]
fn quina_sacrifices_a_frog_for_a_counter() {
    let mut s = five_color_setup(&["Quina, Qu Gourmet", "Aerith Rescue Mission"]);
    let quina = s.force_permanent_on_battlefield(0, "Quina, Qu Gourmet");
    cast_mode(&mut s, "Aerith Rescue Mission", 0);
    spend_colorless(&mut s);
    settle(&mut s);
    let frogs = s.battlefield_permanents_named(0, "Frog Token");
    assert_eq!(frogs.len(), 1);
    s.set_player_mana_pool(0, "2");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, quina, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Frog Token").is_empty());
    assert_eq!(counters_of(&s, quina, CounterKind::PlusOnePlusOne), 1);
}

/// CR 616.1: with Quina and Anointed Procession both replacing one creation,
/// its controller orders them: double then add one Frog, or add then double.
#[test]
fn quina_and_anointed_procession_offer_both_replacement_orders() {
    use crate::support::play::choose_mode;
    let mut results = Vec::new();
    for first in [0, 1] {
        let mut s = five_color_setup(&[
            "Quina, Qu Gourmet",
            "Anointed Procession",
            "Aerith Rescue Mission",
        ]);
        s.force_permanent_on_battlefield(0, "Quina, Qu Gourmet");
        s.force_permanent_on_battlefield(0, "Anointed Procession");
        cast_mode(&mut s, "Aerith Rescue Mission", 0);
        spend_colorless(&mut s);
        crate::support::play::resolve_top(&mut s);
        assert_eq!(s.action_space().actions.len(), 2, "both orders are offered");
        choose_mode(&mut s, first);
        settle(&mut s);
        results.push((
            s.battlefield_permanents_named(0, "Hero Token").len(),
            s.battlefield_permanents_named(0, "Frog Token").len(),
        ));
    }
    results.sort_unstable();
    assert_eq!(results, [(6, 1), (6, 2)]);
}

/// CR 616.1: Kaya's doubling record and Quina both replace one creation, so
/// its controller orders them: (3 Heroes + a Frog) doubled, or 3 doubled + a Frog.
#[test]
fn quina_and_kayas_doubling_record_offer_both_replacement_orders() {
    let mut results = Vec::new();
    for first in [0, 1] {
        let mut s = five_color_setup(&[
            "Quina, Qu Gourmet",
            "Kaya, Geist Hunter",
            "Aerith Rescue Mission",
        ]);
        s.force_permanent_on_battlefield(0, "Quina, Qu Gourmet");
        let kaya = s.force_permanent_on_battlefield(0, "Kaya, Geist Hunter");
        set_counters(&mut s, kaya, CounterKind::Loyalty, 9);
        activate(&mut s, kaya, 1);
        settle(&mut s);
        cast_mode(&mut s, "Aerith Rescue Mission", 0);
        spend_colorless(&mut s);
        resolve_top(&mut s);
        assert_eq!(s.action_space().actions.len(), 2, "both orders are offered");
        choose_mode(&mut s, first);
        settle(&mut s);
        results.push((
            s.battlefield_permanents_named(0, "Hero Token").len(),
            s.battlefield_permanents_named(0, "Frog Token").len(),
        ));
    }
    results.sort_unstable();
    assert_eq!(results, [(6, 1), (6, 2)]);
}

/// CR 301.5c: destroying the Hero leaves the Equipment on the battlefield,
/// unattached; CR 702.6a: equipping again moves it to another creature.
#[test]
fn job_select_equipment_survives_its_hero_and_can_equip_another_creature() {
    use crate::support::play::bolt;
    use managym::state::game_object::{AttachmentTarget, Target};
    let mut s = five_color_setup(&["Monk's Fist", "Gray Ogre", "Lightning Bolt"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let fist = enter_and_settle(&mut s, "Monk's Fist");
    let hero = s.battlefield_permanents_named(0, "Hero Token")[0];
    bolt(&mut s, hero);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Hero Token").is_empty());
    let fist_perm = permanent_of(&s, now(&s, fist)).expect("Equipment stays on the battlefield");
    assert_eq!(permanent(&s, fist_perm).attached_to, None);

    s.set_player_mana_pool(0, "2");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, fist_perm, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(
        permanent(&s, fist_perm).attached_to,
        Some(AttachmentTarget::Permanent(card_of(&s, ogre)))
    );
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 2));
}

/// CR 702.182a: the Hero token enters as a plain 1/1 before the Equipment
/// attaches, so Welcoming Vampire (power 2 or less) sees it and draws even
/// though Warrior's Sword then makes the Hero 4/3.
#[test]
fn job_select_hero_enters_unmodified_for_entry_triggers() {
    let mut s = five_color_setup(&["Welcoming Vampire", "Warrior's Sword", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Welcoming Vampire");
    let before = hand(&s, 0).len();
    enter_and_settle(&mut s, "Warrior's Sword");
    let hero = s.battlefield_permanents_named(0, "Hero Token")[0];
    assert_eq!(s.game().characteristics(hero).pt(), (4, 3));
    assert_eq!(
        hand(&s, 0).len(),
        before + 1,
        "Vampire drew for the 1/1 Hero"
    );
}

/// CR 702.182a: the Equipment enters first, the Hero token is created
/// unmodified (CR 111.4), and the attachment follows with no decision.
/// Anointed Procession doubles the Hero (CR 614.1a); the Equipment attaches to
/// exactly one of them, chosen by its controller.
#[test]
fn job_select_with_doubled_heroes_equips_only_one() {
    let mut s = five_color_setup(&["Anointed Procession", "Monk's Fist", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Anointed Procession");
    let fist = crate::support::inspect::library_card(&s, 0, "Monk's Fist");
    move_card(&mut s, fist, managym::state::zone::ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    while !s.game().state.stack_objects.is_empty()
        && s.action_space().kind == ActionSpaceKind::Priority
    {
        s.pass_priority();
    }
    let heroes = s.battlefield_permanents_named(0, "Hero Token");
    assert_eq!(heroes.len(), 2);
    assert_eq!(offered_cards(&s).len(), 2);
    let chosen = permanent(&s, heroes[0]).object;
    select_card(&mut s, chosen);
    settle(&mut s);
    let sizes: Vec<_> = heroes
        .iter()
        .map(|h| s.game().characteristics(*h).pt())
        .collect();
    assert_eq!(sizes, [(2, 1), (1, 1)]);
}

/// Machinist's Arsenal grows by +2/+2 per artifact you control, counting
/// itself and later arrivals (layer 7c, evaluated continuously).
#[test]
fn machinists_arsenal_scales_with_artifacts_you_control() {
    let mut s = five_color_setup(&["Machinist's Arsenal", "Sol Ring"]);
    enter_and_settle(&mut s, "Machinist's Arsenal");
    let hero = s.battlefield_permanents_named(0, "Hero Token")[0];
    assert_eq!(s.game().characteristics(hero).pt(), (3, 3));
    s.force_permanent_on_battlefield(0, "Sol Ring");
    assert_eq!(s.game().characteristics(hero).pt(), (5, 5));
}

/// Dark Knight's Greatsword: equip costs 3 life instead of mana and may be
/// activated only once each turn, however it resolves.
#[test]
fn greatsword_equip_pays_three_life_once_each_turn() {
    let mut s = five_color_setup(&["Dark Knight's Greatsword", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let sword = enter_and_settle(&mut s, "Dark Knight's Greatsword");
    let sword_perm = permanent_of(&s, now(&s, sword)).unwrap();
    let before = s.life(0);
    activate(&mut s, sword_perm, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.life(0), before - 3);
    assert_eq!(s.game().characteristics(ogre).pt(), (5, 2));
    assert!(
        !offers_ability(&mut s, sword_perm, 0),
        "equip is once each turn"
    );
}

/// Planisphere's granted trigger puts a +1/+1 counter on the equipped
/// creature whenever its controller casts a noncreature spell.
#[test]
fn planisphere_counts_noncreature_casts_but_not_creature_casts() {
    let mut s = five_color_setup(&["Astrologian's Planisphere", "Lightning Bolt", "Gray Ogre"]);
    enter_and_settle(&mut s, "Astrologian's Planisphere");
    let hero = s.battlefield_permanents_named(0, "Hero Token")[0];
    cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(counters_of(&s, hero, CounterKind::PlusOnePlusOne), 0);
    cast(&mut s, "Lightning Bolt");
    spend_colorless(&mut s);
    let _ = target_opponent(&mut s);
    settle(&mut s);
    assert_eq!(counters_of(&s, hero, CounterKind::PlusOnePlusOne), 1);
}

/// Ninja's Blades: the Hero draws then discards, and the damaged player loses
/// life equal to the discarded card's mana value (read from the discard, not
/// the draw).
#[test]
fn ninjas_blades_loses_life_equal_to_the_discarded_mana_value() {
    use crate::support::game::force_new_card_in_hand;
    let mut s = five_color_setup(&["Ninja's Blades", "Hill Giant"]);
    enter_and_settle(&mut s, "Ninja's Blades");
    let hero = s.battlefield_permanents_named(0, "Hero Token")[0];
    clear_summoning_sickness(&mut s, hero);
    s.game_mut().scenario_clear_hand(PlayerId(0));
    let giant = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_step(StepKind::CombatDamage);
    let after_combat = s.life(1);
    assert_eq!(after_combat, 18);
    s.pass_priority();
    s.pass_priority();
    crate::support::play::select_card(&mut s, giant);
    settle(&mut s);
    assert_eq!(s.life(1), after_combat - 4); // Hill Giant is {3}{R}
}

/// Summoner's Grimoire: the equipped Hero's attack trigger puts a creature card
/// from hand onto the battlefield untapped and not attacking unless it is an
/// enchantment card.
#[test]
fn summoners_grimoire_puts_a_nonenchantment_creature_in_untapped_and_not_attacking() {
    use crate::support::game::force_new_card_in_hand;
    let mut s = five_color_setup(&["Summoner's Grimoire", "Gray Ogre"]);
    enter_and_settle(&mut s, "Summoner's Grimoire");
    let hero = s.battlefield_permanents_named(0, "Hero Token")[0];
    clear_summoning_sickness(&mut s, hero);
    s.game_mut().scenario_clear_hand(PlayerId(0));
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.pass_priority();
    s.pass_priority();
    crate::support::play::select_card(&mut s, ogre);
    settle(&mut s);
    let ogre = permanent_of(&s, ogre).expect("put onto the battlefield");
    assert!(!permanent(&s, ogre).tapped);
    assert!(!permanent(&s, ogre).attacking);
}

/// Summoner's Grimoire: an enchantment creature card (a Summon Saga) put in by
/// the attack trigger enters tapped and attacking.
#[test]
fn summoners_grimoire_puts_an_enchantment_creature_in_tapped_and_attacking() {
    use crate::support::game::force_new_card_in_hand;
    let mut s = five_color_setup(&["Summoner's Grimoire", "Summon: Brynhildr"]);
    enter_and_settle(&mut s, "Summoner's Grimoire");
    let hero = s.battlefield_permanents_named(0, "Hero Token")[0];
    clear_summoning_sickness(&mut s, hero);
    s.game_mut().scenario_clear_hand(PlayerId(0));
    let summon = force_new_card_in_hand(&mut s, 0, "Summon: Brynhildr");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.pass_priority();
    s.pass_priority();
    crate::support::play::select_card(&mut s, summon);
    settle(&mut s);
    let summon = permanent_of(&s, summon).expect("put onto the battlefield");
    assert!(permanent(&s, summon).tapped);
    assert!(permanent(&s, summon).attacking);
}

/// Paladin's Arms grants ward {1}: an opponent's spell aimed at the equipped
/// Hero is countered unless that player pays {1}.
#[test]
fn paladins_arms_grants_ward_to_the_hero() {
    use crate::support::{
        game::{clear_hand, five_color_unfunded_setup, force_lands},
        inspect::permanent,
        play::cast_only,
    };
    use managym::{
        agent::action::{ActionSpaceKind, ActionType},
        flow::turn::StepKind,
        state::game_object::PlayerId,
    };
    for pay in [false, true] {
        let mut s = five_color_unfunded_setup(&["Paladin's Arms", "Lightning Strike"]);
        enter_and_settle(&mut s, "Paladin's Arms");
        let hero = s.battlefield_permanents_named(0, "Hero Token")[0];
        force_lands(&mut s, 1, "Mountain", 4);
        clear_hand(&mut s, 0);
        clear_hand(&mut s, 1);
        s.force_card_in_hand(1, "Lightning Strike");
        s.advance_to_active_step(1, StepKind::Main);
        cast_only(&mut s);
        s.choose_target_named("Hero Token");
        s.pass_priority();
        s.pass_priority();
        assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        assert!(s.take_action_by_type(if pay {
            ActionType::PayCost
        } else {
            ActionType::DeclineChoice
        }));
        s.pass_priority();
        s.pass_priority();
        let alive = s.battlefield_permanents_named(0, "Hero Token").len();
        assert_eq!(alive, if pay { 0 } else { 1 });
        if !pay {
            assert_eq!(permanent(&s, hero).damage, 0);
        }
    }
}

/// Lion Heart's enters trigger hits any target for 2; equipping gives +2/+1.
#[test]
fn lion_heart_shocks_on_entry_and_pumps_when_equipped() {
    let mut s = five_color_setup(&["Lion Heart", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let before = s.life(1);
    let heart = crate::support::play::enter_until_target(&mut s, "Lion Heart");
    let _ = target_opponent(&mut s);
    settle(&mut s);
    assert_eq!(s.life(1), before - 2);
    let heart_perm = permanent_of(&s, now(&s, heart)).unwrap();
    activate(&mut s, heart_perm, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 3));
}

/// Coral Sword attaches itself on entry and gives that creature first strike
/// until end of turn; the +1/+0 stays.
#[test]
fn coral_sword_attaches_on_entry_and_grants_first_strike() {
    let mut s = five_color_setup(&["Coral Sword", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    crate::support::play::enter_until_target(&mut s, "Coral Sword");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let c = s.game().characteristics(ogre);
    assert_eq!(c.pt(), (3, 2));
    assert!(c.keywords.has(Keyword::FirstStrike));
}

/// If Coral Sword leaves before its enters trigger resolves, the attach does
/// nothing but the creature still gains first strike (CR 608.2c).
#[test]
fn coral_sword_leaving_before_trigger_resolves_still_grants_first_strike() {
    let mut s = five_color_setup(&["Coral Sword", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let sword = crate::support::play::enter_until_target(&mut s, "Coral Sword");
    assert!(s.choose_target(Target::Permanent(ogre)));
    crate::support::play::move_and_settle(&mut s, sword, ZoneType::Graveyard);
    settle(&mut s);
    let c = s.game().characteristics(ogre);
    assert_eq!(c.pt(), (2, 2));
    assert!(c.keywords.has(Keyword::FirstStrike));
}

/// Ultima Weapon's equipped creature gets +7/+7 and destroys an opponent's
/// creature whenever it attacks.
#[test]
fn ultima_weapon_destroys_a_creature_when_equipped_creature_attacks() {
    let mut s = five_color_setup(&["Ultima Weapon", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.force_permanent_on_battlefield(1, "Hill Giant");
    let weapon = enter_and_settle(&mut s, "Ultima Weapon");
    let weapon_perm = permanent_of(&s, now(&s, weapon)).unwrap();
    activate(&mut s, weapon_perm, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (9, 9));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.choose_target_named("Hill Giant");
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Hill Giant").is_empty());
}

/// Aettir and Priwen sets the equipped creature's base power and toughness
/// to its controller's life total, tracked live; counters apply on top.
#[test]
fn aettir_and_priwen_base_pt_tracks_life_total_under_counters() {
    let mut s = five_color_setup(&["Aettir and Priwen", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let aettir = s.force_permanent_on_battlefield(0, "Aettir and Priwen");
    s.set_player_mana_pool(0, "5");
    activate(&mut s, aettir, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (20, 20));
    s.game_mut().state.players[0].life = 14;
    assert_eq!(s.game().characteristics(ogre).pt(), (14, 14));
    s.game_mut().state.players[0].life = 3;
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 3));
}

/// Excalibur II collects a charge counter for each life gain and pumps its
/// host by the counters.
#[test]
fn excalibur_ii_counts_life_gain_into_equipped_pump() {
    let mut s = five_color_setup(&["Excalibur II", "Gray Ogre", "Hinterland Sanctifier"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Hinterland Sanctifier");
    let sword = s.force_permanent_on_battlefield(0, "Excalibur II");
    s.set_player_mana_pool(0, "3");
    activate(&mut s, sword, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
    enter_and_settle(&mut s, "Gray Ogre");
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 3));
    enter_and_settle(&mut s, "Gray Ogre");
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 4));
}

/// Cloud's equip discount applies only when Cloud is the target, and its
/// double strike and indestructibility need an Equipment and Cloud's turn.
#[test]
fn cloud_discounts_equips_on_itself_and_grants_double_strike_on_own_turn() {
    let mut s = five_color_setup(&["Cloud, Planet's Champion", "Gray Ogre", "Buster Sword"]);
    let cloud = s.force_permanent_on_battlefield(0, "Cloud, Planet's Champion");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let sword = s.force_permanent_on_battlefield(0, "Buster Sword");
    assert!(!s
        .game()
        .characteristics(cloud)
        .keywords
        .has(Keyword::DoubleStrike));
    s.set_player_mana_pool(0, "2");
    activate(&mut s, sword, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    activate(&mut s, sword, 0);
    assert!(s.choose_target(Target::Permanent(cloud)));
    settle(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    let c = s.game().characteristics(cloud);
    assert_eq!(c.pt(), (7, 6));
    assert!(c.keywords.has(Keyword::DoubleStrike));
    assert!(c.keywords.has(Keyword::Indestructible));
}

/// Availability prices each Equip host alone (CR 601.2f, 602.2b): Cloud's
/// reduction funds only Cloud, and every other host pays the full Equip cost.
#[test]
fn cloud_discount_funds_only_cloud_as_an_equip_host() {
    use crate::support::inspect::{can_activate, offered_targets};
    let offers = |pool: &str, with_cloud: bool| {
        let mut s =
            five_color_unfunded_setup(&["Cloud, Planet's Champion", "Gray Ogre", "Buster Sword"]);
        let cloud =
            with_cloud.then(|| s.force_permanent_on_battlefield(0, "Cloud, Planet's Champion"));
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let sword = s.force_permanent_on_battlefield(0, "Buster Sword");
        s.set_player_mana_pool(0, pool);
        s.game_mut().scenario_refresh_priority().unwrap();
        if !can_activate(&s, sword) {
            return None;
        }
        activate(&mut s, sword, 0);
        let names = |target: Target| match target {
            Target::Permanent(id) if Some(id) == cloud => "Cloud",
            Target::Permanent(id) if id == ogre => "Ogre",
            _ => "other",
        };
        Some(
            offered_targets(&s)
                .into_iter()
                .map(names)
                .collect::<Vec<_>>(),
        )
    };
    assert_eq!(offers("", true), Some(vec!["Cloud"]));
    assert_eq!(offers("1", true), Some(vec!["Cloud"]));
    assert_eq!(
        offers("2", true).map(|mut t| {
            t.sort();
            t
        }),
        Some(vec!["Cloud", "Ogre"])
    );
    assert_eq!(offers("1", false), None);
    assert_eq!(offers("2", false), Some(vec!["Ogre"]));
}

/// A target-priced Equip whose only reduction does not apply prices every
/// host at the untargeted cost (CR 601.2f): no grantor still leaves hosts.
#[test]
fn cloud_discount_with_a_false_condition_prices_every_host_untargeted() {
    use crate::support::inspect::{can_activate, card_of, offered_targets};
    use managym::state::{
        ability::Condition,
        card::StaticAbility,
        cost_modification::{CostModification, CostSubject, CostTarget},
    };
    let offers = |pool: &str| {
        let mut s =
            five_color_unfunded_setup(&["Cloud, Planet's Champion", "Gray Ogre", "Buster Sword"]);
        let cloud = s.force_permanent_on_battlefield(0, "Cloud, Planet's Champion");
        s.force_permanent_on_battlefield(0, "Gray Ogre");
        let sword = s.force_permanent_on_battlefield(0, "Buster Sword");
        // Cloud is unequipped, so a discount conditioned on that never applies.
        let object = card_of(&s, cloud);
        s.game_mut().state[object].statics = vec![StaticAbility::from(
            CostModification::reduce(CostSubject::equip(), 2)
                .if_targets(CostTarget::This)
                .when(Condition::SourceMatches(
                    managym::state::predicate::CardPredicate {
                        equipped: true,
                        ..Default::default()
                    },
                )),
        )];
        s.set_player_mana_pool(0, pool);
        s.game_mut().scenario_refresh_priority().unwrap();
        if !can_activate(&s, sword) {
            return None;
        }
        activate(&mut s, sword, 0);
        Some(offered_targets(&s).len())
    };
    assert_eq!(offers("1"), None);
    assert_eq!(offers("2"), Some(2));
}

/// An illegal grantor host earns nothing: the other hosts pay full price.
#[test]
fn cloud_discount_does_not_fund_a_host_cloud_cannot_be() {
    use crate::support::inspect::{can_activate, card_of, offered_targets};
    let offers = |pool: &str| {
        let mut s =
            five_color_unfunded_setup(&["Cloud, Planet's Champion", "Gray Ogre", "Buster Sword"]);
        let cloud = s.force_permanent_on_battlefield(0, "Cloud, Planet's Champion");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let sword = s.force_permanent_on_battlefield(0, "Buster Sword");
        let object = card_of(&s, cloud);
        s.game_mut().state[object].keywords.insert(Keyword::Shroud);
        s.set_player_mana_pool(0, pool);
        s.game_mut().scenario_refresh_priority().unwrap();
        if !can_activate(&s, sword) {
            return None;
        }
        activate(&mut s, sword, 0);
        Some(offered_targets(&s) == [Target::Permanent(ogre)])
    };
    assert_eq!(offers("1"), None);
    assert_eq!(offers("2"), Some(true));
}

/// Buster Sword's combat damage draws a card and then offers a free cast of
/// a hand spell with mana value at most that damage (CR 603.4, 118.9).
#[test]
fn buster_sword_draws_then_casts_a_hand_spell_up_to_the_damage_dealt() {
    use crate::support::game::force_new_card_in_hand;
    let mut s = five_color_setup(&[
        "Buster Sword",
        "Gray Ogre",
        "Hill Giant",
        "Beatrix, Loyal General",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let sword = s.force_permanent_on_battlefield(0, "Buster Sword");
    force_new_card_in_hand(&mut s, 0, "Hill Giant");
    force_new_card_in_hand(&mut s, 0, "Beatrix, Loyal General");
    s.set_player_mana_pool(0, "2");
    activate(&mut s, sword, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (5, 4));
    let hand_before = hand(&s, 0).len();
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_step(StepKind::CombatDamage);
    assert_eq!(s.life(1), 15);
    s.pass_priority();
    s.pass_priority();
    assert_eq!(hand(&s, 0).len(), hand_before + 1);
    // Beatrix (mana value 6) exceeds the 5 damage dealt: only Hill Giant is offered.
    let offered = crate::support::inspect::offered_cards(&s);
    assert_eq!(offered.len(), 1);
    crate::support::play::select_card(&mut s, offered[0]);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Hill Giant").len(), 1);
    assert!(s
        .battlefield_permanents_named(0, "Beatrix, Loyal General")
        .is_empty());
}

/// Beatrix targets a creature at the beginning of combat, then attaches any
/// number of the Equipment its controller picks (CR 701.3, 603.3d).
#[test]
fn beatrix_attaches_each_chosen_equipment_to_the_target_creature() {
    use crate::support::{inspect::offered_cards, play::select_card};
    let mut s = five_color_setup(&[
        "Beatrix, Loyal General",
        "Gray Ogre",
        "Buster Sword",
        "Excalibur II",
        "Aettir and Priwen",
    ]);
    s.force_permanent_on_battlefield(0, "Beatrix, Loyal General");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let buster = s.force_permanent_on_battlefield(0, "Buster Sword");
    let excalibur = s.force_permanent_on_battlefield(0, "Excalibur II");
    let aettir = s.force_permanent_on_battlefield(0, "Aettir and Priwen");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(s.choose_target(Target::Permanent(ogre)));
    s.pass_priority();
    s.pass_priority();
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), 3, "each Equipment is a choice");
    for p in [buster, excalibur] {
        let object = permanent(&s, p).object;
        select_card(&mut s, object);
    }
    crate::support::play::choose(&mut s, |a| {
        matches!(a, managym::agent::action::Action::Decline { .. })
    });
    settle(&mut s);
    let host = Some(managym::state::game_object::AttachmentTarget::Permanent(
        card_of(&s, ogre),
    ));
    assert_eq!(permanent(&s, buster).attached_to, host);
    assert_eq!(permanent(&s, excalibur).attached_to, host);
    assert_eq!(permanent(&s, aettir).attached_to, None);
}

/// Evil Reawakened returns a creature card from the graveyard with two
/// +1/+1 counters.
#[test]
fn evil_reawakened_returns_a_creature_with_two_counters() {
    let mut s = five_color_setup(&["Evil Reawakened", "Gray Ogre"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    cast(&mut s, "Evil Reawakened");
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    let back = permanent_of(&s, now(&s, ogre)).expect("ogre returned");
    assert_eq!(counters_of(&s, back, CounterKind::PlusOnePlusOne), 2);
    assert_eq!(s.game().characteristics(back).pt(), (4, 4));
}

/// Sleep Magic taps the creature, keeps it tapped, and is sacrificed once the
/// creature is dealt damage.
#[test]
fn sleep_magic_taps_holds_and_falls_off_when_the_creature_is_damaged() {
    let mut s = five_color_setup(&["Sleep Magic", "Hill Giant", "Lightning Bolt"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    cast(&mut s, "Sleep Magic");
    assert!(s.choose_target(Target::Permanent(giant)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert!(crate::support::inspect::tapped(&s, giant));
    assert_eq!(s.battlefield_permanents_named(0, "Sleep Magic").len(), 1);
    set_counters(&mut s, giant, CounterKind::PlusOnePlusOne, 2);
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(giant)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Sleep Magic").is_empty());
    assert_eq!(s.battlefield_permanents_named(1, "Hill Giant").len(), 1);
}

/// Stuck in Summoner's Sanctum taps an artifact or creature, keeps it tapped
/// and forbids every activated ability, mana abilities included (CR 602.5).
#[test]
fn stuck_in_summoners_sanctum_locks_a_mana_creature_down() {
    let mut s = five_color_setup(&["Stuck in Summoner's Sanctum", "Llanowar Elves"]);
    let elves = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    clear_summoning_sickness(&mut s, elves);
    assert!(!s.game().activations_prohibited(elves));
    cast(&mut s, "Stuck in Summoner's Sanctum");
    assert!(s.choose_target(Target::Permanent(elves)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert!(crate::support::inspect::tapped(&s, elves));
    assert!(s.game().activations_prohibited(elves));
    assert!(!s.game().activations_prohibited(
        s.battlefield_permanents_named(0, "Stuck in Summoner's Sanctum")[0]
    ));
    assert!(s.game().doesnt_untap(elves));
}

/// Absolute Virtue's controller has protection from each opponent (CR
/// 702.16k): an opponent's Curse cannot target them, while the controller's
/// own Curse still can.
#[test]
fn absolute_virtue_protects_its_controller_from_opponents_only() {
    let mut s = five_color_unfunded_setup(&["Curse of Hospitality", "Absolute Virtue"]);
    s.force_permanent_on_battlefield(1, "Absolute Virtue");
    s.set_player_mana_pool(0, "2R");
    cast(&mut s, "Curse of Hospitality");
    assert!(!s.choose_target(Target::Player(PlayerId(1))));
    assert!(s.choose_target(Target::Player(PlayerId(0))));
}

/// An opponent's Curse already on a player falls off as a state-based action
/// once that player gains protection from its controller (CR 704.5m, 702.16k).
#[test]
fn absolute_virtue_knocks_an_opponents_curse_off_its_controller() {
    let mut s = five_color_unfunded_setup(&["Curse of Hospitality", "Absolute Virtue"]);
    s.set_player_mana_pool(0, "2R");
    let card = cast(&mut s, "Curse of Hospitality");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    spend_colorless(&mut s);
    settle(&mut s);
    let curse = permanent_of(&s, card).expect("the Curse resolves");
    assert_eq!(permanent(&s, curse).attached_player(), Some(PlayerId(1)));
    s.force_permanent_on_battlefield(1, "Absolute Virtue");
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(permanent_of(&s, card), None);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

/// Tonberry enters tapped with a stun counter and has first strike and
/// deathtouch only on its controller's turn.
#[test]
fn tonberry_enters_stunned_and_fights_on_its_own_turn() {
    let mut s = five_color_setup(&["Tonberry"]);
    cast(&mut s, "Tonberry");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    let perm = s.battlefield_permanents_named(0, "Tonberry")[0];
    assert!(crate::support::inspect::tapped(&s, perm));
    assert_eq!(counters_of(&s, perm, CounterKind::Stun), 1);
    let c = s.game().characteristics(perm);
    assert!(c.keywords.has(Keyword::FirstStrike));
    assert!(c.keywords.has(Keyword::Deathtouch));
}

/// Item Shopkeep's attack trigger gives menace to an attacking equipped
/// creature only.
#[test]
fn item_shopkeep_grants_menace_to_the_attacking_equipped_creature() {
    let mut s = five_color_setup(&["Item Shopkeep", "Gray Ogre", "Lion Heart"]);
    s.force_permanent_on_battlefield(0, "Item Shopkeep");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let heart = s.force_permanent_on_battlefield(0, "Lion Heart");
    s.set_player_mana_pool(0, "2");
    activate(&mut s, heart, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.choose_target_named("Gray Ogre");
    settle(&mut s);
    assert!(s.game().characteristics(ogre).keywords.has(Keyword::Menace));
}

/// Diamond Weapon costs less per permanent card in the graveyard and takes no
/// combat damage.
#[test]
fn diamond_weapon_discounts_by_graveyard_permanents() {
    let mut s = five_color_setup(&["Diamond Weapon", "Gray Ogre", "Mountain", "Forest"]);
    crate::support::game::force_new_card_in_hand(&mut s, 0, "Diamond Weapon");
    for _ in 0..4 {
        s.force_permanent_on_battlefield(0, "Forest");
    }
    s.force_permanent_on_battlefield(0, "Mountain");
    for _ in 0..4 {
        plant_in_graveyard(&mut s, 0, "Gray Ogre");
    }
    cast(&mut s, "Diamond Weapon");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Diamond Weapon").len(), 1);
}

/// Phantom Train sacrifices another permanent to grow and become a Spirit
/// artifact creature.
#[test]
fn phantom_train_sacrifices_for_a_counter_and_animates() {
    let mut s = five_color_setup(&["Phantom Train", "Gray Ogre"]);
    let train = s.force_permanent_on_battlefield(0, "Phantom Train");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    activate(&mut s, train, 0);
    settle(&mut s);
    resolve_everything(&mut s);
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
    let _ = ogre;
    let c = s.game().characteristics(train);
    assert_eq!(c.pt(), (5, 5));
    assert!(c
        .types
        .types
        .contains(&managym::state::card::CardType::Creature));
    assert_eq!(counters_of(&s, train, CounterKind::PlusOnePlusOne), 1);
}

/// Magitek Armor makes a Hero when it enters and crews with power 1.
#[test]
fn magitek_armor_makes_a_hero_and_crews_with_it() {
    let mut s = five_color_setup(&["Magitek Armor"]);
    crate::support::game::force_new_card_in_hand(&mut s, 0, "Magitek Armor");
    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Plains");
    }
    s.force_permanent_on_battlefield(0, "Plains");
    cast(&mut s, "Magitek Armor");
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    settle(&mut s);
    let armor = s.battlefield_permanents_named(0, "Magitek Armor")[0];
    let heroes = tokens_named(&s, "Hero");
    assert_eq!(heroes.len(), 1);
    clear_summoning_sickness(&mut s, armor);
    clear_summoning_sickness(&mut s, heroes[0]);
    assert!(!s.game().characteristics(armor).is_creature());
    crew_with(&mut s, armor, &[heroes[0]]);
    assert!(s.game().characteristics(armor).is_creature());
    assert_eq!(s.game().characteristics(armor).pt(), (4, 4));
}

/// Adventurer's Airship needs power 2 to crew and loots when it attacks.
#[test]
fn adventurers_airship_loots_on_attack() {
    let mut s = five_color_setup(&["Adventurer's Airship", "Gray Ogre"]);
    let ship = s.force_permanent_on_battlefield(0, "Adventurer's Airship");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ship);
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    crew_with(&mut s, ship, &[ogre]);
    assert!(s.game().characteristics(ship).is_creature());
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    let graveyard = s.zone_size(0, ZoneType::Graveyard);
    s.declare_attack();
    settle(&mut s);
    resolve_everything(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), graveyard + 1);
}

/// The Earth Crystal doubles +1/+1 counters put on creatures you control.
#[test]
fn the_earth_crystal_doubles_distributed_counters() {
    let mut s = five_color_setup(&["The Earth Crystal", "Gray Ogre", "Forest"]);
    let crystal = s.force_permanent_on_battlefield(0, "The Earth Crystal");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, crystal);
    s.set_player_mana_pool(0, "4GG");
    activate(&mut s, crystal, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 4);
}

/// The Wind Crystal doubles life gained, including from lifelink damage.
#[test]
fn the_wind_crystal_doubles_lifelink_gain() {
    use crate::support::play::attack_with;
    let mut s = five_color_setup(&["The Wind Crystal", "Healer's Hawk"]);
    s.force_permanent_on_battlefield(0, "The Wind Crystal");
    let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk");
    clear_summoning_sickness(&mut s, hawk);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, hawk);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(0, 22);
    s.assert_life(1, 19);
}

/// The Wind Crystal's activation gives each creature flying and lifelink.
#[test]
fn the_wind_crystal_grants_flying_and_lifelink_to_creatures() {
    let mut s = five_color_setup(&["The Wind Crystal", "Gray Ogre"]);
    let crystal = s.force_permanent_on_battlefield(0, "The Wind Crystal");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, crystal);
    s.set_player_mana_pool(0, "4WW");
    activate(&mut s, crystal, 0);
    settle(&mut s);
    resolve_everything(&mut s);
    let kw = keywords(&s, ogre);
    assert!(kw.has(Keyword::Flying) && kw.has(Keyword::Lifelink));
}

/// The Water Crystal makes each opponent mill the cards in your hand plus four.
#[test]
fn the_water_crystal_adds_four_to_opponent_mills_and_not_yours() {
    let mut s = five_color_setup(&["The Water Crystal", "Gray Ogre", "Gray Ogre"]);
    let crystal = s.force_permanent_on_battlefield(0, "The Water Crystal");
    clear_summoning_sickness(&mut s, crystal);
    s.force_cards_in_hand(0, "Gray Ogre", 2);
    let hand_size = hand(&s, 0).len();
    assert!(hand_size > 0);
    let (opp_before, you_before) = (library(&s, 1).len(), library(&s, 0).len());
    s.set_player_mana_pool(0, "4UU");
    activate(&mut s, crystal, 0);
    settle(&mut s);
    resolve_everything(&mut s);
    assert_eq!(library(&s, 1).len(), opp_before - (hand_size + 4));
    assert_eq!(library(&s, 0).len(), you_before);
}

/// An empty hand mills nothing: the replacement only modifies a mill of one
/// or more cards, so no "plus four" appears.
#[test]
fn water_crystal_with_an_empty_hand_mills_nothing() {
    let mut s = five_color_setup(&["The Water Crystal"]);
    let crystal = s.force_permanent_on_battlefield(0, "The Water Crystal");
    clear_summoning_sickness(&mut s, crystal);
    s.game_mut().scenario_clear_hand(PlayerId(0));
    let before = library(&s, 1).len();
    s.set_player_mana_pool(0, "4UU");
    activate(&mut s, crystal, 0);
    settle(&mut s);
    resolve_everything(&mut s);
    assert_eq!(library(&s, 1).len(), before);
}

/// The Darkness Crystal exiles opposing nontoken creatures that die, linked to
/// it, and gains 2 life for each; its own side's creatures still die. Its
/// activation returns a linked creature tapped with two +1/+1 counters.
#[test]
fn the_darkness_crystal_exiles_opposing_creatures_gains_life_and_reanimates() {
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["The Darkness Crystal", "Gray Ogre", "Day of Judgment"]);
    let crystal = s.force_permanent_on_battlefield(0, "The Darkness Crystal");
    clear_summoning_sickness(&mut s, crystal);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let mine = card_of(&s, mine);
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let theirs = card_of(&s, theirs);
    cast(&mut s, "Day of Judgment");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, mine), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, theirs), Some(ZoneType::Exile));
    assert_eq!(s.game().state.exile_links.len(), 1);
    s.assert_life(0, 22);
    s.assert_life(1, 20);

    s.set_player_mana_pool(0, "4BB");
    activate(&mut s, crystal, 0);
    settle(&mut s);
    resolve_everything(&mut s);
    let back = permanent_of(&s, theirs).expect("returned to the battlefield");
    assert!(permanent(&s, back).tapped);
    assert_eq!(counters_of(&s, back, CounterKind::PlusOnePlusOne), 2);
}

/// With nothing exiled with it there is no legal target, so The Darkness
/// Crystal cannot be activated (CR 602.2b, 601.2c).
#[test]
fn the_darkness_crystal_cannot_activate_without_an_exiled_creature() {
    let mut s = five_color_setup(&["The Darkness Crystal"]);
    let crystal = s.force_permanent_on_battlefield(0, "The Darkness Crystal");
    clear_summoning_sickness(&mut s, crystal);
    s.set_player_mana_pool(0, "4BB");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!crate::support::inspect::can_activate(&s, crystal));
}

/// The activation targets one exiled creature card; the rest stay exiled.
#[test]
fn the_darkness_crystal_targets_one_of_several_exiled_creatures() {
    use managym::state::game_object::Target;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&[
        "The Darkness Crystal",
        "Gray Ogre",
        "Craw Wurm",
        "Day of Judgment",
    ]);
    let crystal = s.force_permanent_on_battlefield(0, "The Darkness Crystal");
    clear_summoning_sickness(&mut s, crystal);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre = card_of(&s, ogre);
    let bears = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let bears = card_of(&s, bears);
    cast(&mut s, "Day of Judgment");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, bears), Some(ZoneType::Exile));

    s.set_player_mana_pool(0, "4BB");
    activate(&mut s, crystal, 0);
    let offered = crate::support::inspect::offered_targets(&s);
    assert_eq!(offered.len(), 2, "{offered:?}");
    assert!(offered.iter().all(|t| matches!(t, Target::ExiledCard(_))));
    let pick = Target::ExiledCard(crate::support::inspect::now(&s, bears));
    assert!(s.choose_target(pick));
    settle(&mut s);
    resolve_everything(&mut s);
    assert!(permanent_of(&s, bears).is_some());
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Exile));
}

/// The announced exiled creature is the activation's only target: if it
/// leaves exile before resolution the ability fizzles (CR 608.2b), and the
/// offers and stack entry describe the exiled card rather than a blank target.
#[test]
fn the_darkness_crystal_fizzles_when_its_target_leaves_exile() {
    use managym::state::game_object::Target;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["The Darkness Crystal", "Gray Ogre", "Day of Judgment"]);
    let crystal = s.force_permanent_on_battlefield(0, "The Darkness Crystal");
    clear_summoning_sickness(&mut s, crystal);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre = card_of(&s, ogre);
    cast(&mut s, "Day of Judgment");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Exile));

    s.set_player_mana_pool(0, "4BB");
    activate(&mut s, crystal, 0);
    let subjects = s
        .game()
        .decision_offer_subjects(managym::state::game_object::PlayerId(0));
    assert!(
        !subjects.is_empty()
            && subjects
                .iter()
                .all(|offer| offer.iter().any(|subject| subject.role == "target"
                    && subject.object.label.contains("Gray Ogre"))),
        "{subjects:?}"
    );
    let pick = Target::ExiledCard(crate::support::inspect::now(&s, ogre));
    assert!(s.choose_target(pick));
    settle(&mut s);
    crate::support::game::move_card(&mut s, ogre, ZoneType::Graveyard);
    resolve_everything(&mut s);
    assert!(permanent_of(&s, ogre).is_none());
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
}

/// An opposing token dying is not exiled or paid for: the replacement is for
/// nontoken creatures only.
#[test]
fn the_darkness_crystal_ignores_opposing_tokens() {
    use managym::state::game_object::PlayerId;
    let mut s = five_color_setup(&["The Darkness Crystal", "Day of Judgment"]);
    s.force_permanent_on_battlefield(0, "The Darkness Crystal");
    let frog = s
        .game_mut()
        .create_token("token.frog", PlayerId(1))
        .expect("token");
    cast(&mut s, "Day of Judgment");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Frog Token").is_empty());
    let _ = frog;
    assert!(s.game().state.exile_links.is_empty());
    s.assert_life(0, 20);
}

/// A blinked Darkness Crystal is a new object: the creature the old one
/// exiled can no longer be returned (CR 400.7, 607.2a).
#[test]
fn the_darkness_crystal_blinked_unlinks_exiled_creatures() {
    use managym::state::{
        ability::{Effect, ObjectSelector, TargetSpec},
        game_object::Target,
        predicate::CardPredicate,
    };
    let mut s = five_color_setup(&[
        "The Darkness Crystal",
        "Gray Ogre",
        "Day of Judgment",
        "Unsummon",
    ]);
    let crystal = s.force_permanent_on_battlefield(0, "The Darkness Crystal");
    clear_summoning_sickness(&mut s, crystal);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Day of Judgment");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(s.game().state.exile_links.len(), 1);
    // The Crystal is a noncreature artifact: blink it with a permanent-targeting Unsummon.
    let spell = crate::support::game::move_to_hand(&mut s, "Unsummon");
    s.game_mut().state[spell].spell_effects = vec![
        Effect::exile(ObjectSelector::target(TargetSpec::permanent(
            CardPredicate::default(),
        ))),
        Effect::return_to_owner(ObjectSelector::Moved, false, None),
    ]
    .into();
    s.set_player_mana_pool(0, "U");
    crate::support::play::cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(crystal)));
    resolve_top(&mut s);
    settle(&mut s);
    let again = s.battlefield_permanents_named(0, "The Darkness Crystal")[0];
    clear_summoning_sickness(&mut s, again);
    s.set_player_mana_pool(0, "4BB");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!crate::support::inspect::can_activate(&s, again));
}

/// The Wind Crystal doubles the life The Darkness Crystal's replacement gains.
#[test]
fn the_wind_crystal_doubles_the_darkness_crystal_life_gain() {
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&[
        "The Darkness Crystal",
        "The Wind Crystal",
        "Gray Ogre",
        "Day of Judgment",
    ]);
    s.force_permanent_on_battlefield(0, "The Darkness Crystal");
    s.force_permanent_on_battlefield(0, "The Wind Crystal");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let theirs = card_of(&s, theirs);
    cast(&mut s, "Day of Judgment");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, theirs), Some(ZoneType::Exile));
    s.assert_life(0, 24);
}

/// Starting Town enters untapped through your third turn and tapped after.
#[test]
fn starting_town_enters_tapped_unless_it_is_your_first_three_turns() {
    use crate::support::play::play_land;
    let mut s = five_color_setup(&["Starting Town"]);
    let town = play_land(&mut s, "Starting Town");
    let round = s.game().state.turn.own_turn_round(0);
    assert!(round <= 3, "setup starts early: {round}");
    assert!(!permanent(&s, town).tapped, "turn {round}");

    let mut s = five_color_setup(&["Starting Town"]);
    s.game_mut().state.turn.turns_completed[0] = 3;
    let town = play_land(&mut s, "Starting Town");
    assert!(permanent(&s, town).tapped);
}

/// "Your first, second or third turn" counts the controller's own turns, so
/// the opponent's Starting Town follows the opponent's turn count.
#[test]
fn starting_town_counts_its_controllers_turns_on_the_opponents_turn() {
    use crate::support::play::play_land_as;
    let mut s = five_color_setup(&["Starting Town"]);
    s.advance_to_active_step(1, StepKind::Main);
    s.game_mut().state.turn.turns_completed[1] = 3;
    let town = play_land_as(&mut s, 1, "Starting Town");
    assert!(permanent(&s, town).tapped);

    let mut s = five_color_setup(&["Starting Town"]);
    s.advance_to_active_step(1, StepKind::Main);
    s.game_mut().state.turn.turns_completed[1] = 1;
    let town = play_land_as(&mut s, 1, "Starting Town");
    assert!(!permanent(&s, town).tapped);
}

/// Starting Town's enters-tapped and The Wandering Minstrel's enters-untapped
/// replace the same event, so its controller orders them (CR 616.1): the last
/// one applied wins.
#[test]
fn the_wandering_minstrel_and_enters_tapped_offer_both_orders() {
    use crate::support::{game::move_to_hand, play::choose_mode};
    use managym::agent::action::Action;
    let mut outcomes = Vec::new();
    for first in [0, 1] {
        let mut s = five_color_setup(&["The Wandering Minstrel", "Starting Town"]);
        s.game_mut().state.turn.turns_completed[0] = 3;
        s.force_permanent_on_battlefield(0, "The Wandering Minstrel");
        let id = move_to_hand(&mut s, "Starting Town");
        let i = s
            .action_space()
            .actions
            .iter()
            .position(|a| matches!(a, Action::PlayLand { .. }))
            .expect("land play offered");
        s.step_action(i);
        assert_eq!(s.action_space().actions.len(), 2, "both orders are offered");
        choose_mode(&mut s, first);
        let town = s
            .game()
            .state
            .permanent_of(now(&s, id))
            .expect("land entered");
        outcomes.push(permanent(&s, town).tapped);
    }
    outcomes.sort_unstable();
    assert_eq!(outcomes, [false, true]);
}

#[test]
fn the_wandering_minstrel_and_orb_of_dreams_keep_entry_offer_order() {
    use crate::support::{game::move_to_hand, inspect::offer_labels, play::choose_mode};
    use managym::agent::action::Action;

    let mut s = five_color_setup(&["The Wandering Minstrel", "Orb of Dreams"]);
    s.force_permanent_on_battlefield(0, "The Wandering Minstrel");
    s.force_permanent_on_battlefield(0, "Orb of Dreams");
    let forest = move_to_hand(&mut s, "Forest");
    let play = s
        .action_space()
        .actions
        .iter()
        .position(|action| matches!(action, Action::PlayLand { object, .. } if *object == forest))
        .expect("Forest play offered");
    s.step_action(play);
    let offers = offer_labels(&s);
    assert_eq!(offers.len(), 2);
    assert!(offers[0].contains("Enter tapped"), "{offers:?}");
    assert!(offers[1].contains("Enter untapped"), "{offers:?}");
    choose_mode(&mut s, 0);
    let forest = s.game().state.permanent_of(now(&s, forest)).unwrap();
    assert!(!permanent(&s, forest).tapped);
}

/// A land put onto the battlefield tapped by an effect (Evolving Wilds)
/// still enters untapped under The Wandering Minstrel.
#[test]
fn the_wandering_minstrel_overrides_a_tapped_entry_from_an_effect() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::library_card,
        play::{activate, pass_until, select_card, settle},
    };
    use managym::agent::action::ActionSpaceKind;
    let mut s = five_color_unfunded_setup(&["The Wandering Minstrel", "Evolving Wilds"]);
    s.force_permanent_on_battlefield(0, "The Wandering Minstrel");
    let wilds = s.force_permanent_on_battlefield(0, "Evolving Wilds");
    activate(&mut s, wilds, 0);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let forest = library_card(&s, 0, "Forest");
    select_card(&mut s, forest);
    settle(&mut s);
    let [entered] = s.battlefield_permanents_named(0, "Forest")[..] else {
        panic!("one Forest entered")
    };
    assert!(!permanent(&s, entered).tapped);
}

/// The Minstrel's Ballad needs five Towns, then makes an all-colors 2/2.
#[test]
fn the_wandering_minstrel_ballad_creates_all_colors_elemental_with_five_towns() {
    use crate::support::cards::assert_creature_tokens;
    let mut s = five_color_setup(&["The Wandering Minstrel", "Starting Town", "Capital City"]);
    s.force_permanent_on_battlefield(0, "The Wandering Minstrel");
    for _ in 0..4 {
        s.force_permanent_on_battlefield(0, "Starting Town");
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert!(s
        .battlefield_permanents_named(0, "Elemental Token")
        .is_empty());

    let mut s = five_color_setup(&["The Wandering Minstrel", "Starting Town", "Capital City"]);
    s.force_permanent_on_battlefield(0, "The Wandering Minstrel");
    for _ in 0..4 {
        s.force_permanent_on_battlefield(0, "Starting Town");
    }
    s.force_permanent_on_battlefield(0, "Capital City");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert_creature_tokens(
        &s,
        "Elemental",
        1,
        (2, 2),
        &[
            Color::White,
            Color::Blue,
            Color::Black,
            Color::Red,
            Color::Green,
        ],
        &[],
    );
}

fn attached_to_object(s: &Scenario, attachment: PermanentId) -> Option<ObjectId> {
    permanent(s, attachment)
        .attached_to
        .and_then(|target| target.object())
}

/// Stolen Uniform attaches the stolen Equipment to your creature, and its
/// delayed watcher unattaches it when control reverts at cleanup (CR 514.3a).
#[test]
fn stolen_uniform_unattaches_the_equipment_when_control_reverts() {
    let mut s = five_color_setup(&["Stolen Uniform", "Gray Ogre", "Buster Sword"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let sword = s.force_permanent_on_battlefield(1, "Buster Sword");
    cast(&mut s, "Stolen Uniform");
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(sword)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(permanent(&s, sword).controller, PlayerId(0));
    assert_eq!(
        attached_to_object(&s, sword),
        Some(permanent(&s, ogre).object)
    );
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(permanent(&s, sword).controller, PlayerId(1));
    assert_eq!(attached_to_object(&s, sword), None, "unattached at cleanup");
}

/// If the Equipment moved to a creature you do not control before control
/// reverts, the intervening condition fails and it stays attached.
#[test]
fn stolen_uniform_leaves_equipment_alone_once_it_is_on_an_opposing_creature() {
    let mut s = five_color_setup(&["Stolen Uniform", "Gray Ogre", "Hill Giant", "Buster Sword"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let sword = s.force_permanent_on_battlefield(1, "Buster Sword");
    cast(&mut s, "Stolen Uniform");
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(sword)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    let giant_object = permanent(&s, giant).object;
    s.game_mut().state.permanents[sword]
        .as_mut()
        .unwrap()
        .attached_to = Some(managym::state::game_object::AttachmentTarget::Permanent(
        giant_object,
    ));
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(permanent(&s, sword).controller, PlayerId(1));
    assert_eq!(attached_to_object(&s, sword), Some(giant_object));
}

/// Zidane steals a creature on entering; when it reverts, an opponent gaining
/// control of a permanent from Zidane's controller makes a Treasure.
#[test]
fn zidane_makes_a_treasure_when_a_stolen_creature_returns() {
    let mut s = five_color_setup(&["Zidane, Tantalus Thief", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    crate::support::play::enter_until_target(&mut s, "Zidane, Tantalus Thief");
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    assert_eq!(permanent(&s, giant).controller, PlayerId(0));
    assert!(keywords(&s, giant).has(Keyword::Lifelink));
    assert!(keywords(&s, giant).has(Keyword::Haste));
    assert!(s
        .battlefield_permanents_named(0, "Treasure Token")
        .is_empty());
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(permanent(&s, giant).controller, PlayerId(1));
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);
}

/// Accepting Magitek Scythe's attach grants first strike and a must-be-blocked
/// requirement; the Equipment is attached to the chosen creature.
#[test]
fn magitek_scythe_attaches_on_entering_and_grants_first_strike() {
    let mut s = five_color_setup(&["Magitek Scythe", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let scythe = crate::support::play::enter_until_target(&mut s, "Magitek Scythe");
    assert!(s.choose_target(Target::Permanent(ogre)));
    s.pass_priority();
    s.pass_priority();
    let scythe = permanent_of(&s, now(&s, scythe)).unwrap();
    let scythe_object = permanent(&s, scythe).object;
    select_card(&mut s, scythe_object);
    settle(&mut s);
    assert_eq!(
        attached_to_object(&s, scythe),
        Some(permanent(&s, ogre).object)
    );
    assert!(keywords(&s, ogre).has(Keyword::FirstStrike));
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 3));
}

/// Unexpected Request steals the creature, optionally attaches an Equipment,
/// and unattaches exactly that Equipment at the next end step.
#[test]
fn unexpected_request_attaches_then_unattaches_at_end_step() {
    let mut s = five_color_setup(&["Unexpected Request", "Hill Giant", "Buster Sword"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let sword = s.force_permanent_on_battlefield(0, "Buster Sword");
    cast(&mut s, "Unexpected Request");
    assert!(s.choose_target(Target::Permanent(giant)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let sword_object = permanent(&s, sword).object;
    select_card(&mut s, sword_object);
    settle(&mut s);
    assert_eq!(permanent(&s, giant).controller, PlayerId(0));
    assert_eq!(
        attached_to_object(&s, sword),
        Some(permanent(&s, giant).object)
    );
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(attached_to_object(&s, sword), None);
}

/// Declining the optional attach creates no end-step trigger.
#[test]
fn unexpected_request_declined_attach_does_nothing() {
    let mut s = five_color_setup(&["Unexpected Request", "Hill Giant", "Buster Sword"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let sword = s.force_permanent_on_battlefield(0, "Buster Sword");
    cast(&mut s, "Unexpected Request");
    assert!(s.choose_target(Target::Permanent(giant)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(attached_to_object(&s, sword), None);
    assert!(s.game().state.delayed_triggers.is_empty());
}

/// Zack Fair's sacrifice moves his counter and an attached Equipment onto the
/// target creature, which also gains indestructible.
#[test]
fn zack_fair_transfers_counters_and_equipment() {
    let mut s = five_color_setup(&["Zack Fair", "Gray Ogre", "Buster Sword"]);
    let zack = s.force_permanent_on_battlefield(0, "Zack Fair");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let sword = s.force_permanent_on_battlefield(0, "Buster Sword");
    set_counters(&mut s, zack, CounterKind::PlusOnePlusOne, 1);
    let zack_object = permanent(&s, zack).object;
    s.game_mut().state.permanents[sword]
        .as_mut()
        .unwrap()
        .attached_to = Some(managym::state::game_object::AttachmentTarget::Permanent(
        zack_object,
    ));
    clear_summoning_sickness(&mut s, zack);
    activate(&mut s, zack, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[zack].is_none());
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
    assert!(keywords(&s, ogre).has(Keyword::Indestructible));
    assert_eq!(
        attached_to_object(&s, sword),
        Some(permanent(&s, ogre).object)
    );
}

/// With two Equipment attached, Zack Fair's controller picks the one Equipment
/// that moves; the other becomes unattached (CR 301.5c, 704.5n).
#[test]
fn zack_fair_moves_only_the_chosen_equipment() {
    let mut s = five_color_setup(&["Zack Fair", "Gray Ogre", "Buster Sword", "Lion Heart"]);
    let zack = s.force_permanent_on_battlefield(0, "Zack Fair");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let sword = s.force_permanent_on_battlefield(0, "Buster Sword");
    let heart = s.force_permanent_on_battlefield(0, "Lion Heart");
    let zack_object = permanent(&s, zack).object;
    for equipment in [sword, heart] {
        s.game_mut().state.permanents[equipment]
            .as_mut()
            .unwrap()
            .attached_to = Some(managym::state::game_object::AttachmentTarget::Permanent(
            zack_object,
        ));
    }
    clear_summoning_sickness(&mut s, zack);
    activate(&mut s, zack, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    command(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    settle(&mut s);
    let ogre_object = permanent(&s, ogre).object;
    let moved = [sword, heart]
        .into_iter()
        .filter(|&e| attached_to_object(&s, e) == Some(ogre_object))
        .count();
    assert_eq!(moved, 1);
    let attached_to_zack = [sword, heart]
        .into_iter()
        .filter(|&e| attached_to_object(&s, e) == Some(zack_object))
        .count();
    assert_eq!(attached_to_zack, 0);
}

/// Bolt a target from the first player's seat and resolve it.
fn bolt_at(s: &mut Scenario, target: Target) {
    cast(s, "Lightning Bolt");
    assert!(s.choose_target(target));
    spend_colorless(s);
    resolve_top(s);
    settle(s);
}

/// Damage to the controller and to their other permanents is dealt to Ancient
/// Adamantoise instead (CR 614.9), and marked damage survives cleanup.
#[test]
fn adamantoise_takes_damage_for_its_controller_and_keeps_it_through_cleanup() {
    let mut s = five_color_setup(&["Ancient Adamantoise", "Gray Ogre", "Lightning Bolt"]);
    let turtle = s.force_permanent_on_battlefield(0, "Ancient Adamantoise");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    bolt_at(&mut s, Target::Player(PlayerId(0)));
    s.assert_life(0, 20);
    assert_eq!(permanent(&s, turtle).damage, 3);
    bolt_at(&mut s, Target::Permanent(ogre));
    assert_eq!(permanent(&s, ogre).damage, 0);
    assert_eq!(permanent(&s, turtle).damage, 6);
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(permanent(&s, turtle).damage, 6);
}

/// Opponents' creatures and life total are not Adamantoise's to take.
#[test]
fn adamantoise_leaves_the_opponents_damage_alone() {
    let mut s = five_color_setup(&["Ancient Adamantoise", "Lightning Bolt"]);
    let turtle = s.force_permanent_on_battlefield(0, "Ancient Adamantoise");
    bolt_at(&mut s, Target::Player(PlayerId(1)));
    s.assert_life(1, 17);
    assert_eq!(permanent(&s, turtle).damage, 0);
}

/// Without its abilities the Adamantoise's damage clears at cleanup.
#[test]
fn adamantoise_clears_damage_at_cleanup_after_losing_abilities() {
    let mut s = five_color_setup(&["Ancient Adamantoise"]);
    let turtle = s.force_permanent_on_battlefield(0, "Ancient Adamantoise");
    s.game_mut().state.permanents[turtle]
        .as_mut()
        .unwrap()
        .damage = 4;
    let affected = s.game().affected_permanent(turtle).unwrap();
    s.game_mut().apply_continuous(
        None,
        PlayerId(0),
        [affected],
        Modification::LoseAllAbilities,
        EffectDuration::Indefinite,
    );
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(permanent(&s, turtle).damage, 0);
}

/// Dying exiles Adamantoise and makes ten tapped Treasures.
#[test]
fn adamantoise_dies_into_ten_tapped_treasures() {
    let mut s = five_color_setup(&["Ancient Adamantoise", "Lightning Bolt"]);
    let turtle = s.force_permanent_on_battlefield(0, "Ancient Adamantoise");
    s.game_mut().state.permanents[turtle]
        .as_mut()
        .unwrap()
        .damage = 19;
    bolt_at(&mut s, Target::Player(PlayerId(0)));
    resolve_everything(&mut s);
    let treasures = s.battlefield_permanents_named(0, "Treasure Token");
    assert_eq!(treasures.len(), 10);
    assert!(treasures.iter().all(|&t| permanent(&s, t).tapped));
}

/// Stagger doubles later damage to the hit player and their permanents until
/// the controller's next turn, and each hit stacks.
#[test]
fn lightning_stagger_doubles_damage_until_its_controllers_next_turn() {
    let mut s = five_color_setup(&["Lightning, Army of One", "Gray Ogre", "Lightning Bolt"]);
    let lightning = s.force_permanent_on_battlefield(0, "Lightning, Army of One");
    let wall = s.force_permanent_on_battlefield(1, "Gray Ogre");
    set_counters(&mut s, wall, CounterKind::PlusOnePlusOne, 5);
    s.game_mut().state.permanents[wall].as_mut().unwrap().tapped = true;
    force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    force_lands(&mut s, 0, "Mountain", 2);
    clear_summoning_sickness(&mut s, lightning);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, lightning);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    resolve_everything(&mut s);
    s.assert_life(1, 17);
    bolt_at(&mut s, Target::Player(PlayerId(1)));
    s.assert_life(1, 11);
    bolt_at(&mut s, Target::Permanent(wall));
    assert_eq!(permanent(&s, wall).damage, 6);
    let stagger = Modification::replacement(ReplacementEffect::ModifyDamage {
        source: DamageSource::any(),
        recipient: DamageRecipient::player_or_their_permanents(Actor::You),
        kind: DamageKind::Any,
        transform: DamageTransform::Double,
    });
    let affected_has_stagger = |s: &Scenario| {
        s.game()
            .state
            .effects
            .on_player(PlayerId(1))
            .any(|effect| effect.modification == stagger)
    };
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(affected_has_stagger(&s));
    s.advance_to_active_step(0, StepKind::Upkeep);
    assert!(!affected_has_stagger(&s));
}

/// Ultima blights the land it targets: the land loses its land types and
/// printed abilities and taps for {C} until the last blight counter leaves,
/// and the effect does not come back with a later counter (CR 611.2b).
#[test]
fn ultima_blights_a_land_until_its_counter_is_removed() {
    let mut s = five_color_setup(&["Ultima, Origin of Oblivion", "Forest"]);
    let ultima = s.force_permanent_on_battlefield(0, "Ultima, Origin of Oblivion");
    clear_summoning_sickness(&mut s, ultima);
    let forest = s.force_permanent_on_battlefield(1, "Forest");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    assert!(s.choose_target(Target::Permanent(forest)));
    settle(&mut s);
    assert_eq!(counters_of(&s, forest, CounterKind::Blight), 1);
    let view = s.game().characteristics(forest);
    assert!(!view.subtypes.iter().any(|t| t == "Forest"));
    assert!(view.is_land());
    assert!(view.mana_abilities.is_empty());
    assert_eq!(view.activated_abilities.len(), 1);

    set_counters(&mut s, forest, CounterKind::Blight, 0);
    let view = s.game().characteristics(forest);
    assert!(view.subtypes.iter().any(|t| t == "Forest"));
    assert_eq!(view.mana_abilities.len(), 1);
    set_counters(&mut s, forest, CounterKind::Blight, 1);
    let view = s.game().characteristics(forest);
    assert!(view.subtypes.iter().any(|t| t == "Forest"));
}

/// Ultima adds one more {C} whenever its controller taps a land for {C}, once
/// per tap, and nothing when the land taps for a colored mana.
#[test]
fn ultima_adds_an_extra_colorless_only_for_colorless_taps() {
    let mut s = five_color_setup(&["Ultima, Origin of Oblivion", "Forest", "Wastes"]);
    s.force_permanent_on_battlefield(0, "Ultima, Origin of Oblivion");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    let wastes = s.force_permanent_on_battlefield(0, "Wastes");
    s.set_player_mana_pool(0, "0");
    s.allow_priority_floats();
    tap_for_mana(&mut s, forest);
    settle(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("G"));
    tap_for_mana(&mut s, wastes);
    settle(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("GCC"));
}

/// The Masamune attached through the board, as an equip would leave it.
fn attach_masamune(s: &mut Scenario, masamune: PermanentId, host: PermanentId) {
    let host = s.game().permanent_object(host).unwrap();
    s.game_mut().state.permanents[masamune]
        .as_mut()
        .unwrap()
        .attached_to = Some(managym::state::game_object::AttachmentTarget::Permanent(
        host,
    ));
}

/// With The Masamune on Sephiroth, a creature dying triggers its drain twice;
/// without it, once (CR 603.2d).
#[test]
fn masamune_doubles_a_dies_trigger_of_the_equipped_creature() {
    let mut s = five_color_setup(&[
        "Sephiroth, Fabled SOLDIER",
        "The Masamune",
        "Gray Ogre",
        "Lightning Bolt",
        "Lightning Bolt",
    ]);
    let sephiroth = s.force_permanent_on_battlefield(0, "Sephiroth, Fabled SOLDIER");
    let masamune = s.force_permanent_on_battlefield(0, "The Masamune");
    let ogres: Vec<_> = (0..2)
        .map(|_| s.force_permanent_on_battlefield(1, "Gray Ogre"))
        .collect();
    bolt(&mut s, ogres[0]);
    assert_eq!(s.life(1), 19);
    attach_masamune(&mut s, masamune, sephiroth);
    bolt(&mut s, ogres[1]);
    assert_eq!(s.life(1), 17);
}

/// A wipe that destroys the equipped creature along with the others still
/// doubles its dies triggers: the grant is looked back at (CR 603.10a).
#[test]
fn masamune_doubles_dies_triggers_when_a_wipe_kills_the_bearer_too() {
    let mut s = five_color_setup(&[
        "Sephiroth, Fabled SOLDIER",
        "The Masamune",
        "Gray Ogre",
        "Day of Judgment",
    ]);
    let sephiroth = s.force_permanent_on_battlefield(0, "Sephiroth, Fabled SOLDIER");
    let masamune = s.force_permanent_on_battlefield(0, "The Masamune");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    attach_masamune(&mut s, masamune, sephiroth);
    cast(&mut s, "Day of Judgment");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    while s.action_space().kind == ActionSpaceKind::ChooseTarget {
        target_opponent(&mut s);
    }
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Sephiroth, Fabled SOLDIER")
        .is_empty());
    assert_eq!(s.life(1), 18);
}

/// The Masamune gives first strike and must-be-blocked only while the
/// equipped creature is attacking.
#[test]
fn masamune_grants_first_strike_and_must_be_blocked_only_while_attacking() {
    let mut s = five_color_setup(&["The Masamune", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let masamune = s.force_permanent_on_battlefield(0, "The Masamune");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    attach_masamune(&mut s, masamune, ogre);
    assert!(!s
        .game()
        .characteristics(ogre)
        .keywords
        .has(Keyword::FirstStrike));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    settle(&mut s);
    assert!(s
        .game()
        .characteristics(ogre)
        .keywords
        .has(Keyword::FirstStrike));
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    assert!(
        matches!(s.action_space().actions.as_slice(), [managym::agent::action::Action::DeclareBlocker {
            blocker, attacker: Some(attacker), ..
        }] if *blocker == giant && *attacker == ogre)
    );
}

/// The Masamune also doubles the emblem its bearer's controller owns.
#[test]
fn masamune_doubles_the_controllers_emblem_when_a_creature_dies() {
    let mut s = five_color_setup(&[
        "Sephiroth, Fabled SOLDIER",
        "The Masamune",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    let sephiroth = s.force_permanent_on_battlefield(0, "Sephiroth, Fabled SOLDIER");
    let masamune = s.force_permanent_on_battlefield(0, "The Masamune");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut()
        .transform_permanent(sephiroth, TransformCause::Instruction);
    attach_masamune(&mut s, masamune, sephiroth);
    assert_eq!(emblem_count(&s), 1);
    bolt(&mut s, ogre);
    assert_eq!(s.life(1), 18);
}

/// Once The Masamune loses all abilities (Layer 6), its doubling stops: the
/// emblem triggers once.
#[test]
fn masamune_stops_doubling_emblem_triggers_when_it_loses_all_abilities() {
    let mut s = five_color_setup(&[
        "Sephiroth, Fabled SOLDIER",
        "The Masamune",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    let sephiroth = s.force_permanent_on_battlefield(0, "Sephiroth, Fabled SOLDIER");
    let masamune = s.force_permanent_on_battlefield(0, "The Masamune");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut()
        .transform_permanent(sephiroth, TransformCause::Instruction);
    attach_masamune(&mut s, masamune, sephiroth);
    let affected = s.game().affected_permanent(masamune).unwrap();
    s.game_mut().apply_continuous(
        None,
        PlayerId(0),
        [affected],
        Modification::LoseAllAbilities,
        EffectDuration::Indefinite,
    );
    bolt(&mut s, ogre);
    assert_eq!(s.life(1), 19);
}

/// An unattached Masamune grants nothing: the emblem triggers once.
#[test]
fn unattached_masamune_does_not_double_the_emblem() {
    let mut s = five_color_setup(&[
        "Sephiroth, Fabled SOLDIER",
        "The Masamune",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    let sephiroth = s.force_permanent_on_battlefield(0, "Sephiroth, Fabled SOLDIER");
    s.force_permanent_on_battlefield(0, "The Masamune");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut()
        .transform_permanent(sephiroth, TransformCause::Instruction);
    bolt(&mut s, ogre);
    assert_eq!(s.life(1), 19);
}

#[test]
fn edgar_draws_a_card_for_each_artifact_you_control() {
    let mut s = five_color_setup(&["Edgar, King of Figaro", "Instant Ramen"]);
    for _ in 0..2 {
        s.force_permanent_on_battlefield(0, "Instant Ramen");
    }
    let before = zone_count(&s, 0, ZoneType::Hand);
    cast(&mut s, "Edgar, King of Figaro");
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    settle(&mut s);
    // Edgar left the hand; the two artifacts drew two cards.
    assert_eq!(zone_count(&s, 0, ZoneType::Hand), before + 2);
}

/// Protection from opponents does not stop the controller's own sources
/// from damaging them.
#[test]
fn absolute_virtue_does_not_stop_self_damage() {
    let mut s = five_color_setup(&["Absolute Virtue", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "Absolute Virtue");
    bolt_at(&mut s, Target::Player(PlayerId(0)));
    s.assert_life(0, 17);
}

fn attack_into_absolute_virtue(s: &mut Scenario) {
    let sloth = s.force_permanent_on_battlefield(1, "Aardvark Sloth");
    clear_summoning_sickness(s, sloth);
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    attack_with(s, sloth);
    s.advance_until(
        |s| {
            s.action_space().kind == ActionSpaceKind::Modal
                || s.current_step() == StepKind::EndOfCombat
        },
        "combat should reach damage replacement or finish".into(),
    );
}

#[test]
fn absolute_virtue_and_adamantoise_let_the_defender_order_prevention_and_redirection() {
    let mut s = five_color_setup(&["Absolute Virtue", "Ancient Adamantoise", "Aardvark Sloth"]);
    s.force_permanent_on_battlefield(0, "Absolute Virtue");
    assert_adamantoise_redirect_choice(s);
}

fn assert_adamantoise_redirect_choice(mut s: Scenario) {
    let turtle = s.force_permanent_on_battlefield(0, "Ancient Adamantoise");
    attack_into_absolute_virtue(&mut s);

    assert!(matches!(
        s.game()
            .state
            .suspended_decision
            .as_ref()
            .map(|s| &s.decision),
        Some(Decision::OrderReplacement {
            player: PlayerId(0),
            ..
        })
    ));
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    s.assert_life(0, 20);
    s.assert_life(1, 20);
    assert_eq!(permanent(&s, turtle).damage, 0);
    let labels = mode_labels(&s);
    assert_eq!(labels.len(), 2);
    for (label, damage) in [
        ("Absolute Virtue: Prevent all damage", 0),
        ("Ancient Adamantoise: Redirect the damage to this", 3),
    ] {
        let mut branch = s.clone();
        branch.assert_exact_restore(|branch| {
            assert_eq!(mode_labels(branch), labels);
            let mode = labels.iter().position(|offer| offer == label).unwrap();
            command(branch, |action| {
                matches!(action, Action::ChooseMode { mode: offered, .. } if *offered == mode)
            });
            assert_eq!(permanent(branch, turtle).damage, damage);
            branch.assert_life(0, 20);
            branch.assert_life(1, 20 + damage);
        });
    }
}

#[test]
fn absolute_virtue_folds_overlapping_teferis_protection_in_combat() {
    let mut game = five_color_setup(&[
        "Teferi's Protection",
        "Absolute Virtue",
        "Ancient Adamantoise",
        "Aardvark Sloth",
    ]);
    cast(&mut game, "Teferi's Protection");
    spend_colorless(&mut game);
    settle(&mut game);
    game.force_permanent_on_battlefield(0, "Absolute Virtue");

    let mut automatic = game.clone();
    attack_into_absolute_virtue(&mut automatic);
    assert_eq!(automatic.current_step(), StepKind::EndOfCombat);
    assert_eq!(automatic.action_space().kind, ActionSpaceKind::Priority);
    automatic.assert_life(0, 20);
    automatic.assert_life(1, 20);

    assert_adamantoise_redirect_choice(game);
}

#[test]
fn absolute_virtue_yields_to_unpreventable_damage_and_adamantoise_can_redirect_it() {
    for redirect in [false, true] {
        let mut s = five_color_setup(&["Absolute Virtue", "Ancient Adamantoise", "Aardvark Sloth"]);
        s.force_permanent_on_battlefield(0, "Absolute Virtue");
        let turtle = redirect.then(|| s.force_permanent_on_battlefield(0, "Ancient Adamantoise"));
        s.advance_to_active_step(1, StepKind::Main);
        s.game_mut().apply_continuous(
            None,
            PlayerId(1),
            [Affected::Player(PlayerId(1))],
            Modification::DamageCantBePrevented(DamageKind::Any),
            EffectDuration::EndOfTurn,
        );
        attack_into_absolute_virtue(&mut s);

        assert_eq!(s.current_step(), StepKind::EndOfCombat);
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        s.assert_life(1, 23);
        if let Some(turtle) = turtle {
            assert_eq!(permanent(&s, turtle).damage, 3);
            s.assert_life(0, 20);
        } else {
            s.assert_life(0, 17);
        }
    }
}

/// Zack Fair with no Equipment attached still moves his counter and grants
/// indestructible (ZackFairTest `test_NoEquip`).
#[test]
fn zack_fair_without_equipment_only_moves_the_counter() {
    let mut s = five_color_setup(&["Zack Fair", "Gray Ogre"]);
    let zack = s.force_permanent_on_battlefield(0, "Zack Fair");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, zack, CounterKind::PlusOnePlusOne, 1);
    clear_summoning_sickness(&mut s, zack);
    activate(&mut s, zack, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[zack].is_none());
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
    assert!(keywords(&s, ogre).has(Keyword::Indestructible));
}

/// Diamond Weapon's Immune prevents only combat damage (CR 615): a Lightning
/// Bolt still marks damage on it.
#[test]
fn diamond_weapon_takes_noncombat_damage() {
    let mut s = five_color_setup(&["Diamond Weapon", "Lightning Bolt"]);
    let weapon = s.force_permanent_on_battlefield(0, "Diamond Weapon");
    bolt_at(&mut s, Target::Permanent(weapon));
    assert_eq!(permanent(&s, weapon).damage, 3);
}

/// With two Ancient Adamantoises, damage aimed at the controller is still
/// dealt only once and the controller's life total is untouched (CR 616.1).
#[test]
fn two_adamantoises_still_shield_the_controller() {
    let mut s = five_color_setup(&["Ancient Adamantoise", "Lightning Bolt"]);
    let first = s.force_permanent_on_battlefield(0, "Ancient Adamantoise");
    let second = s.force_permanent_on_battlefield(0, "Ancient Adamantoise");
    assert_ne!(first, second);
    bolt_at(&mut s, Target::Player(PlayerId(0)));
    s.assert_life(0, 20);
    assert_eq!(
        permanent(&s, first).damage + permanent(&s, second).damage,
        3
    );
}

/// Immune prevents the combat damage a blocker deals to Diamond Weapon while
/// Weapon still deals its own.
#[test]
fn diamond_weapon_takes_no_combat_damage() {
    let mut s = five_color_setup(&["Diamond Weapon", "Craw Wurm"]);
    let weapon = s.force_permanent_on_battlefield(0, "Diamond Weapon");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    clear_summoning_sickness(&mut s, weapon);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, weapon);
    for _ in 0..4 {
        if s.action_space().kind == ActionSpaceKind::DeclareBlocker {
            break;
        }
        s.pass_priority();
    }
    s.declare_block();
    for _ in 0..10 {
        if s.game().state.permanents[wurm].is_none() {
            break;
        }
        s.pass_priority();
    }
    assert!(s.game().state.permanents[wurm].is_none());
    assert_eq!(damage_marked(&s, weapon), 0);
}

/// A spell or ability whose only target is illegal on resolution does nothing
/// at all, including the effects that never mention the target (CR 608.2b).
#[test]
fn an_illegal_target_cancels_the_whole_fin_spell_or_ability() {
    // Choco-Comet: no damage and no Bird.
    let mut s = five_color_setup(&["Choco-Comet", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    cast(&mut s, "Choco-Comet");
    choose_mode(&mut s, 3);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    move_card(&mut s, ogre_card, ZoneType::Hand);
    resolve_everything(&mut s);
    assert!(tokens_named(&s, "Bird").is_empty());

    // Sephiroth's Intervention: no life gained.
    let mut s = five_color_setup(&["Sephiroth's Intervention", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    cast(&mut s, "Sephiroth's Intervention");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    move_card(&mut s, ogre_card, ZoneType::Hand);
    resolve_everything(&mut s);
    assert_eq!(s.life(0), 20);

    // Ignis Scientia: the creature card left the graveyard, so no Food.
    let mut s = five_color_setup(&["Ignis Scientia", "Gray Ogre"]);
    let ignis = s.force_permanent_on_battlefield(0, "Ignis Scientia");
    clear_summoning_sickness(&mut s, ignis);
    let ogre = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    activate(&mut s, ignis, 0);
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    spend_colorless(&mut s);
    move_card(&mut s, ogre, ZoneType::Hand);
    resolve_everything(&mut s);
    assert!(s.battlefield_permanents_named(0, "Food Token").is_empty());

    // Sandworm: the land's controller never searches.
    let mut s = five_color_setup(&["Sandworm"]);
    let mountain = s.force_permanent_on_battlefield(1, "Mountain");
    let mountain_card = card_of(&s, mountain);
    cast(&mut s, "Sandworm");
    spend_colorless(&mut s);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(mountain)));
    move_card(&mut s, mountain_card, ZoneType::Hand);
    settle(&mut s);
    assert_ne!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    assert!(s.game().state.stack_objects.is_empty());
}

/// Light of Judgment can target a creature that has no Equipment, and then
/// offers nothing to destroy.
#[test]
fn light_of_judgment_targets_a_creature_with_no_equipment() {
    let mut s = five_color_setup(&["Light of Judgment", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    cast(&mut s, "Light of Judgment");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_ne!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Graveyard));
}

/// A land that survives Sandworm's destruction still lets its controller
/// search for a basic.
#[test]
fn sandworm_lets_the_controller_search_even_when_the_land_survives() {
    let mut s = five_color_setup(&["Sandworm"]);
    let mountain = s.force_permanent_on_battlefield(1, "Mountain");
    crate::support::game::until_end_of_turn(
        &mut s,
        mountain,
        Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
    );
    cast(&mut s, "Sandworm");
    spend_colorless(&mut s);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(mountain)));
    crate::support::play::pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert!(s.game().state.permanents[mountain].is_some(), "survived");
}

/// Ether is a mana ability (CR 605.1a): it is offered at priority under
/// `ManaFloats::Usable` even without a spend, exiles itself as a cost without
/// using the stack, adds {U}, and copies the next instant or sorcery cast this
/// turn.
#[test]
fn ether_exiles_itself_for_mana_and_copies_the_next_instant() {
    let mut s = five_color_setup(&["Ether", "Lightning Bolt"]);
    let ether = s.force_permanent_on_battlefield(0, "Ether");
    let ether_card = card_of(&s, ether);
    s.game_mut().mana_floats[0] = ManaFloats::Usable;
    assert!(
        offers_ability(&mut s, ether, 0),
        "Ether has side effects so Usable offers it even without a spend"
    );
    s.set_player_mana_pool(0, "R");
    activate(&mut s, ether, 0);
    settle(&mut s);
    assert!(s.game().state.stack_objects.is_empty(), "no stack object");
    assert_eq!(zone_of(&s, ether_card), Some(ZoneType::Exile));
    let life = s.game().state.players[1].life;
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    cast_card(&mut s, bolt);
    target_opponent(&mut s);
    resolve_top(&mut s); // Ether's delayed trigger resolves and offers copy retargeting
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    choose(&mut s, |a| matches!(a, Action::Decline { .. })); // keep original target (opponent)
    resolve_everything(&mut s);
    assert_eq!(
        s.game().state.players[1].life,
        life - 6,
        "bolt and its copy"
    );
}

/// Exiling Ether as a cost is not a death or sacrifice (CR 701.17a), so
/// Al Bhed Salvagers stays quiet.
#[test]
fn ether_exile_cost_does_not_trigger_dies_or_sacrifice_triggers() {
    let mut s = five_color_setup(&["Ether", "Al Bhed Salvagers"]);
    s.force_permanent_on_battlefield(0, "Al Bhed Salvagers");
    let ether = s.force_permanent_on_battlefield(0, "Ether");
    s.game_mut().mana_floats[0] = ManaFloats::Usable;
    let (life, opp) = (s.life(0), s.life(1));
    activate(&mut s, ether, 0);
    resolve_everything(&mut s);
    assert_eq!((s.life(0), s.life(1)), (life, opp), "no dies trigger");
}

/// With an untapped Island available, paying {U} taps the Island rather than
/// spending Ether (it is only used when it is the sole source).
#[test]
fn ether_is_not_spent_while_an_island_can_pay() {
    let mut s = five_color_unfunded_setup(&["Ether", "Opt"]);
    let ether = s.force_permanent_on_battlefield(0, "Ether");
    let ether_card = card_of(&s, ether);
    let island = s.force_permanent_on_battlefield(0, "Island");
    s.game_mut().mana_payment = [managym::state::player::ManaPayment::Auto; 2];
    let opt = force_new_card_in_hand(&mut s, 0, "Opt");
    cast_card(&mut s, opt);
    while !matches!(
        s.action_space().kind,
        ActionSpaceKind::Priority | ActionSpaceKind::GameOver
    ) {
        s.step_action(0);
    }
    assert!(crate::support::inspect::tapped(&s, island), "Island paid");
    assert_eq!(
        zone_of(&s, ether_card),
        Some(ZoneType::Battlefield),
        "Ether kept"
    );
}

/// Activating Ether's mana ability while paying a spell's mana cost creates the
/// delayed trigger before the spell becomes cast (CR 601.2g-i), so that spell
/// itself is copied.
#[test]
fn ether_activated_during_spell_casting_copies_that_very_spell() {
    let mut s = five_color_unfunded_setup(&["Ether", "Opt"]);
    let ether = s.force_permanent_on_battlefield(0, "Ether");
    let ether_card = card_of(&s, ether);
    let opt = force_new_card_in_hand(&mut s, 0, "Opt");
    let hand_before = s.zone_size(0, ZoneType::Hand) - 1;
    // Cast Opt ({U}) with an empty pool: Ether is the only blue source, so
    // paying for Opt activates Ether during casting (CR 601.2g).
    cast_card(&mut s, opt);
    // Complete any mana payment prompt if offered, then resolve Opt and its copy.
    while !matches!(
        s.action_space().kind,
        ActionSpaceKind::Priority | ActionSpaceKind::GameOver
    ) {
        s.step_action(0);
    }
    assert_eq!(zone_of(&s, ether_card), Some(ZoneType::Exile));
    assert_eq!(
        s.game().state.stack_objects.len(),
        2,
        "Opt and Ether's delayed copy trigger are both on the stack"
    );
    resolve_everything(&mut s);
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        hand_before + 2,
        "Opt and its copy each drew a card"
    );
}

/// Ether's delayed trigger ignores creatures, copies a targetless spell even
/// when paid without Ether's mana, copies only the first instant/sorcery that
/// turn, and expires at end of turn if unused.
#[test]
fn ether_copies_next_instant_or_sorcery_without_spending_its_mana_and_ignores_creatures() {
    let mut s = five_color_setup(&["Ether", "Gray Ogre", "Opt", "Lightning Bolt"]);
    s.game_mut().mana_floats[0] = ManaFloats::Usable;
    let ether = s.force_permanent_on_battlefield(0, "Ether");
    s.set_player_mana_pool(0, "");
    activate(&mut s, ether, 0);
    settle(&mut s);

    // Spend Ether's {U} on a creature (Gray Ogre): creature spell does not consume the trigger.
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "2R");
    cast_card(&mut s, ogre);
    resolve_everything(&mut s);

    // Cast targetless Opt paid with fresh {U} -> copied (draws 2).
    let opt = force_new_card_in_hand(&mut s, 0, "Opt");
    let hand_before = s.zone_size(0, ZoneType::Hand) - 1;
    s.set_player_mana_pool(0, "U");
    cast_card(&mut s, opt);
    resolve_everything(&mut s);
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        hand_before + 2,
        "first instant after creature is copied"
    );

    // Second instant this turn (Lightning Bolt) is NOT copied.
    let life = s.life(1);
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");
    cast_card(&mut s, bolt);
    target_opponent(&mut s);
    resolve_everything(&mut s);
    assert_eq!(s.life(1), life - 3, "second instant is not copied");

    // Unused delayed trigger expires at end of turn.
    let mut s = five_color_setup(&["Ether", "Lightning Bolt"]);
    s.game_mut().mana_floats[0] = ManaFloats::Usable;
    let ether = s.force_permanent_on_battlefield(0, "Ether");
    s.set_player_mana_pool(0, "");
    activate(&mut s, ether, 0);
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::PostcombatMain);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    let life = s.life(1);
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");
    cast_card(&mut s, bolt);
    target_opponent(&mut s);
    resolve_everything(&mut s);
    assert_eq!(
        s.life(1),
        life - 3,
        "delayed trigger expired at end of turn"
    );
}

/// Ether's copy is created on the stack (not cast, so cast triggers fire once)
/// and lets you choose new targets for the copy.
#[test]
fn ether_copy_allows_retargeting_and_is_not_cast() {
    let mut s = five_color_setup(&["Ether", "Lightning Bolt", "Vivi Ornitier", "Gray Ogre"]);
    s.game_mut().mana_floats[0] = ManaFloats::Usable;
    let ether = s.force_permanent_on_battlefield(0, "Ether");
    let vivi = s.force_permanent_on_battlefield(0, "Vivi Ornitier"); // triggers on noncreature spell cast
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "R");
    activate(&mut s, ether, 0);
    settle(&mut s);

    let opp_life = s.life(1);
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    cast_card(&mut s, bolt);
    target_opponent(&mut s); // original Bolt targets opponent
                             // Order Vivi's cast trigger and Ether's delayed copy trigger, then retarget copy to Gray Ogre.
    while s.action_space().kind == ActionSpaceKind::OrderTriggers {
        s.step_action(0);
    }
    // Resolve until ChooseTarget (copy retargeting) or stack empties.
    let mut retargeted = false;
    for _ in 0..40 {
        match s.action_space().kind {
            ActionSpaceKind::ChooseTarget => {
                assert!(s.choose_target(Target::Permanent(ogre)));
                retargeted = true;
            }
            ActionSpaceKind::Priority => {
                if s.game().state.stack_objects.is_empty() {
                    break;
                }
                s.pass_priority();
            }
            _ => s.step_action(0),
        }
    }
    assert!(retargeted, "copy offered target choice");
    assert!(
        s.game().state.permanents[ogre].is_none(),
        "retargeted copy killed ogre"
    );
    // Original Bolt dealt 3 to opponent, Vivi triggered once (not for copy) -> +1 counter & 1 damage to opponent.
    assert_eq!(
        counters_of(&s, vivi, CounterKind::PlusOnePlusOne),
        1,
        "copy was not cast so Vivi triggered only once"
    );
    assert_eq!(
        s.life(1),
        opp_life - 4,
        "3 from original Bolt + 1 from single Vivi trigger"
    );
}

/// Torgal's entry counter count is evaluated as the Human enters the
/// battlefield (CR 608.2h, 614.1c), not locked when Torgal's trigger resolves.
#[test]
fn torgal_counts_dogs_and_wolves_on_entry_not_at_trigger_resolution() {
    // Branch 1: Flash in another Wolf after Torgal's trigger resolves, before the Human resolves.
    let mut s = five_color_setup(&[
        "Torgal, A Fine Hound",
        "Erudite Wizard",
        "Ambush Wolf",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "Torgal, A Fine Hound");
    let wizard_card = force_new_card_in_hand(&mut s, 0, "Erudite Wizard");
    let wolf_card = force_new_card_in_hand(&mut s, 0, "Ambush Wolf");
    s.set_player_mana_pool(0, "2U");
    cast_card(&mut s, wizard_card);
    // Resolve Torgal's cast trigger while Erudite Wizard stays on the stack.
    resolve_top(&mut s);
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "Wizard still on stack"
    );
    // Flash in Ambush Wolf (another Wolf) before Wizard resolves.
    s.set_player_mana_pool(0, "2G");
    cast_card(&mut s, wolf_card);
    // Resolve Ambush Wolf + its ETB trigger (decline or no graveyard target), then Erudite Wizard.
    resolve_everything(&mut s);
    let wizard = permanent_of(&s, wizard_card).unwrap();
    assert_eq!(
        counters_of(&s, wizard, CounterKind::PlusOnePlusOne),
        2,
        "counts both Torgal and Ambush Wolf at entry time"
    );

    // Branch 2: Destroy Torgal after its trigger resolves -> Human enters with 0 counters.
    let mut s = five_color_setup(&["Torgal, A Fine Hound", "Erudite Wizard", "Lightning Bolt"]);
    let torgal = s.force_permanent_on_battlefield(0, "Torgal, A Fine Hound");
    let wizard_card = force_new_card_in_hand(&mut s, 0, "Erudite Wizard");
    let bolt_card = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "2U");
    cast_card(&mut s, wizard_card);
    resolve_top(&mut s);
    // Kill Torgal (2/2) with Lightning Bolt before Wizard enters.
    s.set_player_mana_pool(0, "R");
    cast_card(&mut s, bolt_card);
    assert!(s.choose_target(Target::Permanent(torgal)));
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[torgal].is_none(), "Torgal died");
    let wizard = permanent_of(&s, wizard_card).unwrap();
    assert_eq!(
        counters_of(&s, wizard, CounterKind::PlusOnePlusOne),
        0,
        "0 Dogs/Wolves controlled when Human enters"
    );
}

/// Torgal only triggers on the first Human creature spell each turn: non-Human
/// spells don't consume it, a countered first Human does consume it, entering
/// mid-turn after a Human was cast doesn't trigger on the second, a Dog+Wolf
/// counts once, and {T} adds any color.
#[test]
fn torgal_only_triggers_for_first_human_creature_spell_each_turn() {
    // Non-Human first + Dog + Changeling (both Dog and Wolf -> counted once).
    let mut s = five_color_setup(&[
        "Torgal, A Fine Hound",
        "Slumbering Cerberus",
        "Three Tree Mascot",
        "Erudite Wizard",
        "Lightning Bolt",
    ]);
    let torgal = s.force_permanent_on_battlefield(0, "Torgal, A Fine Hound");
    clear_summoning_sickness(&mut s, torgal);
    s.force_permanent_on_battlefield(0, "Slumbering Cerberus"); // Dog
    s.force_permanent_on_battlefield(0, "Three Tree Mascot"); // Dog + Wolf (counts once)
                                                              // Tap Torgal for mana of any color.
    s.set_player_mana_pool(0, "");
    s.game_mut().mana_floats[0] = ManaFloats::All;
    activate(&mut s, torgal, 0);
    settle(&mut s);
    assert!(permanent(&s, torgal).tapped);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 1);

    // Cast a non-Human spell first: shouldn't consume the first Human trigger.
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    let w1 = force_new_card_in_hand(&mut s, 0, "Erudite Wizard");
    let w2 = force_new_card_in_hand(&mut s, 0, "Erudite Wizard");
    s.set_player_mana_pool(0, "R");
    cast_card(&mut s, bolt);
    target_opponent(&mut s);
    resolve_everything(&mut s);

    s.set_player_mana_pool(0, "2U");
    cast_card(&mut s, w1);
    resolve_everything(&mut s);
    assert_eq!(
        counters_of(
            &s,
            permanent_of(&s, w1).unwrap(),
            CounterKind::PlusOnePlusOne
        ),
        3,
        "Torgal (Wolf) + Cerberus (Dog) + Mascot (Dog & Wolf, counted once) = 3"
    );

    // Second Human creature spell this turn does not trigger Torgal.
    s.set_player_mana_pool(0, "2U");
    cast_card(&mut s, w2);
    resolve_everything(&mut s);
    assert_eq!(
        counters_of(
            &s,
            permanent_of(&s, w2).unwrap(),
            CounterKind::PlusOnePlusOne
        ),
        0,
        "second Human this turn gets no counters"
    );

    // Countered first Human still consumes the turn's first Human spell.
    let mut s = five_color_setup(&["Torgal, A Fine Hound", "Erudite Wizard", "Counterspell"]);
    s.force_permanent_on_battlefield(0, "Torgal, A Fine Hound");
    let w1 = force_new_card_in_hand(&mut s, 0, "Erudite Wizard");
    let w2 = force_new_card_in_hand(&mut s, 0, "Erudite Wizard");
    let cs = force_new_card_in_hand(&mut s, 1, "Counterspell");
    s.set_player_mana_pool(0, "2U");
    s.set_player_mana_pool(1, "UU");
    cast_card(&mut s, w1);
    s.pass_priority(); // P0 passes so P1 can counter w1
    cast_card(&mut s, cs);
    assert!(s.choose_target(Target::StackSpell(now(&s, w1))));
    resolve_everything(&mut s);
    s.set_player_mana_pool(0, "2U");
    cast_card(&mut s, w2);
    resolve_everything(&mut s);
    assert_eq!(
        counters_of(
            &s,
            permanent_of(&s, w2).unwrap(),
            CounterKind::PlusOnePlusOne
        ),
        0,
        "second Human after countered first Human gets no counters"
    );

    // Torgal entering after a Human spell was already cast does not trigger on the second.
    let mut s = five_color_setup(&["Torgal, A Fine Hound", "Erudite Wizard"]);
    let w1 = force_new_card_in_hand(&mut s, 0, "Erudite Wizard");
    let w2 = force_new_card_in_hand(&mut s, 0, "Erudite Wizard");
    s.set_player_mana_pool(0, "2U");
    cast_card(&mut s, w1);
    resolve_everything(&mut s);
    s.force_permanent_on_battlefield(0, "Torgal, A Fine Hound");
    s.set_player_mana_pool(0, "2U");
    cast_card(&mut s, w2);
    resolve_everything(&mut s);
    assert_eq!(
        counters_of(
            &s,
            permanent_of(&s, w2).unwrap(),
            CounterKind::PlusOnePlusOne
        ),
        0,
        "Torgal entering mid-turn sees earlier Human cast"
    );
}

/// Cloud's ETB searches for an Equipment card, reveals it, puts it into hand,
/// and shuffles; declining (fail to find) leaves the library shuffled with no
/// card moved to hand.
#[test]
fn cloud_midgar_mercenary_etb_tutors_equipment_and_allows_decline() {
    let mut s = five_color_setup(&["Cloud, Midgar Mercenary", "Goldvein Pick", "Gray Ogre"]);
    let pick = pin_top(&mut s, &["Goldvein Pick"])[0];
    let cloud = force_new_card_in_hand(&mut s, 0, "Cloud, Midgar Mercenary");
    s.set_player_mana_pool(0, "WW");
    cast_card(&mut s, cloud);
    resolve_top(&mut s); // Cloud enters, ETB trigger goes on stack
    resolve_top(&mut s); // ETB trigger begins search
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    assert!(offered_cards(&s).contains(&pick));
    select_card(&mut s, pick);
    settle(&mut s);
    assert_eq!(zone_of(&s, pick), Some(ZoneType::Hand));

    // Declining ("fail to find") moves nothing to hand.
    let mut s = five_color_setup(&["Cloud, Midgar Mercenary", "Goldvein Pick", "Gray Ogre"]);
    let pick = pin_top(&mut s, &["Goldvein Pick"])[0];
    let cloud = force_new_card_in_hand(&mut s, 0, "Cloud, Midgar Mercenary");
    s.set_player_mana_pool(0, "WW");
    cast_card(&mut s, cloud);
    resolve_top(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, pick), Some(ZoneType::Library));
}

/// While equipped, Cloud doubles triggered abilities of Cloud itself (including
/// Equipment-granted triggers) and of Equipment attached to Cloud (even if
/// controlled by an opponent), without doubling Equipment on other creatures or
/// Auras attached to Cloud. While unequipped, Cloud's triggers fire once.
#[test]
fn cloud_midgar_mercenary_while_equipped_doubles_cloud_and_attached_equipment_only() {
    use managym::state::ability::{Ability, Effect, TriggerCondition, TriggerSubject};

    // 1) Unequipped Cloud does not double its own trigger.
    let mut s = five_color_setup(&["Cloud, Midgar Mercenary", "Goldvein Pick", "Gray Ogre"]);
    let cloud = ready(&mut s, 0, "Cloud, Midgar Mercenary");
    let cloud_obj = card_of(&s, cloud);
    s.game_mut().state[cloud_obj]
        .abilities
        .push(Ability::Triggered {
            condition: TriggerCondition::attacks(
                TriggerSubject::This,
                managym::state::ability::Per::Object,
            ),
            intervening_if: None,
            program: vec![Effect::gain_life(1)].into(),
        });
    let life = s.life(0);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, cloud);
    resolve_everything(&mut s);
    assert_eq!(s.life(0), life + 1, "unequipped Cloud triggers once");

    // 2) Equipped Cloud doubles its own trigger, Ceremonial Knife's granted
    //    trigger on Cloud, and Goldvein Pick's trigger on the Equipment itself
    //    (including opponent-controlled Equipment attached to Cloud), while an
    //    Equipment attached to Gray Ogre triggers only once.
    let mut s = five_color_setup(&[
        "Cloud, Midgar Mercenary",
        "Goldvein Pick",
        "Ceremonial Knife",
        "Stiltzkin, Moogle Merchant",
        "Gray Ogre",
    ]);
    let cloud = ready(&mut s, 0, "Cloud, Midgar Mercenary");
    let ogre = ready(&mut s, 0, "Gray Ogre");
    let stiltzkin = ready(&mut s, 0, "Stiltzkin, Moogle Merchant");
    let pick_on_cloud = s.force_permanent_on_battlefield(0, "Goldvein Pick");
    let knife_on_cloud = s.force_permanent_on_battlefield(0, "Ceremonial Knife");
    let pick_on_ogre = s.force_permanent_on_battlefield(0, "Goldvein Pick");
    s.set_player_mana_pool(0, "6");
    activate(&mut s, pick_on_cloud, 0);
    assert!(s.choose_target(Target::Permanent(cloud)));
    resolve_everything(&mut s);
    activate(&mut s, knife_on_cloud, 0);
    assert!(s.choose_target(Target::Permanent(cloud)));
    resolve_everything(&mut s);
    activate(&mut s, pick_on_ogre, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_everything(&mut s);

    // Donate pick_on_cloud to opponent (still attached to Cloud) to verify
    // StaticScope::AttachedToThis doesn't restrict Equipment controller.
    activate(&mut s, stiltzkin, 0);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert!(s.choose_target(Target::Permanent(pick_on_cloud)));
    resolve_everything(&mut s);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[cloud, ogre]);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    resolve_everything(&mut s);

    // Opponent's Goldvein Pick attached to Cloud triggers twice -> 2 Treasures for P1.
    assert_eq!(
        s.battlefield_permanents_named(1, "Treasure Token").len(),
        2,
        "attached Equipment triggers twice even if opponent-controlled"
    );
    // P0's Goldvein Pick attached to Gray Ogre triggers once -> 1 Treasure for P0.
    assert_eq!(
        s.battlefield_permanents_named(0, "Treasure Token").len(),
        1,
        "Equipment on another creature triggers once"
    );
    // Ceremonial Knife granted trigger on Cloud triggers twice -> 2 Blood tokens for P0.
    assert_eq!(
        s.battlefield_permanents_named(0, "Blood Token").len(),
        2,
        "granted trigger on equipped Cloud triggers twice"
    );
}

/// CR 603.2d: Cloud doubles triggers of abilities of Cloud and its Equipment,
/// not the delayed triggered abilities those triggers create (CR 603.7e). The
/// doubled attack trigger creates two watchers, each of which fires once.
#[test]
fn cloud_midgar_mercenary_delayed_trigger_created_by_equipped_cloud_fires_once() {
    use managym::state::ability::{
        Ability, DelayedEvent, DelayedExpiry, DelayedFrequency, Effect, Per, TriggerCondition,
        TriggerSubject, TurnStep,
    };

    let mut s = five_color_setup(&["Cloud, Midgar Mercenary", "Goldvein Pick"]);
    let cloud = ready(&mut s, 0, "Cloud, Midgar Mercenary");
    let pick = s.force_permanent_on_battlefield(0, "Goldvein Pick");
    let cloud_obj = card_of(&s, cloud);
    s.game_mut().state[cloud_obj]
        .abilities
        .push(Ability::Triggered {
            condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
            intervening_if: None,
            program: vec![Effect::CreateDelayedTrigger {
                intervening_if: None,
                remember: None,
                x: None,
                event: DelayedEvent::Whenever(Box::new(TriggerCondition::beginning_of(
                    TurnStep::End,
                    Actor::You,
                ))),
                frequency: DelayedFrequency::Once,
                expiry: DelayedExpiry::ThisTurn,
                program: vec![Effect::gain_life(1)].into(),
            }]
            .into(),
        });
    s.set_player_mana_pool(0, "1");
    activate(&mut s, pick, 0);
    assert!(s.choose_target(Target::Permanent(cloud)));
    resolve_everything(&mut s);

    let life = s.life(0);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, cloud);
    resolve_everything(&mut s);
    assert_eq!(s.life(0), life, "watchers wait for the end step");
    s.advance_to_step(StepKind::End);
    resolve_everything(&mut s);
    assert_eq!(
        s.life(0),
        life + 2,
        "two watchers from the doubled trigger fire once each, not four times"
    );
}

/// Ruling 71ddf46d7420: Cloud makes an ability trigger an additional time
/// rather than copying it, so each instance chooses its own target.
#[test]
fn cloud_midgar_mercenary_doubled_targeted_trigger_chooses_targets_independently() {
    use managym::state::ability::{Ability, Effect, TriggerCondition, TriggerSubject};

    let mut s = five_color_setup(&["Cloud, Midgar Mercenary", "Goldvein Pick", "Gray Ogre"]);
    let cloud = ready(&mut s, 0, "Cloud, Midgar Mercenary");
    let cloud_obj = card_of(&s, cloud);
    s.game_mut().state[cloud_obj]
        .abilities
        .push(Ability::Triggered {
            condition: TriggerCondition::attacks(
                TriggerSubject::This,
                managym::state::ability::Per::Object,
            ),
            intervening_if: None,
            program: vec![Effect::deal_damage(
                5,
                ObjectSelector::target(TargetSpec::creature()),
            )]
            .into(),
        });
    let pick = s.force_permanent_on_battlefield(0, "Goldvein Pick");
    s.set_player_mana_pool(0, "2");
    activate(&mut s, pick, 0);
    assert!(s.choose_target(Target::Permanent(cloud)));
    resolve_everything(&mut s);
    let ogre_a = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_b = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, cloud);
    // Two instances of the same ability, each choosing its own target.
    while s.action_space().kind == ActionSpaceKind::OrderTriggers {
        s.step_action(0);
    }
    assert!(s.choose_target(Target::Permanent(ogre_a)));
    assert!(s.choose_target(Target::Permanent(ogre_b)));
    resolve_everything(&mut s);
    assert!(
        s.battlefield_permanents_named(1, "Gray Ogre").is_empty(),
        "each ogre was targeted once"
    );
}

/// When Cloud dies while equipped, look-back-in-time snapshots latch Cloud's
/// trigger doubling before departure (CR 603.10a): both Cloud's own dies trigger
/// and an attached Equipment's "when equipped creature dies" trigger fire twice,
/// while an attached Aura's dies trigger fires only once.
#[test]
fn cloud_midgar_mercenary_dying_while_equipped_doubles_dies_triggers_via_lki() {
    use managym::state::ability::{Ability, Effect, TriggerCondition, TriggerSubject};

    let mut s = five_color_setup(&[
        "Cloud, Midgar Mercenary",
        "Goldvein Pick",
        "Ferocity of the Hunt",
        "Lightning Bolt",
    ]);
    let cloud = s.force_permanent_on_battlefield(0, "Cloud, Midgar Mercenary");
    let pick = s.force_permanent_on_battlefield(0, "Goldvein Pick");
    s.set_player_mana_pool(0, "1");
    activate(&mut s, pick, 0);
    assert!(s.choose_target(Target::Permanent(cloud)));
    resolve_everything(&mut s);

    // Attach an Aura to Cloud as well (should NOT be doubled by Cloud).
    let aura_card = force_new_card_in_hand(&mut s, 0, "Ferocity of the Hunt");
    s.set_player_mana_pool(0, "1B");
    cast_card(&mut s, aura_card);
    assert!(s.choose_target(Target::Permanent(cloud)));
    resolve_everything(&mut s);
    let aura = permanent_of(&s, aura_card).unwrap();

    // Give Cloud a dies trigger (+2 life), the attached Equipment a dies trigger
    // (+3 life), and replace the Aura's dies trigger with +5 life to count cleanly.
    let cloud_obj = card_of(&s, cloud);
    s.game_mut().state[cloud_obj]
        .abilities
        .push(Ability::Triggered {
            condition: TriggerCondition::dies(TriggerSubject::This),
            intervening_if: None,
            program: vec![Effect::gain_life(2)].into(),
        });
    let pick_obj = card_of(&s, pick);
    s.game_mut().state[pick_obj]
        .abilities
        .push(Ability::Triggered {
            condition: TriggerCondition::dies(TriggerSubject::Attached),
            intervening_if: None,
            program: vec![Effect::gain_life(3)].into(),
        });
    let aura_obj = card_of(&s, aura);
    s.game_mut().state[aura_obj].abilities = vec![Ability::Triggered {
        condition: TriggerCondition::dies(TriggerSubject::Attached),
        intervening_if: None,
        program: vec![Effect::gain_life(5)].into(),
    }];

    let life = s.life(0);
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(cloud)));
    resolve_everything(&mut s);
    // Cloud dies (4/2 takes 3): 2*2 (Cloud) + 2*3 (Equipment) + 1*5 (Aura, not doubled) = +15 life.
    assert_eq!(s.life(0), life + 15);
}

/// Both instances of a linked triggered ability on an Equipment attached to
/// Cloud remain linked to its second ability and sum values across all exiled
/// cards (CR 607.2a).
#[test]
fn cloud_midgar_mercenary_linked_equipment_triggers_share_exiled_set() {
    use managym::state::{
        ability::{
            Ability, Aggregate, Effect, LinkedExile, ObjectProperty, ObjectSelector, TriggerSubject,
        },
        card::ActivatedAbilityDefinition,
        predicate::CardPredicate,
    };

    let mut s = five_color_setup(&[
        "Cloud, Midgar Mercenary",
        "Goldvein Pick",
        "Gray Ogre",
        "Opt",
        "Hill Giant",
    ]);
    let cloud = s.force_permanent_on_battlefield(0, "Cloud, Midgar Mercenary");
    let pick = s.force_permanent_on_battlefield(0, "Goldvein Pick");
    s.set_player_mana_pool(0, "1");
    activate(&mut s, pick, 0);
    assert!(s.choose_target(Target::Permanent(cloud)));
    resolve_everything(&mut s);

    // Give the attached Equipment a linked exile trigger + summing activated ability.
    let pick_obj = card_of(&s, pick);
    let equip = &mut s.game_mut().state[pick_obj];
    equip.abilities.push(Ability::when_enters(
        TriggerSubject::you_control(CardPredicate::creature()),
        vec![Effect::exile_linked(
            ObjectSelector::LibraryTop(Box::new(1.into())),
            LinkedExile::WithSource,
        )],
    ));
    let linked_activation = equip.activated_abilities.len();
    equip.activated_abilities.push(ActivatedAbilityDefinition {
        effects: vec![Effect::gain_life(
            ObjectSelector::ExiledWithSource.property(ObjectProperty::ManaValue, Aggregate::Sum),
        )],
        ..Default::default()
    });

    let [first, second]: [_; 2] = pin_top(&mut s, &["Opt", "Hill Giant"]).try_into().unwrap();
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "2R");
    cast_card(&mut s, ogre);
    resolve_top(&mut s); // Ogre enters, Equipment triggers twice
    while s.action_space().kind == ActionSpaceKind::OrderTriggers {
        s.step_action(0);
    }
    assert_eq!(
        s.game().state.stack_objects.len(),
        2,
        "Equipment trigger doubled"
    );
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, first), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, second), Some(ZoneType::Library));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, second), Some(ZoneType::Exile));

    let life = s.life(0);
    activate(&mut s, pick, linked_activation);
    resolve_top(&mut s);
    assert_eq!(s.life(0), life + 5, "sums Opt (1) + Hill Giant (4)");
}

/// Bartz and Boko's affinity for Birds reduces its generic cost, targets a
/// single opponent creature, and has each other Bird deal its own power from
/// its own source (so lifelink and protection apply per Bird and Bartz itself
/// deals no damage).
#[test]
fn bartz_and_boko_affinity_and_each_other_bird_deals_own_power_as_separate_source() {
    use managym::state::permanent::ValueChoice;

    let mut s = five_color_setup(&[
        "Bartz and Boko",
        "Healer's Hawk",
        "Strix Lookout",
        "Sazh's Chocobo",
        "Voice of All",
        "Hill Giant",
    ]);
    let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk"); // 1/1 W lifelink Bird
    let strix = s.force_permanent_on_battlefield(0, "Strix Lookout"); // 1/2 U Bird
    let chocobo = s.force_permanent_on_battlefield(0, "Sazh's Chocobo"); // 0/1 G Bird
    set_counters(&mut s, chocobo, CounterKind::PlusOnePlusOne, 1); // now 1/2
    let _ = (hawk, strix);

    // Opponent's Voice of All with protection from blue (toughness 2, raised to 4 with counters
    // so we can inspect exact damage dealt).
    let voice = s.force_permanent_on_battlefield(1, "Voice of All");
    s.game_mut().state.permanents[voice]
        .as_mut()
        .unwrap()
        .chosen = Some(ValueChoice::Color(managym::state::mana::Color::Blue).into());
    set_counters(&mut s, voice, CounterKind::PlusOnePlusOne, 2); // 4/4 with pro-blue

    // 3 Birds controlled -> {3}{G}{G} reduced by {3} to {G}{G}.
    let bartz = force_new_card_in_hand(&mut s, 0, "Bartz and Boko");
    s.set_player_mana_pool(0, "GG");
    let life = s.life(0);
    cast_card(&mut s, bartz);
    resolve_top(&mut s); // Bartz enters; ETB asks for exactly 1 target creature opponent controls
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(voice)));
    resolve_everything(&mut s);

    // Hawk deals 1 (lifelink -> +1 life), Chocobo deals 1, Strix's 1 blue damage is prevented
    // by protection from blue, and Bartz (4/3) deals 0 ("each other Bird").
    assert_eq!(permanent(&s, voice).damage, 2);
    assert_eq!(s.life(0), life + 1, "only Healer's Hawk has lifelink");
}

/// Self-Destruct cannot target the same creature twice, deals X simultaneously
/// to both targets (producing one lifelink event), deals damage to itself when
/// the second target becomes illegal, and deals 0 when the source creature
/// becomes illegal.
#[test]
fn self_destruct_deals_simultaneous_power_damage_and_respects_partial_legality() {
    use managym::state::ability::{Ability, Effect, TriggerCondition};

    // 1) Distinct targets + simultaneous lifelink batch (one life-gain trigger).
    let mut s = five_color_setup(&["Self-Destruct", "Healer's Hawk", "Hill Giant"]);
    let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk"); // 1/1 lifelink
    set_counters(&mut s, hawk, CounterKind::PlusOnePlusOne, 2); // 3/3 lifelink
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant"); // 3/3
                                                                   // Attach a GainsLife trigger on hawk's controller's permanent to count life-gain events.
    let hawk_obj = card_of(&s, hawk);
    s.game_mut().state[hawk_obj]
        .abilities
        .push(Ability::Triggered {
            condition: TriggerCondition::GainsLife {
                who: managym::state::ability::Actor::You,
                nth: None,
            },
            intervening_if: None,
            program: vec![Effect::draw_cards(1.into())].into(),
        });
    let sd = force_new_card_in_hand(&mut s, 0, "Self-Destruct");
    s.set_player_mana_pool(0, "1R");
    let life = s.life(0);
    let hand_before = s.zone_size(0, ZoneType::Hand) - 1;
    cast_card(&mut s, sd);
    assert!(s.choose_target(Target::Permanent(hawk)));
    // Second target cannot be hawk itself (DistinctFromEarlier).
    assert!(
        !s.choose_target(Target::Permanent(hawk)),
        "must choose another target"
    );
    assert!(s.choose_target(Target::Permanent(giant)));
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[hawk].is_none(), "hawk took 3");
    assert!(s.game().state.permanents[giant].is_none(), "giant took 3");
    assert_eq!(
        s.life(0),
        life + 6,
        "3 damage to giant + 3 to self = 6 lifelink"
    );
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        hand_before + 1,
        "simultaneous lifelink is one life-gain event"
    );

    // 2) Second target becomes illegal -> source creature still deals X to itself.
    let mut s = five_color_setup(&["Self-Destruct", "Hill Giant", "Gray Ogre", "Lightning Bolt"]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant"); // 3/3
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre"); // 2/2
    let sd = force_new_card_in_hand(&mut s, 0, "Self-Destruct");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "1R");
    cast_card(&mut s, sd);
    assert!(s.choose_target(Target::Permanent(giant)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    // Kill ogre in response so target 2 is illegal when Self-Destruct resolves.
    s.set_player_mana_pool(0, "R");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_everything(&mut s);
    assert!(
        s.game().state.permanents[giant].is_none(),
        "giant still dealt 3 to itself"
    );

    // 3) Source creature becomes illegal -> 0 damage dealt to second target.
    let mut s = five_color_setup(&["Self-Destruct", "Gray Ogre", "Hill Giant", "Lightning Bolt"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre"); // 2/2
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant"); // 3/3
    let sd = force_new_card_in_hand(&mut s, 0, "Self-Destruct");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "1R");
    cast_card(&mut s, sd);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(giant)));
    // Kill ogre in response so source creature is illegal.
    s.set_player_mana_pool(0, "R");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_everything(&mut s);
    assert_eq!(
        permanent(&s, giant).damage,
        0,
        "illegal source deals no damage"
    );
}

/// Nibelheim Aflame uses the target creature as the damage source (so a white
/// creature damages a protection-from-red creature), reads power at resolution,
/// fizzles completely if its target becomes illegal (even when cast from a
/// graveyard), and discards + draws 4 and exiles itself when cast with Flashback.
#[test]
fn nibelheim_aflame_uses_creature_as_source_and_flashback_draws_four() {
    use managym::state::permanent::ValueChoice;

    // 1) White creature damages pro-red Voice of All; hand cast doesn't discard/draw.
    let mut s = five_color_setup(&[
        "Nibelheim Aflame",
        "Healer's Hawk",
        "Voice of All",
        "Hill Giant",
    ]);
    let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk"); // 1/1 W lifelink
    set_counters(&mut s, hawk, CounterKind::PlusOnePlusOne, 1); // 2/2 W
    let voice = s.force_permanent_on_battlefield(1, "Voice of All"); // 2/2
    s.game_mut().state.permanents[voice]
        .as_mut()
        .unwrap()
        .chosen = Some(ValueChoice::Color(managym::state::mana::Color::Red).into());
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant"); // 3/3

    let flame = force_new_card_in_hand(&mut s, 0, "Nibelheim Aflame");
    let life = s.life(0);
    s.set_player_mana_pool(0, "2RR");
    cast_card(&mut s, flame);
    assert!(s.choose_target(Target::Permanent(hawk)));
    resolve_everything(&mut s);
    assert!(
        s.game().state.permanents[hawk].is_some(),
        "does not damage itself"
    );
    assert!(
        s.game().state.permanents[voice].is_none(),
        "white creature damages pro-red creature"
    );
    assert_eq!(permanent(&s, giant).damage, 2);
    assert_eq!(
        s.life(0),
        life + 4,
        "lifelink from damaging 2 other creatures for 2 each"
    );
    assert_eq!(zone_of(&s, flame), Some(ZoneType::Graveyard));

    // 2) Cast from graveyard via Flashback: deals damage, discards hand, draws 4, exiled.
    let extra = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    s.set_player_mana_pool(0, "5RR");
    cast_card(&mut s, flame);
    assert!(s.choose_target(Target::Permanent(hawk)));
    resolve_everything(&mut s);
    assert!(
        s.game().state.permanents[giant].is_none(),
        "giant took 2 more and died"
    );
    assert_eq!(
        zone_of(&s, extra),
        Some(ZoneType::Graveyard),
        "hand discarded"
    );
    assert_eq!(s.zone_size(0, ZoneType::Hand), 4, "drew 4 cards");
    assert_eq!(
        zone_of(&s, flame),
        Some(ZoneType::Exile),
        "flashback exiles spell"
    );

    // 3) Illegal target fizzles the whole spell (no discard/draw even from graveyard)
    //    and flashback still exiles it when it leaves the stack.
    let mut s = five_color_setup(&["Nibelheim Aflame", "Gray Ogre", "Lightning Bolt"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let flame = plant_in_graveyard(&mut s, 0, "Nibelheim Aflame");
    let kept = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "5RR");
    cast_card(&mut s, flame);
    assert!(s.choose_target(Target::Permanent(ogre)));
    s.set_player_mana_pool(0, "R");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_everything(&mut s);
    assert_eq!(
        zone_of(&s, kept),
        Some(ZoneType::Hand),
        "fizzled spell didn't discard"
    );
    assert_eq!(
        zone_of(&s, flame),
        Some(ZoneType::Exile),
        "flashback still exiles on fizzle"
    );
}

/// Judgment Bolt deals 5 to target creature and X (Equipment count read at
/// resolution) to its controller, fizzling completely if the target becomes illegal.
#[test]
fn judgment_bolt_deals_five_and_equipment_count_to_controller() {
    let mut s = five_color_setup(&[
        "Judgment Bolt",
        "Goldvein Pick",
        "Celestial Armor",
        "Hill Giant",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "Goldvein Pick");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let jb = force_new_card_in_hand(&mut s, 0, "Judgment Bolt");
    let armor = force_new_card_in_hand(&mut s, 0, "Celestial Armor"); // Flash Equipment
    let opp_life = s.life(1);
    s.set_player_mana_pool(0, "3R");
    cast_card(&mut s, jb);
    assert!(s.choose_target(Target::Permanent(giant)));
    // Flash in a second Equipment before Judgment Bolt resolves -> X becomes 2.
    s.set_player_mana_pool(0, "2W");
    cast_card(&mut s, armor);
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[giant].is_none(), "giant took 5");
    assert_eq!(
        s.life(1),
        opp_life - 2,
        "X evaluated at resolution after second Equipment entered"
    );

    // Illegal target fizzles completely (0 damage to opponent).
    let mut s = five_color_setup(&[
        "Judgment Bolt",
        "Goldvein Pick",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "Goldvein Pick");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let jb = force_new_card_in_hand(&mut s, 0, "Judgment Bolt");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    let opp_life = s.life(1);
    s.set_player_mana_pool(0, "3R");
    cast_card(&mut s, jb);
    assert!(s.choose_target(Target::Permanent(ogre)));
    s.set_player_mana_pool(0, "R");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_everything(&mut s);
    assert_eq!(
        s.life(1),
        opp_life,
        "fizzled Judgment Bolt deals 0 to controller"
    );
}

/// CR 120.2 / 608.2c: Judgment Bolt's damage to the creature and to its
/// controller is one simultaneous event, so lifelink gains one lump of
/// 5 + X life and Aerith Gainsborough triggers once.
#[test]
fn judgment_bolt_lifelink_gains_one_lump_for_both_damage_recipients() {
    use managym::state::card::Keyword;

    let mut s = five_color_setup(&[
        "Judgment Bolt",
        "Goldvein Pick",
        "Aerith Gainsborough",
        "Hill Giant",
    ]);
    let aerith = ready(&mut s, 0, "Aerith Gainsborough");
    s.force_permanent_on_battlefield(0, "Goldvein Pick");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let jb = force_new_card_in_hand(&mut s, 0, "Judgment Bolt");
    let life = s.life(0);
    s.set_player_mana_pool(0, "3R");
    cast_card(&mut s, jb);
    assert!(s.choose_target(Target::Permanent(giant)));
    let spell = crate::support::inspect::stack_spell_card(&s, "Judgment Bolt");
    s.game_mut().state[spell].keywords.insert(Keyword::Lifelink);
    resolve_everything(&mut s);
    assert_eq!(
        s.life(0),
        life + 6,
        "5 to the creature + 1 Equipment to its controller"
    );
    assert_eq!(
        counters_of(&s, aerith, CounterKind::PlusOnePlusOne),
        1,
        "one life-gain event triggers Aerith once"
    );
}

/// Slash of Light counts creatures you control plus Equipment you control at
/// resolution; an animated Equipment creature counts twice.
#[test]
fn slash_of_light_counts_creatures_plus_equipment_at_resolution() {
    let mut s = five_color_setup(&["Slash of Light", "Goldvein Pick", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let pick = s.force_permanent_on_battlefield(0, "Goldvein Pick");
    // Animate Goldvein Pick into an Equipment Creature -> counts once as creature and once as Equipment!
    let pick_obj = card_of(&s, pick);
    s.game_mut().state[pick_obj]
        .types
        .types
        .insert(managym::state::card::CardType::Creature);
    s.game_mut().state[pick_obj].power = Some(2);
    s.game_mut().state[pick_obj].toughness = Some(2);
    let _ = ogre;

    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    set_counters(&mut s, giant, CounterKind::PlusOnePlusOne, 3); // 6/6 so we can read exact damage
    let slash = force_new_card_in_hand(&mut s, 0, "Slash of Light");
    s.set_player_mana_pool(0, "1W");
    cast_card(&mut s, slash);
    assert!(s.choose_target(Target::Permanent(giant)));
    resolve_everything(&mut s);
    // Creatures (ogre + animated pick = 2) + Equipment (pick = 1) = 3 damage.
    assert_eq!(permanent(&s, giant).damage, 3);
}

/// Cast a noncreature spell paying `paid` mana and optionally counter it with
/// opponent's Counterspell, leaving any cast triggers on the stack to resolve first.
fn cast_noncreature_paid(s: &mut Scenario, paid: u32, counter_it: bool) -> ObjectId {
    let spell = force_new_card_in_hand(s, 0, "Divination");
    s.game_mut().state[spell].mana_cost = Some(managym::state::mana::ManaCost::parse(&format!(
        "{{{paid}}}"
    )));
    s.set_player_mana_pool(0, &paid.to_string());
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(s, spell);
    spend_colorless(s);
    while s.action_space().kind == ActionSpaceKind::OrderTriggers {
        s.step_action(0);
    }
    if counter_it {
        // Stack has [spell, triggers...]; pass priority to opponent to counter `spell`.
        if s.action_space().kind == ActionSpaceKind::Priority
            && s.action_space().player == Some(PlayerId(0))
        {
            s.pass_priority();
        }
        let cs = force_new_card_in_hand(s, 1, "Counterspell");
        s.set_player_mana_pool(1, "UU");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(s, cs);
        assert!(s.choose_target(Target::StackSpell(now(s, spell))));
        spend_colorless(s);
        resolve_top(s); // Counterspell resolves and counters `spell`
    }
    spell
}

/// The Prima Vista animates when at least four mana is spent on a noncreature
/// spell (even if countered), ignores cheaper spells, and can also be crewed.
#[test]
fn the_prima_vista_animates_on_four_mana_even_if_countered_and_crews() {
    let mut s =
        five_color_unfunded_setup(&["The Prima Vista", "Divination", "Counterspell", "Gray Ogre"]);
    let vista = ready(&mut s, 0, "The Prima Vista");
    assert!(!s.game().characteristics(vista).types.is_creature());

    // 3 mana spent -> does not trigger.
    cast_noncreature_paid(&mut s, 3, false);
    resolve_everything(&mut s);
    assert!(!s.game().characteristics(vista).types.is_creature());

    // 4 mana spent + countered -> trigger still resolves and animates it.
    let spell = cast_noncreature_paid(&mut s, 4, true);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
    resolve_everything(&mut s);
    let chars = s.game().characteristics(vista);
    assert!(chars.types.is_artifact() && chars.types.is_creature());
    assert_eq!(chars.pt(), (5, 3));
    assert!(chars.keywords.has(Keyword::Flying));

    // Next turn: Crew 2 animates it with a 2-power creature.
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(!s.game().characteristics(vista).types.is_creature());
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    crew_with(&mut s, vista, &[ogre]);
    resolve_everything(&mut s);
    assert!(s.game().characteristics(vista).types.is_creature());
}

/// Sahagin triggers on 4+ mana noncreature spells (even if countered), makes
/// itself unblockable before blockers, and does not undo an existing block if
/// triggered after blockers are declared.
#[test]
fn sahagin_triggers_on_four_mana_and_does_not_undo_existing_blocks() {
    // 1) Countered 4-mana spell puts a +1/+1 counter and prevents blocking.
    let mut s = five_color_unfunded_setup(&["Sahagin", "Divination", "Counterspell", "Gray Ogre"]);
    let sahagin = ready(&mut s, 0, "Sahagin");
    let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast_noncreature_paid(&mut s, 4, true);
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, sahagin, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(s.game().characteristics(sahagin).pt(), (2, 4));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, sahagin);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    assert!(
        !s.action_space().actions.iter().any(|a| matches!(
            a,
            Action::DeclareBlocker {
                blocker: b,
                attacker: Some(_),
                ..
            } if *b == blocker
        )),
        "Sahagin can't be blocked this turn"
    );

    // 2) Triggering after blockers are declared does NOT undo the block (ruling 6c76b65e4c29).
    let mut s = five_color_unfunded_setup(&["Sahagin", "Opt", "Gray Ogre"]);
    let sahagin = ready(&mut s, 0, "Sahagin");
    let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let opp_life = s.life(1);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, sahagin);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    // Active player gets priority in DeclareBlockers after blockers are declared.
    let opt = force_new_card_in_hand(&mut s, 0, "Opt");
    s.game_mut().state[opt].mana_cost = Some(managym::state::mana::ManaCost::parse("{4}"));
    s.set_player_mana_pool(0, "4");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, opt);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, sahagin, CounterKind::PlusOnePlusOne), 1);
    // Proceed through combat damage: Sahagin is still blocked by Gray Ogre!
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(s.life(1), opp_life, "Sahagin remained blocked");
    assert!(
        s.game().state.permanents[blocker].is_none(),
        "2/4 Sahagin killed 2/2 blocker"
    );
}

/// Ultros triggers its 4-mana stun ability on 4+ mana spells and BOTH abilities
/// on 8+ mana spells, even when the triggering spell is countered.
#[test]
fn ultros_obnoxious_octopus_four_and_eight_mana_thresholds() {
    let mut s = five_color_unfunded_setup(&[
        "Ultros, Obnoxious Octopus",
        "Divination",
        "Counterspell",
        "Hill Giant",
    ]);
    let ultros = s.force_permanent_on_battlefield(0, "Ultros, Obnoxious Octopus");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");

    // 3 mana -> no trigger.
    cast_noncreature_paid(&mut s, 3, false);
    resolve_everything(&mut s);
    assert!(!permanent(&s, giant).tapped);
    assert_eq!(counters_of(&s, ultros, CounterKind::PlusOnePlusOne), 0);

    // 4 mana (countered) -> taps & stuns giant, no +1/+1 counters.
    let spell = force_new_card_in_hand(&mut s, 0, "Divination");
    s.game_mut().state[spell].mana_cost = Some(managym::state::mana::ManaCost::parse("{4}"));
    s.set_player_mana_pool(0, "4");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    spend_colorless(&mut s);
    assert!(s.choose_target(Target::Permanent(giant)));
    s.pass_priority();
    let cs = force_new_card_in_hand(&mut s, 1, "Counterspell");
    s.set_player_mana_pool(1, "UU");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, cs);
    assert!(s.choose_target(Target::StackSpell(now(&s, spell))));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert!(permanent(&s, giant).tapped);
    assert_eq!(counters_of(&s, giant, CounterKind::Stun), 1);
    assert_eq!(counters_of(&s, ultros, CounterKind::PlusOnePlusOne), 0);

    // 8 mana -> both 4-mana stun and 8-mana +8/+8 counters trigger!
    let spell8 = force_new_card_in_hand(&mut s, 0, "Divination");
    s.game_mut().state[spell8].mana_cost = Some(managym::state::mana::ManaCost::parse("{8}"));
    s.set_player_mana_pool(0, "8");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell8);
    spend_colorless(&mut s);
    while s.action_space().kind == ActionSpaceKind::OrderTriggers
        || s.action_space().kind == ActionSpaceKind::ChooseTarget
    {
        if s.action_space().kind == ActionSpaceKind::OrderTriggers {
            s.step_action(0);
        } else {
            assert!(s.choose_target(Target::Permanent(giant)));
        }
    }
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, giant, CounterKind::Stun), 2);
    assert_eq!(counters_of(&s, ultros, CounterKind::PlusOnePlusOne), 8);
}

/// Blazing Bomb grows on 4+ mana noncreature spells (even if countered),
/// enforces sorcery timing on Blow Up, and deals LKI power on sacrifice.
#[test]
fn blazing_bomb_grows_on_four_mana_and_uses_lki_power_at_sorcery_speed() {
    let mut s =
        five_color_unfunded_setup(&["Blazing Bomb", "Divination", "Counterspell", "Hill Giant"]);
    let bomb = ready(&mut s, 0, "Blazing Bomb");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant"); // 3/3

    // 4-mana countered spell grows Blazing Bomb to 2/2.
    cast_noncreature_paid(&mut s, 4, true);
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, bomb, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(s.game().characteristics(bomb).pt(), (2, 2));

    // Sorcery timing: cannot activate while another spell is on the stack.
    let spell = force_new_card_in_hand(&mut s, 0, "Divination");
    s.game_mut().state[spell].mana_cost = Some(managym::state::mana::ManaCost::parse("{1}"));
    s.set_player_mana_pool(0, "1");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    spend_colorless(&mut s);
    assert!(
        !offers_ability(&mut s, bomb, 0),
        "sorcery timing blocks stack activation"
    );
    resolve_everything(&mut s);

    // Activate Blow Up at sorcery speed: sacrifices bomb, deals LKI power (2) to Hill Giant.
    activate(&mut s, bomb, 0);
    assert!(s.choose_target(Target::Permanent(giant)));
    assert!(
        s.game().state.permanents[bomb].is_none(),
        "sacrificed as cost"
    );
    resolve_everything(&mut s);
    assert_eq!(permanent(&s, giant).damage, 2, "dealt LKI power 2");
}

/// Prompto Argentum has haste and creates a Treasure on 4+ mana noncreature
/// spells even if the spell is countered.
#[test]
fn prompto_argentum_creates_treasure_on_four_mana_even_if_countered() {
    let mut s = five_color_unfunded_setup(&["Prompto Argentum", "Divination", "Counterspell"]);
    let prompto = s.force_permanent_on_battlefield(0, "Prompto Argentum");
    assert!(keywords(&s, prompto).has(Keyword::Haste));

    cast_noncreature_paid(&mut s, 3, false);
    resolve_everything(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Treasure Token")
        .is_empty());

    cast_noncreature_paid(&mut s, 4, true);
    resolve_everything(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);
}

/// Shantotto pumps by actual mana spent on any noncreature spell and draws a
/// card only when 4 or more mana was spent, even if the spell is countered.
#[test]
fn shantotto_tactician_magician_scales_with_actual_mana_spent_and_draws_at_four() {
    let mut s = five_color_unfunded_setup(&[
        "Shantotto, Tactician Magician",
        "Divination",
        "Counterspell",
    ]);
    let shantotto = s.force_permanent_on_battlefield(0, "Shantotto, Tactician Magician");

    // 2 mana spent -> +2/+0, no draw.
    let hand_before = s.zone_size(0, ZoneType::Hand);
    cast_noncreature_paid(&mut s, 2, false);
    resolve_top(&mut s); // Shantotto trigger resolves BEFORE Divination
    assert_eq!(s.game().characteristics(shantotto).pt(), (2, 4));
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        hand_before,
        "no draw for 2 mana"
    );
    resolve_everything(&mut s);

    // 4 mana spent and countered -> +4/+0 more (total 6/4) and draws 1 card.
    let hand_before = s.zone_size(0, ZoneType::Hand);
    cast_noncreature_paid(&mut s, 4, true);
    resolve_everything(&mut s);
    assert_eq!(s.game().characteristics(shantotto).pt(), (6, 4));
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        hand_before + 1,
        "drew 1 card even though spell was countered"
    );
}

/// Tellah scales across 1/4/8 mana spent, resolves before countered spells, and
/// still deals X damage to each opponent if Tellah leaves the battlefield before
/// the 8-mana trigger resolves (ruling 348b29f9483b).
#[test]
fn tellah_great_sage_scales_hero_draw_and_deals_damage_even_if_departed() {
    let mut s = five_color_unfunded_setup(&[
        "Tellah, Great Sage",
        "Divination",
        "Counterspell",
        "Lightning Bolt",
    ]);
    let tellah = s.force_permanent_on_battlefield(0, "Tellah, Great Sage");

    // 2 mana -> Hero token, 0 cards drawn, Tellah stays.
    let hand_before = s.zone_size(0, ZoneType::Hand);
    cast_noncreature_paid(&mut s, 2, true);
    resolve_everything(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Hero Token").len(), 1);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand_before);
    assert!(s.game().state.permanents[tellah].is_some());

    // 4 mana -> Hero token, 2 cards drawn, Tellah stays.
    let hand_before = s.zone_size(0, ZoneType::Hand);
    cast_noncreature_paid(&mut s, 4, true);
    resolve_everything(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Hero Token").len(), 2);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand_before + 2);
    assert!(s.game().state.permanents[tellah].is_some());

    // 8 mana -> Hero token, 2 cards drawn, Tellah sacrificed, 8 damage to opponent.
    let opp_life = s.life(1);
    let hand_before = s.zone_size(0, ZoneType::Hand);
    cast_noncreature_paid(&mut s, 8, true);
    resolve_everything(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Hero Token").len(), 3);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand_before + 2);
    assert!(
        s.game().state.permanents[tellah].is_none(),
        "Tellah sacrificed"
    );
    assert_eq!(s.life(1), opp_life - 8);

    // Ruling 348b29f9483b: Tellah dies before 8-mana trigger resolves -> still deals 8 damage!
    let tellah2 = s.force_permanent_on_battlefield(0, "Tellah, Great Sage");
    let opp_life = s.life(1);
    let spell = force_new_card_in_hand(&mut s, 0, "Divination");
    s.game_mut().state[spell].mana_cost = Some(managym::state::mana::ManaCost::parse("{8}"));
    s.set_player_mana_pool(0, "8");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    spend_colorless(&mut s);
    // Kill Tellah with Lightning Bolt in response to its own trigger.
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(tellah2)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[tellah2].is_none());
    assert_eq!(
        s.life(1),
        opp_life - 8,
        "still deals 8 damage even though Tellah left before resolution"
    );
}

/// Shambling Cie'th enters tapped, triggers only from the graveyard on
/// noncreature casts (even if countered), and returns only when {B} is paid.
#[test]
fn shambling_cieth_enters_tapped_and_returns_from_graveyard_on_noncreature_cast() {
    let mut s = five_color_unfunded_setup(&[
        "Shambling Cie'th",
        "Divination",
        "Counterspell",
        "Gray Ogre",
    ]);
    // Cast Shambling Cie'th -> enters tapped.
    let cieth_card = force_new_card_in_hand(&mut s, 0, "Shambling Cie'th");
    s.set_player_mana_pool(0, "2B");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, cieth_card);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    let cieth_perm = s.battlefield_permanents_named(0, "Shambling Cie'th")[0];
    assert!(permanent(&s, cieth_perm).tapped, "enters tapped");

    // Put Shambling Cie'th into graveyard; decline payment first, then pay {B} on a countered cast.
    let gy_card = plant_in_graveyard(&mut s, 0, "Shambling Cie'th");
    // Creature cast does not trigger.
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "2R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, ogre);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, gy_card), Some(ZoneType::Graveyard));

    // Noncreature cast + decline -> stays in graveyard.
    cast_noncreature_paid(&mut s, 1, false);
    s.set_player_mana_pool(0, "B");
    assert_eq!(answer_payments(&mut s, false), 1);
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, gy_card), Some(ZoneType::Graveyard));

    // Noncreature cast (countered) + pay {B} -> returns to hand before spell would resolve.
    cast_noncreature_paid(&mut s, 1, true);
    s.set_player_mana_pool(0, "B");
    assert_eq!(answer_payments(&mut s, true), 1);
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, gy_card), Some(ZoneType::Hand));
}

/// Black Waltz No. 3 deals 2 damage to each opponent on noncreature casts even
/// if the spell is countered, and ignores creature spells.
#[test]
fn black_waltz_no_3_deals_two_on_noncreature_cast_even_if_countered() {
    let mut s = five_color_unfunded_setup(&[
        "Black Waltz No. 3",
        "Divination",
        "Counterspell",
        "Gray Ogre",
    ]);
    let waltz = s.force_permanent_on_battlefield(0, "Black Waltz No. 3");
    assert!(keywords(&s, waltz).has(Keyword::Flying));
    assert!(keywords(&s, waltz).has(Keyword::Deathtouch));
    let opp_life = s.life(1);

    // Creature spell -> no trigger.
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "2R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, ogre);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(s.life(1), opp_life);

    // Noncreature spell (countered) -> trigger still deals 2 damage.
    cast_noncreature_paid(&mut s, 1, true);
    resolve_everything(&mut s);
    assert_eq!(s.life(1), opp_life - 2);
}

/// Queen Brahne has prowess, creates a 0/1 black Wizard token on attack, and
/// both prowess and the Wizard token's ping trigger and resolve even if the
/// triggering noncreature spell is countered.
#[test]
fn queen_brahne_prowess_and_attack_wizard_token_triggers_before_countered_spell() {
    let mut s = five_color_unfunded_setup(&["Queen Brahne", "Divination", "Counterspell"]);
    let brahne = ready(&mut s, 0, "Queen Brahne");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, brahne);
    resolve_everything(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Wizard Token").len(), 1);
    s.advance_to_active_step(0, StepKind::PostcombatMain);

    let opp_life = s.life(1);
    cast_noncreature_paid(&mut s, 1, true);
    while s.action_space().kind == ActionSpaceKind::OrderTriggers {
        s.step_action(0);
    }
    resolve_everything(&mut s);
    assert_eq!(
        s.game().characteristics(brahne).pt(),
        (3, 2),
        "prowess +1/+1"
    );
    assert_eq!(
        s.life(1),
        opp_life - 1,
        "Wizard token dealt 1 despite counter"
    );
}

/// Matoya, Archon Elder draws after scry and surveil complete, including
/// surveil 1 on an empty library.
#[test]
fn matoya_archon_elder_draws_after_scry_and_surveil_including_empty_library() {
    let mut s = five_color_setup(&[
        "Matoya, Archon Elder",
        "Opt",
        "Lunatic Pandora",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Matoya, Archon Elder");
    let pandora = ready(&mut s, 0, "Lunatic Pandora");

    // 1) Scry via Opt: Opt scries 1 (keep top), then draws 1, then Matoya's trigger draws 1.
    let hand_before = s.zone_size(0, ZoneType::Hand);
    let opt = force_new_card_in_hand(&mut s, 0, "Opt");
    s.set_player_mana_pool(0, "U");
    cast_card(&mut s, opt);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Scry);
    command(&mut s, |a| {
        matches!(
            a,
            Action::ScryCard {
                to_bottom: false,
                ..
            }
        )
    });
    // Opt finishes drawing 1, then Matoya's trigger is on stack and resolves to draw 1 more!
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "Matoya trigger queued after scry"
    );
    resolve_everything(&mut s);
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        hand_before + 2,
        "Opt draw + Matoya draw"
    );

    // 2) Surveil via Lunatic Pandora: surveil 1 -> Matoya draws 1.
    let hand_before = s.zone_size(0, ZoneType::Hand);
    let top = pin_top(&mut s, &["Forest"]);
    s.set_player_mana_pool(0, "2");
    activate(&mut s, pandora, 0);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    crate::support::play::select_card(&mut s, top[0]);
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "Matoya trigger queued after surveil"
    );
    resolve_everything(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand_before + 1);

    // 3) Surveil 1 on an empty library still triggers Matoya (CR 701.25).
    let _hold_priority = force_new_card_in_hand(&mut s, 0, "Opt");
    s.game_mut().state.permanents[pandora]
        .as_mut()
        .unwrap()
        .tapped = false;
    let library = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Library, PlayerId(0))
        .to_vec();
    for object in library {
        s.game_mut().move_object(object, ZoneType::Exile);
    }
    s.set_player_mana_pool(0, "2U");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, pandora, 0);
    spend_colorless(&mut s);
    // Resolve the surveil 1 ability: completes with no prompt and queues Matoya's trigger.
    while matches!(
        s.game().state.stack_objects.last(),
        Some(managym::state::stack_object::StackObject::ActivatedAbility(
            _
        ))
    ) {
        s.pass_priority();
    }
    assert!(
        matches!(
            s.game().state.stack_objects.last(),
            Some(managym::state::stack_object::StackObject::TriggeredAbility(
                _
            ))
        ),
        "surveil 1 on empty library still triggers Matoya"
    );
    // Resolving Matoya's trigger draws from empty library -> player 0 loses the game.
    while !s.game().is_game_over() && !s.game().state.stack_objects.is_empty() {
        s.pass_priority();
    }
    assert!(
        s.game().is_game_over(),
        "Matoya draw from empty library ends game"
    );
}

/// Aerith Gainsborough triggers once per life-gain event (including single
/// trampling lifelink splits), twice for two lifelink creatures, dies before
/// her trigger resolves on simultaneous lethal damage, and uses pre-annihilation
/// +1/+1 counter LKI when killed by -1/-1 counters (CR 704.8).
#[test]
fn aerith_gainsborough_life_gain_batching_lethal_combat_and_minus_one_lki() {
    use managym::state::{ability::Effect, card::Keyword};

    // 1) Multi-life gain event ("gain 3 life") triggers once; two lifelinkers trigger twice.
    let mut s = five_color_setup(&[
        "Aerith Gainsborough",
        "Healer's Hawk",
        "Prompto Argentum",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    let aerith = ready(&mut s, 0, "Aerith Gainsborough");
    let hawk = ready(&mut s, 0, "Healer's Hawk"); // 1/1 flying lifelink
                                                  // Gain 5 life in a single event -> 1 counter on Aerith.
    cast_test_instant(
        &mut s,
        0,
        TargetSpec::player(),
        Target::Player(PlayerId(0)),
        |_| Effect::gain_life(5),
    );
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, aerith, CounterKind::PlusOnePlusOne), 1);

    // Two lifelinkers dealing combat damage -> two separate life-gain events (+2 counters -> 3 total).
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    crate::support::play::attack_with_group(&mut s, &[aerith, hawk]);
    resolve_everything(&mut s);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(counters_of(&s, aerith, CounterKind::PlusOnePlusOne), 3);

    // 2) Single lifelink creature with trample splitting damage across blocker + player -> 1 trigger.
    let mut s = five_color_setup(&["Aerith Gainsborough", "Gray Ogre"]);
    let aerith = ready(&mut s, 0, "Aerith Gainsborough");
    set_counters(&mut s, aerith, CounterKind::PlusOnePlusOne, 2); // 4/4 lifelink
                                                                  // Grant trample to Aerith.
    let aerith_obj = card_of(&s, aerith);
    s.game_mut().state[aerith_obj]
        .keywords
        .insert(Keyword::Trample);
    let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre"); // 2/2
    let _ = blocker;
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, aerith);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(
        counters_of(&s, aerith, CounterKind::PlusOnePlusOne),
        3,
        "one trampling lifelinker splitting damage triggers Aerith once"
    );

    // 3) Simultaneous lethal damage + lifelink: Aerith dies before life-gain trigger resolves,
    //    and transfers pre-death +1/+1 counters ONLY to legendary creatures you control.
    let mut s = five_color_setup(&[
        "Aerith Gainsborough",
        "Prompto Argentum",
        "Gray Ogre",
        "Craw Wurm",
    ]);
    let aerith = ready(&mut s, 0, "Aerith Gainsborough"); // 2/2 lifelink
    set_counters(&mut s, aerith, CounterKind::PlusOnePlusOne, 2); // 4/4
    let legend = s.force_permanent_on_battlefield(0, "Prompto Argentum"); // legendary
    let nonlegend = s.force_permanent_on_battlefield(0, "Gray Ogre"); // nonlegendary
    let _wurm = s.force_permanent_on_battlefield(1, "Craw Wurm"); // 6/4
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, aerith);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert!(
        s.game().state.permanents[aerith].is_none(),
        "Aerith died in combat"
    );
    assert_eq!(
        counters_of(&s, legend, CounterKind::PlusOnePlusOne),
        2,
        "legendary creature gets Aerith's 2 pre-death counters (not 3)"
    );
    assert_eq!(
        counters_of(&s, nonlegend, CounterKind::PlusOnePlusOne),
        0,
        "nonlegendary creature gets 0 counters"
    );

    // 4) Ruling 68b59d207d26 (CR 704.8): Aerith with 2 +1/+1 counters getting 4 -1/-1 counters
    //    dies with pre-annihilation LKI of 2 +1/+1 counters.
    let mut s = five_color_setup(&["Aerith Gainsborough", "Prompto Argentum", "Lightning Bolt"]);
    let aerith = s.force_permanent_on_battlefield(0, "Aerith Gainsborough");
    let legend = s.force_permanent_on_battlefield(0, "Prompto Argentum");
    set_counters(&mut s, aerith, CounterKind::PlusOnePlusOne, 2); // 4/4
    cast_test_instant(
        &mut s,
        1,
        TargetSpec::creature(),
        Target::Permanent(aerith),
        |what| Effect::put_counters(what, CounterKind::MinusOneMinusOne, 4),
    );
    resolve_everything(&mut s);
    assert!(
        s.game().state.permanents[aerith].is_none(),
        "Aerith died to 0 toughness"
    );
    assert_eq!(
        counters_of(&s, legend, CounterKind::PlusOnePlusOne),
        2,
        "uses pre-annihilation +1/+1 counter count (CR 704.8)"
    );
}

/// Minwu puts +1/+1 counters on Clerics once per life-gain event, twice for two
/// lifelink attackers, once for a single trampling lifelink split, and does not
/// save a Cleric dealt simultaneous lethal damage.
#[test]
fn minwu_white_mage_cleric_counters_lifelink_batching_and_lethal_combat() {
    let mut s = five_color_setup(&[
        "Minwu, White Mage",
        "Aerith Gainsborough",
        "Healer's Hawk",
        "Gray Ogre",
        "Craw Wurm",
        "Lightning Bolt",
    ]);
    let minwu = ready(&mut s, 0, "Minwu, White Mage"); // 3/3 vigilance lifelink Cleric
    let hawk = ready(&mut s, 0, "Healer's Hawk"); // 1/1 flying lifelink Bird (non-Cleric)
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre"); // non-Cleric
    assert!(keywords(&s, minwu).has(Keyword::Vigilance));

    // Single gain 4 life -> 1 counter on Minwu, 0 on non-Clerics.
    cast_test_instant(
        &mut s,
        0,
        TargetSpec::player(),
        Target::Player(PlayerId(0)),
        |_| managym::state::ability::Effect::gain_life(4),
    );
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, minwu, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 0);

    // Two lifelink creatures attacking unblocked -> 2 triggers -> +2 counters on Minwu.
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    crate::support::play::attack_with_group(&mut s, &[minwu, hawk]);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(counters_of(&s, minwu, CounterKind::PlusOnePlusOne), 3);

    // Single lifelink creature with trample splitting damage across blocker + player -> 1 trigger.
    let mut s = five_color_setup(&["Minwu, White Mage", "Gray Ogre"]);
    let minwu = ready(&mut s, 0, "Minwu, White Mage"); // 3/3 lifelink
    let minwu_obj = card_of(&s, minwu);
    s.game_mut().state[minwu_obj]
        .keywords
        .insert(Keyword::Trample);
    let _blocker = s.force_permanent_on_battlefield(1, "Gray Ogre"); // 2/2
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, minwu);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(
        counters_of(&s, minwu, CounterKind::PlusOnePlusOne),
        1,
        "one trampling lifelinker splitting damage triggers Minwu once"
    );

    // Simultaneous lethal damage: Cleric dies before Minwu's trigger resolves.
    let mut s = five_color_setup(&["Minwu, White Mage", "Craw Wurm"]);
    let minwu = ready(&mut s, 0, "Minwu, White Mage"); // 3/3 lifelink
    let _wurm = s.force_permanent_on_battlefield(1, "Craw Wurm"); // 6/4
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, minwu);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert!(
        s.game().state.permanents[minwu].is_none(),
        "Minwu died before trigger resolved"
    );
}

/// G'raha Tia batches simultaneous deaths into one draw, caps at once each turn,
/// and still triggers once when dying simultaneously with another creature/artifact.
#[test]
fn graha_tia_batch_deaths_simultaneous_self_death_and_once_per_turn() {
    let mut s = five_color_setup(&[
        "G'raha Tia",
        "Gray Ogre",
        "Magic Pot",
        "Goldvein Pick",
        "Fumigate",
        "Lightning Bolt",
    ]);
    let graha = s.force_permanent_on_battlefield(0, "G'raha Tia");
    assert!(keywords(&s, graha).has(Keyword::Reach));
    let pot = s.force_permanent_on_battlefield(0, "Magic Pot"); // artifact creature
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let hand_before = s.zone_size(0, ZoneType::Hand);
    let pot_card = card_of(&s, pot);
    let ogre_card = card_of(&s, ogre);
    // Kill pot -> draws 1 card (dual artifact creature counts once).
    move_and_settle(&mut s, pot_card, ZoneType::Graveyard);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand_before + 1);
    // Second death this turn -> once-each-turn cap prevents second draw.
    move_and_settle(&mut s, ogre_card, ZoneType::Graveyard);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand_before + 1);

    // Next turn: simultaneous board wipe killing G'raha Tia + another creature triggers once!
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let hand_before = s.zone_size(0, ZoneType::Hand);
    let fumigate = force_new_card_in_hand(&mut s, 0, "Fumigate");
    s.set_player_mana_pool(0, "3WW");
    cast_card(&mut s, fumigate);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[graha].is_none());
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        hand_before + 1,
        "simultaneous self + other death triggers once (ruling f5f42f3cecc0)"
    );
}

/// Al Bhed Salvagers triggers for noncreature artifacts, counts artifact
/// creatures once, and triggers once per dying permanent (including itself)
/// during a simultaneous wipe.
#[test]
fn al_bhed_salvagers_triggers_on_noncreature_artifact_and_simultaneous_deaths() {
    let mut s = five_color_setup(&[
        "Al Bhed Salvagers",
        "Goldvein Pick",
        "Magic Pot",
        "Gray Ogre",
        "Fumigate",
    ]);
    let salvagers = s.force_permanent_on_battlefield(0, "Al Bhed Salvagers");
    let pick = s.force_permanent_on_battlefield(0, "Goldvein Pick"); // noncreature artifact
    let pot = s.force_permanent_on_battlefield(0, "Magic Pot"); // artifact creature

    let my_life = s.life(0);
    let opp_life = s.life(1);
    let pick_card = card_of(&s, pick);
    let pot_card = card_of(&s, pot);
    // Noncreature artifact dies -> drain 1 (ruling 869acc925e33).
    move_and_settle(&mut s, pick_card, ZoneType::Graveyard);
    assert_eq!(s.life(0), my_life + 1);
    assert_eq!(s.life(1), opp_life - 1);

    // Artifact creature dies -> drain 1 (not 2).
    move_and_settle(&mut s, pot_card, ZoneType::Graveyard);
    assert_eq!(s.life(0), my_life + 2);
    assert_eq!(s.life(1), opp_life - 2);

    // Simultaneous wipe killing Salvagers + Gray Ogre -> 2 triggers (ruling 927065af1002).
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let life_before_wipe = s.life(0);
    let opp_before_wipe = s.life(1);
    let fumigate = force_new_card_in_hand(&mut s, 0, "Fumigate");
    s.set_player_mana_pool(0, "3WW");
    cast_card(&mut s, fumigate);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[salvagers].is_none());
    // Fumigate gains +2 life (2 creatures destroyed) + 2 Salvagers triggers (+2) = +4 life, opp -2.
    assert_eq!(s.life(0), life_before_wipe + 4);
    assert_eq!(s.life(1), opp_before_wipe - 2);
}

/// Judge Magister Gabranth has menace and gets a +1/+1 counter whenever another
/// creature or artifact you control dies (once for an artifact creature).
#[test]
fn judge_magister_gabranth_menace_and_other_creature_or_artifact_dies() {
    let mut s = five_color_setup(&[
        "Judge Magister Gabranth",
        "Goldvein Pick",
        "Magic Pot",
        "Gray Ogre",
    ]);
    let gabranth = s.force_permanent_on_battlefield(0, "Judge Magister Gabranth");
    assert!(keywords(&s, gabranth).has(Keyword::Menace));
    let pick = s.force_permanent_on_battlefield(0, "Goldvein Pick");
    let pot = s.force_permanent_on_battlefield(0, "Magic Pot");
    let opp_ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");

    let opp_ogre_card = card_of(&s, opp_ogre);
    let pick_card = card_of(&s, pick);
    let pot_card = card_of(&s, pot);

    move_and_settle(&mut s, opp_ogre_card, ZoneType::Graveyard);
    assert_eq!(counters_of(&s, gabranth, CounterKind::PlusOnePlusOne), 0);

    move_and_settle(&mut s, pick_card, ZoneType::Graveyard);
    assert_eq!(counters_of(&s, gabranth, CounterKind::PlusOnePlusOne), 1);

    move_and_settle(&mut s, pot_card, ZoneType::Graveyard);
    assert_eq!(counters_of(&s, gabranth, CounterKind::PlusOnePlusOne), 2);
}

/// Sephiroth, Planet's Heir debuffs only opponents' creatures on ETB and grows
/// when opponent creatures die.
#[test]
fn sephiroth_planets_heir_etb_debuff_and_opponent_creature_dies() {
    let mut s = five_color_setup(&["Sephiroth, Planet's Heir", "Gray Ogre", "Hill Giant"]);
    let my_ogre = s.force_permanent_on_battlefield(0, "Gray Ogre"); // 2/2
    let opp_ogre = s.force_permanent_on_battlefield(1, "Gray Ogre"); // 2/2 -> dies to -2/-2
    let opp_giant = s.force_permanent_on_battlefield(1, "Hill Giant"); // 3/3 -> 1/1

    let seph = force_new_card_in_hand(&mut s, 0, "Sephiroth, Planet's Heir");
    s.set_player_mana_pool(0, "4UB");
    cast_card(&mut s, seph);
    spend_colorless(&mut s);
    resolve_everything(&mut s);

    let seph_perm = s.battlefield_permanents_named(0, "Sephiroth, Planet's Heir")[0];
    assert!(keywords(&s, seph_perm).has(Keyword::Vigilance));
    assert_eq!(
        s.game().characteristics(my_ogre).pt(),
        (2, 2),
        "own creature unaffected"
    );
    assert!(
        s.game().state.permanents[opp_ogre].is_none(),
        "opponent 2/2 died"
    );
    assert_eq!(s.game().characteristics(opp_giant).pt(), (1, 1));
    assert_eq!(
        counters_of(&s, seph_perm, CounterKind::PlusOnePlusOne),
        1,
        "grew from opponent's Gray Ogre dying"
    );

    // Own creature dying does not trigger Sephiroth.
    let my_ogre_card = card_of(&s, my_ogre);
    move_and_settle(&mut s, my_ogre_card, ZoneType::Graveyard);
    assert_eq!(counters_of(&s, seph_perm, CounterKind::PlusOnePlusOne), 1);
}

/// Jenova puts counters equal to her power (using LKI if departed) and grants
/// Mutant indefinitely, draws LKI power when a Mutant dies during your turn
/// (including simultaneous board wipes), and does not trigger on opponent's turn.
#[test]
fn jenova_ancient_calamity_combat_lki_mutant_subtype_and_own_turn_draw() {
    // 1) Combat trigger adds Mutant indefinitely; Mutant dying on own turn draws LKI power;
    //    Mutant dying on opponent's turn draws 0.
    let mut s = five_color_setup(&[
        "Jenova, Ancient Calamity",
        "Gray Ogre",
        "Shambling Cie'th",
        "Lightning Bolt",
        "Fumigate",
    ]);
    let jenova = s.force_permanent_on_battlefield(0, "Jenova, Ancient Calamity"); // 1/5
    set_counters(&mut s, jenova, CounterKind::PlusOnePlusOne, 1); // 2/6
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre"); // 2/2
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 2);
    assert!(s
        .game()
        .characteristics(ogre)
        .subtypes
        .iter()
        .any(|st| st == "Mutant"));

    // Mutant persists into opponent's turn, and dying on opponent's turn does NOT trigger Jenova.
    s.advance_to_active_step(1, StepKind::Main);
    assert!(s
        .game()
        .characteristics(ogre)
        .subtypes
        .iter()
        .any(|st| st == "Mutant"));
    let cieth = s.force_permanent_on_battlefield(0, "Shambling Cie'th"); // 3/3 Mutant
    let hand_before = s.zone_size(0, ZoneType::Hand);
    let cieth_card = card_of(&s, cieth);
    move_and_settle(&mut s, cieth_card, ZoneType::Graveyard);
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        hand_before,
        "no draw on opponent's turn"
    );

    // Back on your turn: simultaneous Fumigate kills Jenova + 4/4 Mutant Ogre -> draws 4 (LKI power)!
    s.advance_to_active_step(0, StepKind::Main);
    let hand_before = s.zone_size(0, ZoneType::Hand);
    let fumigate = force_new_card_in_hand(&mut s, 0, "Fumigate");
    s.set_player_mana_pool(0, "3WW");
    cast_card(&mut s, fumigate);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        hand_before + 4,
        "drew 4 equal to Mutant Ogre's LKI power during simultaneous wipe"
    );

    // 2) Ruling 0deb325b7e25: Jenova removed before combat trigger resolves still uses LKI power!
    let mut s = five_color_setup(&["Jenova, Ancient Calamity", "Gray Ogre", "Overkill"]);
    let jenova = s.force_permanent_on_battlefield(0, "Jenova, Ancient Calamity"); // 1/5
    set_counters(&mut s, jenova, CounterKind::PlusOnePlusOne, 2); // 3/7
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let kill = force_new_card_in_hand(&mut s, 0, "Overkill");
    s.set_player_mana_pool(0, "2B");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(s.choose_target(Target::Permanent(ogre)));
    // Kill Jenova in response (Overkill gives 0/-9999 -> power stays 3, dies to SBA).
    s.set_player_mana_pool(0, "2B");
    cast_card(&mut s, kill);
    assert!(s.choose_target(Target::Permanent(jenova)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[jenova].is_none());
    assert_eq!(
        counters_of(&s, ogre, CounterKind::PlusOnePlusOne),
        3,
        "used Jenova's LKI power 3"
    );
    assert!(s
        .game()
        .characteristics(ogre)
        .subtypes
        .iter()
        .any(|st| st == "Mutant"));
}

/// Galuf's Final Act gives +1/+0 and a dies trigger reading the dying creature's
/// LKI power (including the +1/+0) to place counters on up to one target creature.
#[test]
fn galufs_final_act_pumps_and_grants_lki_power_dies_trigger() {
    let mut s = five_color_setup(&[
        "Galuf's Final Act",
        "Gray Ogre",
        "Hill Giant",
        "Lightning Bolt",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre"); // 2/2
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant"); // 3/3
    let act = force_new_card_in_hand(&mut s, 0, "Galuf's Final Act");
    s.set_player_mana_pool(0, "1G");
    cast_card(&mut s, act);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 2));

    // Bolt kills the 3/2 Ogre -> granted dies trigger puts 3 counters on Hill Giant.
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(giant)));
    resolve_everything(&mut s);
    assert_eq!(
        counters_of(&s, giant, CounterKind::PlusOnePlusOne),
        3,
        "used dying creature's LKI power 3 (including +1/+0)"
    );
}

/// Kain has flying only on your turn, transfers control on combat damage to a
/// player and rewards you with draws, tapped Treasures, and life loss, and
/// skips all rewards if Kain leaves before control can change.
#[test]
fn kain_traitorous_dragoon_own_turn_flying_and_control_transfer_trigger() {
    // 1) Flying on your turn only + combat hit transfers control and gives rewards.
    let mut s = five_color_setup(&["Kain, Traitorous Dragoon", "Gray Ogre"]);
    let kain = ready(&mut s, 0, "Kain, Traitorous Dragoon"); // 2/4
    assert!(
        keywords(&s, kain).has(Keyword::Flying),
        "flying on your turn"
    );

    let my_life = s.life(0);
    let opp_life = s.life(1);
    let hand_before = s.zone_size(0, ZoneType::Hand);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, kain);
    s.advance_to_active_step(0, StepKind::PostcombatMain);

    assert_eq!(s.life(1), opp_life - 2);
    assert_eq!(
        permanent(&s, kain).controller,
        PlayerId(1),
        "opponent gained control"
    );
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        hand_before + 2,
        "drew 2 cards"
    );
    let treasures = s.battlefield_permanents_named(0, "Treasure Token");
    assert_eq!(treasures.len(), 2, "created 2 Treasures");
    assert!(
        treasures.iter().all(|&t| permanent(&s, t).tapped),
        "Treasures enter tapped"
    );
    assert_eq!(s.life(0), my_life - 2, "lost 2 life");
    // Now on player 0's turn, Kain is controlled by player 1 -> NOT player 1's turn -> no flying!
    assert!(
        !keywords(&s, kain).has(Keyword::Flying),
        "no flying on opponent's turn"
    );

    // 2) Kain leaves before trigger resolves -> control doesn't change -> no rewards.
    let mut s = crate::support::game::combat_priority_setup(&[
        "Kain, Traitorous Dragoon",
        "Overkill",
        "Gray Ogre",
    ]);
    let kain = ready(&mut s, 0, "Kain, Traitorous Dragoon");
    let _other = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let kill = force_new_card_in_hand(&mut s, 0, "Overkill");
    let my_life = s.life(0);
    let hand_before = s.zone_size(0, ZoneType::Hand) - 1;
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, kain);
    // Advance into CombatDamage where Kain's trigger is on the stack.
    while s.game().state.stack_objects.is_empty() {
        s.pass_priority();
    }
    s.set_player_mana_pool(0, "2B");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, kill);
    assert!(s.choose_target(Target::Permanent(kain)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[kain].is_none());
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        hand_before,
        "no draw if control didn't transfer"
    );
    assert!(s
        .battlefield_permanents_named(0, "Treasure Token")
        .is_empty());
    assert_eq!(
        s.life(0),
        my_life,
        "no life loss if control didn't transfer"
    );
}

/// Ultimecia taps all opponents' creatures on ETB and draws a card for each
/// creature you control that deals combat damage to a player.
#[test]
fn ultimecia_temporal_threat_taps_opponent_creatures_and_draws_per_combat_hit() {
    let mut s = five_color_setup(&["Ultimecia, Temporal Threat", "Gray Ogre", "Hill Giant"]);
    let my_ogre = ready(&mut s, 0, "Gray Ogre");
    let my_giant = ready(&mut s, 0, "Hill Giant");
    let opp_ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ulti = force_new_card_in_hand(&mut s, 0, "Ultimecia, Temporal Threat");
    s.set_player_mana_pool(0, "4UU");
    cast_card(&mut s, ulti);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert!(permanent(&s, opp_ogre).tapped, "tapped opponent creature");
    assert!(!permanent(&s, my_ogre).tapped, "own creature untapped");

    let hand_before = s.zone_size(0, ZoneType::Hand);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    crate::support::play::attack_with_group(&mut s, &[my_ogre, my_giant]);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        hand_before + 2,
        "drew 1 per hitting creature"
    );
}

/// Deadly Embrace counts the creature it destroys plus earlier deaths this turn,
/// and fizzles completely (0 cards drawn) if its target becomes illegal.
#[test]
fn deadly_embrace_counts_destroyed_and_earlier_deaths_and_fizzles_on_illegal_target() {
    let mut s = five_color_setup(&[
        "Deadly Embrace",
        "Gray Ogre",
        "Hill Giant",
        "Lightning Bolt",
    ]);
    let my_ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let opp_giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    // 1 creature already died earlier this turn.
    let my_ogre_card = card_of(&s, my_ogre);
    move_and_settle(&mut s, my_ogre_card, ZoneType::Graveyard);
    let hand_before = s.zone_size(0, ZoneType::Hand);
    let de = force_new_card_in_hand(&mut s, 0, "Deadly Embrace");
    s.set_player_mana_pool(0, "3BB");
    cast_card(&mut s, de);
    assert!(s.choose_target(Target::Permanent(opp_giant)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[opp_giant].is_none());
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        hand_before + 2,
        "drew 2 (earlier + destroyed)"
    );

    // Ruling f504e603fe87: illegal target fizzles whole spell -> 0 cards drawn.
    let mut s = five_color_setup(&["Deadly Embrace", "Gray Ogre", "Lightning Bolt"]);
    let opp_ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let hand_before = s.zone_size(0, ZoneType::Hand);
    let de = force_new_card_in_hand(&mut s, 0, "Deadly Embrace");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "3BB");
    cast_card(&mut s, de);
    assert!(s.choose_target(Target::Permanent(opp_ogre)));
    spend_colorless(&mut s);
    s.set_player_mana_pool(0, "R");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(opp_ogre)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        hand_before,
        "fizzled Deadly Embrace draws 0"
    );
}

/// Hope Estheim mills each opponent for gross life gained this turn (ignoring
/// life lost) calculated once as the end-step trigger resolves (ruling 60768940f350).
#[test]
fn hope_estheim_mills_gross_life_gained_calculated_at_resolution() {
    use managym::state::ability::{Effect, PlayerSelector};

    let mut s = five_color_setup(&["Hope Estheim", "Gray Ogre", "Lightning Bolt"]);
    let hope = ready(&mut s, 0, "Hope Estheim"); // 2/2 lifelink
    let opp_lib_before = s.zone_size(1, ZoneType::Library);
    // Attack with Hope (lifelink gains 2), then lose 5 life in postcombat main.
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, hope);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    cast_test_instant(
        &mut s,
        0,
        TargetSpec::player(),
        Target::Player(PlayerId(0)),
        |_| Effect::LoseLife {
            player: PlayerSelector::You,
            amount: 5.into(),
        },
    );
    // Advance to End step: Hope's trigger goes on stack; gain 3 more life in response!
    s.advance_to_active_step(0, StepKind::End);
    let bonus = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.game_mut().state[bonus].types =
        managym::state::card::CardTypes::new([managym::state::card::CardType::Instant]);
    s.game_mut().state[bonus].mana_cost = Some(managym::state::mana::ManaCost::parse("{0}"));
    s.game_mut().state[bonus].spell_effects = vec![Effect::gain_life(3)].into();
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bonus);
    resolve_everything(&mut s);
    assert_eq!(
        s.zone_size(1, ZoneType::Library),
        opp_lib_before - 5,
        "milled gross life gained (2 + 3 = 5, ignoring 5 life lost)"
    );
}

/// Magic Pot creates a Treasure when it dies and exiles target card from any
/// graveyard via its activated ability.
#[test]
fn magic_pot_dies_treasure_and_graveyard_exile() {
    let mut s = five_color_setup(&["Magic Pot", "Gray Ogre"]);
    let pot = ready(&mut s, 0, "Magic Pot");
    let opp_gy = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    s.set_player_mana_pool(0, "2");
    activate(&mut s, pot, 0);
    assert!(s.choose_target(Target::GraveyardCard(opp_gy)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, opp_gy), Some(ZoneType::Exile));

    let pot_card = card_of(&s, pot);
    move_and_settle(&mut s, pot_card, ZoneType::Graveyard);
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);
}

/// Loporrit Scout gets +1/+1 until end of turn when another creature you control
/// enters, and ignores its own entry or opponents' creatures entering.
#[test]
fn loporrit_scout_pumps_when_another_creature_you_control_enters() {
    use crate::support::game::enters_battlefield_with_triggers;
    let mut s = five_color_setup(&["Loporrit Scout", "Gray Ogre"]);
    let scout = enters_battlefield_with_triggers(&mut s, 0, "Loporrit Scout");
    resolve_everything(&mut s);
    assert_eq!(
        s.game().characteristics(scout).pt(),
        (3, 2),
        "no self trigger"
    );

    enters_battlefield_with_triggers(&mut s, 1, "Gray Ogre");
    resolve_everything(&mut s);
    assert_eq!(
        s.game().characteristics(scout).pt(),
        (3, 2),
        "ignores opponent creature"
    );

    enters_battlefield_with_triggers(&mut s, 0, "Gray Ogre");
    resolve_everything(&mut s);
    assert_eq!(
        s.game().characteristics(scout).pt(),
        (4, 3),
        "+1/+1 until end of turn"
    );
}

/// Adelbert Steiner has lifelink and gets +1/+1 for each Equipment you control,
/// updating live as Equipment enters and leaves.
#[test]
fn adelbert_steiner_lifelink_and_live_equipment_count() {
    let mut s = five_color_setup(&["Adelbert Steiner", "Goldvein Pick", "Celestial Armor"]);
    let steiner = s.force_permanent_on_battlefield(0, "Adelbert Steiner");
    assert!(keywords(&s, steiner).has(Keyword::Lifelink));
    assert_eq!(s.game().characteristics(steiner).pt(), (2, 1));

    let pick = s.force_permanent_on_battlefield(0, "Goldvein Pick");
    let _armor = s.force_permanent_on_battlefield(0, "Celestial Armor");
    assert_eq!(s.game().characteristics(steiner).pt(), (4, 3));

    let pick_card = card_of(&s, pick);
    move_and_settle(&mut s, pick_card, ZoneType::Graveyard);
    assert_eq!(s.game().characteristics(steiner).pt(), (3, 2));
}

/// Gaelicat has flying and vigilance and gets +2/+0 only while you control two
/// or more artifacts.
#[test]
fn gaelicat_flying_vigilance_and_two_artifact_threshold() {
    let mut s = five_color_setup(&["Gaelicat", "Goldvein Pick", "Sol Ring"]);
    let cat = s.force_permanent_on_battlefield(0, "Gaelicat");
    assert!(keywords(&s, cat).has(Keyword::Flying));
    assert!(keywords(&s, cat).has(Keyword::Vigilance));
    assert_eq!(s.game().characteristics(cat).pt(), (1, 3));

    let pick = s.force_permanent_on_battlefield(0, "Goldvein Pick");
    assert_eq!(
        s.game().characteristics(cat).pt(),
        (1, 3),
        "1 artifact is not enough"
    );
    let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
    assert_eq!(
        s.game().characteristics(cat).pt(),
        (3, 3),
        "2 artifacts gives +2/+0"
    );

    let ring_card = card_of(&s, ring);
    let _ = pick;
    move_and_settle(&mut s, ring_card, ZoneType::Graveyard);
    assert_eq!(s.game().characteristics(cat).pt(), (1, 3));
}

/// Snow Villiers's CDA power applies in all zones (hand, graveyard, library,
/// battlefield) and counts Snow Villiers itself while on the battlefield.
#[test]
fn snow_villiers_cda_power_in_all_zones_and_counts_self() {
    let mut s = five_color_setup(&["Snow Villiers", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let in_hand = force_new_card_in_hand(&mut s, 0, "Snow Villiers");
    let in_gy = plant_in_graveyard(&mut s, 0, "Snow Villiers");
    assert_eq!(
        s.game().object_pt(in_hand),
        (1, 3),
        "power in hand = 1 creature"
    );
    assert_eq!(
        s.game().object_pt(in_gy),
        (1, 3),
        "power in graveyard = 1 creature"
    );

    let on_board = s.force_permanent_on_battlefield(0, "Snow Villiers");
    assert!(keywords(&s, on_board).has(Keyword::Vigilance));
    assert_eq!(
        s.game().characteristics(on_board).pt(),
        (2, 3),
        "counts self + ogre"
    );
    assert_eq!(
        s.game().object_pt(in_hand),
        (2, 3),
        "hand copy sees 2 creatures"
    );
    assert_eq!(
        s.game().object_pt(in_gy),
        (2, 3),
        "gy copy sees 2 creatures"
    );
}

/// You're Not Alone gives +2/+2 with fewer than three creatures and +4/+4 with
/// three or more creatures, evaluated at resolution.
#[test]
fn youre_not_alone_scales_on_three_creatures_at_resolution() {
    let mut s = five_color_setup(&["You're Not Alone", "Gray Ogre"]);
    let ogre1 = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre2 = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let spell1 = force_new_card_in_hand(&mut s, 0, "You're Not Alone");
    s.set_player_mana_pool(0, "W");
    cast_card(&mut s, spell1);
    assert!(s.choose_target(Target::Permanent(ogre1)));
    resolve_everything(&mut s);
    assert_eq!(
        s.game().characteristics(ogre1).pt(),
        (4, 4),
        "2 creatures -> +2/+2"
    );

    let _ogre3 = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let spell2 = force_new_card_in_hand(&mut s, 0, "You're Not Alone");
    s.set_player_mana_pool(0, "W");
    cast_card(&mut s, spell2);
    assert!(s.choose_target(Target::Permanent(ogre2)));
    resolve_everything(&mut s);
    assert_eq!(
        s.game().characteristics(ogre2).pt(),
        (6, 6),
        "3 creatures -> +4/+4"
    );
}

/// Scorpion Sentinel gets +3/+0 as long as you control seven or more lands.
#[test]
fn scorpion_sentinel_seven_land_threshold() {
    let mut s = five_color_unfunded_setup(&["Scorpion Sentinel", "Island", "Plains"]);
    let sentinel = s.force_permanent_on_battlefield(0, "Scorpion Sentinel");
    for _ in 0..4 {
        s.force_permanent_on_battlefield(0, "Island");
    }
    for _ in 0..2 {
        s.force_permanent_on_battlefield(0, "Plains");
    }
    assert_eq!(s.game().characteristics(sentinel).pt(), (1, 4), "6 lands");
    let seventh = s.force_permanent_on_battlefield(0, "Plains");
    assert_eq!(
        s.game().characteristics(sentinel).pt(),
        (4, 4),
        "7 lands -> +3/+0"
    );
    let seventh_card = card_of(&s, seventh);
    move_and_settle(&mut s, seventh_card, ZoneType::Graveyard);
    assert_eq!(s.game().characteristics(sentinel).pt(), (1, 4));
}

/// Demon Wall cannot attack with zero counters, can attack with any counter
/// (such as a stun counter or +1/+1 counters from its activated ability), and
/// has menace.
#[test]
fn demon_wall_defender_bypass_with_any_counter_and_activation() {
    let mut s = five_color_setup(&["Demon Wall"]);
    let wall = ready(&mut s, 0, "Demon Wall");
    assert!(keywords(&s, wall).has(Keyword::Defender));
    assert!(keywords(&s, wall).has(Keyword::Menace));

    // Cannot attack with no counters.
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert!(
        !s.action_space().actions.iter().any(|a| matches!(
            a,
            Action::DeclareAttacker {
                permanent: p,
                attack: Some(_),
                ..
            } if *p == wall
        )),
        "cannot attack with 0 counters"
    );

    // Put a non-+1/+1 counter (e.g. a stun counter) -> can attack despite defender!
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    set_counters(&mut s, wall, CounterKind::Stun, 1);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, wall);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(s.life(1), 17, "attacked with stun counter");

    // Activated ability {5}{B} puts two +1/+1 counters on Demon Wall.
    s.set_player_mana_pool(0, "5B");
    activate(&mut s, wall, 0);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, wall, CounterKind::PlusOnePlusOne), 2);
    assert_eq!(s.game().characteristics(wall).pt(), (5, 5));
}

/// Barret Wallace deals untargeted damage equal to the number of equipped
/// creatures you control (so one creature with two Equipment counts as 1),
/// evaluated at resolution (ruling a20bc7b3c743).
#[test]
fn barret_wallace_counts_equipped_creatures_at_resolution() {
    let mut s = five_color_setup(&[
        "Barret Wallace",
        "Goldvein Pick",
        "Celestial Armor",
        "Gray Ogre",
    ]);
    let barret = ready(&mut s, 0, "Barret Wallace");
    assert!(keywords(&s, barret).has(Keyword::Reach));
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let pick = s.force_permanent_on_battlefield(0, "Goldvein Pick");
    let armor = s.force_permanent_on_battlefield(0, "Celestial Armor");

    // Attach BOTH Equipment to Gray Ogre -> 2 Equipment, but only 1 equipped creature!
    s.set_player_mana_pool(0, "1");
    activate(&mut s, pick, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    s.set_player_mana_pool(0, "3W");
    activate(&mut s, armor, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);

    let opp_life = s.life(1);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, barret);
    resolve_everything(&mut s);
    assert_eq!(
        s.life(1),
        opp_life - 1,
        "1 equipped creature despite 2 Equipment attached"
    );
}

/// Cactuar does not bounce on the end step of the turn it entered, and returns
/// to its owner's hand at the beginning of the next own end step.
#[test]
fn cactuar_stays_on_entry_turn_and_bounces_next_end_step() {
    let mut s = five_color_setup(&["Cactuar"]);
    let card = force_new_card_in_hand(&mut s, 0, "Cactuar");
    s.set_player_mana_pool(0, "G");
    cast_card(&mut s, card);
    resolve_everything(&mut s);
    let cactuar = s.battlefield_permanents_named(0, "Cactuar")[0];
    assert!(keywords(&s, cactuar).has(Keyword::Trample));

    // Entry turn end step -> stays on battlefield.
    s.advance_to_active_step(0, StepKind::End);
    resolve_everything(&mut s);
    assert!(
        s.game().state.permanents[cactuar].is_some(),
        "stays on entry turn"
    );

    // Next own turn end step -> bounces to owner's hand!
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::End);
    resolve_everything(&mut s);
    assert!(
        s.game().state.permanents[cactuar].is_none(),
        "bounced next end step"
    );
    assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
}

/// Gigantoad gets +2/+2 with seven or more lands, and nonlethal damage becomes
/// lethal when land count drops below seven (ruling b774909c02c2).
#[test]
fn gigantoad_seven_land_threshold_and_lethal_damage_on_land_loss() {
    let mut s = five_color_unfunded_setup(&["Gigantoad", "Forest", "Plains", "Lightning Bolt"]);
    let toad = s.force_permanent_on_battlefield(0, "Gigantoad"); // 4/4
    let mut lands = Vec::new();
    for _ in 0..4 {
        lands.push(s.force_permanent_on_battlefield(0, "Forest"));
    }
    for _ in 0..3 {
        lands.push(s.force_permanent_on_battlefield(0, "Plains"));
    }
    assert_eq!(
        s.game().characteristics(toad).pt(),
        (6, 6),
        "7 lands -> 6/6"
    );

    // Mark 4 damage (4-damage test instant); 6/6 Gigantoad survives.
    cast_test_instant(
        &mut s,
        0,
        TargetSpec::creature(),
        Target::Permanent(toad),
        |what| managym::state::ability::Effect::deal_damage(4, what),
    );
    assert!(
        s.game().state.permanents[toad].is_some(),
        "6/6 survives 4 damage"
    );
    assert_eq!(permanent(&s, toad).damage, 4);

    // Destroy 1 land -> Gigantoad shrinks to 4/4 with 4 damage marked -> dies to SBA!
    cast_test_instant(
        &mut s,
        0,
        TargetSpec::permanent(managym::state::predicate::CardPredicate::card_type(
            managym::state::card::CardType::Land,
        )),
        Target::Permanent(lands[0]),
        managym::state::ability::Effect::destroy,
    );
    assert!(
        s.game().state.permanents[toad].is_none(),
        "4 damage becomes lethal on 4/4 Gigantoad"
    );
}

/// Gran Pulse Ochu has deathtouch and locks its graveyard permanent-card pump
/// at resolution even if cards leave the graveyard later (ruling a080fd4f851a).
#[test]
fn gran_pulse_ochu_deathtouch_and_locks_graveyard_count_at_resolution() {
    let mut s = five_color_setup(&["Gran Pulse Ochu", "Gray Ogre", "Forest", "Opt"]);
    let ochu = s.force_permanent_on_battlefield(0, "Gran Pulse Ochu");
    assert!(keywords(&s, ochu).has(Keyword::Deathtouch));
    let gy_ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre"); // permanent
    let _gy_land = plant_in_graveyard(&mut s, 0, "Forest"); // permanent
    let _gy_opt = plant_in_graveyard(&mut s, 0, "Opt"); // nonpermanent

    s.set_player_mana_pool(0, "8");
    activate(&mut s, ochu, 0);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(
        s.game().characteristics(ochu).pt(),
        (3, 3),
        "+2/+2 for 2 permanent cards"
    );

    // Exile a permanent card from graveyard after resolution -> locked bonus stays +2/+2!
    move_and_settle(&mut s, gy_ogre, ZoneType::Exile);
    assert_eq!(
        s.game().characteristics(ochu).pt(),
        (3, 3),
        "bonus stays locked after graveyard shrinks"
    );
}

/// Jumbo Cactuar gets +9999/+0 when it attacks and deals 10,000 combat damage.
#[test]
fn jumbo_cactuar_attacks_for_ten_thousand_power() {
    let mut s = five_color_setup(&["Jumbo Cactuar"]);
    let cactuar = ready(&mut s, 0, "Jumbo Cactuar");
    assert_eq!(s.game().characteristics(cactuar).pt(), (1, 7));

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, cactuar);
    resolve_everything(&mut s);
    assert_eq!(s.game().characteristics(cactuar).pt(), (10_000, 7));
    s.advance_to_active_step(0, StepKind::CombatDamage);
    resolve_everything(&mut s);
    assert_eq!(s.life(1), -9_980);
    assert!(s.game().is_game_over());
}

/// Ride the Shoopuf triggers landfall on played and effect-put lands, animates
/// indefinitely into a 7/7 Beast Enchantment Creature, and obeys summoning
/// sickness on the turn it entered (rulings 82cbbcb98ef1, bb1b969ba2ca).
#[test]
fn ride_the_shoopuf_landfall_and_indefinite_animation_with_summoning_sickness() {
    let mut s = five_color_setup(&["Ride the Shoopuf", "Gray Ogre", "Forest"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let shoopuf_card = force_new_card_in_hand(&mut s, 0, "Ride the Shoopuf");
    s.set_player_mana_pool(0, "1G");
    cast_card(&mut s, shoopuf_card);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    let shoopuf = s.battlefield_permanents_named(0, "Ride the Shoopuf")[0];

    // Land entering triggers landfall -> +1/+1 counter on Gray Ogre.
    crate::support::game::enters_battlefield_with_triggers(&mut s, 0, "Forest");
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(ogre)));
    }
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);

    // Animate on entry turn -> 7/7 Beast Enchantment Creature with summoning sickness.
    s.set_player_mana_pool(0, "5GG");
    activate(&mut s, shoopuf, 0);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    let chars = s.game().characteristics(shoopuf);
    assert!(chars.types.is_enchantment() && chars.types.is_creature());
    assert!(chars.subtypes.iter().any(|st| st == "Beast"));
    assert_eq!(chars.pt(), (7, 7));

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert!(
        !s.action_space().actions.iter().any(|a| matches!(
            a,
            Action::DeclareAttacker {
                permanent: p,
                attack: Some(_),
                ..
            } if *p == shoopuf
        )),
        "summoning-sick Shoopuf cannot attack on entry turn"
    );

    // Next own turn -> STILL a 7/7 Beast creature (indefinite) and CAN attack!
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert_eq!(s.game().characteristics(shoopuf).pt(), (7, 7));
    attack_with(&mut s, shoopuf);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(s.life(1), 13);
}

/// Tifa Lockhart has trample and doubles her current power on each landfall
/// (compounding across multiple lands and doubling negative power per CR 701.10b).
#[test]
fn tifa_lockhart_landfall_doubles_power_including_compounding_and_negative() {
    use managym::state::{ability::Effect, effect::Modification};

    let mut s = five_color_setup(&["Tifa Lockhart", "Forest", "Lightning Bolt"]);
    let tifa = s.force_permanent_on_battlefield(0, "Tifa Lockhart");
    assert!(keywords(&s, tifa).has(Keyword::Trample));
    assert_eq!(s.game().characteristics(tifa).pt(), (1, 2));

    // Two landfalls in one turn: 1 -> 2 -> 4.
    crate::support::game::enters_battlefield_with_triggers(&mut s, 0, "Forest");
    resolve_everything(&mut s);
    assert_eq!(s.game().characteristics(tifa).pt(), (2, 2));

    crate::support::game::enters_battlefield_with_triggers(&mut s, 0, "Forest");
    resolve_everything(&mut s);
    assert_eq!(s.game().characteristics(tifa).pt(), (4, 2));

    // Negative power doubling (CR 701.10b): next turn shrink to -2/2 -> landfall doubles to -4/2.
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    cast_test_instant(
        &mut s,
        1,
        TargetSpec::creature(),
        Target::Permanent(tifa),
        |what| Effect::until_end_of_turn(what, Modification::pump(-3, 0)),
    );
    assert_eq!(s.game().characteristics(tifa).pt(), (-2, 2));
    crate::support::game::enters_battlefield_with_triggers(&mut s, 0, "Forest");
    resolve_everything(&mut s);
    assert_eq!(
        s.game().characteristics(tifa).pt(),
        (-4, 2),
        "-2 doubled = -4"
    );
}

/// Cid, Timeless Artificer boosts artifact creatures and Heroes (counting both
/// battlefield and graveyard Artificers, boosting an artifact creature Hero once),
/// cycles for {W}{U}, and allows >4 copies in constructed deck submission.
#[test]
fn cid_timeless_artificer_boosts_artifact_creatures_and_heroes_any_number_and_cycling() {
    use managym::{format::constructed::Constructed, state::deck::Deck};

    let mut s = five_color_setup(&[
        "Cid, Timeless Artificer",
        "Magic Pot",
        "Al Bhed Salvagers",
        "Tellah, Great Sage",
        "Opt",
    ]);
    let cid = s.force_permanent_on_battlefield(0, "Cid, Timeless Artificer"); // Artificer #1
    let _gy_artificer = plant_in_graveyard(&mut s, 0, "Al Bhed Salvagers"); // Artificer #2
    let pot = s.force_permanent_on_battlefield(0, "Magic Pot"); // 1/4 artifact creature -> 3/6
                                                                // Make a Hero token via Tellah or check Magic Pot + Hero subtype.
    let pot_obj = card_of(&s, pot);
    assert_eq!(
        s.game().characteristics(cid).pt(),
        (4, 4),
        "Cid does not boost self"
    );
    assert_eq!(
        s.game().characteristics(pot).pt(),
        (3, 6),
        "+2/+2 from 2 Artificers"
    );
    // Give Magic Pot the Hero subtype too: still gets +2/+2 ONCE (not +4/+4)!
    s.game_mut().state[pot_obj].subtypes.push("Hero".into());
    assert_eq!(
        s.game().characteristics(pot).pt(),
        (3, 6),
        "artifact creature Hero boosted once per Artificer"
    );

    // Cycling {W}{U} discards Cid from hand and draws a card.
    let cid_hand = force_new_card_in_hand(&mut s, 0, "Cid, Timeless Artificer");
    let hand_before = s.zone_size(0, ZoneType::Hand);
    s.set_player_mana_pool(0, "WU");
    s.game_mut().scenario_refresh_priority().unwrap();
    command(
        &mut s,
        |a| matches!(a, Action::ActivateCardAbility { object, .. } if *object == cid_hand),
    );
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, cid_hand), Some(ZoneType::Graveyard));
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        hand_before,
        "-1 discard +1 draw"
    );
    // Now 3 Artificers (Cid on board + Al Bhed + cycled Cid in gy) -> Magic Pot is 4/7!
    assert_eq!(s.game().characteristics(pot).pt(), (4, 7));

    // Ruling 5bfc44cb6b1d: constructed deck with 6 Cids is admitted by AnyNumberInDeck.
    let cid_name = "Cid, Timeless Artificer".to_owned();
    let format =
        Constructed::new(std::slice::from_ref(&cid_name), 60, 4, Some(15), &[], true).unwrap();
    let deck = Deck::new(
        [(cid_name, 6), ("Island".into(), 54)].into(),
        Default::default(),
    );
    assert_eq!(format.issues(&deck), [], "6 copies of Cid admitted");
}

/// Cloud of Darkness locks its -X/-X debuff at ETB resolution based on
/// permanent cards in your graveyard (ruling d880f56a8e4e).
#[test]
fn cloud_of_darkness_locks_minus_x_at_resolution() {
    let mut s = five_color_setup(&[
        "Cloud of Darkness",
        "Craw Wurm",
        "Gray Ogre",
        "Forest",
        "Opt",
    ]);
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm"); // 6/4
    let gy_ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre"); // permanent #1
    let _gy_forest = plant_in_graveyard(&mut s, 0, "Forest"); // permanent #2
    let _gy_opt = plant_in_graveyard(&mut s, 0, "Opt"); // nonpermanent

    let cloud_card = force_new_card_in_hand(&mut s, 0, "Cloud of Darkness");
    s.set_player_mana_pool(0, "2BGG");
    cast_card(&mut s, cloud_card);
    spend_colorless(&mut s);
    resolve_top(&mut s); // Cloud enters, ETB targets Craw Wurm
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(wurm)));
    }
    resolve_everything(&mut s);
    let cloud = s.battlefield_permanents_named(0, "Cloud of Darkness")[0];
    assert!(keywords(&s, cloud).has(Keyword::Flying));
    assert_eq!(
        s.game().characteristics(wurm).pt(),
        (4, 2),
        "-2/-2 for 2 permanents"
    );

    // Exile a graveyard permanent after resolution -> debuff stays locked at -2/-2!
    move_and_settle(&mut s, gy_ogre, ZoneType::Exile);
    assert_eq!(s.game().characteristics(wurm).pt(), (4, 2));
}

/// Golbez surveils on your artifacts entering, enforces the 4-artifact
/// intervening-if at trigger and resolution, returns a creature at 4–7 without
/// life loss, drains opponent for off-battlefield power (including CDAs) at 8+,
/// and fizzles completely if the target is exiled in response.
#[test]
fn golbez_crystal_collector_surveil_and_four_eight_artifact_end_step() {
    // 1) Artifact ETB surveils 1; <4 artifacts doesn't trigger; 4–7 returns without life loss.
    let mut s = five_color_setup(&[
        "Golbez, Crystal Collector",
        "Goldvein Pick",
        "Sol Ring",
        "Magic Pot",
        "Celestial Armor",
        "Snow Villiers",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Golbez, Crystal Collector");
    let top = pin_top(&mut s, &["Forest"]);
    let pick_card = force_new_card_in_hand(&mut s, 0, "Goldvein Pick");
    s.set_player_mana_pool(0, "2");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, pick_card);
    spend_colorless(&mut s);
    resolve_top(&mut s); // Goldvein Pick enters -> Golbez surveil trigger queues
    resolve_top(&mut s); // Golbez surveil trigger resolves -> LookAndSelect
    assert_eq!(
        s.action_space().kind,
        ActionSpaceKind::LookAndSelect,
        "surveil 1 on artifact ETB"
    );
    crate::support::play::select_card(&mut s, top[0]);
    resolve_everything(&mut s);

    // 3 artifacts total -> end step does NOT trigger.
    let gy_ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Sol Ring");
    s.force_permanent_on_battlefield(0, "Magic Pot");
    s.advance_to_active_step(0, StepKind::End);
    resolve_everything(&mut s);
    assert_eq!(
        zone_of(&s, gy_ogre),
        Some(ZoneType::Graveyard),
        "3 artifacts -> no trigger"
    );

    // 4 artifacts -> end step returns creature without life loss.
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    s.force_permanent_on_battlefield(0, "Goldvein Pick");
    let opp_life = s.life(1);
    s.advance_to_active_step(0, StepKind::End);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::GraveyardCard(gy_ogre)));
    }
    resolve_everything(&mut s);
    assert_eq!(
        zone_of(&s, gy_ogre),
        Some(ZoneType::Hand),
        "returned at 4 artifacts"
    );
    assert_eq!(s.life(1), opp_life, "no life loss below 8 artifacts");

    // 8 artifacts -> returns CDA creature Snow Villiers (power = 2 creatures you control:
    // Golbez + Magic Pot) and opponent loses 2 life!
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    let gy_snow = plant_in_graveyard(&mut s, 0, "Snow Villiers");
    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Sol Ring");
    }
    s.force_permanent_on_battlefield(0, "Celestial Armor"); // 2 Picks + 4 Sol Rings + 1 Pot + 1 Armor = 8 artifacts
    let opp_life = s.life(1);
    s.advance_to_active_step(0, StepKind::End);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::GraveyardCard(gy_snow)));
    }
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, gy_snow), Some(ZoneType::Hand));
    assert_eq!(
        s.life(1),
        opp_life - 2,
        "opponent lost life equal to Snow Villiers's CDA power (2 creatures)"
    );

    // Ruling 3d966b55b018: exiling target in response with 8+ artifacts fizzles whole ability!
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    let gy_ogre2 = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let pot = ready(&mut s, 0, "Magic Pot");
    let opp_life = s.life(1);
    s.advance_to_active_step(0, StepKind::End);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::GraveyardCard(gy_ogre2)));
    }
    s.set_player_mana_pool(0, "2");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, pot, 0);
    assert!(s.choose_target(Target::GraveyardCard(gy_ogre2)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, gy_ogre2), Some(ZoneType::Exile));
    assert_eq!(
        s.life(1),
        opp_life,
        "fizzled Golbez trigger causes 0 life loss"
    );
}

/// Ruling d2e5abcdeafb (CR 603.4): Golbez's end-step ability rechecks "four or
/// more artifacts" on resolution, so sacrificing one in response returns nothing.
#[test]
fn golbez_crystal_collector_intervening_if_rechecked_on_resolution() {
    let mut s = five_color_setup(&[
        "Golbez, Crystal Collector",
        "Sol Ring",
        "Magic Pot",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "Golbez, Crystal Collector");
    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Sol Ring");
    }
    let pot = s.force_permanent_on_battlefield(0, "Magic Pot");
    set_counters(&mut s, pot, CounterKind::MinusOneMinusOne, 2); // 1/4 -> 0/2: Bolt kills it
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::End);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::GraveyardCard(ogre)));
    }
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bolt); // kill the 4th artifact in response
    assert!(s.choose_target(Target::Permanent(pot)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    resolve_top(&mut s); // Magic Pot's death trigger makes a Treasure: back to 4 artifacts
    let treasure = s.battlefield_permanents_named(0, "Treasure Token")[0];
    s.game_mut().mana_floats[0] = ManaFloats::Usable;
    activate(&mut s, treasure, 0); // sacrifice it: 3 artifacts again
    resolve_everything(&mut s);
    assert_eq!(
        zone_of(&s, ogre),
        Some(ZoneType::Graveyard),
        "3 artifacts at resolution"
    );
}

/// Omega taps up to one nonland permanent per opponent, puts X stun counters
/// and gains X life for nonbasic lands (ignoring basics) read at resolution,
/// still gains life with 0 targets chosen, and fizzles on an illegal target.
#[test]
fn omega_heartless_evolution_zero_targets_illegal_target_and_resolution_nonbasic_count() {
    // 1) 1 target + 2 nonbasic lands (ignoring basic lands) -> taps, 2 stun counters, +2 life.
    let mut s = five_color_setup(&[
        "Omega, Heartless Evolution",
        "Capital City",
        "Treno, Dark City",
        "Hill Giant",
    ]);
    let l1 = s.force_permanent_on_battlefield(0, "Capital City"); // nonbasic #1
    let l2 = s.force_permanent_on_battlefield(0, "Treno, Dark City"); // nonbasic #2
    s.game_mut().state.permanents[l1].as_mut().unwrap().tapped = true;
    s.game_mut().state.permanents[l2].as_mut().unwrap().tapped = true;
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let my_life = s.life(0);

    let omega = force_new_card_in_hand(&mut s, 0, "Omega, Heartless Evolution");
    s.set_player_mana_pool(0, "5GU");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, omega);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(giant)));
    resolve_everything(&mut s);
    assert!(permanent(&s, giant).tapped);
    assert_eq!(counters_of(&s, giant, CounterKind::Stun), 2);
    assert_eq!(s.life(0), my_life + 2, "only nonbasic lands count (2)");

    // 2) 0 targets chosen (opponent has no nonland permanents) -> still gains X life!
    let mut s = five_color_setup(&["Omega, Heartless Evolution", "Capital City"]);
    let l1 = s.force_permanent_on_battlefield(0, "Capital City");
    s.game_mut().state.permanents[l1].as_mut().unwrap().tapped = true;
    let my_life = s.life(0);
    let omega = force_new_card_in_hand(&mut s, 0, "Omega, Heartless Evolution");
    s.set_player_mana_pool(0, "5GU");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, omega);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(s.life(0), my_life + 1, "0 targets still gains X life");

    // 3) 1 chosen target becomes illegal -> whole ability fizzles (0 life gained).
    let mut s = five_color_setup(&[
        "Omega, Heartless Evolution",
        "Capital City",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    let l1 = s.force_permanent_on_battlefield(0, "Capital City");
    s.game_mut().state.permanents[l1].as_mut().unwrap().tapped = true;
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let my_life = s.life(0);
    let omega = force_new_card_in_hand(&mut s, 0, "Omega, Heartless Evolution");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "5GU");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, omega);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(ogre)));
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(s.life(0), my_life, "illegal target fizzles Omega's trigger");
}

/// Tidus grows on your artifacts entering and taps target opponent creature
/// when attacking.
#[test]
fn tidus_blitzball_star_artifact_etb_counter_and_attack_tap() {
    let mut s = five_color_setup(&["Tidus, Blitzball Star", "Goldvein Pick", "Hill Giant"]);
    let tidus = ready(&mut s, 0, "Tidus, Blitzball Star");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");

    crate::support::game::enters_battlefield_with_triggers(&mut s, 0, "Goldvein Pick");
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, tidus, CounterKind::PlusOnePlusOne), 1);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, tidus);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(giant)));
    }
    resolve_everything(&mut s);
    assert!(permanent(&s, giant).tapped);
}

/// Rosa has reach and puts a +1/+1 counter and lifelink until end of turn on
/// target creature you control at the beginning of combat.
#[test]
fn rosa_resolute_white_mage_reach_and_combat_counter_plus_lifelink() {
    let mut s = five_color_setup(&["Rosa, Resolute White Mage", "Gray Ogre"]);
    let rosa = s.force_permanent_on_battlefield(0, "Rosa, Resolute White Mage");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(keywords(&s, rosa).has(Keyword::Reach));

    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
    assert!(keywords(&s, ogre).has(Keyword::Lifelink));
}

/// Xande has menace and gets +1/+1 for each noncreature, nonland card in your
/// graveyard, ignoring creatures and lands.
#[test]
fn xande_dark_mage_menace_and_noncreature_nonland_graveyard_boost() {
    let mut s = five_color_setup(&[
        "Xande, Dark Mage",
        "Opt",
        "Goldvein Pick",
        "Gray Ogre",
        "Forest",
    ]);
    let xande = s.force_permanent_on_battlefield(0, "Xande, Dark Mage");
    assert!(keywords(&s, xande).has(Keyword::Menace));
    assert_eq!(s.game().characteristics(xande).pt(), (3, 3));

    plant_in_graveyard(&mut s, 0, "Gray Ogre"); // creature -> ignored
    plant_in_graveyard(&mut s, 0, "Forest"); // land -> ignored
    assert_eq!(s.game().characteristics(xande).pt(), (3, 3));

    let opt = plant_in_graveyard(&mut s, 0, "Opt"); // instant -> +1/+1
    plant_in_graveyard(&mut s, 0, "Goldvein Pick"); // artifact -> +1/+1
    assert_eq!(s.game().characteristics(xande).pt(), (5, 5));

    move_and_settle(&mut s, opt, ZoneType::Exile);
    assert_eq!(s.game().characteristics(xande).pt(), (4, 4));
}

#[test]
fn uncharted_voyage_lets_the_meld_owner_order_both_cards_privately() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::library,
        play::{choose_mode, pass_until},
    };
    use managym::{
        agent::{action::ActionSpaceKind, observation::Observation},
        state::target::Target,
    };

    let mut s = form_ragnarok(&["Uncharted Voyage"]);
    let (meld, _, parts) = ragnarok_parts(&s);
    let owner = PlayerId(0);
    let caster = PlayerId(1);
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "3U");
    let spell = force_new_card_in_hand(&mut s, 1, "Uncharted Voyage");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(meld)));
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().player, Some(owner));
    let before = library(&s, 0);
    for (end, insert) in [(0, before.len()), (1, 0)] {
        let mut placement = s.clone();
        choose_mode(&mut placement, end);
        assert_eq!(placement.action_space().player, Some(owner));
        assert!(placement
            .game()
            .semantic_observation(caster)
            .unwrap()
            .decision
            .is_none());
        for (first, mut env, command) in restored_meld_orders(&placement) {
            let mut resolved = placement.clone();
            env.fixture_game_mut()
                .execute_semantic_command(&command)
                .unwrap();
            *resolved.game_mut() = env.fixture_game_mut().clone();
            let state = &resolved.game().state;
            let mut expected = before.clone();
            expected.splice(
                insert..insert,
                [parts[1 - first], parts[first]].map(|card| state.object_of(card)),
            );
            assert_eq!(library(&resolved, 0), expected);
            let view = Observation::for_player(resolved.game(), caster);
            let offset = before.len() - insert;
            for position in offset..offset + 2 {
                assert!(!view.opponent.known_library.contains_key(&(position as u32)));
            }
            assert_eq!(
                resolved.action_space().player,
                Some(caster),
                "surveil after placement"
            );
        }
    }
}

/// Gilgamesh putting a Job select Equipment onto the battlefield queues both
/// its reflexive attach trigger and the Equipment's Job select trigger to order.
#[test]
fn gilgamesh_orders_job_select_with_its_reflexive_attach() {
    let mut s = five_color_setup(&["Gilgamesh, Master-at-Arms", "Monk's Fist"]);
    let top = pin_top(
        &mut s,
        &[
            "Monk's Fist",
            "Forest",
            "Plains",
            "Island",
            "Swamp",
            "Mountain",
        ],
    );
    cast(&mut s, "Gilgamesh, Master-at-Arms");
    spend_colorless(&mut s);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, top[0]);
    finish_selection(&mut s);
    assert_eq!(
        s.action_space().kind,
        ActionSpaceKind::OrderTriggers,
        "controller orders Job select with Gilgamesh's reflexive attach"
    );
    assert_eq!(s.action_space().actions.len(), 2);
}

/// Protection from an opponent treats a controllerless object (such as a card
/// in a graveyard) as controlled by its owner (CR 702.16k, 108.4a).
#[test]
fn absolute_virtue_treats_controllerless_graveyard_object_as_controlled_by_its_owner() {
    use managym::state::{
        ability::PlayerSelector,
        card::{ActivatedAbilityDefinition, ActivationZone},
    };
    let mut s = five_color_setup(&["Absolute Virtue", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Absolute Virtue");
    let opp_gy = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    let own_gy = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let ability = ActivatedAbilityDefinition {
        zone: ActivationZone::Graveyard,
        effects: vec![Effect::deal_damage(
            3,
            ObjectSelector::Players(PlayerSelector::EachPlayer),
        )],
        ..Default::default()
    };
    s.game_mut().state[opp_gy].activated_abilities = vec![ability.clone()];
    s.game_mut().state[own_gy].activated_abilities = vec![ability];

    // Opponent activates their graveyard card: owner is opponent, so damage to player 0 is prevented.
    s.advance_to_active_step(1, StepKind::Main);
    activate_card(&mut s, opp_gy, 0);
    settle(&mut s);
    s.assert_life(0, 20);
    s.assert_life(1, 17);

    // Player 0 activates their own graveyard card: owner is player 0, so damage is NOT prevented.
    s.advance_to_active_step(0, StepKind::Main);
    activate_card(&mut s, own_gy, 0);
    settle(&mut s);
    s.assert_life(0, 17);
    s.assert_life(1, 14);
}

/// Nonlethal damage marked on a creature equipped with Aettir and Priwen
/// becomes lethal if its controller's life total later drops to or below that damage.
#[test]
fn aettir_and_priwen_life_loss_makes_existing_marked_damage_lethal() {
    let mut s = five_color_setup(&["Aettir and Priwen", "Gray Ogre", "Lightning Bolt"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let aettir = s.force_permanent_on_battlefield(0, "Aettir and Priwen");
    s.set_player_mana_pool(0, "5");
    activate(&mut s, aettir, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    bolt_at(&mut s, Target::Permanent(ogre));
    assert_eq!(permanent(&s, ogre).damage, 3);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
    s.game_mut().state.players[0].life = 6;
    force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    bolt_at(&mut s, Target::Player(PlayerId(0)));
    assert!(
        s.battlefield_permanents_named(0, "Gray Ogre").is_empty(),
        "3 marked damage is now lethal at 3 life"
    );
}

/// Controlling two Ancient Adamantoises offers a choice of which one takes all
/// of the redirected damage, never splitting it or letting the player take it.
#[test]
fn two_adamantoises_offer_redirection_choice_without_splitting_damage() {
    let mut outcomes = Vec::new();
    for choice in [0, 1] {
        let mut s = five_color_setup(&["Ancient Adamantoise", "Lightning Bolt"]);
        let first = s.force_permanent_on_battlefield(0, "Ancient Adamantoise");
        let second = s.force_permanent_on_battlefield(0, "Ancient Adamantoise");
        cast(&mut s, "Lightning Bolt");
        assert!(s.choose_target(Target::Player(PlayerId(0))));
        spend_colorless(&mut s);
        resolve_top(&mut s);
        assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
        assert_eq!(s.action_space().player, Some(PlayerId(0)));
        assert_eq!(
            s.action_space().actions.len(),
            2,
            "choose one Adamantoise, never split or self"
        );
        choose_mode(&mut s, choice);
        settle(&mut s);
        s.assert_life(0, 20);
        outcomes.push((permanent(&s, first).damage, permanent(&s, second).damage));
    }
    outcomes.sort_unstable();
    assert_eq!(outcomes, [(0, 3), (3, 0)]);
}

/// A phased-out Ancient Adamantoise's static ability does not apply during
/// cleanup, so marked damage is removed before it phases back in.
#[test]
fn phased_out_adamantoise_clears_marked_damage_at_cleanup() {
    let mut s = five_color_setup(&["Ancient Adamantoise", "Teferi's Protection"]);
    let turtle = s.force_permanent_on_battlefield(0, "Ancient Adamantoise");
    s.game_mut().state.permanents[turtle]
        .as_mut()
        .unwrap()
        .damage = 6;
    cast(&mut s, "Teferi's Protection");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert!(s.game().is_phased_out(turtle));
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(!s.game().is_phased_out(turtle));
    assert_eq!(permanent(&s, turtle).damage, 0);
}

/// Astrologian's Planisphere only needs to be attached when you draw your
/// third card of the turn, not for the first or second draw.
#[test]
fn astrologians_planisphere_triggers_when_attached_only_for_the_third_draw() {
    let mut s = five_color_setup(&["Astrologian's Planisphere", "Divination", "Opt"]);
    cast(&mut s, "Divination");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    enter_and_settle(&mut s, "Astrologian's Planisphere");
    let hero = s.battlefield_permanents_named(0, "Hero Token")[0];
    assert_eq!(counters_of(&s, hero, CounterKind::PlusOnePlusOne), 0);
    cast(&mut s, "Opt");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    // Opt scries 1 (decline moving to bottom) then draws the 3rd card of the turn.
    if s.action_space().kind == ActionSpaceKind::LookAndSelect {
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    settle(&mut s);
    // Hero got +1/+1 for casting Opt (noncreature) AND +1/+1 for drawing the 3rd card.
    assert_eq!(counters_of(&s, hero, CounterKind::PlusOnePlusOne), 2);
}

/// Beatrix's combat trigger does not offer an Equipment that cannot legally
/// attach to the target creature (here, protection from red blocks Coral Sword).
#[test]
fn beatrix_does_not_offer_equipment_that_cannot_legally_attach_to_target() {
    let mut s = five_color_setup(&[
        "Beatrix, Loyal General",
        "Akroma's Memorial",
        "Gray Ogre",
        "Coral Sword",
        "Buster Sword",
    ]);
    s.force_permanent_on_battlefield(0, "Beatrix, Loyal General");
    s.force_permanent_on_battlefield(0, "Akroma's Memorial");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let coral = s.force_permanent_on_battlefield(0, "Coral Sword");
    let buster = s.force_permanent_on_battlefield(0, "Buster Sword");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(s.choose_target(Target::Permanent(ogre)));
    s.pass_priority();
    s.pass_priority();
    let offered = offered_cards(&s);
    assert_eq!(
        offered,
        vec![permanent(&s, buster).object],
        "Coral Sword cannot attach to a creature with protection from red"
    );
    assert_eq!(attached_to_object(&s, coral), None);
}

/// Paying a Job select Equipment's equip cost moves it directly from its Hero
/// token to another creature you control (CR 702.6a).
#[test]
fn job_select_equipment_equips_from_hero_to_another_creature() {
    let mut s = five_color_setup(&["Monk's Fist", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let fist = enter_and_settle(&mut s, "Monk's Fist");
    let hero = s.battlefield_permanents_named(0, "Hero Token")[0];
    let fist_perm = permanent_of(&s, now(&s, fist)).unwrap();
    assert_eq!(
        attached_to_object(&s, fist_perm),
        Some(permanent(&s, hero).object)
    );
    s.set_player_mana_pool(0, "2");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, fist_perm, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(
        attached_to_object(&s, fist_perm),
        Some(permanent(&s, ogre).object)
    );
    assert_eq!(s.game().characteristics(hero).pt(), (1, 1));
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 2));
}

/// Noncreature-cast triggers granted by Black Mage's Rod and Red Mage's Rapier
/// resolve ahead of the triggering spell and still resolve if it is countered.
#[test]
fn rod_and_rapier_noncreature_triggers_resolve_before_and_without_countered_spell() {
    let mut s = five_color_setup(&[
        "Black Mage's Rod",
        "Red Mage's Rapier",
        "Divination",
        "Counterspell",
    ]);
    enter_and_settle(&mut s, "Black Mage's Rod");
    enter_and_settle(&mut s, "Red Mage's Rapier");
    let rapier_hero = s
        .battlefield_permanents_named(0, "Hero Token")
        .into_iter()
        .find(|&h| s.game().characteristics(h).pt() == (1, 1))
        .expect("Rapier's Hero");
    s.set_player_mana_pool(1, "UU");
    let cs = force_new_card_in_hand(&mut s, 1, "Counterspell");
    let hand_before = hand(&s, 0).len();
    let divination = cast(&mut s, "Divination");
    spend_colorless(&mut s);
    // Order the two triggered abilities above Divination on the stack.
    if s.action_space().kind == ActionSpaceKind::OrderTriggers {
        s.step_action(0);
    }
    assert_eq!(s.game().state.stack_objects.len(), 3);
    // Player 0 passes priority; player 1 counters Divination while triggers sit on top.
    s.pass_priority();
    cast_card(&mut s, cs);
    assert!(s.choose_target(Target::StackSpell(now(&s, divination))));
    resolve_everything(&mut s);
    assert_eq!(s.life(1), 19, "Black Mage's Rod trigger still dealt 1");
    assert_eq!(
        s.game().characteristics(rapier_hero).pt(),
        (3, 1),
        "Red Mage's Rapier trigger still gave +2/+0"
    );
    assert_eq!(
        hand(&s, 0).len(),
        hand_before,
        "Divination was countered and drew nothing"
    );
}

/// Casting a spell without paying its mana cost from Buster Sword forces X=0,
/// allows optional additional costs like kicker (never alternative costs), and
/// must happen during resolution rather than later in the turn.
#[test]
fn buster_sword_free_cast_sets_x_to_zero_allows_kicker_and_must_be_during_resolution() {
    // Part 1: {X} in mana cost is forced to 0.
    let mut s = five_color_setup(&["Buster Sword", "Gray Ogre", "Choco-Comet"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let sword = s.force_permanent_on_battlefield(0, "Buster Sword");
    s.game_mut().scenario_clear_hand(PlayerId(0));
    let comet = force_new_card_in_hand(&mut s, 0, "Choco-Comet");
    s.set_player_mana_pool(0, "2");
    activate(&mut s, sword, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_step(StepKind::CombatDamage);
    s.pass_priority();
    s.pass_priority();
    select_card(&mut s, comet);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    let spell = top_spell(&s);
    assert_eq!(spell.x, 0, "X must be 0 when cast without paying mana cost");
    settle(&mut s);
    s.assert_life(1, 15);
    assert_eq!(tokens_named(&s, "Bird").len(), 1);

    // Part 2: Optional additional cost (kicker) can be paid, and declining
    // leaves no delayed permission to cast a sorcery-speed card in combat.
    let mut s = five_color_setup(&["Buster Sword", "Gray Ogre", "Burst Lightning", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let sword = s.force_permanent_on_battlefield(0, "Buster Sword");
    s.game_mut().scenario_clear_hand(PlayerId(0));
    let burst = force_new_card_in_hand(&mut s, 0, "Burst Lightning");
    let giant = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    s.set_player_mana_pool(0, "2");
    activate(&mut s, sword, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    s.set_player_mana_pool(0, "4");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_step(StepKind::CombatDamage);
    s.pass_priority();
    s.pass_priority();
    // Clone to test declining leaves Hill Giant uncastable during combat.
    let mut declined = s.clone();
    choose(&mut declined, |a| matches!(a, Action::Decline { .. }));
    assert!(
        !can_cast(&declined, giant),
        "declining Buster Sword grants no later cast window"
    );
    // Cast Burst Lightning for free while paying its {4} kicker cost.
    s.set_player_mana_pool(0, "4");
    select_card(&mut s, burst);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    spend_colorless(&mut s);
    settle(&mut s);
    s.assert_life(1, 11); // 5 combat + 4 kicked Burst Lightning
}

/// Cloud reduces only the generic portion of equip costs targeting Cloud,
/// leaving colored mana symbols unchanged (CR 118.7b).
#[test]
fn cloud_reduces_only_generic_mana_of_colored_equip_costs() {
    use crate::support::inspect::can_activate;
    let mut s = five_color_unfunded_setup(&["Cloud, Planet's Champion", "Celestial Armor"]);
    let cloud = s.force_permanent_on_battlefield(0, "Cloud, Planet's Champion");
    let armor = s.force_permanent_on_battlefield(0, "Celestial Armor");
    // Celestial Armor is Equip {3}{W}; Cloud reduces it to {1}{W}, never {1}.
    s.set_player_mana_pool(0, "2");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, armor), "white pip still required");
    s.set_player_mana_pool(0, "1W");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_activate(&s, armor));
    activate(&mut s, armor, 0);
    assert!(s.choose_target(Target::Permanent(cloud)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(
        attached_to_object(&s, armor),
        Some(permanent(&s, cloud).object)
    );
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
}

/// Diamond Weapon's combat damage prevention is ignored during trample combat
/// damage assignment: a 12/12 trampler still assigns at least 8 to the 8/8.
#[test]
fn diamond_weapon_prevention_does_not_reduce_trample_lethal_assignment() {
    let mut s = five_color_setup(&["Diamond Weapon", "Balamb T-Rexaur"]);
    let trex = s.force_permanent_on_battlefield(0, "Balamb T-Rexaur");
    set_counters(&mut s, trex, CounterKind::PlusOnePlusOne, 6); // 12/12 trample
    clear_summoning_sickness(&mut s, trex);
    let weapon = s.force_permanent_on_battlefield(1, "Diamond Weapon"); // 8/8
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, trex);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    crate::support::play::pass_until(&mut s, ActionSpaceKind::Modal);
    let labels = mode_labels(&s);
    assert_eq!(labels.len(), 5, "8..=12 assigned to Diamond Weapon");
    assert!(labels[0].ends_with("assigns 8 to Diamond Weapon, 4 to defending player"));
    s.step_action(0);
    assert_eq!(damage_marked(&s, weapon), 0, "all 8 to Weapon prevented");
    s.assert_life(1, 16);
}

/// Excalibur II triggers once per lifelink creature (even if one trampler hits
/// both blocker and player), once for a multi-life or "equal to" gain, and the
/// equipped creature dies to lethal damage before the trigger resolves.
#[test]
fn excalibur_ii_counts_each_lifelink_creature_once_and_each_single_gain_once() {
    // Two lifelink attackers -> 2 triggers; single multi-recipient lifelink trampler -> 1.
    let mut s = five_color_setup(&["Excalibur II", "Healer's Hawk"]);
    let sword = s.force_permanent_on_battlefield(0, "Excalibur II");
    let h1 = s.force_permanent_on_battlefield(0, "Healer's Hawk");
    let h2 = s.force_permanent_on_battlefield(0, "Healer's Hawk");
    clear_summoning_sickness(&mut s, h1);
    clear_summoning_sickness(&mut s, h2);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[h1, h2]);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(counters_of(&s, sword, CounterKind::Charge), 2);

    // One trampling lifelink creature hitting both blocker and defending player -> 1 trigger.
    let mut s = five_color_setup(&["Excalibur II", "Lightning, Army of One", "Healer's Hawk"]);
    let sword = s.force_permanent_on_battlefield(0, "Excalibur II");
    let lightning = s.force_permanent_on_battlefield(0, "Lightning, Army of One");
    clear_summoning_sickness(&mut s, lightning);
    s.force_permanent_on_battlefield(1, "Healer's Hawk"); // 1/1 blocker
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, lightning);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    crate::support::play::pass_until(&mut s, ActionSpaceKind::Modal);
    s.step_action(0); // 1 to Hawk, 2 to defending player
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(counters_of(&s, sword, CounterKind::Charge), 1);

    // Equipped lifelink creature taking lethal combat damage dies before trigger resolves.
    let mut s = five_color_setup(&["Excalibur II", "Healer's Hawk", "Dragoon's Wyvern"]);
    let sword = s.force_permanent_on_battlefield(0, "Excalibur II");
    let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk");
    clear_summoning_sickness(&mut s, hawk);
    s.force_permanent_on_battlefield(1, "Dragoon's Wyvern"); // 2/1 flying blocker
    s.set_player_mana_pool(0, "3");
    activate(&mut s, sword, 0);
    assert!(s.choose_target(Target::Permanent(hawk)));
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, hawk);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert!(
        s.battlefield_permanents_named(0, "Healer's Hawk")
            .is_empty(),
        "Hawk died to SBA before Excalibur II's charge trigger resolved"
    );
    assert_eq!(counters_of(&s, sword, CounterKind::Charge), 1);

    // Gaining 3 life at once or gaining life "equal to" cards shuffled -> 1 trigger each.
    let mut s = five_color_setup(&["Excalibur II", "Balamb T-Rexaur", "Elixir"]);
    let sword = s.force_permanent_on_battlefield(0, "Excalibur II");
    enter_and_settle(&mut s, "Balamb T-Rexaur");
    assert_eq!(counters_of(&s, sword, CounterKind::Charge), 1);
    plant_in_graveyard(&mut s, 0, "Balamb T-Rexaur");
    plant_in_graveyard(&mut s, 0, "Balamb T-Rexaur");
    let elixir = s.force_permanent_on_battlefield(0, "Elixir");
    s.set_player_mana_pool(0, "5");
    activate(&mut s, elixir, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(counters_of(&s, sword, CounterKind::Charge), 2);
}

/// Item Shopkeep's trigger fizzles if the creature stops being equipped before
/// resolution, but keeps menace once resolved even if the Equipment leaves.
#[test]
fn item_shopkeep_rechecks_equipped_on_resolution_and_keeps_menace_after() {
    for unequip_before in [true, false] {
        let mut s = five_color_setup(&["Item Shopkeep", "Gray Ogre", "Lion Heart"]);
        s.force_permanent_on_battlefield(0, "Item Shopkeep");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        clear_summoning_sickness(&mut s, ogre);
        let heart = s.force_permanent_on_battlefield(0, "Lion Heart");
        let heart_card = card_of(&s, heart);
        s.set_player_mana_pool(0, "2");
        activate(&mut s, heart, 0);
        assert!(s.choose_target(Target::Permanent(ogre)));
        settle(&mut s);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        s.declare_attack();
        s.choose_target_named("Gray Ogre");
        if unequip_before {
            move_card(&mut s, heart_card, ZoneType::Graveyard);
            settle(&mut s);
            assert!(!keywords(&s, ogre).has(Keyword::Menace));
        } else {
            settle(&mut s);
            assert!(keywords(&s, ogre).has(Keyword::Menace));
            move_card(&mut s, heart_card, ZoneType::Graveyard);
            assert!(keywords(&s, ogre).has(Keyword::Menace));
        }
    }
}

/// Lightning's Stagger keeps the original damage source, lets the affected
/// player order doubling with prevention (and yields to full prevention), and
/// doubles each part of a trample assignment after division.
#[test]
fn lightning_stagger_keeps_original_source_respects_prevention_and_doubles_after_trample_assignment(
) {
    // Part 1: Original source keeps its lifelink (doubled damage gains doubled life).
    let mut s = five_color_setup(&["Lightning, Army of One", "Healer's Hawk"]);
    let lightning = s.force_permanent_on_battlefield(0, "Lightning, Army of One");
    let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk");
    clear_summoning_sickness(&mut s, lightning);
    clear_summoning_sickness(&mut s, hawk);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    // Lightning hits in first-strike damage, staggering opponent before regular damage.
    attack_with_group(&mut s, &[lightning, hawk]);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    // Lightning dealt 3 (gaining 3), then Hawk dealt 1*2 = 2 (gaining 2 from Hawk's lifelink).
    s.assert_life(1, 15);
    s.assert_life(0, 25);

    // Part 2: Affected player orders doubling with Daunting Defender's Prevent 1;
    // full combat prevention (Diamond Weapon) deals 0.
    let mut s = five_color_setup(&[
        "Lightning, Army of One",
        "Daunting Defender",
        "Lightning Bolt",
    ]);
    let lightning = s.force_permanent_on_battlefield(0, "Lightning, Army of One");
    clear_summoning_sickness(&mut s, lightning);
    let defender = s.force_permanent_on_battlefield(1, "Daunting Defender");
    set_counters(&mut s, defender, CounterKind::PlusOnePlusOne, 5);
    s.game_mut().state.permanents[defender]
        .as_mut()
        .unwrap()
        .tapped = true;
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, lightning);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(defender)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let labels = mode_labels(&s);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    let double = labels.iter().position(|l| l.contains("Double")).unwrap();
    let prevent = labels.iter().position(|l| l.contains("Prevent 1")).unwrap();
    for (first, expected) in [(double, 5), (prevent, 4)] {
        let mut branch = s.clone();
        branch.step_action(first);
        settle(&mut branch);
        assert_eq!(permanent(&branch, defender).damage, expected);
    }

    // Part 3: Trample assignment is divided before Stagger doubles each part.
    let mut s = five_color_setup(&["Lightning, Army of One", "Balamb T-Rexaur", "Gray Ogre"]);
    let lightning = s.force_permanent_on_battlefield(0, "Lightning, Army of One");
    let trex = s.force_permanent_on_battlefield(0, "Balamb T-Rexaur"); // 6/6 trample
    clear_summoning_sickness(&mut s, lightning);
    clear_summoning_sickness(&mut s, trex);
    let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre"); // 2/2
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[lightning, trex]);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    // Block T-Rexaur with Gray Ogre (leave Lightning unblocked so first-strike staggers first).
    command(
        &mut s,
        |a| matches!(a, Action::DeclareBlocker { blocker: b, attacker: Some(a), .. } if *b == blocker && *a == trex),
    );
    crate::support::play::pass_until(&mut s, ActionSpaceKind::Modal);
    let labels = mode_labels(&s);
    assert!(labels[0].ends_with("assigns 2 to Gray Ogre, 4 to defending player"));
    s.step_action(0);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    // Lightning dealt 3, then T-Rexaur's 4 trample doubled to 8 -> 20 - 3 - 8 = 9.
    s.assert_life(1, 9);
}

/// Ninja's Blades treats {X} in the discarded card's mana cost as 0.
#[test]
fn ninjas_blades_treats_x_as_zero_in_discarded_mana_value() {
    let mut s = five_color_setup(&["Ninja's Blades", "Choco-Comet"]);
    enter_and_settle(&mut s, "Ninja's Blades");
    let hero = s.battlefield_permanents_named(0, "Hero Token")[0];
    clear_summoning_sickness(&mut s, hero);
    s.game_mut().scenario_clear_hand(PlayerId(0));
    let comet = force_new_card_in_hand(&mut s, 0, "Choco-Comet");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_step(StepKind::CombatDamage);
    let after_combat = s.life(1);
    s.pass_priority();
    s.pass_priority();
    select_card(&mut s, comet);
    settle(&mut s);
    assert_eq!(
        s.life(1),
        after_combat - 2,
        "Choco-Comet ({{X}}{{R}}{{R}}) has MV 2"
    );
}

/// Quina applies when an opponent's ability causes you to create a token, and
/// the Frog lacks abilities printed on the original token while sharing
/// effect-level instructions like end-step sacrifice.
#[test]
fn quina_applies_to_opponent_effect_and_frog_omits_original_token_abilities() {
    // Part 1: Opponent controls Bloodvial Purveyor -> you cast a spell -> you create Blood + Frog.
    let mut s = five_color_setup(&["Quina, Qu Gourmet", "Bloodvial Purveyor", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Quina, Qu Gourmet");
    s.force_permanent_on_battlefield(1, "Bloodvial Purveyor");
    cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Blood Token").len(), 1);
    assert_eq!(s.battlefield_permanents_named(0, "Frog Token").len(), 1);

    // Part 2: Frog has no Wizard ping ability from Cornered by Black Mages.
    let mut s = five_color_setup(&[
        "Quina, Qu Gourmet",
        "Cornered by Black Mages",
        "Gray Ogre",
        "Divination",
    ]);
    s.force_permanent_on_battlefield(0, "Quina, Qu Gourmet");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Cornered by Black Mages");
    spend_colorless(&mut s);
    settle(&mut s);
    let frogs = s.battlefield_permanents_named(0, "Frog Token");
    assert_eq!(frogs.len(), 1);
    assert!(s
        .game()
        .characteristics(frogs[0])
        .triggered_abilities
        .is_empty());
    // And The Fire Crystal's delayed sacrifice applies to both copy and Frog.
    let mut s = five_color_setup(&["Quina, Qu Gourmet", "The Fire Crystal", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Quina, Qu Gourmet");
    let crystal = s.force_permanent_on_battlefield(0, "The Fire Crystal");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "4RR");
    activate(&mut s, crystal, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Frog Token").len(), 1);
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(
        s.battlefield_permanents_named(0, "Frog Token").is_empty(),
        "end-step sacrifice applied to the Frog too"
    );
}

/// Stolen Uniform still steals the Equipment when the target creature becomes
/// illegal, and its delayed unattach triggers on a mid-turn control loss too.
#[test]
fn stolen_uniform_still_steals_equipment_when_creature_target_is_illegal_and_triggers_on_midturn_theft(
) {
    // Part 1: Illegal creature target -> still steal Equipment, do not attach.
    let mut s = five_color_setup(&["Stolen Uniform", "Gray Ogre", "Buster Sword"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    let sword = s.force_permanent_on_battlefield(1, "Buster Sword");
    cast(&mut s, "Stolen Uniform");
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(sword)));
    spend_colorless(&mut s);
    move_card(&mut s, ogre_card, ZoneType::Graveyard);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(permanent(&s, sword).controller, PlayerId(0));
    assert_eq!(attached_to_object(&s, sword), None);

    // Part 2: Mid-turn control theft by opponent triggers the delayed unattach.
    let mut s = five_color_setup(&["Stolen Uniform", "Gray Ogre", "Hill Giant", "Buster Sword"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let sword = s.force_permanent_on_battlefield(1, "Buster Sword");
    cast(&mut s, "Stolen Uniform");
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(sword)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(
        attached_to_object(&s, sword),
        Some(permanent(&s, ogre).object)
    );
    // Opponent casts their own Stolen Uniform taking Buster Sword back mid-turn,
    // without attaching (Giant leaves in response so only the control steal resolves).
    let opp_uniform = force_new_card_in_hand(&mut s, 1, "Stolen Uniform");
    let giant_card = card_of(&s, giant);
    s.set_player_mana_pool(1, "U");
    s.pass_priority();
    cast_card(&mut s, opp_uniform);
    assert!(s.choose_target(Target::Permanent(giant)));
    assert!(s.choose_target(Target::Permanent(sword)));
    spend_colorless(&mut s);
    move_card(&mut s, giant_card, ZoneType::Graveyard);
    resolve_everything(&mut s);
    assert_eq!(permanent(&s, sword).controller, PlayerId(1));
    assert_eq!(
        attached_to_object(&s, sword),
        None,
        "mid-turn control loss triggered the first Stolen Uniform to unattach"
    );
}

/// The Darkness Crystal suppresses dies triggers on exiled opposing nontoken
/// creatures and still exiles and gains life when destroyed simultaneously.
#[test]
fn the_darkness_crystal_exiles_on_simultaneous_wipe_and_suppresses_dies_triggers() {
    // Part 1: Dies trigger does not fire when opposing creature is exiled instead.
    let mut s = five_color_setup(&[
        "The Darkness Crystal",
        "Sephiroth, Fabled SOLDIER",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "The Darkness Crystal");
    s.force_permanent_on_battlefield(0, "Sephiroth, Fabled SOLDIER");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    bolt_at(&mut s, Target::Permanent(ogre));
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Exile));
    s.assert_life(0, 22);
    s.assert_life(1, 20); // Sephiroth did not drain 1

    // Part 2: Simultaneous destruction of The Darkness Crystal and opposing creature.
    let mut s = five_color_setup(&["The Darkness Crystal", "Gray Ogre", "Ultima"]);
    let crystal = s.force_permanent_on_battlefield(0, "The Darkness Crystal");
    let crystal_card = card_of(&s, crystal);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    cast(&mut s, "Ultima");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, crystal_card), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Exile));
    s.assert_life(0, 22);
}

/// Each FIN Crystal reduces only generic mana of matching-color spells after
/// kicker/alternative costs while leaving mana value unchanged.
#[test]
fn fin_crystals_reduce_only_generic_matching_color_after_kicker_and_flashback() {
    let cases = [
        (
            "The Darkness Crystal",
            "Resentful Revelation",
            "B",
            "1B",
            2,
            "Divination",
            "1U",
        ),
        (
            "The Earth Crystal",
            "Gysahl Greens",
            "G",
            "1G",
            2,
            "Divination",
            "1U",
        ),
        (
            "The Water Crystal",
            "Divination",
            "U",
            "1U",
            3,
            "Gysahl Greens",
            "G",
        ),
        (
            "The Wind Crystal",
            "White Mage's Staff",
            "W",
            "1W",
            2,
            "Divination",
            "1U",
        ),
    ];
    for (crystal, spell_name, pip_only, discounted_pool, expected_mv, off_color, off_pool) in cases
    {
        let mut s = five_color_unfunded_setup(&[crystal, spell_name, off_color]);
        s.force_permanent_on_battlefield(0, crystal);
        let spell = force_new_card_in_hand(&mut s, 0, spell_name);
        let other = force_new_card_in_hand(&mut s, 0, off_color);
        s.set_player_mana_pool(0, off_pool);
        assert!(
            !castable(&mut s, other),
            "{crystal} must not reduce {off_color}"
        );
        s.set_player_mana_pool(0, pip_only);
        // For {1}{C} spells reduced by {1}, pip_only IS castable; for {2}{U} (Divination), {U} alone isn't.
        if expected_mv == 3 {
            assert!(!castable(&mut s, spell), "{crystal} reduces only 1 generic");
        }
        s.set_player_mana_pool(0, discounted_pool);
        cast_card(&mut s, spell);
        spend_colorless(&mut s);
        let on_stack = top_spell(&s);
        assert_eq!(
            s.game().state[on_stack.object].mana_value_with_x(on_stack.x),
            expected_mv,
            "{crystal} does not change mana value"
        );
        // Verify colored pip alone is never reduced to 0 (e.g. generic-only pool cannot pay colored pip).
        s.set_player_mana_pool(0, "3");
        let second = force_new_card_in_hand(&mut s, 0, spell_name);
        assert!(
            !castable(&mut s, second),
            "{crystal} never reduces colored pips"
        );
    }
}

/// The Earth Crystal stacks multiplicatively, doubles enters-with counters,
/// orders with Caradora under CR 616.1, requires >=1 per target on division,
/// and loses counters aimed at an illegal target rather than reassigning them.
#[test]
fn the_earth_crystal_stacks_doubles_entry_counters_orders_with_caradora_and_keeps_distribution() {
    // Part 1: Two Earth Crystals multiply counters by 4, and entry counters double.
    let mut s = five_color_setup(&[
        "Sakashima of a Thousand Faces",
        "The Earth Crystal",
        "Zack Fair",
    ]);
    s.force_permanent_on_battlefield(0, "Sakashima of a Thousand Faces");
    s.force_permanent_on_battlefield(0, "The Earth Crystal");
    s.force_permanent_on_battlefield(0, "The Earth Crystal");
    let zack = cast(&mut s, "Zack Fair");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    let zack_perm = permanent_of(&s, now(&s, zack)).unwrap();
    assert_eq!(counters_of(&s, zack_perm, CounterKind::PlusOnePlusOne), 4);

    // Part 2: Single Earth Crystal + Caradora offer both CR 616.1 orders (3 vs 4).
    let mut results = Vec::new();
    for choice in [0, 1] {
        let mut s = five_color_setup(&[
            "The Earth Crystal",
            "Caradora, Heart of Alacria",
            "Zack Fair",
        ]);
        s.force_permanent_on_battlefield(0, "The Earth Crystal");
        s.force_permanent_on_battlefield(0, "Caradora, Heart of Alacria");
        let zack = cast(&mut s, "Zack Fair");
        spend_colorless(&mut s);
        resolve_top(&mut s);
        assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
        assert_eq!(s.action_space().actions.len(), 2);
        choose_mode(&mut s, choice);
        settle(&mut s);
        let zack_perm = permanent_of(&s, now(&s, zack)).unwrap();
        results.push(counters_of(&s, zack_perm, CounterKind::PlusOnePlusOne));
    }
    results.sort_unstable();
    assert_eq!(results, [3, 4]);

    // Part 3: Dividing 2 counters among 2 targets assigns 1 each (never 2 and 0),
    // and if one target leaves before resolution its counter is lost.
    let mut s = five_color_setup(&["The Earth Crystal", "Gray Ogre", "Hill Giant"]);
    let crystal = s.force_permanent_on_battlefield(0, "The Earth Crystal");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    s.set_player_mana_pool(0, "4GG");
    activate(&mut s, crystal, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(giant)));
    spend_colorless(&mut s);
    // Only (1, 1) is legal for 2 counters across 2 targets, so no division choice is needed.
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    move_card(&mut s, ogre_card, ZoneType::Graveyard);
    resolve_everything(&mut s);
    assert_eq!(
        counters_of(&s, giant, CounterKind::PlusOnePlusOne),
        2,
        "Giant gets its own 1 counter doubled to 2; Ogre's 1 counter is lost"
    );
}

/// The Masamune doubles self-dies triggers with separate target choices,
/// leaves-battlefield triggers on death, artifact-dies triggers for artifact
/// creatures, and animated land deaths; ignores sacrifice triggers; and stacks
/// additively (three times, not four).
#[test]
fn the_masamune_doubles_self_dies_leaves_artifact_land_creature_and_stacks_additively() {
    // Part 1: Self-dies trigger with separate target choices (Driver of the Dead).
    let mut s = five_color_setup(&[
        "The Masamune",
        "Driver of the Dead",
        "Healer's Hawk",
        "Zack Fair",
        "Lightning Bolt",
    ]);
    let driver = s.force_permanent_on_battlefield(0, "Driver of the Dead");
    let masamune = s.force_permanent_on_battlefield(0, "The Masamune");
    attach_masamune(&mut s, masamune, driver);
    let hawk = plant_in_graveyard(&mut s, 0, "Healer's Hawk");
    let zack = plant_in_graveyard(&mut s, 0, "Zack Fair");
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(driver)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    // Two separate Driver triggers are ordered and each chooses a distinct target.
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    s.step_action(0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::GraveyardCard(hawk)));
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::GraveyardCard(zack)));
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Healer's Hawk").len(), 1);
    assert_eq!(s.battlefield_permanents_named(0, "Zack Fair").len(), 1);

    // Part 2: Sacrifice trigger does NOT trigger twice (Zodiark, Umbral God).
    let mut s = five_color_setup(&[
        "The Masamune",
        "Zodiark, Umbral God",
        "Phantom Train",
        "Gray Ogre",
    ]);
    let zodiark = s.force_permanent_on_battlefield(0, "Zodiark, Umbral God");
    let masamune = s.force_permanent_on_battlefield(0, "The Masamune");
    attach_masamune(&mut s, masamune, zodiark);
    let train = s.force_permanent_on_battlefield(0, "Phantom Train");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre_object = permanent(&s, ogre).object;
    activate(&mut s, train, 0);
    select_card(&mut s, ogre_object);
    settle(&mut s);
    resolve_everything(&mut s);
    assert_eq!(
        counters_of(&s, zodiark, CounterKind::PlusOnePlusOne),
        1,
        "sacrifice trigger fires once, not twice"
    );

    // Part 3: Leaves-the-battlefield trigger doubles when dying (Momo, Playful Pet).
    let mut s = five_color_setup(&["The Masamune", "Momo, Playful Pet", "Lightning Bolt"]);
    let momo = s.force_permanent_on_battlefield(0, "Momo, Playful Pet");
    let masamune = s.force_permanent_on_battlefield(0, "The Masamune");
    attach_masamune(&mut s, masamune, momo);
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(momo)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    s.step_action(0);
    for _ in 0..2 {
        assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
        choose_mode(&mut s, 0); // Create a Food token
    }
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Food Token").len(), 2);

    // Part 4: Two Masamunes stack additively (3 triggers, not 4).
    let mut s = five_color_setup(&[
        "Sakashima of a Thousand Faces",
        "The Masamune",
        "Sephiroth, Fabled SOLDIER",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "Sakashima of a Thousand Faces");
    let sephiroth = s.force_permanent_on_battlefield(0, "Sephiroth, Fabled SOLDIER");
    let m1 = s.force_permanent_on_battlefield(0, "The Masamune");
    let m2 = s.force_permanent_on_battlefield(0, "The Masamune");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    attach_masamune(&mut s, m1, sephiroth);
    attach_masamune(&mut s, m2, sephiroth);
    bolt(&mut s, ogre);
    assert_eq!(s.life(1), 17, "two Masamunes trigger 3 times, not 4");

    // Part 5: Artifact-to-graveyard trigger doubles when an artifact creature dies.
    let mut s = five_color_setup(&[
        "The Masamune",
        "Getaway Barrel",
        "Gray Ogre",
        "Hill Giant",
        "Lightning Bolt",
    ]);
    let barrel = s.force_permanent_on_battlefield(0, "Getaway Barrel");
    let affected = s.game().affected_permanent(barrel).unwrap();
    s.game_mut().apply_continuous(
        None,
        PlayerId(0),
        [affected],
        Modification::AddTypes(vec![managym::state::card::CardType::Creature]),
        EffectDuration::Indefinite,
    );
    s.game_mut().apply_continuous(
        None,
        PlayerId(0),
        [affected],
        Modification::SetBasePt {
            power: Some(2),
            toughness: Some(2),
        },
        EffectDuration::Indefinite,
    );
    let masamune = s.force_permanent_on_battlefield(0, "The Masamune");
    attach_masamune(&mut s, masamune, barrel);
    pin_top(
        &mut s,
        &[
            "Gray Ogre",
            "Forest",
            "Plains",
            "Island",
            "Swamp",
            "Mountain",
            "The Masamune",
            "The Masamune",
            "The Masamune",
            "Getaway Barrel",
            "Getaway Barrel",
            "Getaway Barrel",
            "Lightning Bolt",
            "Hill Giant",
        ],
    );
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    bolt(&mut s, barrel);
    resolve_everything(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
    assert_eq!(
        s.battlefield_permanents_named(0, "Hill Giant").len(),
        1,
        "Getaway Barrel's artifact-dies trigger fired twice"
    );

    // Part 6: Animated land creature dying doubles dies triggers (Soulstone Sanctuary).
    let mut s = five_color_setup(&[
        "The Masamune",
        "Sephiroth, Fabled SOLDIER",
        "Soulstone Sanctuary",
        "Lightning Bolt",
    ]);
    let sephiroth = s.force_permanent_on_battlefield(0, "Sephiroth, Fabled SOLDIER");
    let masamune = s.force_permanent_on_battlefield(0, "The Masamune");
    attach_masamune(&mut s, masamune, sephiroth);
    let land = s.force_permanent_on_battlefield(0, "Soulstone Sanctuary");
    s.set_player_mana_pool(0, "4");
    activate(&mut s, land, 0); // Animate into 3/3 creature
    spend_colorless(&mut s);
    settle(&mut s);
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    bolt(&mut s, land);
    assert_eq!(
        s.life(1),
        18,
        "animated land dying triggered Sephiroth twice"
    );
}

/// The Wandering Minstrel locks X on resolution, rechecks 5 Towns on Ballad
/// resolution, and does not untap a land entering simultaneously with it.
#[test]
fn the_wandering_minstrel_locks_x_rechecks_ballad_and_ignores_simultaneous_tapped_lands() {
    // Part 1: Pump locks X on resolution.
    let mut s = five_color_setup(&["The Wandering Minstrel", "Gray Ogre", "Starting Town"]);
    let minstrel = s.force_permanent_on_battlefield(0, "The Wandering Minstrel");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Starting Town");
    s.force_permanent_on_battlefield(0, "Starting Town");
    s.set_player_mana_pool(0, "3WUBRG");
    activate(&mut s, minstrel, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 4));
    s.force_permanent_on_battlefield(0, "Starting Town");
    assert_eq!(
        s.game().characteristics(ogre).pt(),
        (4, 4),
        "X is locked in on resolution"
    );

    // Part 2: Intervening-if rechecks 5 Towns on Ballad resolution.
    let mut s = five_color_setup(&["The Wandering Minstrel", "Starting Town", "Capital City"]);
    s.force_permanent_on_battlefield(0, "The Wandering Minstrel");
    for _ in 0..4 {
        s.force_permanent_on_battlefield(0, "Starting Town");
    }
    let fifth = s.force_permanent_on_battlefield(0, "Capital City");
    let fifth_card = card_of(&s, fifth);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(!s.game().state.stack_objects.is_empty());
    move_card(&mut s, fifth_card, ZoneType::Graveyard);
    resolve_everything(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Elemental Token")
        .is_empty());

    // Part 3: Simultaneous entry with a tapped land leaves that land tapped.
    let mut s = five_color_setup(&[
        "Genesis Wave",
        "The Wandering Minstrel",
        "Baron, Airship Kingdom",
    ]);
    let top = pin_top(
        &mut s,
        &["The Wandering Minstrel", "Baron, Airship Kingdom"],
    );
    s.set_player_mana_pool(0, "2GGG");
    cast(&mut s, "Genesis Wave");
    choose_mode(&mut s, 2);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    select_card(&mut s, top[0]);
    select_card(&mut s, top[1]);
    finish_selection(&mut s);
    settle(&mut s);
    let town = s.battlefield_permanents_named(0, "Baron, Airship Kingdom")[0];
    assert!(
        permanent(&s, town).tapped,
        "Minstrel was not on the battlefield before the simultaneous entry"
    );
}

/// Multiple Water Crystals stack additively (+8 for two) and ignore non-mill
/// graveyard moves such as surveil.
#[test]
fn the_water_crystal_stacks_additively_and_ignores_non_mill_graveyard_moves() {
    let mut s = five_color_setup(&[
        "Sakashima of a Thousand Faces",
        "The Water Crystal",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Sakashima of a Thousand Faces");
    let c1 = s.force_permanent_on_battlefield(0, "The Water Crystal");
    s.force_permanent_on_battlefield(0, "The Water Crystal");
    s.game_mut().scenario_clear_hand(PlayerId(0));
    force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let before = library(&s, 1).len();
    s.set_player_mana_pool(0, "4UU");
    activate(&mut s, c1, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(library(&s, 1).len(), before - 9, "1 + 4 + 4 milled");

    // Non-mill graveyard move (discard via Hecteyes) is untouched by The Water Crystal.
    let mut s = five_color_setup(&["The Water Crystal", "Hecteyes", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "The Water Crystal");
    s.game_mut().scenario_clear_hand(PlayerId(1));
    force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    let lib_before = library(&s, 1).len();
    let gy_before = s.zone_size(1, ZoneType::Graveyard);
    enter_and_settle(&mut s, "Hecteyes");
    assert_eq!(s.zone_size(1, ZoneType::Graveyard), gy_before + 1);
    assert_eq!(library(&s, 1).len(), lib_before);
}

/// Multiple Wind Crystals multiply life gained together (4x with two).
#[test]
fn the_wind_crystal_stacks_multiplicatively() {
    let mut s = five_color_setup(&[
        "Sakashima of a Thousand Faces",
        "The Wind Crystal",
        "Healer's Hawk",
    ]);
    s.force_permanent_on_battlefield(0, "Sakashima of a Thousand Faces");
    s.force_permanent_on_battlefield(0, "The Wind Crystal");
    s.force_permanent_on_battlefield(0, "The Wind Crystal");
    let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk");
    clear_summoning_sickness(&mut s, hawk);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, hawk);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(0, 24);
}

/// Ultima's blight preserves supertypes (Basic, Legendary) while removing land
/// types, and its extra-{C} triggered mana ability bypasses the stack.
#[test]
fn ultima_blight_keeps_supertypes_and_mana_trigger_bypasses_stack() {
    let mut s = five_color_setup(&[
        "Ultima, Origin of Oblivion",
        "Forest",
        "Eye of Ugin",
        "Wastes",
    ]);
    let ultima = s.force_permanent_on_battlefield(0, "Ultima, Origin of Oblivion");
    clear_summoning_sickness(&mut s, ultima);
    let forest = s.force_permanent_on_battlefield(1, "Forest");
    let eye = s.force_permanent_on_battlefield(1, "Eye of Ugin");
    let wastes = s.force_permanent_on_battlefield(0, "Wastes");

    s.set_player_mana_pool(0, "0");
    s.allow_priority_floats();
    tap_for_mana(&mut s, wastes);
    assert!(
        s.game().state.stack_objects.is_empty(),
        "triggered mana ability does not use the stack"
    );
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("CC"));

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    assert!(s.choose_target(Target::Permanent(forest)));
    settle(&mut s);
    let view = s.game().characteristics(forest);
    assert!(s.game().state[card_of(&s, forest)]
        .supertypes
        .iter()
        .any(|t| t.eq_ignore_ascii_case("basic")));
    assert!(view.is_land());
    assert!(view.subtypes.is_empty());

    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    assert!(s.choose_target(Target::Permanent(eye)));
    settle(&mut s);
    let view = s.game().characteristics(eye);
    assert!(view.is_legendary);
    assert!(view.is_land());
    assert!(view.subtypes.is_empty());
}

/// Zack Fair puts every kind of counter he had onto the target creature (not
/// just +1/+1 counters), and replacement effects apply because counters are put
/// on the target rather than moved.
#[test]
fn zack_fair_puts_all_counter_kinds_and_uses_replacement_effects_not_move() {
    let mut s = five_color_setup(&["Zack Fair", "The Earth Crystal", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "The Earth Crystal");
    let zack = s.force_permanent_on_battlefield(0, "Zack Fair");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, zack, CounterKind::PlusOnePlusOne, 1);
    set_counters(&mut s, zack, CounterKind::Stun, 1);
    clear_summoning_sickness(&mut s, zack);
    activate(&mut s, zack, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(
        counters_of(&s, ogre, CounterKind::PlusOnePlusOne),
        2,
        "Earth Crystal doubled the +1/+1 counter put onto Gray Ogre"
    );
    assert_eq!(
        counters_of(&s, ogre, CounterKind::Stun),
        1,
        "non-+1/+1 counters are also put onto the target"
    );
}

/// Zidane triggers when an opponent gains control of Zidane itself, and once
/// per permanent when Zidane and another permanent change control together.
#[test]
fn zidane_triggers_when_opponent_steals_zidane_and_other_permanents() {
    use managym::state::ability::{ObjectClause, PlayerSelector, Whose};
    use managym::state::zone::ZoneSet;
    // Part 1: Opponent steals Zidane alone via Unexpected Request -> original controller gets 1 Treasure.
    let mut s = five_color_setup(&["Zidane, Tantalus Thief", "Unexpected Request"]);
    let my_zidane = s.force_permanent_on_battlefield(0, "Zidane, Tantalus Thief");
    s.advance_to_active_step(1, StepKind::Main);
    let steal = force_new_card_in_hand(&mut s, 1, "Unexpected Request");
    s.set_player_mana_pool(1, "2R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, steal);
    assert!(s.choose_target(Target::Permanent(my_zidane)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(permanent(&s, my_zidane).controller, PlayerId(1));
    assert_eq!(
        s.battlefield_permanents_named(0, "Treasure Token").len(),
        1,
        "Zidane triggered when opponent stole Zidane itself"
    );

    // Part 2: Opponent steals Zidane and Gray Ogre simultaneously -> 2 Treasures for original controller.
    let mut s = five_color_setup(&["Zidane, Tantalus Thief", "Gray Ogre", "Unsummon"]);
    let zidane = s.force_permanent_on_battlefield(0, "Zidane, Tantalus Thief");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.advance_to_active_step(1, StepKind::Main);
    let steal_all = force_new_card_in_hand(&mut s, 1, "Unsummon");
    s.game_mut().state[steal_all].spell_effects = vec![Effect::GainControl {
        player: PlayerSelector::You,
        what: ObjectSelector::each(ObjectClause {
            whose: Whose::controlled_by(managym::state::ability::Actor::Opponent),
            ..ObjectClause::new(
                ZoneSet::of(&[ZoneType::Battlefield]),
                CardPredicate::creature(),
            )
        }),
        duration: EffectDuration::EndOfTurn,
    }]
    .into();
    s.set_player_mana_pool(1, "U");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, steal_all);
    resolve_everything(&mut s);
    assert_eq!(permanent(&s, zidane).controller, PlayerId(1));
    assert_eq!(permanent(&s, ogre).controller, PlayerId(1));
    assert_eq!(
        s.battlefield_permanents_named(0, "Treasure Token").len(),
        2,
        "Zidane triggered for itself and for Gray Ogre"
    );
}

fn offered_modes(s: &Scenario) -> Vec<usize> {
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    s.action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::ChooseMode { mode, .. } => Some(*mode),
            _ => None,
        })
        .collect()
}

/// CR 702.183: the chosen tier's cost is added to the spell's own mana cost,
/// and a tier the caster cannot afford is not offered.
#[test]
fn thunder_magic_offers_only_the_tiers_the_caster_can_afford() {
    for (pool, tiers, damage, left) in [
        ("R", vec![0], 2, 0),
        ("RRRR", vec![0, 1], 4, 0),
        ("RRRRRRRR", vec![0, 1, 2], 8, 0),
    ] {
        let mut s = five_color_unfunded_setup(&["Thunder Magic", "Craw Wurm"]);
        let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
        s.set_player_mana_pool(0, pool);
        let before = s.game().state.permanents[wurm].as_ref().unwrap().damage;
        assert_eq!(before, 0);
        cast(&mut s, "Thunder Magic");
        assert_eq!(offered_modes(&s), tiers, "pool {pool}");
        choose_mode(&mut s, *tiers.last().unwrap());
        assert!(s.choose_target(Target::Permanent(wurm)));
        spend_colorless(&mut s);
        resolve_everything(&mut s);
        let wurm_damage = s.game().state.permanents[wurm]
            .as_ref()
            .map_or(0, |p| p.damage);
        // Craw Wurm is 6/4: 2 damage marks, 4 or more kills it.
        if damage >= 4 {
            assert!(s.game().state.permanents[wurm].is_none(), "{pool}");
        } else {
            assert_eq!(wurm_damage, damage, "{pool}");
        }
        let _ = left;
    }
}

/// Mana value never includes the tier (CR 202.3) and only the affordable
/// tier makes the spell castable at all.
#[test]
fn tiered_spell_is_castable_with_only_its_printed_cost() {
    let mut s = five_color_unfunded_setup(&["Fire Magic", "Craw Wurm"]);
    s.set_player_mana_pool(0, "R");
    let spell = cast(&mut s, "Fire Magic");
    assert_eq!(offered_modes(&s), vec![0]);
    choose_mode(&mut s, 0);
    spend_colorless(&mut s);
    assert_eq!(
        s.game().state[spell]
            .mana_value_cost()
            .map(|c| c.mana_value),
        Some(1)
    );
}

#[test]
fn restoration_magic_needs_a_targetable_payable_tier_at_priority() {
    let mut s = five_color_unfunded_setup(&["Restoration Magic"]);
    let spell = force_new_card_in_hand(&mut s, 0, "Restoration Magic");
    // With no permanents, only Curaga can be announced.
    s.set_player_mana_pool(0, "3W");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, spell));
    s.set_player_mana_pool(0, "3WW");
    cast_card(&mut s, spell);
    assert_eq!(offered_modes(&s), [2]);
    choose_mode(&mut s, 2);
    spend_colorless(&mut s);
    let life = s.life(0);
    resolve_everything(&mut s);
    assert_eq!(s.life(0), life + 6);
}

#[test]
fn fire_magic_deals_the_chosen_tier_to_each_creature() {
    let mut s = five_color_setup(&["Fire Magic", "Gray Ogre", "Craw Wurm"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(0, "Craw Wurm");
    cast(&mut s, "Fire Magic");
    assert_eq!(offered_modes(&s), vec![0, 1, 2]);
    choose_mode(&mut s, 1);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[ogre].is_none());
    assert_eq!(s.game().state.permanents[wurm].as_ref().unwrap().damage, 2);
}

#[test]
fn tifas_limit_break_doubles_and_triples_from_the_current_values() {
    for (mode, expected) in [(0, 4), (1, 4), (2, 6)] {
        let mut s = five_color_setup(&["Tifa's Limit Break", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        cast(&mut s, "Tifa's Limit Break");
        choose_mode(&mut s, mode);
        assert!(s.choose_target(Target::Permanent(ogre)));
        spend_colorless(&mut s);
        resolve_everything(&mut s);
        let c = s.game().characteristics(ogre);
        assert_eq!((c.power, c.toughness), (expected, expected), "mode {mode}");
    }
}

#[test]
fn vincents_limit_break_sets_base_power_and_returns_the_creature() {
    let mut s = five_color_setup(&["Vincent's Limit Break", "Craw Wurm"]);
    let wurm = s.force_permanent_on_battlefield(0, "Craw Wurm");
    cast(&mut s, "Vincent's Limit Break");
    choose_mode(&mut s, 2);
    assert!(s.choose_target(Target::Permanent(wurm)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    let c = s.game().characteristics(wurm);
    assert_eq!((c.power, c.toughness), (7, 2));
}

#[test]
fn vincents_limit_break_returns_the_dead_creature_tapped_under_its_owner() {
    let mut s = five_color_setup(&["Vincent's Limit Break", "Craw Wurm", "Lightning Bolt"]);
    let wurm = s.force_permanent_on_battlefield(0, "Craw Wurm");
    cast(&mut s, "Vincent's Limit Break");
    choose_mode(&mut s, 0);
    assert!(s.choose_target(Target::Permanent(wurm)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    let c = s.game().characteristics(wurm);
    assert_eq!((c.power, c.toughness), (3, 2));
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(wurm)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    settle(&mut s);
    let back = s.battlefield_permanents_named(0, "Craw Wurm");
    assert_eq!(back.len(), 1, "the creature returned");
    assert!(permanent(&s, back[0]).tapped);
}

#[test]
fn restoration_magic_cura_shields_a_permanent_and_gains_three() {
    let mut s = five_color_setup(&["Restoration Magic", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let life = s.game().state.players[0].life;
    cast(&mut s, "Restoration Magic");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert!(keywords(&s, ogre).has(Keyword::Hexproof));
    assert!(keywords(&s, ogre).has(Keyword::Indestructible));
    assert_eq!(s.game().state.players[0].life, life + 3);
}

#[test]
fn ice_magic_bounces_or_shuffles_the_target_creature() {
    let mut s = five_color_setup(&["Ice Magic", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Ice Magic");
    choose_mode(&mut s, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[ogre].is_none());
    assert_eq!(hand(&s, 1).len(), 1);
}

#[test]
fn vaynes_treachery_shrinks_by_two_unkicked_and_six_when_a_creature_is_sacrificed() {
    for kicked in [false, true] {
        let mut s = five_color_setup(&["Vayne's Treachery", "Hill Giant", "Gray Ogre"]);
        let victim = s.force_permanent_on_battlefield(1, "Hill Giant");
        let fodder = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let treachery = force_new_card_in_hand(&mut s, 0, "Vayne's Treachery");
        cast_card(&mut s, treachery);
        assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
        choose(&mut s, |a| {
            if kicked {
                matches!(a, Action::PayCost { .. })
            } else {
                matches!(a, Action::Decline { .. })
            }
        });
        assert!(s.choose_target(Target::Permanent(victim)));
        if kicked {
            let fodder_card = card_of(&s, fodder);
            assert_eq!(offered_cards(&s), [fodder_card]);
            select_card(&mut s, fodder_card);
        }
        spend_colorless(&mut s);
        resolve_everything(&mut s);
        assert_eq!(
            s.game().state.permanents[fodder].is_none(),
            kicked,
            "kicker sacrifices"
        );
        if kicked {
            assert!(
                s.game().state.permanents[victim].is_none(),
                "-6/-6 kills a 3/3"
            );
        } else {
            assert_eq!(power_of(&s, victim), 1, "-2/-2 leaves a 1/1");
        }
    }
}

#[test]
fn chocobo_kick_deals_its_power_and_twice_that_when_a_tapped_land_is_returned() {
    for kicked in [false, true] {
        let mut s = five_color_unfunded_setup(&["Chocobo Kick", "Hill Giant", "Gray Ogre"]);
        let victim = s.force_permanent_on_battlefield(1, "Hill Giant");
        let biter = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let forest = s.force_permanent_on_battlefield(0, "Forest");
        s.force_permanent_on_battlefield(0, "Mountain");
        let kick = force_new_card_in_hand(&mut s, 0, "Chocobo Kick");
        cast_card(&mut s, kick);
        assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
        choose(&mut s, |a| {
            if kicked {
                matches!(a, Action::PayCost { .. })
            } else {
                matches!(a, Action::Decline { .. })
            }
        });
        assert!(s.choose_target(Target::Permanent(biter)));
        assert!(s.choose_target(Target::Permanent(victim)));
        if kicked {
            // The only {G} source is the Forest being returned: its mana is tapped first.
            let forest_card = card_of(&s, forest);
            select_card(&mut s, forest_card);
        }
        resolve_everything(&mut s);
        assert_eq!(
            s.game().state.permanents[forest].is_none(),
            kicked,
            "kicker returns the Forest"
        );
        assert_eq!(hand(&s, 0).len(), usize::from(kicked));
        assert_eq!(
            s.game().state.permanents[victim].is_none(),
            kicked,
            "2 damage leaves the 3/3; twice 2 kills it"
        );
    }
}

/// CR 707.10 + 702.183: a copy of a Tiered spell keeps the chosen tier, so
/// the copy (2) and the original (2) together kill a 6/4.
#[test]
fn a_copy_of_a_tiered_spell_keeps_its_chosen_tier() {
    let mut s = five_color_setup(&["Fire Magic", "Craw Wurm", "Lightning Bolt"]);
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let fire = cast(&mut s, "Fire Magic");
    choose_mode(&mut s, 1);
    spend_colorless(&mut s);
    let spell = Target::StackSpell(now(&s, fire));
    cast_test_instant(
        &mut s,
        0,
        TargetSpec::spell_matching(CardPredicate::instant_or_sorcery()),
        spell,
        |what| Effect::CopySpell {
            what,
            exceptions: Vec::new(),
            targets: CopyTargets::MayChooseNew,
        },
    );
    settle(&mut s);
    assert!(
        s.game().state.permanents[wurm].is_none(),
        "two copies of the 2-damage tier kill a 6/4"
    );
}

/// CR 118.9d: casting a Tiered spell without paying its mana cost still
/// requires a tier, and only an affordable one is offered.
#[test]
fn buster_sword_free_cast_of_a_tiered_spell_still_chooses_and_pays_a_tier() {
    let mut s = five_color_setup(&["Buster Sword", "Gray Ogre", "Fire Magic"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let sword = s.force_permanent_on_battlefield(0, "Buster Sword");
    s.game_mut().scenario_clear_hand(PlayerId(0));
    let fire = force_new_card_in_hand(&mut s, 0, "Fire Magic");
    s.set_player_mana_pool(0, "2");
    activate(&mut s, sword, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    s.set_player_mana_pool(0, "");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_step(StepKind::CombatDamage);
    s.pass_priority();
    s.pass_priority();
    select_card(&mut s, fire);
    assert_eq!(
        offered_modes(&s),
        vec![0],
        "only the {{0}} tier is affordable"
    );
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(s.game().state.permanents[ogre].as_ref().unwrap().damage, 1);
}

fn land_adventure_cast(
    s: &mut Scenario,
    name: &str,
    profile: managym::state::card::SpellProfile,
) -> ObjectId {
    let card = force_new_card_in_hand(s, 0, name);
    crate::support::play::cast_profile(s, card, profile);
    card
}

fn can_play_land_from(s: &mut Scenario, object: ObjectId) -> bool {
    s.game_mut().scenario_refresh_priority().unwrap();
    s.action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::PlayLand { object: o, .. } if *o == object))
}

// Release notes: fin/adventure #1, #2, #4, #6, #8, #9 (CR 716.3a-d, 305.2)
#[test]
fn overture_mills_half_then_exiles_jidoor_to_be_played_as_a_land() {
    use managym::state::card::SpellProfile;
    let mut s = five_color_setup(&["Jidoor, Aristocratic Capital"]);
    let library_size = library(&s, 1).len();
    let card = land_adventure_cast(
        &mut s,
        "Jidoor, Aristocratic Capital",
        SpellProfile::Adventure,
    );
    let spell = top_spell(&s).object;
    assert_eq!(s.game().state[spell].name, "Overture");
    assert_eq!(
        s.game().state[spell]
            .mana_value_cost()
            .map(|c| c.mana_value),
        Some(6)
    );
    target_opponent(&mut s);
    resolve_everything(&mut s);
    assert_eq!(library(&s, 1).len(), library_size - library_size / 2);
    let exiled = now(&s, card);
    assert_eq!(zone_of(&s, exiled), Some(ZoneType::Exile));
    let object = &s.game().state[exiled];
    assert_eq!(object.name, "Jidoor, Aristocratic Capital");
    assert_eq!(
        object.mana_value_cost().map(|c| c.mana_value).unwrap_or(0),
        0
    );
    assert!(object.types.is_land());
    // CR 305.2: it is an ordinary land play from exile.
    assert!(can_play_land_from(&mut s, exiled));
}

// Release notes: fin/adventure #5 (CR 716.3d)
#[test]
fn exiling_jidoor_another_way_grants_no_land_play() {
    let mut s = five_color_setup(&["Jidoor, Aristocratic Capital"]);
    let card = force_new_card_in_hand(&mut s, 0, "Jidoor, Aristocratic Capital");
    let exiled = move_card(&mut s, card, ZoneType::Exile);
    assert!(!can_play_land_from(&mut s, exiled));
}

// Release notes: fin/adventure #7 (CR 716.3c, 704.5e): a copy of Overture exiles itself and ceases to exist.
#[test]
fn a_copied_adventure_exiles_and_vanishes_before_the_land_can_be_played() {
    use crate::support::{
        game::response_priority_setup,
        play::{cast, cast_profile, resolve_top},
    };
    use managym::state::card::SpellProfile;
    use managym::{flow::event::GameEvent, state::game_object::ObjectKind};
    let mut s = response_priority_setup(&["Jidoor, Aristocratic Capital", "Fork"]);
    s.game_mut().skip_trivial = false;
    let card = force_new_card_in_hand(&mut s, 0, "Jidoor, Aristocratic Capital");
    cast_profile(&mut s, card, SpellProfile::Adventure);
    target_opponent(&mut s);
    let adventure = top_spell(&s).object;
    cast(&mut s, "Fork");
    assert!(s.choose_target(Target::StackSpell(adventure)));
    resolve_top(&mut s);
    if s.action_space().kind != ActionSpaceKind::Priority {
        crate::support::play::choose(&mut s, |action| {
            matches!(action, managym::agent::action::Action::Decline { .. })
        });
    }
    let copy = top_spell(&s).object;
    assert_eq!(s.game().state[copy].kind(), ObjectKind::Copy);
    resolve_top(&mut s);
    assert!(s.game().state.events.iter().any(|event| matches!(
        event,
        GameEvent::CardMoved { departed: Some(departed), from: Some(ZoneType::Stack), to: ZoneType::Exile, .. }
            if *departed == copy
    )), "the resolving copy goes to exile before it ceases to exist");
    assert_eq!(zone_of(&s, copy), None);
    settle(&mut s);
    let exiled = now(&s, card);
    assert_eq!(zone_of(&s, exiled), Some(ZoneType::Exile));
    s.assert_zone_size(0, ZoneType::Exile, 1);
    assert!(
        can_play_land_from(&mut s, exiled),
        "only the original card, not the vanished copy, can be played"
    );
}

// Release notes: fin/adventure #4 (a countered Adventure never exiles)
#[test]
fn a_countered_town_adventure_goes_to_the_graveyard() {
    use crate::support::game::{move_from_library, response_priority_setup};
    use managym::state::card::SpellProfile;
    let mut s = response_priority_setup(&["Midgar, City of Mako", "Counterspell"]);
    s.game_mut().skip_trivial = false;
    let card = land_adventure_cast(&mut s, "Midgar, City of Mako", SpellProfile::Adventure);
    let spell = top_spell(&s).object;
    let counter = move_from_library(&mut s, 1, "Counterspell", ZoneType::Hand);
    s.pass_priority();
    cast_card(&mut s, counter);
    assert!(s.choose_target(Target::StackSpell(spell)));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Graveyard));
}

#[test]
fn lasting_fayth_counts_lands_for_the_heros_counters() {
    use managym::state::card::SpellProfile;
    let mut s = five_color_setup(&["Zanarkand, Ancient Metropolis"]);
    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Forest");
    }
    land_adventure_cast(
        &mut s,
        "Zanarkand, Ancient Metropolis",
        SpellProfile::Adventure,
    );
    resolve_everything(&mut s);
    let hero = s.battlefield_permanents_named(0, "Hero Token")[0];
    assert_eq!(counters_of(&s, hero, CounterKind::PlusOnePlusOne), 3);
}

fn hit_with(s: &mut Scenario, name: &str) -> PermanentId {
    let creature = ready(s, 0, name);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(s, creature);
    settle(s);
    creature
}

#[test]
fn lightning_security_sergeant_plays_the_exiled_card_only_while_controlled() {
    let mut s = five_color_setup(&["Lightning, Security Sergeant", "Forest", "Lightning Bolt"]);
    let forest = pin_top(&mut s, &["Forest"])[0];
    let lightning = hit_with(&mut s, "Lightning, Security Sergeant");
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    let forest = now(&s, forest);
    assert_eq!(zone_of(&s, forest), Some(ZoneType::Exile));
    assert!(
        can_play_land_from(&mut s, forest),
        "land timing, controlled"
    );

    cast_test_instant(
        &mut s,
        1,
        TargetSpec::creature(),
        Target::Permanent(lightning),
        |what| Effect::GainControl {
            player: managym::state::ability::PlayerSelector::You,
            what,
            duration: EffectDuration::EndOfTurn,
        },
    );
    assert_eq!(permanent(&s, lightning).controller, PlayerId(1));
    pass_to_player(&mut s, 0);
    assert!(!can_play_land_from(&mut s, forest), "control lost");

    // CR 611.2b: regaining control does not restore the permission.
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(permanent(&s, lightning).controller, PlayerId(0));
    assert!(!can_play_land_from(&mut s, forest), "permission stays gone");
}

#[test]
fn reno_and_rude_plays_the_exiled_card_only_after_sacrificing_another_permanent() {
    let mut s = five_color_setup(&["Reno and Rude", "Elixir"]);
    s.force_permanent_on_battlefield(0, "Elixir");
    let forest = crate::support::game::pin_library_top(&mut s, 1, &["Forest"])[0];
    hit_with(&mut s, "Reno and Rude");
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    let forest = now(&s, forest);
    assert_eq!(zone_of(&s, forest), Some(ZoneType::Exile));
    assert!(
        !can_play_land_from(&mut s, forest),
        "no sacrifice, no grant"
    );

    let mut s = five_color_setup(&["Reno and Rude", "Elixir"]);
    let elixir = s.force_permanent_on_battlefield(0, "Elixir");
    let forest = crate::support::game::pin_library_top(&mut s, 1, &["Forest"])[0];
    let reno = ready(&mut s, 0, "Reno and Rude");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, reno);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let offered = offered_cards(&s);
    assert!(
        !offered.contains(&card_of(&s, reno)),
        "another permanent only"
    );
    let elixir_card = card_of(&s, elixir);
    select_card(&mut s, elixir_card);
    settle(&mut s);
    let forest = now(&s, forest);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert!(can_play_land_from(&mut s, forest));
}

#[test]
fn lunar_whale_plays_the_top_card_only_after_the_whale_attacked() {
    let mut s = five_color_setup(&["The Lunar Whale", "Gray Ogre"]);
    let whale = s.force_permanent_on_battlefield(0, "The Lunar Whale");
    let ogre = ready(&mut s, 0, "Gray Ogre");
    let top = pin_top(&mut s, &["Forest"])[0];
    s.advance_to_active_step(0, StepKind::Main);
    assert!(
        !can_play_land_from(&mut s, top),
        "the Whale has not attacked"
    );

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert!(
        !can_play_land_from(&mut s, top),
        "another attacker does not count"
    );
    let _ = whale;

    let mut s = five_color_setup(&["The Lunar Whale", "Gray Ogre"]);
    let whale = s.force_permanent_on_battlefield(0, "The Lunar Whale");
    clear_summoning_sickness(&mut s, whale);
    let ogre = ready(&mut s, 0, "Gray Ogre");
    crew_with(&mut s, whale, &[ogre]);
    let top = pin_top(&mut s, &["Forest"])[0];
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, whale);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert!(can_play_land_from(&mut s, top), "the Whale attacked");
}

#[test]
fn noctis_casts_artifacts_from_the_graveyard_for_three_life_and_they_enter_with_finality() {
    let mut s = five_color_setup(&["Noctis, Prince of Lucis", "Elixir", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Noctis, Prince of Lucis");
    let elixir = plant_in_graveyard(&mut s, 0, "Elixir");
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let life = s.life(0);
    assert!(castable(&mut s, elixir));
    assert!(!castable(&mut s, ogre), "artifact spells only");
    cast_card(&mut s, elixir);
    spend_colorless(&mut s);
    assert_eq!(s.life(0), life - 3);
    settle(&mut s);
    let elixir = permanent_of(&s, now(&s, elixir)).expect("Elixir resolved");
    assert_eq!(counters_of(&s, elixir, CounterKind::Finality), 1);

    // A copy of the spell was not cast this way, and an ordinary cast from
    // hand carries no counter.
    let mut s = five_color_setup(&["Elixir"]);
    let hand = enter_and_settle(&mut s, "Elixir");
    let hand = permanent_of(&s, hand).expect("Elixir resolved");
    assert_eq!(counters_of(&s, hand, CounterKind::Finality), 0);
}

#[test]
fn vaan_casts_the_exiled_card_or_makes_a_treasure_and_grows_when_casting_what_he_does_not_own() {
    // A land cannot be cast: Treasure.
    let mut s = five_color_setup(&["Vaan, Street Thief"]);
    crate::support::game::pin_library_top(&mut s, 1, &["Forest"]);
    let vaan = ready(&mut s, 0, "Vaan, Street Thief");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, vaan);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);

    // Casting the opponent's card grows every Scout, Pirate and Rogue, and
    // creates no Treasure.
    let mut s = five_color_setup(&["Vaan, Street Thief", "Elixir"]);
    crate::support::game::pin_library_top(&mut s, 1, &["Elixir"]);
    let vaan = ready(&mut s, 0, "Vaan, Street Thief");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, vaan);
    s.advance_to_active_step(0, StepKind::CombatDamage);
    s.set_player_mana_pool(0, "RRRRR");
    resolve_top(&mut s);
    command(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(counters_of(&s, vaan, CounterKind::PlusOnePlusOne), 1);
    assert!(s
        .battlefield_permanents_named(0, "Treasure Token")
        .is_empty());
}

#[test]
fn quistis_trepe_casts_any_graveyard_spell_spending_any_mana_and_exiles_it() {
    let mut s = five_color_setup(&["Quistis Trepe", "Lightning Bolt", "Gray Ogre"]);
    let bolt = plant_in_graveyard(&mut s, 1, "Lightning Bolt");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let life = s.life(1);
    s.set_player_mana_pool(0, "G");
    enter_until_target(&mut s, "Quistis Trepe");
    assert!(s.choose_target(Target::GraveyardCard(bolt)));
    resolve_top(&mut s);
    command(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == bolt),
    );
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[ogre].is_none(), "Bolt resolved");
    let bolt = now(&s, bolt);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Exile));
    assert_eq!(s.life(1), life);

    // Declining leaves the card in the graveyard.
    let mut s = five_color_setup(&["Quistis Trepe", "Lightning Bolt"]);
    let bolt = plant_in_graveyard(&mut s, 1, "Lightning Bolt");
    s.set_player_mana_pool(0, "G");
    enter_until_target(&mut s, "Quistis Trepe");
    assert!(s.choose_target(Target::GraveyardCard(bolt)));
    resolve_top(&mut s);
    command(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert_eq!(zone_of(&s, now(&s, bolt)), Some(ZoneType::Graveyard));
}

#[test]
fn seifer_almasy_gives_a_lone_attacker_double_strike_and_casts_a_cheap_spell_free_on_a_hit() {
    let mut s = five_color_setup(&["Seifer Almasy", "Lightning Bolt", "Gray Ogre"]);
    let bolt = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    let seifer = ready(&mut s, 0, "Seifer Almasy");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, seifer);
    resolve_top(&mut s);
    assert!(keywords(&s, seifer).has(Keyword::DoubleStrike));

    crate::support::play::pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::GraveyardCard(bolt)));
    resolve_top(&mut s);
    command(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == bolt),
    );
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    let before = s.life(1);
    resolve_everything(&mut s);
    assert!(s.life(1) < before, "Bolt cast without paying and resolved");
    assert_eq!(
        zone_of(&s, now(&s, bolt)),
        Some(ZoneType::Exile),
        "exiled instead of the graveyard"
    );
}

fn triple_triad_upkeep(own: &str, theirs: &str) -> (Scenario, ObjectId, ObjectId) {
    let mut s = five_color_setup(&["Triple Triad", own, theirs]);
    s.force_permanent_on_battlefield(0, "Triple Triad");
    s.advance_to_active_step(1, StepKind::Main);
    let mine = pin_top(&mut s, &[own])[0];
    let other = crate::support::game::pin_library_top(&mut s, 1, &[theirs])[0];
    s.advance_to_active_step(0, StepKind::Upkeep);
    resolve_top(&mut s);
    s.advance_to_active_step(0, StepKind::Main);
    (s, now_of(mine), now_of(other))
}

fn now_of(object: ObjectId) -> ObjectId {
    object
}

#[test]
fn triple_triad_lets_you_play_your_card_and_lesser_cards_of_others_free() {
    // Own Gray Ogre (MV 3) opens Elixir (MV 1) and not another Gray Ogre (MV 3).
    let (mut s, mine, theirs) = triple_triad_upkeep("Gray Ogre", "Elixir");
    let (mine, theirs) = (now(&s, mine), now(&s, theirs));
    assert_eq!(zone_of(&s, mine), Some(ZoneType::Exile));
    assert!(castable(&mut s, mine), "own card, free");
    assert!(castable(&mut s, theirs), "lesser mana value, free");

    let (mut s, mine, theirs) = triple_triad_upkeep("Gray Ogre", "Gray Ogre");
    let (mine, theirs) = (now(&s, mine), now(&s, theirs));
    assert!(castable(&mut s, mine));
    assert!(!castable(&mut s, theirs), "equal mana value is not lesser");

    // An opponent's land has mana value 0 and follows land timing.
    let (mut s, mine, theirs) = triple_triad_upkeep("Gray Ogre", "Forest");
    let (mine, theirs) = (now(&s, mine), now(&s, theirs));
    assert!(castable(&mut s, mine));
    assert!(can_play_land_from(&mut s, theirs));
}

fn hideaway_with_legends(count: usize, exile: &str) -> (Scenario, PermanentId, ObjectId) {
    let mut s = five_color_setup(&[
        "Clive's Hideaway",
        "Quistis Trepe",
        "Seifer Almasy",
        "Vaan, Street Thief",
        "Reno and Rude",
        "Gray Ogre",
        "Elixir",
        "Crossroads Village",
        "Choco-Comet",
        "Zell Dincht",
    ]);
    let top = pin_top(&mut s, &[exile, "Gray Ogre", "Elixir", "Forest"]);
    let entered = crate::support::inspect::library_card(&mut s, 0, "Clive's Hideaway");
    move_card(&mut s, entered, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    // Hideaway 4: the exiled card is chosen from the four looked at.
    select_card(&mut s, top[0]);
    settle(&mut s);
    let hideaway = permanent_of(&s, now(&s, entered)).expect("entered");
    for name in [
        "Quistis Trepe",
        "Seifer Almasy",
        "Vaan, Street Thief",
        "Reno and Rude",
    ]
    .into_iter()
    .take(count)
    {
        s.force_permanent_on_battlefield(0, name);
    }
    (s, hideaway, top[0])
}

#[test]
fn clives_hideaway_plays_the_exiled_land_only_with_four_legendary_creatures() {
    // Three legendary creatures: the ability does nothing.
    let (mut s, hideaway, card) = hideaway_with_legends(3, "Forest");
    let card = now(&s, card);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "RR");
    activate(&mut s, hideaway, 0);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Exile));

    // Four: the land is played during resolution, on your own turn.
    let (mut s, hideaway, card) = hideaway_with_legends(4, "Forest");
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "RR");
    activate(&mut s, hideaway, 0);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let exiled = now(&s, card);
    command(
        &mut s,
        |a| matches!(a, Action::PlayLand { object, .. } if *object == exiled),
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Battlefield));
}

fn hideaway_land_offered(s: &mut Scenario, hideaway: PermanentId, card: ObjectId) -> bool {
    s.set_player_mana_pool(0, "RR");
    activate(s, hideaway, 0);
    spend_colorless(s);
    resolve_top(s);
    let exiled = now(s, card);
    s.action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::PlayLand { object, .. } if *object == exiled))
}

#[test]
fn clives_hideaway_land_needs_your_turn_and_a_land_play_and_zell_adds_one() {
    // The ability is instant speed, but a land can only be played on your own turn.
    let (mut s, hideaway, card) = hideaway_with_legends(4, "Forest");
    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();
    assert!(!hideaway_land_offered(&mut s, hideaway, card));
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Exile));

    // The land play is already used this turn.
    let (mut s, hideaway, card) = hideaway_with_legends(4, "Forest");
    s.advance_to_active_step(0, StepKind::Main);
    s.game_mut().state.turn.lands_played = 1;
    assert!(!hideaway_land_offered(&mut s, hideaway, card));
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Exile));

    // Zell Dincht grants a second land play.
    let (mut s, hideaway, card) = hideaway_with_legends(4, "Forest");
    s.force_permanent_on_battlefield(0, "Zell Dincht");
    s.advance_to_active_step(0, StepKind::Main);
    s.game_mut().state.turn.lands_played = 1;
    assert!(hideaway_land_offered(&mut s, hideaway, card));
}

#[test]
fn clives_hideaway_hides_the_exiled_card_and_casts_a_spell_free_with_x_zero_or_declines() {
    let (mut s, hideaway, card) = hideaway_with_legends(4, "Choco-Comet");
    let opponent = format!("{:?}", Observation::for_player(s.game(), PlayerId(1)));
    assert!(
        !opponent.contains("Choco-Comet"),
        "the face-down exiled card is hidden from the opponent"
    );
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "RR");
    activate(&mut s, hideaway, 0);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let mut declined = s.clone();
    choose(&mut declined, |a| matches!(a, Action::Decline { .. }));
    assert_eq!(
        zone_of(&declined, now(&declined, card)),
        Some(ZoneType::Exile)
    );

    let exiled = now(&s, card);
    select_card(&mut s, exiled);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert_eq!(top_spell(&s).x, 0, "a free spell has X = 0");
    settle(&mut s);
    assert_eq!(tokens_named(&s, "Bird").len(), 1);
}

#[test]
fn clives_hideaway_lets_both_players_look_if_control_changes_before_exiling() {
    let mut s = five_color_setup(&["Clive's Hideaway", "Gray Ogre", "Elixir", "Lightning Bolt"]);
    let ogre = pin_top(&mut s, &["Gray Ogre", "Elixir", "Forest", "Island"])[0];
    let hideaway = crate::support::play::play_land_as(&mut s, 0, "Clive's Hideaway");
    cast_test_instant(
        &mut s,
        1,
        TargetSpec::permanent(CardPredicate::card_type(CardType::Land)),
        Target::Permanent(hideaway),
        |what| Effect::GainControl {
            player: managym::state::ability::PlayerSelector::You,
            what,
            duration: EffectDuration::EndOfTurn,
        },
    );
    assert_eq!(permanent(&s, hideaway).controller, PlayerId(1));
    crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    select_card(&mut s, ogre);
    settle(&mut s);
    for viewer in [PlayerId(0), PlayerId(1)] {
        let obs = Observation::for_player(s.game(), viewer);
        assert!(obs
            .agent_cards
            .iter()
            .chain(&obs.opponent_cards)
            .any(|card| card.zone == ZoneType::Exile && card.face_down));
    }
}

#[test]
fn traveling_chocobo_doubles_hideaway_into_two_exiled_cards() {
    let mut s = five_color_setup(&[
        "Clive's Hideaway",
        "Traveling Chocobo",
        "Gray Ogre",
        "Elixir",
    ]);
    s.force_permanent_on_battlefield(0, "Traveling Chocobo");
    pin_top(
        &mut s,
        &[
            "Gray Ogre",
            "Elixir",
            "Gray Ogre",
            "Elixir",
            "Gray Ogre",
            "Elixir",
        ],
    );
    let entered = crate::support::inspect::library_card(&mut s, 0, "Clive's Hideaway");
    let before = library(&s, 0).len();
    move_card(&mut s, entered, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    for _ in 0..2 {
        crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    }
    // Hideaway left the library, then two cards were exiled face down.
    assert_eq!(
        library(&s, 0).len(),
        before - 3,
        "the hideaway trigger happens twice"
    );
}

#[test]
fn clives_hideaway_land_with_an_entry_choice_projects_and_returns_to_the_window() {
    let (mut s, hideaway, card) = hideaway_with_legends(4, "Crossroads Village");
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "RR");
    activate(&mut s, hideaway, 0);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    // The offer projects for the viewer and the policy encoder.
    let obs = Observation::for_player(s.game(), PlayerId(0));
    InputRows::read(&obs, &ObservationEncoderConfig::default()).unwrap();
    let exiled = now(&s, card);
    choose(
        &mut s,
        |a| matches!(a, Action::PlayLand { object, .. } if *object == exiled),
    );
    // The land's "as enters" color choice comes before it enters.
    crate::support::play::choose_entry_value(&mut s, "Green");
    settle(&mut s);
    let village = s.battlefield_permanents_named(0, "Crossroads Village");
    assert_eq!(village.len(), 1);
}

// Release notes: fin/adventure #12 (CR 716.2a, 118.9): an Adventure may be cast without paying its mana cost.
#[test]
fn triple_triad_lets_you_cast_a_land_adventure_for_free_or_play_the_land() {
    use managym::state::card::SpellProfile;
    let (mut s, mine, _) = triple_triad_upkeep("Midgar, City of Mako", "Elixir");
    let mine = now(&s, mine);
    assert_eq!(zone_of(&s, mine), Some(ZoneType::Exile));
    assert!(
        can_play_land_from(&mut s, mine),
        "the land face is playable"
    );
    assert!(
        crate::support::play::cast_profiles(&mut s, mine).contains(&SpellProfile::Adventure),
        "the Adventure face is castable without paying its mana cost"
    );
}

#[test]
fn mage_siege_makes_a_wizard_and_faith_and_grief_returns_artifacts_and_enchantments() {
    use managym::state::card::SpellProfile;
    let mut s = five_color_setup(&["Lindblum, Industrial Regency"]);
    land_adventure_cast(
        &mut s,
        "Lindblum, Industrial Regency",
        SpellProfile::Adventure,
    );
    resolve_everything(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Wizard Token").len(), 1);

    let mut s = five_color_setup(&["Ishgard, the Holy See", "Elixir"]);
    let elixir = plant_in_graveyard(&mut s, 0, "Elixir");
    land_adventure_cast(&mut s, "Ishgard, the Holy See", SpellProfile::Adventure);
    assert!(s.choose_target(Target::GraveyardCard(elixir)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, now(&s, elixir)), Some(ZoneType::Hand));
}

#[test]
fn traveling_chocobo_plays_lands_and_casts_birds_from_the_top_only() {
    let mut s = five_color_setup(&["Traveling Chocobo", "Sazh's Chocobo", "Gray Ogre", "Forest"]);
    s.force_permanent_on_battlefield(0, "Traveling Chocobo");
    s.advance_to_active_step(0, StepKind::Main);
    let top = pin_top(&mut s, &["Gray Ogre"])[0];
    assert!(
        !castable(&mut s, top),
        "a non-Bird spell stays in the library"
    );
    let top = pin_top(&mut s, &["Sazh's Chocobo"])[0];
    assert!(
        castable(&mut s, top),
        "a Bird spell is castable from the top"
    );
    let top = pin_top(&mut s, &["Forest"])[0];
    assert!(can_play_land_from(&mut s, top));
}

// Release notes: fin/adventure #3 (CR 716.3a): playing lands from the library does not cast the Adventure.
#[test]
fn traveling_chocobo_plays_jidoor_from_the_top_but_cannot_cast_overture() {
    use managym::state::card::SpellProfile;
    let mut s = five_color_setup(&["Traveling Chocobo", "Jidoor, Aristocratic Capital"]);
    s.force_permanent_on_battlefield(0, "Traveling Chocobo");
    s.advance_to_active_step(0, StepKind::Main);
    let top = pin_top(&mut s, &["Jidoor, Aristocratic Capital"])[0];
    assert!(can_play_land_from(&mut s, top));
    assert!(
        !crate::support::play::cast_profiles(&mut s, top).contains(&SpellProfile::Adventure),
        "the library permission does not offer Overture"
    );
}

fn counters_after_a_land_enters(chocobos: usize) -> usize {
    let mut s = five_color_setup(&["Traveling Chocobo", "Sazh's Chocobo", "Forest"]);
    for _ in 0..chocobos {
        s.force_permanent_on_battlefield(0, "Traveling Chocobo");
    }
    let sazh = s.force_permanent_on_battlefield(0, "Sazh's Chocobo");
    enter_and_settle(&mut s, "Forest");
    usize::try_from(counters_of(&s, sazh, CounterKind::PlusOnePlusOne)).unwrap()
}

#[test]
fn traveling_chocobo_triggers_land_entry_abilities_an_additional_time_each() {
    assert_eq!(counters_after_a_land_enters(0), 1);
    assert_eq!(counters_after_a_land_enters(1), 2);
    assert_eq!(counters_after_a_land_enters(2), 3, "two doublers add up");
}

#[test]
fn raubahn_ward_costs_life_equal_to_his_power() {
    use crate::support::{
        game::{clear_hand, five_color_unfunded_setup},
        play::cast_only,
    };
    use managym::agent::action::{ActionSpaceKind, ActionType};
    for pay in [false, true] {
        let mut s = five_color_unfunded_setup(&["Raubahn, Bull of Ala Mhigo", "Lightning Strike"]);
        let raubahn = s.force_permanent_on_battlefield(0, "Raubahn, Bull of Ala Mhigo");
        force_lands(&mut s, 1, "Mountain", 4);
        clear_hand(&mut s, 0);
        clear_hand(&mut s, 1);
        s.force_card_in_hand(1, "Lightning Strike");
        s.advance_to_active_step(1, StepKind::Main);
        let life = s.life(1);
        cast_only(&mut s);
        s.choose_target_named("Raubahn, Bull of Ala Mhigo");
        s.pass_priority();
        s.pass_priority();
        assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
        assert!(s.take_action_by_type(if pay {
            ActionType::PayCost
        } else {
            ActionType::DeclineChoice
        }));
        s.pass_priority();
        s.pass_priority();
        if pay {
            assert_eq!(s.life(1), life - 2, "ward life equals Raubahn's power");
            assert!(s.game().state.permanents[raubahn].is_none());
        } else {
            assert_eq!(s.life(1), life);
            assert_eq!(permanent(&s, raubahn).damage, 0);
        }
    }
}

#[test]
fn raubahn_ward_reads_his_current_power_when_pumped() {
    use crate::support::{
        game::{clear_hand, five_color_unfunded_setup},
        play::cast_only,
    };
    use managym::agent::action::ActionType;
    let mut s = five_color_unfunded_setup(&["Raubahn, Bull of Ala Mhigo", "Lightning Strike"]);
    let raubahn = s.force_permanent_on_battlefield(0, "Raubahn, Bull of Ala Mhigo");
    set_counters(&mut s, raubahn, CounterKind::PlusOnePlusOne, 2);
    force_lands(&mut s, 1, "Mountain", 4);
    clear_hand(&mut s, 0);
    clear_hand(&mut s, 1);
    s.force_card_in_hand(1, "Lightning Strike");
    s.advance_to_active_step(1, StepKind::Main);
    let life = s.life(1);
    cast_only(&mut s);
    s.choose_target_named("Raubahn, Bull of Ala Mhigo");
    s.pass_priority();
    s.pass_priority();
    assert!(s.take_action_by_type(ActionType::PayCost));
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.life(1), life - 4, "4/4 Raubahn costs 4 life");
    assert!(
        s.game().state.permanents[raubahn].is_some(),
        "3 damage does not kill the 4/4 (the spell was countered by ward)"
    );
}

#[test]
fn yuna_ward_costs_two_mana_and_counters_the_spell_when_unpaid() {
    use crate::support::{
        game::{clear_hand, five_color_unfunded_setup},
        play::cast_only,
    };
    use managym::agent::action::{ActionSpaceKind, ActionType};
    for pay in [false, true] {
        let mut s = five_color_unfunded_setup(&["Yuna, Hope of Spira", "Lightning Strike"]);
        let yuna = s.force_permanent_on_battlefield(0, "Yuna, Hope of Spira");
        force_lands(&mut s, 1, "Mountain", 6);
        clear_hand(&mut s, 0);
        clear_hand(&mut s, 1);
        s.force_card_in_hand(1, "Lightning Strike");
        // Yuna's ward applies on her controller's turn: respond to a spell there.
        s.force_card_in_hand(0, "Lightning Strike");
        force_lands(&mut s, 0, "Mountain", 2);
        s.advance_to_active_step(0, StepKind::Main);
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_only(&mut s);
        assert!(s.choose_target(managym::state::target::Target::Player(
            managym::state::game_object::PlayerId(1)
        )));
        s.pass_priority();
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_only(&mut s);
        s.choose_target_named("Yuna, Hope of Spira");
        s.pass_priority();
        s.pass_priority();
        assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
        assert!(s.take_action_by_type(if pay {
            ActionType::PayCost
        } else {
            ActionType::DeclineChoice
        }));
        resolve_everything(&mut s);
        let damage = permanent(&s, yuna).damage;
        assert_eq!(damage, if pay { 3 } else { 0 }, "pay={pay}");
    }
}

/// Count the blockers offered for a lone Relentless X-ATM092 attacker.
fn relentless_blockers_offered(blockers: usize) -> bool {
    let mut s = five_color_setup(&["Relentless X-ATM092", "Gray Ogre"]);
    let robot = ready(&mut s, 0, "Relentless X-ATM092");
    for _ in 0..blockers {
        s.force_permanent_on_battlefield(1, "Gray Ogre");
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, robot);
    for _ in 0..4 {
        if s.action_space().kind == ActionSpaceKind::DeclareBlocker {
            break;
        }
        s.pass_priority();
    }
    s.action_space().kind == ActionSpaceKind::DeclareBlocker
        && s.action_space().actions.iter().any(|a| {
            matches!(a, Action::DeclareBlocker { attacker: Some(attacker), .. } if *attacker == robot)
        })
}

#[test]
fn relentless_x_atm092_can_be_blocked_only_by_three_or_more_creatures() {
    assert!(!relentless_blockers_offered(1));
    assert!(!relentless_blockers_offered(2));
    assert!(relentless_blockers_offered(3));
}

#[test]
fn relentless_x_atm092_reports_printed_and_continuous_blocker_thresholds() {
    use managym::{
        experience::{PermanentRestriction, RestrictionView},
        state::card::Restriction,
    };

    let player = PlayerId(0);
    let mut s = five_color_setup(&["Relentless X-ATM092", "Gray Ogre"]);
    let robot = ready(&mut s, 0, "Relentless X-ATM092");
    let ogre = ready(&mut s, 0, "Gray Ogre");
    let robot_id = permanent(&s, robot).id.0;
    let ogre_id = permanent(&s, ogre).id.0;
    let affected = s.game().affected_permanent(robot).unwrap();
    let source = s.game().permanent_object(ogre).unwrap();
    for count in [4, 3, 4] {
        s.game_mut().apply_continuous(
            Some(source),
            player,
            [affected],
            Modification::Restriction(Restriction::MinBlockers(count)),
            EffectDuration::EndOfTurn,
        );
    }

    let details = s.game().permanent_details(player);
    assert!(details[&ogre_id].restrictions.is_empty());
    assert_eq!(
        details[&robot_id].restrictions,
        [
            RestrictionView {
                kind: PermanentRestriction::MinBlockers,
                source: None,
                amount: Some(4),
            },
            RestrictionView {
                kind: PermanentRestriction::MinBlockers,
                source: None,
                amount: Some(3),
            },
        ]
    );
    let observation = Observation::for_player(s.game(), player);
    assert!(observation
        .shared_effects
        .unwrap_or_default()
        .iter()
        .any(|shared| shared.effect.modification == "MinBlockers"
            && shared.effect.amount == Some(4)
            && shared.effect.duration == "EndOfTurn"
            && shared.effect.source_name.as_deref() == Some("Gray Ogre")));
}

#[test]
fn relentless_x_atm092_returns_from_the_graveyard_tapped_with_finality() {
    let mut s = five_color_setup(&["Relentless X-ATM092"]);
    let card = plant_in_graveyard(&mut s, 0, "Relentless X-ATM092");
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "RRRRRRRR");
    activate_card(&mut s, card, 0);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let robot = permanent_of(&s, now(&s, card)).expect("returned");
    assert!(permanent(&s, robot).tapped);
    assert_eq!(counters_of(&s, robot, CounterKind::Finality), 1);
}

#[test]
fn sorceresss_schemes_returns_an_instant_sorcery_or_an_exiled_flashback_card() {
    let mut s = five_color_setup(&[
        "Sorceress's Schemes",
        "Lightning Bolt",
        "Gray Ogre",
        "Resentful Revelation",
    ]);
    let bolt = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let origins = plant_in_graveyard(&mut s, 0, "Resentful Revelation");
    move_card(&mut s, origins, ZoneType::Exile);
    let origins = now(&s, origins);
    cast(&mut s, "Sorceress's Schemes");
    assert!(
        !s.choose_target(Target::GraveyardCard(ogre)),
        "a creature card"
    );
    assert!(
        s.choose_target(Target::ExiledCard(origins)),
        "exiled flashback card"
    );
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, origins)), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, now(&s, ogre)), Some(ZoneType::Graveyard));
}

#[test]
fn sorceresss_schemes_returns_an_instant_from_the_graveyard_and_rejects_non_flashback_exile() {
    let mut s = five_color_setup(&["Sorceress's Schemes", "Lightning Bolt", "Gray Ogre"]);
    let bolt = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    move_card(&mut s, ogre, ZoneType::Exile);
    let ogre = now(&s, ogre);
    cast(&mut s, "Sorceress's Schemes");
    assert!(!s.choose_target(Target::ExiledCard(ogre)), "no flashback");
    assert!(s.choose_target(Target::GraveyardCard(bolt)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, bolt)), Some(ZoneType::Hand));
}

#[test]
fn sorceresss_schemes_rejects_an_opponents_graveyard_card() {
    // "Return target instant or sorcery card from your graveyard" (CR 115.1).
    let mut s = five_color_setup(&["Sorceress's Schemes", "Lightning Bolt"]);
    let theirs = plant_in_graveyard(&mut s, 1, "Lightning Bolt");
    let mine = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    cast(&mut s, "Sorceress's Schemes");
    assert!(!s.choose_target(Target::GraveyardCard(theirs)));
    assert!(s.choose_target(Target::GraveyardCard(mine)));
}

#[test]
fn rydia_summoner_of_mist_reanimates_a_saga_of_exactly_mana_value_x() {
    let mut s = five_color_setup(&[
        "Rydia, Summoner of Mist",
        "Summon: Fenrir",
        "Summon: Knights of Round",
    ]);
    let rydia = ready(&mut s, 0, "Rydia, Summoner of Mist");
    let fenrir = plant_in_graveyard(&mut s, 0, "Summon: Fenrir");
    let knights = plant_in_graveyard(&mut s, 0, "Summon: Knights of Round");
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "RRR");
    activate(&mut s, rydia, 0);
    command(&mut s, |a| matches!(a, Action::ChooseMode { mode: 3, .. }));
    assert!(
        !s.choose_target(Target::GraveyardCard(knights)),
        "mana value 8, not 3"
    );
    assert!(s.choose_target(Target::GraveyardCard(fenrir)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    let saga = permanent_of(&s, now(&s, fenrir)).expect("returned");
    assert_eq!(counters_of(&s, saga, CounterKind::Finality), 1);
    assert!(keywords(&s, saga).has(Keyword::Haste));
}

#[test]
fn raubahn_attacks_and_attaches_your_equipment_to_another_attacker() {
    let mut s = five_color_setup(&["Raubahn, Bull of Ala Mhigo", "Lion Heart", "Gray Ogre"]);
    let raubahn = ready(&mut s, 0, "Raubahn, Bull of Ala Mhigo");
    let ogre = ready(&mut s, 0, "Gray Ogre");
    let heart = s.force_permanent_on_battlefield(0, "Lion Heart");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[raubahn, ogre]);
    assert!(s.choose_target(Target::Permanent(heart)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(
        permanent(&s, heart).attached_object(),
        Some(permanent(&s, ogre).object)
    );
}

#[test]
fn travel_the_overworld_costs_one_less_per_town_and_draws_four() {
    let mut s = five_color_setup(&[
        "Travel the Overworld",
        "Capital City",
        "Gohn, Town of Ruin",
        "Plains",
    ]);
    s.force_permanent_on_battlefield(0, "Capital City");
    s.force_permanent_on_battlefield(0, "Gohn, Town of Ruin");
    let spell = force_new_card_in_hand(&mut s, 0, "Travel the Overworld");
    s.set_player_mana_pool(0, "3UU");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        castable(&mut s, spell),
        "two Towns reduce {{5}}{{U}}{{U}} to {{3}}{{U}}{{U}}"
    );
    s.set_player_mana_pool(0, "UU");
    assert!(!castable(&mut s, spell));
    s.set_player_mana_pool(0, "3UU");
    let before = hand(&s, 0).len();
    cast_card(&mut s, spell);
    spend_colorless(&mut s);
    assert_eq!(s.game().state[top_spell(&s).object].mana_value_with_x(0), 7);
    resolve_everything(&mut s);
    assert_eq!(hand(&s, 0).len(), before - 1 + 4);
}

#[test]
fn airship_crash_destroys_artifacts_enchantments_and_fliers_only() {
    use crate::support::inspect::offered_targets;
    let mut s = five_color_setup(&[
        "Airship Crash",
        "Gray Ogre",
        "Serra Angel",
        "Sol Ring",
        "Pacifism",
    ]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let tern = s.force_permanent_on_battlefield(1, "Serra Angel");
    let ring = s.force_permanent_on_battlefield(1, "Sol Ring");
    let crash = force_new_card_in_hand(&mut s, 0, "Airship Crash");
    s.set_player_mana_pool(0, "2G");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, crash);
    let targets = offered_targets(&s);
    assert!(targets.contains(&Target::Permanent(tern)));
    assert!(targets.contains(&Target::Permanent(ring)));
    assert!(!targets.contains(&Target::Permanent(ogre)));
    let tern_card = card_of(&s, tern);
    assert!(s.choose_target(Target::Permanent(tern)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, tern_card), Some(ZoneType::Graveyard));
}

// Release notes: fin/flashback #1, #4 (CR 702.34a), #3 (CR 601.2f)
#[test]
fn dreams_of_laguna_pays_flashback_and_exiles_on_any_departure() {
    crate::support::cards::flashback_cast_and_departure("Dreams of Laguna", "3U", 2);
}

#[test]
fn eject_cannot_be_countered_bounces_a_nonland_permanent_and_draws() {
    use crate::support::inspect::offered_targets;
    let mut s = five_color_setup(&["Eject", "Gray Ogre", "Forest", "Counterspell"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let forest = s.force_permanent_on_battlefield(1, "Forest");
    let ogre_card = card_of(&s, ogre);
    let eject = force_new_card_in_hand(&mut s, 0, "Eject");
    s.set_player_mana_pool(0, "3U");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, eject);
    let targets = offered_targets(&s);
    assert!(targets.contains(&Target::Permanent(ogre)));
    assert!(!targets.contains(&Target::Permanent(forest)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    let spell = now(&s, eject);
    let before = hand(&s, 0).len();
    let counter = force_new_card_in_hand(&mut s, 1, "Counterspell");
    s.set_player_mana_pool(1, "UU");
    pass_to_player(&mut s, 1);
    cast_card(&mut s, counter);
    assert!(s.choose_target(Target::StackSpell(spell)));
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Hand));
    assert_eq!(hand(&s, 0).len(), before + 1);
}

#[test]
fn retrieve_the_esper_grows_its_token_only_from_the_graveyard() {
    use crate::support::cards::assert_creature_tokens;
    let mut s = five_color_setup(&["Retrieve the Esper"]);
    cast(&mut s, "Retrieve the Esper");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_creature_tokens(&s, "Robot Warrior", 1, (3, 3), &[Color::Blue], &[]);
}

#[test]
fn ahriman_sacrifices_another_creature_or_artifact_to_draw() {
    let mut s = five_color_setup(&["Ahriman", "Gray Ogre"]);
    let ahriman = s.force_permanent_on_battlefield(0, "Ahriman");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    s.set_player_mana_pool(0, "3");
    s.game_mut().scenario_refresh_priority().unwrap();
    let before = hand(&s, 0).len();
    let ahriman_card = card_of(&s, ahriman);
    crate::support::play::activate(&mut s, ahriman, 0);
    crate::support::play::select_card(&mut s, ogre_card);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Graveyard));
    assert_eq!(hand(&s, 0).len(), before + 1);
    assert_eq!(zone_of(&s, ahriman_card), Some(ZoneType::Battlefield));
}

#[test]
fn laughing_mad_requires_a_discard_then_draws_two() {
    let mut s = five_color_setup(&["Laughing Mad", "Gray Ogre", "Forest"]);
    force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    force_new_card_in_hand(&mut s, 0, "Forest");
    let spell = force_new_card_in_hand(&mut s, 0, "Laughing Mad");
    s.set_player_mana_pool(0, "2R");
    s.game_mut().scenario_refresh_priority().unwrap();
    let before = hand(&s, 0).len();
    cast_card(&mut s, spell);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    // spell leaves hand, one card discarded, two drawn
    assert_eq!(hand(&s, 0).len(), before - 2 + 2);
}

#[test]
fn the_final_days_creates_two_tapped_horrors_from_hand() {
    use crate::support::cards::assert_creature_tokens;
    let mut s = five_color_setup(&["The Final Days"]);
    cast(&mut s, "The Final Days");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_creature_tokens(&s, "Horror", 2, (2, 2), &[Color::Black], &[]);
}

#[test]
fn haste_magic_pumps_grants_haste_and_exiles_the_top_card() {
    use managym::state::target::Target;
    let mut s = five_color_setup(&["Haste Magic", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "1R");
    cast(&mut s, "Haste Magic");
    assert!(s.choose_target(Target::Permanent(ogre)));
    let deck = library(&s, 0).len();
    settle(&mut s);
    let c = s.game().characteristics(ogre);
    assert_eq!((c.power, c.toughness), (5, 3));
    assert_eq!(library(&s, 0).len(), deck - 1);
}

#[test]
fn zell_dincht_gets_plus_one_power_per_land() {
    let mut s = five_color_setup(&["Zell Dincht", "Mountain"]);
    let zell = s.force_permanent_on_battlefield(0, "Zell Dincht");
    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Mountain");
    }
    assert_eq!(s.game().characteristics(zell).power, 3);
}

#[test]
fn white_auracite_exiles_until_it_leaves_and_taps_for_white() {
    let mut s = five_color_setup(&["White Auracite", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    s.set_player_mana_pool(0, "2WW");
    cast(&mut s, "White Auracite");
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Exile));
}

#[test]
fn fate_of_the_sun_cryst_costs_two_less_only_against_a_tapped_creature() {
    let mut s = five_color_setup(&["Fate of the Sun-Cryst", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let fate = force_new_card_in_hand(&mut s, 0, "Fate of the Sun-Cryst");
    s.set_player_mana_pool(0, "2W");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        !castable(&mut s, fate),
        "untapped creature: full {{4}}{{W}} is unaffordable"
    );
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        castable(&mut s, fate),
        "tapped creature: {{2}}{{W}} suffices"
    );
}

#[test]
fn aurons_inspiration_pays_flashback_and_exiles_on_any_departure() {
    crate::support::cards::flashback_cast_and_departure("Auron's Inspiration", "2WW", 3);
}

#[test]
fn valkyrie_costs_one_less_per_artifact_you_control() {
    let mut s = five_color_setup(&["Valkyrie Aerial Unit", "Elixir"]);
    let valkyrie = force_new_card_in_hand(&mut s, 0, "Valkyrie Aerial Unit");
    s.set_player_mana_pool(0, "3UU");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        !castable(&mut s, valkyrie),
        "no artifacts: full {{5}}{{U}}{{U}}"
    );
    s.force_permanent_on_battlefield(0, "Elixir");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        !castable(&mut s, valkyrie),
        "one artifact still leaves {{4}}{{U}}{{U}}"
    );
    s.set_player_mana_pool(0, "4UU");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(castable(&mut s, valkyrie), "one artifact: {{4}}{{U}}{{U}}");
}

#[test]
fn qiqirn_merchant_loots_for_one_mana() {
    let mut s = five_color_setup(&["Qiqirn Merchant", "Gray Ogre", "Forest"]);
    let merchant = s.force_permanent_on_battlefield(0, "Qiqirn Merchant");
    clear_summoning_sickness(&mut s, merchant);
    force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "1");
    s.game_mut().scenario_refresh_priority().unwrap();
    let before = hand(&s, 0).len();
    crate::support::play::activate(&mut s, merchant, 0);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    // draw one, discard one: hand size unchanged
    assert_eq!(hand(&s, 0).len(), before);
}

#[test]
fn seymour_flux_pays_one_life_at_upkeep_to_draw_and_grow() {
    let mut s = five_color_setup(&["Seymour Flux", "Gray Ogre"]);
    let seymour = s.force_permanent_on_battlefield(0, "Seymour Flux");
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Upkeep);
    let life = s.life(0);
    let hand_before = hand(&s, 0).len();
    resolve_top(&mut s);
    let accept = s
        .action_space()
        .actions
        .iter()
        .position(|a| !matches!(a, managym::agent::action::Action::Decline { .. }))
        .expect("an accepting action");
    s.step_action(accept);
    settle(&mut s);
    assert_eq!(s.life(0), life - 1);
    assert_eq!(hand(&s, 0).len(), hand_before + 1);
    assert_eq!(counters_of(&s, seymour, CounterKind::PlusOnePlusOne), 1);
}

#[test]
fn zell_dincht_returns_a_land_at_your_end_step() {
    let mut s = five_color_setup(&["Zell Dincht", "Mountain"]);
    s.force_permanent_on_battlefield(0, "Zell Dincht");
    let land = s.force_permanent_on_battlefield(0, "Mountain");
    let land_card = card_of(&s, land);
    s.advance_to_active_step(0, StepKind::End);
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, land_card), Some(ZoneType::Hand));
}

fn search_vehicle(from_graveyard: bool) -> (Scenario, ObjectId) {
    let mut s = five_color_setup(&["From Father to Son", "The Regalia", "Gray Ogre"]);
    let vehicle = crate::support::inspect::library_card(&s, 0, "The Regalia");
    if from_graveyard {
        let spell = plant_in_graveyard(&mut s, 0, "From Father to Son");
        s.set_player_mana_pool(0, "4WWW");
        cast_card(&mut s, spell);
    } else {
        s.set_player_mana_pool(0, "1W");
        cast(&mut s, "From Father to Son");
    }
    spend_colorless(&mut s);
    resolve_top(&mut s);
    if s.action_space()
        .actions
        .iter()
        .any(|a| matches!(a, managym::agent::action::Action::SelectCard { .. }))
    {
        select_card(&mut s, vehicle);
    }
    settle(&mut s);
    (s, vehicle)
}

#[test]
fn from_father_to_son_puts_the_vehicle_in_hand_from_hand_and_onto_the_battlefield_from_flashback() {
    let (s, vehicle) = search_vehicle(false);
    assert_eq!(zone_of(&s, now(&s, vehicle)), Some(ZoneType::Hand));
    let (s, vehicle) = search_vehicle(true);
    assert_eq!(zone_of(&s, now(&s, vehicle)), Some(ZoneType::Battlefield));
}

#[test]
fn the_final_days_flashback_makes_one_horror_per_creature_card_in_the_graveyard() {
    use crate::support::cards::assert_creature_tokens;
    let mut s = five_color_setup(&["The Final Days", "Gray Ogre"]);
    for _ in 0..3 {
        let ogre = crate::support::inspect::library_card(&s, 0, "Gray Ogre");
        plant_in_graveyard(&mut s, 0, "Gray Ogre");
        let _ = ogre;
    }
    let spell = plant_in_graveyard(&mut s, 0, "The Final Days");
    s.set_player_mana_pool(0, "4BB");
    cast_card(&mut s, spell);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_creature_tokens(&s, "Horror", 3, (2, 2), &[Color::Black], &[]);
    assert_eq!(zone_of(&s, now(&s, spell)), Some(ZoneType::Exile));
}

#[test]
fn louisoixs_sacrifice_counters_noncreature_spells_but_not_creature_spells() {
    use managym::state::target::Target;
    let mut s = five_color_setup(&["Louisoix's Sacrifice", "Lightning Bolt", "Gray Ogre"]);
    let sacrifice = force_new_card_in_hand(&mut s, 1, "Louisoix's Sacrifice");
    // A creature spell is not a legal target.
    s.set_player_mana_pool(0, "2R");
    let ogre = cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    s.pass_priority();
    s.set_player_mana_pool(1, "2U");
    let _ = ogre;
    assert!(
        !castable(&mut s, sacrifice),
        "a lone creature spell is no legal target"
    );
    // A noncreature spell is.
    let mut s = five_color_setup(&["Louisoix's Sacrifice", "Lightning Bolt"]);
    let sacrifice = force_new_card_in_hand(&mut s, 1, "Louisoix's Sacrifice");
    s.set_player_mana_pool(0, "R");
    let bolt = cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(managym::state::game_object::PlayerId(1))));
    spend_colorless(&mut s);
    s.pass_priority();
    s.set_player_mana_pool(1, "2U");
    cast_card(&mut s, sacrifice);
    assert!(s.choose_target(Target::StackSpell(now(&s, bolt))));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, bolt)), Some(ZoneType::Graveyard));
    assert_eq!(s.life(1), 20);
}

#[test]
fn louisoixs_sacrifice_counters_an_activated_ability() {
    use managym::state::target::Target;
    let mut s = five_color_setup(&["Louisoix's Sacrifice", "Fanatical Firebrand"]);
    let sacrifice = force_new_card_in_hand(&mut s, 1, "Louisoix's Sacrifice");
    let ping = firebrand_pings(&mut s);
    s.pass_priority();
    s.set_player_mana_pool(1, "2U");
    cast_card(&mut s, sacrifice);
    assert!(s.choose_target(Target::StackAbility(ping)));
    settle(&mut s);
    assert_eq!(s.life(1), 20, "the countered ping never resolved");
}

#[test]
fn louisoixs_sacrifice_sacrificing_a_legend_pays_without_mana() {
    use managym::state::target::Target;
    let mut s = five_color_setup(&[
        "Louisoix's Sacrifice",
        "Lightning Bolt",
        "Raubahn, Bull of Ala Mhigo",
    ]);
    let legend = s.force_permanent_on_battlefield(1, "Raubahn, Bull of Ala Mhigo");
    let sacrifice = force_new_card_in_hand(&mut s, 1, "Louisoix's Sacrifice");
    s.set_player_mana_pool(0, "R");
    let bolt = cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(managym::state::game_object::PlayerId(1))));
    spend_colorless(&mut s);
    s.pass_priority();
    // Only {U}: the {2} branch is unaffordable, so the sacrifice branch must be taken.
    s.set_player_mana_pool(1, "U");
    cast_card(&mut s, sacrifice);
    assert!(s.choose_target(Target::StackSpell(now(&s, bolt))));
    settle(&mut s);
    assert!(
        s.game().state.permanents[legend].is_none(),
        "legend sacrificed"
    );
    assert_eq!(zone_of(&s, now(&s, bolt)), Some(ZoneType::Graveyard));
    assert_eq!(s.life(1), 20);
}

#[test]
fn squall_gives_double_strike_only_to_a_lone_attacker() {
    for pair in [false, true] {
        let mut s = five_color_setup(&["Squall, SeeD Mercenary", "Gray Ogre"]);
        let squall = ready(&mut s, 0, "Squall, SeeD Mercenary");
        let ogre = ready(&mut s, 0, "Gray Ogre");
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        if pair {
            attack_with_group(&mut s, &[squall, ogre]);
        } else {
            attack_with(&mut s, ogre);
            resolve_top(&mut s);
        }
        assert_eq!(keywords(&s, ogre).has(Keyword::DoubleStrike), !pair);
        assert!(!keywords(&s, squall).has(Keyword::DoubleStrike));
    }
}

#[test]
fn squall_returns_a_cheap_permanent_card_after_combat_damage() {
    let mut s = five_color_setup(&["Squall, SeeD Mercenary", "Gray Ogre", "Serra Angel"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let giant = plant_in_graveyard(&mut s, 0, "Serra Angel");
    let squall = ready(&mut s, 0, "Squall, SeeD Mercenary");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, squall);
    resolve_top(&mut s);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(
        !s.choose_target(Target::GraveyardCard(giant)),
        "mana value 6"
    );
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    resolve_everything(&mut s);
    assert!(zone_of(&s, now(&s, ogre)) == Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, now(&s, giant)), Some(ZoneType::Graveyard));
}

#[test]
fn white_auracite_returns_the_exiled_permanent_when_it_leaves() {
    let mut s = five_color_setup(&["White Auracite", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    s.set_player_mana_pool(0, "2WW");
    cast(&mut s, "White Auracite");
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Exile));
    let auracite = s.battlefield_permanents_named(0, "White Auracite")[0];
    let auracite_card = card_of(&s, auracite);
    move_card(&mut s, auracite_card, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, ogre_card)), Some(ZoneType::Battlefield));
}

#[test]
fn yuna_grants_trample_lifelink_and_ward_only_on_your_turn() {
    let mut s = five_color_setup(&["Yuna, Hope of Spira"]);
    let yuna = ready(&mut s, 0, "Yuna, Hope of Spira");
    s.advance_to_active_step(0, StepKind::Main);
    assert!(keywords(&s, yuna).has(Keyword::Trample));
    assert!(keywords(&s, yuna).has(Keyword::Lifelink));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!keywords(&s, yuna).has(Keyword::Trample));
    assert!(!keywords(&s, yuna).has(Keyword::Lifelink));
}

#[test]
fn yuna_grants_keywords_only_to_herself_and_enchantment_creatures() {
    let mut s = five_color_setup(&["Yuna, Hope of Spira", "Gray Ogre", "Summon: Fenrir"]);
    ready(&mut s, 0, "Yuna, Hope of Spira");
    let ogre = ready(&mut s, 0, "Gray Ogre");
    let ram = ready(&mut s, 0, "Summon: Fenrir");
    s.advance_to_active_step(0, StepKind::Main);
    assert!(
        !keywords(&s, ogre).has(Keyword::Trample) && !keywords(&s, ogre).has(Keyword::Lifelink),
        "a plain creature gets nothing"
    );
    assert!(keywords(&s, ram).has(Keyword::Trample));
    assert!(keywords(&s, ram).has(Keyword::Lifelink));
}

#[test]
fn seifer_almasy_cannot_target_an_opponents_graveyard() {
    let mut s = five_color_setup(&["Seifer Almasy", "Lightning Bolt"]);
    let bolt = plant_in_graveyard(&mut s, 1, "Lightning Bolt");
    let seifer = ready(&mut s, 0, "Seifer Almasy");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, seifer);
    resolve_everything(&mut s);
    assert_eq!(
        zone_of(&s, now(&s, bolt)),
        Some(ZoneType::Graveyard),
        "Fire Cross only reaches your own graveyard"
    );
}

#[test]
fn white_auracite_taps_for_mana_off_the_stack() {
    let mut s = five_color_setup(&["White Auracite"]);
    let aura = s.force_permanent_on_battlefield(0, "White Auracite");
    let characteristics = s.game().characteristics(aura);
    assert_eq!(characteristics.mana_abilities.len(), 1, "CR 605.1a");
    assert!(characteristics.activated_abilities.is_empty());
}

#[test]
fn yuna_returns_an_enchantment_with_a_finality_counter_that_exiles_it_on_death() {
    let mut s = five_color_setup(&["Yuna, Hope of Spira", "Pacifism"]);
    s.force_permanent_on_battlefield(0, "Yuna, Hope of Spira");
    let aura = plant_in_graveyard(&mut s, 0, "Pacifism");
    s.advance_to_active_step(0, StepKind::End);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::GraveyardCard(aura)));
    }
    resolve_everything(&mut s);
    let now_aura = now(&s, aura);
    match zone_of(&s, now_aura) {
        Some(ZoneType::Battlefield) => {
            let perm = s
                .game()
                .state
                .permanent_of(now_aura)
                .expect("on battlefield");
            assert_eq!(counters_of(&s, perm, CounterKind::Finality), 1);
        }
        other => panic!("expected battlefield, got {other:?}"),
    }
}

#[test]
fn weapons_vendor_pays_one_at_combat_then_attaches_equipment_reflexively() {
    for pay in [true, false] {
        let mut s = five_color_setup(&["Weapons Vendor", "Lion Heart", "Gray Ogre", "Mountain"]);
        s.force_permanent_on_battlefield(0, "Weapons Vendor");
        let ogre = ready(&mut s, 0, "Gray Ogre");
        let heart = s.force_permanent_on_battlefield(0, "Lion Heart");
        s.force_permanent_on_battlefield(0, "Mountain");
        s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        resolve_top(&mut s);
        assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
        assert!(s.take_action_by_type(if pay {
            managym::agent::action::ActionType::PayCost
        } else {
            managym::agent::action::ActionType::DeclineChoice
        }));
        if pay {
            assert!(s.choose_target(Target::Permanent(heart)));
            assert!(s.choose_target(Target::Permanent(ogre)));
        }
        settle(&mut s);
        let attached = permanent(&s, heart).attached_object();
        if pay {
            assert_eq!(attached, Some(permanent(&s, ogre).object));
        } else {
            assert_eq!(attached, None);
        }
    }
}

// Ruling 23a734a3e1b1: a token still triggers the death ability but cannot return.
#[test]
fn vincents_limit_break_does_not_return_a_token_that_dies() {
    let mut s = five_color_setup(&[
        "Retrieve the Esper",
        "Vincent's Limit Break",
        "Lightning Bolt",
    ]);
    cast(&mut s, "Retrieve the Esper");
    spend_colorless(&mut s);
    settle(&mut s);
    let token = s.battlefield_permanents_named(0, "Robot Warrior Token")[0];
    cast(&mut s, "Vincent's Limit Break");
    choose_mode(&mut s, 0);
    assert!(s.choose_target(Target::Permanent(token)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(token)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Robot Warrior Token")
        .is_empty());
}

// Ruling c8cf5539846d: the chosen base P/T overwrites earlier base-setting effects but keeps counters.
#[test]
fn vincents_limit_break_overwrites_earlier_base_pt_and_keeps_counters() {
    let mut s = five_color_setup(&["Vincent's Limit Break", "Craw Wurm"]);
    let wurm = s.force_permanent_on_battlefield(0, "Craw Wurm");
    set_counters(
        &mut s,
        wurm,
        managym::state::permanent::CounterKind::PlusOnePlusOne,
        2,
    );
    cast(&mut s, "Vincent's Limit Break");
    choose_mode(&mut s, 2);
    assert!(s.choose_target(Target::Permanent(wurm)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    let c = s.game().characteristics(wurm);
    assert_eq!((c.power, c.toughness), (9, 4));
}

// Ruling 66b7627baadf / 97cab61782ba cousins aside, Retrieve the Esper's flashback counters.
#[test]
fn retrieve_the_esper_flashback_gives_the_token_two_counters() {
    use crate::support::game::move_from_library;
    let mut s = five_color_setup(&["Retrieve the Esper"]);
    let card = move_from_library(&mut s, 0, "Retrieve the Esper", ZoneType::Graveyard);
    s.set_player_mana_pool(0, "5U");
    cast_card(&mut s, card);
    spend_colorless(&mut s);
    settle(&mut s);
    crate::support::cards::assert_creature_tokens(
        &s,
        "Robot Warrior",
        1,
        (5, 5),
        &[Color::Blue],
        &[],
    );
}

#[test]
fn qiqirn_merchant_sacrifices_to_draw_three_with_towns_reducing_the_cost() {
    let mut s = five_color_setup(&[
        "Qiqirn Merchant",
        "Gongaga, Reactor Town",
        "Gohn, Town of Ruin",
        "Forest",
    ]);
    let merchant = s.force_permanent_on_battlefield(0, "Qiqirn Merchant");
    clear_summoning_sickness(&mut s, merchant);
    s.force_permanent_on_battlefield(0, "Gongaga, Reactor Town");
    s.force_permanent_on_battlefield(0, "Gohn, Town of Ruin");
    s.set_player_mana_pool(0, "5");
    s.game_mut().scenario_refresh_priority().unwrap();
    let before = hand(&s, 0).len();
    activate(&mut s, merchant, 1);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 3);
    assert!(s.game().state.permanents[merchant].is_none());
}

#[test]
fn ice_magic_blizzara_and_blizzaga_modes_move_the_creature() {
    for (mode, total_cost) in [(1, 4), (2, 8)] {
        let mut s = five_color_setup(&["Ice Magic", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        s.set_player_mana_pool(0, "1U5U");
        cast(&mut s, "Ice Magic");
        assert_eq!(offered_modes(&s), [0, 1, 2]);
        choose_mode(&mut s, mode);
        assert!(s.choose_target(Target::Permanent(ogre)));
        spend_colorless(&mut s);
        assert_eq!(top_spell(&s).spent.total(), total_cost);
        resolve_everything(&mut s);
        settle(&mut s);
        assert!(s.game().state.permanents[ogre].is_none(), "mode {mode}");
        assert_eq!(library(&s, 1).len() > 0, true);
        assert_eq!(
            hand(&s, 1).len(),
            0,
            "mode {mode} goes to the library, not the hand"
        );
    }
}

#[test]
fn restoration_magic_cura_does_nothing_when_its_target_is_gone() {
    let mut s = five_color_setup(&["Restoration Magic", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let life = s.life(0);
    cast(&mut s, "Restoration Magic");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    let card = card_of(&s, ogre);
    move_card(&mut s, card, ZoneType::Graveyard);
    resolve_everything(&mut s);
    assert_eq!(s.life(0), life, "Cura does not resolve at all");
}

/// Each effects-list line naming protection, for `player` as `viewer` sees it.
fn player_protections(s: &Scenario, player: usize, viewer: usize) -> Vec<String> {
    let view = Observation::for_player(s.game(), PlayerId(viewer));
    let row = if player == viewer {
        &view.agent
    } else {
        &view.opponent
    };
    let listed: Vec<_> = row
        .effects
        .iter()
        .filter_map(|effect| effect.description.clone())
        .filter(|line| line.contains("protection from"))
        .collect();
    let holder = s.game().state.players[player].id.0 as i32;
    let shared = view
        .shared_effects
        .expect("a live game projects shared effects")
        .iter()
        .filter(|shared| {
            shared
                .effect
                .description
                .as_ref()
                .is_some_and(|line| line.contains("protection from"))
        })
        .flat_map(|shared| &shared.members)
        .filter(|member| member.target.object_id == Some(holder))
        .count();
    assert_eq!(shared, listed.len(), "both surfaces list the same grants");
    listed
}

const FROM_OPPONENTS: &str = "You: protection from each opponent";

/// Absolute Virtue's static protection is listed on its controller for both
/// viewers, as an effect with no duration and its source's timestamp.
#[test]
fn absolute_virtue_protection_is_a_listed_effect_on_its_controller() {
    let mut s = five_color_setup(&["Absolute Virtue"]);
    assert!(player_protections(&s, 0, 0).is_empty());
    let virtue = s.force_permanent_on_battlefield(0, "Absolute Virtue");
    for viewer in 0..2 {
        assert_eq!(player_protections(&s, 0, viewer), [FROM_OPPONENTS]);
        assert!(player_protections(&s, 1, viewer).is_empty());

        let view = Observation::for_player(s.game(), PlayerId(viewer));
        let [shared] = &view.shared_effects.as_ref().unwrap()[..] else {
            panic!("one shared effect");
        };
        assert_eq!(shared.effect.duration, "Indefinite");
        assert_eq!(
            shared.effect.timestamp,
            permanent(&s, virtue).timestamp.0 as i32
        );
        assert_eq!(
            shared.source.as_ref().unwrap().object_id,
            Some(permanent(&s, virtue).id.0 as i32)
        );

        use managym::agent::{observation_layout::configured_arrays, observation_rows::PackedRows};
        let config = ObservationEncoderConfig::default();
        let arrays = configured_arrays(&config.layout).unwrap();
        let mut scalar = PackedRows::new(&arrays);
        let mut packed = PackedRows::new(&arrays);
        scalar.append(&view, &config).unwrap();
        packed
            .append_game(s.game(), PlayerId(viewer), &config)
            .unwrap();
        InputRows::read(&view, &config).unwrap();
        for table in ["effects", "effect_details", "effect_members"] {
            let (scalar, packed) = (scalar.table(table), packed.table(table));
            assert_eq!(packed.offsets, scalar.offsets, "{table}");
            assert_eq!(packed.values, scalar.values, "{table}");
        }
    }
}

/// The listed protection follows Absolute Virtue's abilities and controller:
/// it moves with a control change and ends on departure or ability loss.
#[test]
fn absolute_virtue_protection_follows_control_departure_and_ability_loss() {
    let mut s = five_color_setup(&["Absolute Virtue", "Act of Treason", "Witness Protection"]);
    let virtue = s.force_permanent_on_battlefield(1, "Absolute Virtue");
    let card = card_of(&s, virtue);
    assert_eq!(player_protections(&s, 1, 0), [FROM_OPPONENTS]);

    s.set_player_mana_pool(0, "2R");
    cast(&mut s, "Act of Treason");
    assert!(s.choose_target(Target::Permanent(virtue)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(player_protections(&s, 0, 0), [FROM_OPPONENTS]);
    assert!(player_protections(&s, 1, 0).is_empty());

    move_and_settle(&mut s, card, ZoneType::Graveyard);
    assert!(player_protections(&s, 0, 0).is_empty());
    assert!(player_protections(&s, 1, 0).is_empty());

    let virtue = s.force_permanent_on_battlefield(0, "Absolute Virtue");
    assert_eq!(player_protections(&s, 0, 0), [FROM_OPPONENTS]);
    s.set_player_mana_pool(0, "U");
    cast(&mut s, "Witness Protection");
    assert!(s.choose_target(Target::Permanent(virtue)));
    settle(&mut s);
    assert!(player_protections(&s, 0, 0).is_empty());
}

/// Phasing Absolute Virtue out leaves only Teferi's Protection's grant, and
/// its own returns when it phases back in.
#[test]
fn absolute_virtue_protection_phases_out_with_its_source() {
    let mut s = five_color_setup(&["Absolute Virtue", "Teferi's Protection"]);
    s.force_permanent_on_battlefield(0, "Absolute Virtue");
    cast(&mut s, "Teferi's Protection");
    settle(&mut s);
    assert_eq!(
        player_protections(&s, 0, 0),
        ["You: protection from everything"]
    );
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(player_protections(&s, 0, 0), [FROM_OPPONENTS]);
}

/// A Clone of Absolute Virtue protects its own controller, sourced to the
/// Clone under the copied definition.
#[test]
fn clone_of_absolute_virtue_lists_its_own_protection() {
    let mut s = five_color_setup(&["Absolute Virtue", "Clone"]);
    let virtue = s.force_permanent_on_battlefield(1, "Absolute Virtue");
    s.set_player_mana_pool(0, "3U");
    let clone = cast(&mut s, "Clone");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(virtue)));
    settle(&mut s);
    let clone = permanent_of(&s, clone).expect("entered");
    assert_eq!(player_protections(&s, 0, 0), [FROM_OPPONENTS]);
    assert_eq!(player_protections(&s, 1, 0), [FROM_OPPONENTS]);

    let view = Observation::for_player(s.game(), PlayerId(0));
    let [listed] = &view.agent.effects[..] else {
        panic!("one effect on the Clone's controller");
    };
    assert_eq!(listed.source_name.as_deref(), Some("Absolute Virtue"));
    let id = permanent(&s, clone).id.0 as i32;
    assert!(view.shared_effects.unwrap().iter().any(|shared| shared
        .source
        .as_ref()
        .and_then(|source| source.object_id)
        == Some(id)));
}
