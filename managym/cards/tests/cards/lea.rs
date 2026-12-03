//! Tests for cards filed in `src/lea.rs`, in card order.

use crate::support::{
    game::{deck, deck_of, five_color_setup, move_card, ready, Scenario},
    inspect::{card_of, current_object, library_card, now, permanent_named, permanent_of, zone_of},
    play::{
        activate_named, cast, cast_card, cast_clone_as, choose, enter_and_settle, resolve_top,
        settle, spend_colorless,
    },
};
use managym::{
    agent::{
        action::{Action, ActionSpaceKind, ActionType},
        observation::Observation,
    },
    flow::turn::StepKind,
    state::{
        card::EntryScope,
        game_object::{PlayerId, Target},
        zone::ZoneType,
    },
};

#[test]
fn dark_ritual_adds_three_black_mana_on_resolution() {
    use managym::state::mana::Mana;

    let mut s = five_color_setup(&["Dark Ritual"]);
    s.set_player_mana_pool(0, "B");
    cast(&mut s, "Dark Ritual");
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    settle(&mut s);
    assert_eq!(
        s.game().state.players[0].mana_pool.mana(),
        &Mana::parse("BBB")
    );
}

#[test]
fn swords_to_plowshares_gives_the_creatures_controller_its_last_known_power() {
    let mut s = five_color_setup(&["Swords to Plowshares", "Giant Growth", "Gray Ogre"]);
    let target = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = card_of(&s, target);
    cast(&mut s, "Giant Growth");
    assert!(s.choose_target(Target::Permanent(target)));
    settle(&mut s);
    cast(&mut s, "Swords to Plowshares");
    assert!(s.choose_target(Target::Permanent(target)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    s.assert_life(0, 20);
    s.assert_life(1, 25);
}

/// CR 121.1 — Resolving a draw spell moves cards from library to hand.
#[test]
fn ancestral_recall_draws_three() {
    let mut s = Scenario::new(
        deck_of("Island", "Ancestral Recall"),
        deck(&[("Island", 40)]),
        1211,
    );

    s.advance_to_active_step(0, StepKind::Main);
    s.force_card_in_hand(0, "Island");
    s.force_card_in_hand(0, "Ancestral Recall");
    assert!(s.take_action_by_type(ActionType::PriorityPlayLand));
    assert!(s.take_action_by_type(ActionType::PriorityCastSpell));

    // Spell is on the stack; snapshot zone sizes before resolution.
    s.assert_zone_size(0, ZoneType::Stack, 1);
    let hand_before = s.zone_size(0, ZoneType::Hand);
    let library_before = s.zone_size(0, ZoneType::Library);

    s.pass_priority();
    s.pass_priority();

    s.assert_zone_size(0, ZoneType::Stack, 0);
    s.assert_zone_size(0, ZoneType::Hand, hand_before + 3);
    s.assert_zone_size(0, ZoneType::Library, library_before - 3);
    // The spell itself goes to the graveyard.
    s.assert_zone_size(0, ZoneType::Graveyard, 1);
}

/// CR 704.5c — Drawing from an empty library loses the game, including
/// draws caused by spell effects.
#[test]
fn ancestral_recall_decking_loses_game() {
    let mut s = Scenario::new(
        deck_of("Island", "Ancestral Recall"),
        deck(&[("Island", 40)]),
        1212,
    );

    s.advance_to_active_step(0, StepKind::Main);
    s.force_card_in_hand(0, "Island");
    s.force_card_in_hand(0, "Ancestral Recall");
    assert!(s.take_action_by_type(ActionType::PriorityPlayLand));

    // Empty player 0's library so the draw spell decks them.
    let library: Vec<_> = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Library, PlayerId(0))
        .to_vec();
    for object in library {
        s.game_mut()
            .state
            .place_object(object, PlayerId(0), ZoneType::Graveyard);
    }

    assert!(s.take_action_by_type(ActionType::PriorityCastSpell));
    s.pass_priority();
    s.pass_priority();

    s.assert_game_over();
    s.assert_winner(1);
}

/// CR 405 — Counterspell can counter a draw spell on the stack; no cards
/// are drawn and the countered spell goes to the graveyard.
#[test]
fn counterspell_counters_ancestral_recall() {
    let mut s = Scenario::new(
        deck_of("Island", "Ancestral Recall"),
        deck_of("Island", "Counterspell"),
        1214,
    );

    s.advance_to_active_step(0, StepKind::Main);
    s.force_permanent_on_battlefield(0, "Island");
    s.force_permanent_on_battlefield(1, "Island");
    s.force_permanent_on_battlefield(1, "Island");
    s.force_card_in_hand(0, "Ancestral Recall");
    s.force_card_in_hand(1, "Counterspell");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(s.take_action_by_type(ActionType::PriorityCastSpell));
    let hand_before = s.zone_size(0, ZoneType::Hand);
    let library_before = s.zone_size(0, ZoneType::Library);
    s.pass_priority();

    assert!(s.take_action_by_type(ActionType::PriorityCastSpell));
    let recall_card = s
        .game()
        .state
        .stack_objects
        .iter()
        .find_map(|obj| match obj {
            managym::state::stack_object::StackObject::Spell(spell) => Some(spell.object),
            _ => None,
        })
        .expect("recall should be on stack");
    assert!(s.choose_target(Target::StackSpell(now(&s, recall_card))));

    s.pass_priority();
    s.pass_priority();

    // Recall was countered: no cards drawn, recall in the graveyard.
    s.assert_zone_size(0, ZoneType::Stack, 0);
    s.assert_zone_size(0, ZoneType::Hand, hand_before);
    s.assert_zone_size(0, ZoneType::Library, library_before);
    assert_eq!(zone_of(&s, recall_card), Some(ZoneType::Graveyard));
}

#[test]
fn cr_120_5_lightning_bolt_marks_damage_before_state_based_destruction() {
    use crate::support::{
        game::five_color_setup,
        inspect::{card_of, top_spell, zone_of},
        play::{cast, resolve_top},
    };
    use managym::{
        flow::event::{DamageTarget, GameEvent},
        state::{game_object::Target, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Lightning Bolt", "Bear Cub"]);
    let bear = s.force_permanent_on_battlefield(1, "Bear Cub");
    let bear_card = card_of(&s, bear);
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(bear)));
    let bolt = top_spell(&s).object;
    resolve_top(&mut s);

    let events = s.drain_events();
    let damage = events.iter().position(|event| matches!(event,
        GameEvent::DamageDealt { source: Some(source), target: DamageTarget::Permanent(target), amount: 3, combat: false }
        if *source == bolt && *target == bear
    )).expect("Bolt dealt three to the Bear");
    let resolved = events
        .iter()
        .position(|event| {
            matches!(
                event, GameEvent::SpellResolved { object_id } if *object_id == bolt
            )
        })
        .expect("Bolt resolved");
    let died = events.iter().position(|event| matches!(
        event, GameEvent::CardMoved { departed: Some(card), from: Some(ZoneType::Battlefield), to: ZoneType::Graveyard, .. }
            if *card == bear_card
    )).expect("Bear died");
    assert!(damage < resolved && resolved < died);
    assert_eq!(zone_of(&s, bear_card), Some(ZoneType::Graveyard));
}

#[test]
fn an_announced_tap_cannot_be_used_to_fund_itself() {
    use managym::state::{
        ability::{Effect, EffectValue},
        card::ActivatedAbilityDefinition,
        mana::ManaCost,
    };

    for tap_source in [false, true] {
        let mut s = five_color_setup(&["Llanowar Elves"]);
        let elves_card = enter_and_settle(&mut s, "Llanowar Elves");
        ready(&mut s, "Llanowar Elves");
        let elves = permanent_named(&s, "Llanowar Elves");
        s.game_mut().state[elves_card]
            .activated_abilities
            .push(ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("1"),
                tap_source,
                sacrifice_source: true,
                effects: vec![Effect::DrawCards {
                    count: EffectValue::Fixed(1),
                }],
                ..Default::default()
            });
        s.set_player_mana_pool(0, "0");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert_eq!(
            s.action_space().actions.iter().any(
                |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == elves)
            ),
            !tap_source
        );
        if !tap_source {
            activate_named(&mut s, "Llanowar Elves", 0);
            assert!(s.game().state.permanents[elves].is_none());
            assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
            assert_eq!(
                s.game().state.stack_objects.len(),
                1,
                "the nonmana parent ability uses the stack"
            );
        }
    }
}

#[test]
fn sol_ring_taps_for_two_colorless() {
    let mut s = crate::support::game::five_color_unfunded_setup(&["Sol Ring", "Prophetic Prism"]);
    let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
    let prism = crate::support::game::move_to_hand(&mut s, "Prophetic Prism");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(crate::support::inspect::can_cast(&s, prism));
    crate::support::play::cast_card(&mut s, prism);
    crate::support::play::settle(&mut s);
    assert!(crate::support::inspect::tapped(&s, ring));
    assert_eq!(
        s.battlefield_permanents_named(0, "Prophetic Prism").len(),
        1
    );
}

/// Clone offers every creature on the battlefield, enters as the chosen one
/// (a card, not a token, still its caster's), and is Clone again once it
/// leaves the battlefield.
#[test]
fn clone_enters_as_a_copy_and_leaves_as_clone() {
    let mut s = five_color_setup(&["Clone", "Gray Ogre", "Wolf Cove Villager"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let villager = s.force_permanent_on_battlefield(0, "Wolf Cove Villager");
    let clone = cast(&mut s, "Clone");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    let offered: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|action| match action {
            Action::ChooseTarget {
                target: Target::Permanent(id),
                ..
            } => Some(*id),
            _ => None,
        })
        .collect();
    assert_eq!(offered.len(), 2);
    assert!(offered.contains(&ogre) && offered.contains(&villager));
    // Project the pending choice too: its entering card and copy candidates
    // must have registered execution labels before a policy can choose.
    let pending = Observation::for_player(s.game(), PlayerId(0));
    assert!(pending
        .continuation
        .iter()
        .any(|frame| !frame.effect_execution.is_empty()));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);

    let copy = permanent_of(&s, clone).expect("entered");
    let object = current_object(&s, clone);
    assert_eq!(object.name, "Gray Ogre");
    assert!(object.is_card());
    assert_eq!(s.game().characteristics(copy).pt(), (2, 2));
    assert_eq!(
        s.game().state.permanents[copy].as_ref().unwrap().controller,
        PlayerId(0)
    );
    let observation = Observation::for_player(s.game(), PlayerId(1));
    let seen = observation
        .opponent_permanents
        .iter()
        .find_map(|permanent| permanent.copy.as_ref())
        .expect("the copy effect is observed");
    assert_eq!(seen.name, "Gray Ogre");

    let clone = move_card(&mut s, clone, ZoneType::Graveyard);
    assert_eq!(s.game().state[clone].name, "Clone");
    assert!(s.game().state[clone].copy().is_none());
}

/// The copied creature's own entry replacement applies (CR 614.12): a copy
/// of Wolf Cove Villager enters tapped. Declining leaves a 0/0 Clone, which
/// dies.
#[test]
fn clone_takes_the_copied_entry_replacements_or_dies_as_itself() {
    let mut s = five_color_setup(&["Clone", "Wolf Cove Villager"]);
    let villager = s.force_permanent_on_battlefield(1, "Wolf Cove Villager");
    let clone = cast_clone_as(&mut s, villager);
    let copy = permanent_of(&s, clone).expect("entered");
    assert!(s.game().state.permanents[copy].as_ref().unwrap().tapped);

    let second = library_card(&s, 0, "Clone");
    let second = move_card(&mut s, second, ZoneType::Hand);
    cast_card(&mut s, second);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, second), Some(ZoneType::Graveyard));
    assert_eq!(current_object(&s, second).name, "Clone");
}

/// CR 614.12: the prospective copy and its entry terms survive another
/// replacement choice and an exact fork. The original printing remains the
/// base for the next appearance, including changes made by a rules fixture.
#[test]
fn clone_copy_survives_suspended_entry_and_keeps_its_printed_base() {
    use managym::state::{card::ReplacementEffect, permanent::CounterKind};

    let mut s = five_color_setup(&["Clone", "Wolf Cove Villager"]);
    let villager = s.force_permanent_on_battlefield(1, "Wolf Cove Villager");
    let source = s.game().state.permanents[villager].as_ref().unwrap().object;
    s.game_mut().state[source].replacement_effects = vec![
        ReplacementEffect::EntersTapped,
        ReplacementEffect::EntersWithCounters {
            on: EntryScope::This,
            condition: None,
            kind: CounterKind::PlusOnePlusOne,
            count: 2.into(),
        },
    ];
    let clone = crate::support::game::move_to_hand(&mut s, "Clone");
    s.game_mut().state[clone].power = Some(3);
    s.game_mut().state[clone].toughness = Some(3);
    cast_card(&mut s, clone);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(villager)));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    assert_eq!(current_object(&s, clone).name, "Wolf Cove Villager");
    // The prospective copy is on the suspended entry, and both copied
    // replacements wait as the modes of the order choice.
    let villager_def = s.game().state[source].definition_id;
    assert_eq!(
        current_object(&s, clone).copy().map(|copy| copy.of),
        Some(villager_def)
    );
    assert_eq!(
        current_object(&s, clone).replacement_effects.len(),
        2,
        "the copy carries the source's replacements"
    );
    assert_eq!(
        s.action_space()
            .actions
            .iter()
            .filter(|action| matches!(action, Action::ChooseMode { .. }))
            .count(),
        2
    );
    let pending = Observation::for_player(s.game(), PlayerId(0));
    let mut fork = s.game().clone();
    assert_eq!(
        pending.to_json(),
        Observation::for_player(&fork, PlayerId(0)).to_json()
    );
    // Both the prospective copy and the unanswered replacement belong to
    // the canonical state. Vary each independently within the same catalog.
    let hash = s.game().state.deterministic_hash();
    assert_eq!(fork.state.deterministic_hash(), hash);
    let entering = now(&s, clone);
    let form = fork.state[entering].form.take().expect("prospective copy");
    assert_ne!(fork.state.deterministic_hash(), hash);
    fork.state[entering].form = Some(form);
    assert_eq!(fork.state.deterministic_hash(), hash);
    fork.state
        .suspended_decision
        .take()
        .expect("pending replacement");
    assert_ne!(fork.state.deterministic_hash(), hash);

    crate::support::play::command(&mut s, |action| {
        matches!(action, Action::ChooseMode { mode: 0, .. })
    });
    settle(&mut s);
    let copy = permanent_of(&s, clone).expect("entered");
    let permanent = s.game().state.permanents[copy].as_ref().unwrap();
    assert!(permanent.tapped);
    assert_eq!(permanent.counter_count(CounterKind::PlusOnePlusOne), 2);
    assert_eq!(current_object(&s, clone).name, "Wolf Cove Villager");

    let clone = move_card(&mut s, clone, ZoneType::Hand);
    assert_eq!(s.game().state[clone].name, "Clone");
    assert_eq!(s.game().state[clone].power, Some(3));
    assert_eq!(s.game().state[clone].toughness, Some(3));
    assert!(s.game().state[clone].copy().is_none());
}

#[test]
fn departed_clone_creates_joo_dee_before_the_sacrifice_choice() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{activate, pass_until, select_card},
    };

    let name = "Joo Dee, One of Many";
    let mut s = five_color_setup(&["Clone", name]);
    let source = s.force_permanent_on_battlefield(1, name);
    let clone = cast_clone_as(&mut s, source);
    let permanent = permanent_of(&s, clone).unwrap();
    clear_summoning_sickness(&mut s, permanent);
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, permanent, 0);
    move_card(&mut s, clone, ZoneType::Hand);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    let tokens = s.battlefield_permanents_named(0, name);
    assert_eq!(tokens.len(), 1);
    let token = card_of(&s, tokens[0]);
    assert!(!s.game().state[token].is_card());
    select_card(&mut s, token);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, name).is_empty());
}

#[test]
fn departed_clone_horde_trigger_survives_a_new_form_and_snapshot() {
    let horde = "Homunculus Horde";
    let mut s = five_color_setup(&["Clone", horde, "Gray Ogre", "Scout's Warning"]);
    let original = s.force_permanent_on_battlefield(1, horde);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let clone = cast_clone_as(&mut s, original);
    s.game_mut().state.turn.history[0].cards_drawn = 1;
    cast(&mut s, "Scout's Warning");
    resolve_top(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 1);

    let parent = s.game().clone();
    let pending = parent.state.deterministic_hash();
    let departed = now(&s, clone);
    let returned = move_card(&mut s, clone, ZoneType::Hand);
    cast_card(&mut s, returned);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert_eq!(s.game().state.stack_objects.len(), 1);

    s.restore(&s.snapshot());
    resolve_top(&mut s);
    assert_eq!(current_object(&s, clone).name, "Gray Ogre");
    let copies = s.battlefield_permanents_named(0, horde);
    assert_eq!(copies.len(), 1);
    let token = card_of(&s, copies[0]);
    assert!(!s.game().state[token].is_card());
    let values = s.game().state[token].copiable_definition();
    assert!(s.game().object_lki(departed).unwrap().copiable.is_none());
    assert!(s.game().state.stack_objects.is_empty());

    assert_eq!(parent.state.deterministic_hash(), pending);
    *s.game_mut() = parent;
    resolve_top(&mut s);
    let copies = s.battlefield_permanents_named(0, horde);
    assert_eq!(copies.len(), 2);
    let live_token = copies
        .into_iter()
        .map(|id| card_of(&s, id))
        .find(|id| !s.game().state[*id].is_card())
        .unwrap();
    assert_eq!(s.game().state[live_token].copiable_definition(), values);
    assert!(s.game().state.stack_objects.is_empty());
}

#[test]
fn cr_707_8a_token_created_as_clone_cannot_acquire_a_second_face_at_entry() {
    use crate::support::{game::set_counters, play::target_opponent};
    use managym::{cards::content_pack::default_content_pack, state::permanent::CounterKind};

    let mut s = five_color_setup(&["Clone Legion", "Clone", "Aang, Swift Savior"]);
    let clone = s.force_permanent_on_battlefield(1, "Clone");
    set_counters(&mut s, clone, CounterKind::PlusOnePlusOne, 1);
    let aang = s.force_permanent_on_battlefield(0, "Aang, Swift Savior");
    crate::support::game::until_end_of_turn(
        &mut s,
        aang,
        managym::state::effect::Modification::Nonlegendary,
    );
    cast(&mut s, "Clone Legion");
    target_opponent(&mut s);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let focus = s.action_space().focus.clone();
    assert!(s.choose_target(Target::Permanent(aang)));
    settle(&mut s);
    let copies = s.battlefield_permanents_named(0, "Aang, Swift Savior");
    assert_eq!(copies.len(), 2);
    let copy = *copies.iter().find(|id| **id != aang).unwrap();
    let token = card_of(&s, copy);
    assert!(!s.game().state[token].is_card());
    assert_eq!(focus, [s.game().state[token].id]);
    let pack = default_content_pack();
    assert!(pack
        .transforming_faces(&s.game().state[card_of(&s, aang)])
        .is_some());
    assert!(pack.transforming_faces(&s.game().state[token]).is_none());
    s.game_mut().transform_permanent(copy);
    assert_eq!(s.game().state[token].name, "Aang, Swift Savior");
}

#[test]
fn howling_mine_gives_the_active_player_an_extra_draw() {
    use crate::support::{game::five_color_setup, play::settle};
    use managym::{flow::turn::StepKind, state::zone::ZoneType};

    let mut s = five_color_setup(&["Howling Mine"]);
    s.force_permanent_on_battlefield(0, "Howling Mine");
    s.advance_to_active_step(1, StepKind::Draw);
    settle(&mut s);

    s.assert_zone_size(0, ZoneType::Hand, 0);
    s.assert_zone_size(1, ZoneType::Hand, 2);
}

#[test]
fn cr_707_10_fork_changes_the_copy_color_and_keeps_the_mode() {
    use crate::support::{inspect::keywords, play::choose_mode};
    use managym::state::{card::Keyword, mana::Color, stack_object::StackObject};

    let mut s = five_color_setup(&["Fork", "Emerald Charm", "Serra Angel", "Shivan Dragon"]);
    let angel = s.force_permanent_on_battlefield(0, "Serra Angel");
    let dragon = s.force_permanent_on_battlefield(0, "Shivan Dragon");
    s.set_player_mana_pool(0, "G");
    cast(&mut s, "Emerald Charm");
    choose_mode(&mut s, 2);
    assert!(s.choose_target(Target::Permanent(angel)));
    let original = s.game().state.stack_objects.last().unwrap().as_target();

    s.set_player_mana_pool(0, "RR");
    cast(&mut s, "Fork");
    assert!(s.choose_target(original));
    let announced = s.game().state.stack_objects.clone();
    resolve_top(&mut s);
    assert_eq!(s.game().state.stack_objects, announced);
    assert!(s.choose_target(Target::Permanent(dragon)));
    let [StackObject::Spell(charm), StackObject::Spell(copy)] =
        s.game().state.stack_objects.as_slice()
    else {
        panic!("expected Emerald Charm and its copy");
    };
    assert_eq!(charm.mode, Some(2));
    assert_eq!(copy.mode, charm.mode);
    assert_eq!(s.game().state[charm.object].colors(), [Color::Green].into());
    assert_eq!(s.game().state[copy.object].colors(), [Color::Red].into());
    resolve_top(&mut s);
    assert!(keywords(&s, angel).has(Keyword::Flying));
    assert!(!keywords(&s, dragon).has(Keyword::Flying));
    settle(&mut s);
    assert!(!keywords(&s, angel).has(Keyword::Flying));
}

#[test]
fn fork_publishes_after_restoring_the_choice_to_keep_an_illegal_target() {
    use managym::{
        decision::{Command, SemanticError},
        search_state::witness,
    };

    let mut s = five_color_setup(&[
        "Arc Trail",
        "Fork",
        "Lightning Bolt",
        "Gray Ogre",
        "Shivan Dragon",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let dragon = s.force_permanent_on_battlefield(0, "Shivan Dragon");
    let departed = Target::Permanent(ogre);
    s.set_player_mana_pool(0, "1R");
    cast(&mut s, "Arc Trail");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert!(s.choose_target(departed));
    spend_colorless(&mut s);
    let original = s.game().state.stack_objects.last().unwrap().as_target();
    s.set_player_mana_pool(0, "R");
    let bolt = crate::support::game::move_to_hand(&mut s, "Lightning Bolt");
    let exposed_targets = s
        .game()
        .semantic_decision_frame()
        .unwrap()
        .object_candidates;
    assert!(!exposed_targets.is_empty());
    cast_card(&mut s, bolt);
    assert!(s.choose_target(departed));
    resolve_top(&mut s);
    assert!(s.game().permanent_object(ogre).is_none());

    s.set_player_mana_pool(0, "RR");
    cast(&mut s, "Fork");
    assert!(s.choose_target(original));
    let announced = s.game().state.stack_objects.clone();
    resolve_top(&mut s);

    let command = |branch: &Scenario, matches: fn(&Action) -> bool| {
        let frame = branch.game().semantic_decision_frame().unwrap();
        let offer_id = branch
            .action_space()
            .actions
            .iter()
            .position(matches)
            .unwrap() as u32;
        Command {
            command_id: format!("fork-{}-{offer_id}", frame.revision),
            expected_revision: frame.revision,
            offer_id,
            answers: vec![],
            object_preconditions: frame
                .object_candidates
                .into_iter()
                .filter(|address| address.offer_id == offer_id)
                .collect(),
        }
    };
    let first = command(&s, |action| {
        matches!(
            action,
            Action::ChooseTarget {
                target: Target::Player(PlayerId(0)),
                ..
            }
        )
    });
    s.assert_zone_size(0, ZoneType::Stack, 2);
    assert_eq!(s.game().state.stack_objects, announced);
    s.game_mut().execute_semantic_command(&first).unwrap();
    s.assert_zone_size(0, ZoneType::Stack, 2);
    assert_eq!(s.game().state.stack_objects, announced);

    let frame = s.game().semantic_decision_frame().unwrap();
    let keep = command(&s, |action| matches!(action, Action::Decline { .. }));
    let stale_object = Command {
        object_preconditions: exposed_targets,
        ..keep.clone()
    };
    let snapshot = s.snapshot();
    let mut restored = s.clone();
    restored.restore(&snapshot);
    assert_eq!(
        serde_json::to_value(restored.game().semantic_decision_frame().unwrap()).unwrap(),
        serde_json::to_value(frame).unwrap()
    );
    for branch in [&mut s, &mut restored] {
        let context = branch.game().decision_context(PlayerId(0)).unwrap();
        let retarget = context.retarget.unwrap();
        let [Some(chosen)] = retarget.chosen.as_slice() else {
            panic!("expected the first target slot to contain seat 1");
        };
        assert_eq!(
            chosen.subject,
            managym::experience::SubjectRef::Player {
                id: managym::experience::PlayerId(0),
            }
        );
        assert!(retarget.keep.unwrap().target.0.is_none());
        assert!(
            branch.game().decision_offer_subjects(PlayerId(0))[keep.offer_id as usize].is_empty()
        );
        assert!(branch
            .game()
            .decision_context(PlayerId(1))
            .unwrap()
            .retarget
            .is_none());
        let before = witness(branch.game());
        assert!(matches!(
            branch.game_mut().execute_semantic_command(&first),
            Err(SemanticError::StaleRevision { .. })
        ));
        assert_eq!(witness(branch.game()), before);
        assert!(matches!(
            branch.game_mut().execute_semantic_command(&stale_object),
            Err(SemanticError::StaleObject)
        ));
        assert_eq!(witness(branch.game()), before);
        branch.game_mut().execute_semantic_command(&keep).unwrap();
        branch.assert_zone_size(0, ZoneType::Stack, 2);
        let stack = &branch.game().state.stack_objects;
        assert_eq!(stack.len(), 2);
        assert_eq!(stack[0].as_target(), original);
        assert_eq!(stack[1].targets(), [Target::Player(PlayerId(0)), departed]);
    }
    assert_eq!(witness(s.game()), witness(restored.game()));
    resolve_top(&mut s);
    assert!(s.game().permanent_object(dragon).is_some());
}

#[test]
fn cr_707_9b_copy_artifact_adds_a_copiable_enchantment_type() {
    use managym::state::card::CardType;

    let mut s = five_color_setup(&["Copy Artifact", "Juggernaut", "Clone"]);
    let juggernaut = s.force_permanent_on_battlefield(0, "Juggernaut");
    s.set_player_mana_pool(0, "1U");
    cast(&mut s, "Copy Artifact");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(juggernaut)));
    settle(&mut s);
    let copy = s
        .battlefield_permanents_named(0, "Juggernaut")
        .into_iter()
        .find(|&id| id != juggernaut)
        .unwrap();

    s.set_player_mana_pool(0, "3U");
    let clone = cast_clone_as(&mut s, copy);
    for id in [copy, permanent_of(&s, clone).expect("Clone entered")] {
        assert_eq!(
            s.game().characteristics(id).types.types,
            [
                CardType::Artifact,
                CardType::Creature,
                CardType::Enchantment
            ]
            .into()
        );
    }
}

/// The five basic lands each tap for their own color, and Reality Fracture
/// reprints them with Unsummon.
#[test]
fn basic_lands_tap_for_their_color_and_are_fra_reprints() {
    use crate::support::play::tap_for_mana;
    use managym::state::mana::Mana;

    let printed = managym_cards::cards_printed_in("fra").unwrap();
    for (land, color) in [
        ("Plains", "W"),
        ("Island", "U"),
        ("Swamp", "B"),
        ("Mountain", "R"),
        ("Forest", "G"),
    ] {
        let key = format!("lea.{}", land.to_lowercase());
        assert!(printed.contains(key.as_str()), "{key}");
        let mut s = five_color_setup(&[]);
        let id = s.force_permanent_on_battlefield(0, land);
        s.set_player_mana_pool(0, "");
        s.allow_priority_floats();
        tap_for_mana(&mut s, id);
        assert_eq!(
            *s.game().state.players[0].mana_pool.mana(),
            Mana::parse(color)
        );
    }
    assert!(printed.contains("lea.unsummon"));
}

#[test]
fn unsummon_returns_a_creature_to_its_owners_hand() {
    let mut s = five_color_setup(&["Unsummon", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = card_of(&s, ogre);
    cast(&mut s, "Unsummon");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let back = now(&s, card);
    assert_eq!(zone_of(&s, back), Some(ZoneType::Hand));
    assert_eq!(current_object(&s, back).owner, PlayerId(1));
}
