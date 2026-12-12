//! Tests for cards filed in `src/iko.rs`, in card order.

use crate::support::{
    game::{
        animate, clear_summoning_sickness, five_color_setup, five_color_unfunded_setup, move_card,
        plant_in_graveyard, player_effect, until_end_of_turn, Scenario,
    },
    inspect::{
        card_of, keywords, library, library_card, library_top, now, offer_labels, offered_cards,
        offered_targets, permanent_named, permanent_of, tapped, zone_of,
    },
    play::{
        activate, activate_first, cast, choose, choose_mode, command, offers_ability, pass_until,
        play_and_settle, resolve_top, select_card, settle, spend_colorless, target_opponent,
    },
};
use managym::{
    agent::{
        action::{Action, ActionSpaceKind},
        observation::Observation,
    },
    flow::{event::GameEvent, turn::StepKind},
    search_state::witness,
    state::{
        card::{Keyword, Keywords},
        effect::{EffectDuration, Modification},
        game_object::{PlayerId, Target},
        permanent::CounterKind,
        player::DecklistDisclosure,
        zone::ZoneType,
    },
};

#[test]
fn fiend_artisan_casts_with_either_color_or_both() {
    for mana in ["BB", "GG", "BG"] {
        let mut s = five_color_unfunded_setup(&["Fiend Artisan"]);
        s.set_player_mana_pool(0, mana);
        let artisan = play_and_settle(&mut s, "Fiend Artisan");
        assert_eq!(zone_of(&s, artisan), Some(ZoneType::Battlefield));
        assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    }
}

#[test]
fn fiend_artisan_counts_its_controllers_creature_cards_and_can_lose_toughness() {
    let mut s = five_color_setup(&[
        "Fiend Artisan",
        "Gray Ogre",
        "Lightning Bolt",
        "Soul-Guide Lantern",
    ]);
    let source = s.force_permanent_on_battlefield(0, "Fiend Artisan");
    let artisan = card_of(&s, source);
    plant_in_graveyard(&mut s, 0, "Forest");
    plant_in_graveyard(&mut s, 1, "Gray Ogre");
    assert_eq!(s.game().characteristics(source).pt(), (1, 1));
    let exiled = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    for _ in 0..2 {
        plant_in_graveyard(&mut s, 0, "Gray Ogre");
    }
    assert_eq!(s.game().characteristics(source).pt(), (4, 4));
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(source)));
    settle(&mut s);
    assert_eq!(zone_of(&s, artisan), Some(ZoneType::Battlefield));

    cast(&mut s, "Soul-Guide Lantern");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::GraveyardCard(exiled)));
    settle(&mut s);
    assert_eq!(zone_of(&s, exiled), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, artisan), Some(ZoneType::Graveyard));
}

#[test]
fn fiend_artisan_is_small_enough_for_squad_rallier_while_in_the_library() {
    use crate::support::game::pin_top;

    let mut s = five_color_unfunded_setup(&["Fiend Artisan", "Squad Rallier", "Gray Ogre"]);
    let rallier = s.force_permanent_on_battlefield(0, "Squad Rallier");
    for _ in 0..3 {
        plant_in_graveyard(&mut s, 0, "Gray Ogre");
    }
    let top = pin_top(&mut s, &["Fiend Artisan", "Island", "Forest", "Plains"]);
    s.set_player_mana_pool(0, "2W");
    activate(&mut s, rallier, 0);
    resolve_top(&mut s);
    assert_eq!(offered_cards(&s), [top[0]]);
    select_card(&mut s, top[0]);
    settle(&mut s);
    assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Hand));
}

#[test]
fn fiend_artisan_requires_another_creature_and_sorcery_timing() {
    let mut s = five_color_unfunded_setup(&["Fiend Artisan", "Gray Ogre", "Opt"]);
    s.set_player_mana_pool(0, "BU");
    let source = s.force_permanent_on_battlefield(0, "Fiend Artisan");
    s.force_permanent_on_battlefield(0, "Forest");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, source);
    assert!(!offers_ability(&mut s, source, 0));

    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().state.permanents[source]
        .as_mut()
        .unwrap()
        .without_continuous_control = true;
    assert!(!offers_ability(&mut s, source, 0));
    clear_summoning_sickness(&mut s, source);
    assert!(offers_ability(&mut s, source, 0));

    cast(&mut s, "Opt");
    assert!(!offers_ability(&mut s, source, 0));
    settle(&mut s);
    assert!(offers_ability(&mut s, source, 0));
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    s.set_player_mana_pool(0, "B");
    assert!(!offers_ability(&mut s, source, 0));
}

fn activation_x_offers(s: &Scenario) -> Vec<usize> {
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    s.action_space()
        .actions
        .iter()
        .map(|a| match *a {
            Action::ChooseMode { mode, .. } => mode,
            _ => panic!("expected a value of X, got {a:?}"),
        })
        .collect()
}

#[test]
fn fiend_artisan_cannot_spend_its_only_sacrifice_for_mana() {
    let mut s = five_color_unfunded_setup(&["Fiend Artisan", "Gray Ogre"]);
    let source = s.force_permanent_on_battlefield(0, "Fiend Artisan");
    clear_summoning_sickness(&mut s, source);
    let treasure = s
        .game_mut()
        .create_token("token.treasure", PlayerId(0))
        .unwrap();
    animate(&mut s, treasure);
    s.game_mut().state.permanents[treasure]
        .as_mut()
        .unwrap()
        .change_counters(CounterKind::PlusOnePlusOne, 1);
    assert!(!offers_ability(&mut s, source, 0));

    s.force_permanent_on_battlefield(0, "Swamp");
    let mut with_only_treasure = s.clone();
    activate(&mut with_only_treasure, source, 0);
    assert_eq!(activation_x_offers(&with_only_treasure), [0]);

    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    activate(&mut s, source, 0);
    assert_eq!(activation_x_offers(&s), [0, 1]);
    choose_mode(&mut s, 1);
    let fodder = card_of(&s, ogre);
    assert_eq!(offered_cards(&s), [fodder]);
    select_card(&mut s, fodder);
    assert!(s.game().state.stack_objects.is_empty());
    crate::support::play::pay_rest(&mut s);
    assert!(s.game().state.permanents[treasure].is_none());
    assert_eq!(zone_of(&s, fodder), Some(ZoneType::Graveyard));
}

#[test]
fn fiend_artisan_can_tap_a_creature_for_mana_before_sacrificing_it() {
    let mut s = five_color_unfunded_setup(&["Fiend Artisan", "Llanowar Elves", "Opt"]);
    let source = s.force_permanent_on_battlefield(0, "Fiend Artisan");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    for permanent in [source, elves] {
        clear_summoning_sickness(&mut s, permanent);
    }
    let fodder = card_of(&s, elves);
    // An opponent who can respond keeps the game at the paid activation.
    s.force_card_in_hand(1, "Opt");
    s.set_player_mana_pool(1, "U");
    s.game_mut().skip_trivial = true;
    activate(&mut s, source, 0);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert!(s.game().state.events.iter().any(|event| matches!(event,
        GameEvent::PermanentTapped { permanent, for_mana: true, .. } if *permanent == elves
    )));
    assert!(tapped(&s, source));
    assert_eq!(zone_of(&s, fodder), Some(ZoneType::Graveyard));
    settle(&mut s);
    assert!(s.game().state.events.iter().any(|event| matches!(
        event,
        GameEvent::LibrarySearched {
            player: PlayerId(0)
        }
    )));
}

#[test]
fn fiend_artisan_searches_privately_and_shuffles_on_either_choice() {
    let mut s = five_color_unfunded_setup(&[
        "Fiend Artisan",
        "Gray Ogre",
        "Llanowar Elves",
        "Wildwood Scourge",
        "Opt",
    ]);
    s.game_mut().state.disclosure = DecklistDisclosure::Closed;
    let source = s.force_permanent_on_battlefield(0, "Fiend Artisan");
    clear_summoning_sickness(&mut s, source);
    let fodder = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let sacrificed = card_of(&s, fodder);
    s.set_player_mana_pool(0, "1G");
    activate(&mut s, source, 0);
    assert_eq!(activation_x_offers(&s), [0, 1]);
    command(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
    assert_eq!(offered_cards(&s), [sacrificed]);
    command(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == sacrificed),
    );
    assert_eq!(zone_of(&s, sacrificed), Some(ZoneType::Graveyard));
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    let elves = library_card(&s, 0, "Llanowar Elves");
    let hydra = library_card(&s, 0, "Wildwood Scourge");
    let expected: Vec<_> = library(&s, 0)
        .into_iter()
        .filter(|object| {
            matches!(
                s.game().state[*object].name.as_str(),
                "Llanowar Elves" | "Wildwood Scourge"
            )
        })
        .collect();
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), expected.len());
    assert!(expected.iter().all(|object| offered.contains(object)));
    let opponent = Observation::for_player(s.game(), PlayerId(1));
    assert!(opponent
        .opponent_cards
        .iter()
        .all(|c| c.zone != ZoneType::Library));
    assert!(opponent.action_space.actions.is_empty());

    let before = witness(s.game()).diagnostics.rng_probe;
    let mut decline = s.clone();
    command(&mut decline, |a| matches!(a, Action::Decline { .. }));
    command(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == elves),
    );
    assert_eq!(zone_of(&s, elves), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&decline, elves), Some(ZoneType::Library));
    for branch in [&s, &decline] {
        assert_ne!(witness(branch.game()).diagnostics.rng_probe, before);
        assert_eq!(zone_of(branch, hydra), Some(ZoneType::Library));
        assert_eq!(
            branch
                .game()
                .state
                .events
                .iter()
                .filter(|event| matches!(
                    event,
                    GameEvent::LibrarySearched {
                        player: PlayerId(0)
                    }
                ))
                .count(),
            1
        );
    }
}

#[test]
fn fiend_artisan_puts_goblin_bushwhacker_onto_the_battlefield_unkicked() {
    let mut s = five_color_unfunded_setup(&["Fiend Artisan", "Goblin Bushwhacker", "Gray Ogre"]);
    let artisan = s.force_permanent_on_battlefield(0, "Fiend Artisan");
    clear_summoning_sickness(&mut s, artisan);
    let fodder = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let sacrifice = card_of(&s, fodder);
    let goblin = library_card(&s, 0, "Goblin Bushwhacker");
    s.set_player_mana_pool(0, "1G");
    activate(&mut s, artisan, 0);
    choose_mode(&mut s, 1);
    select_card(&mut s, sacrifice);
    resolve_top(&mut s);
    select_card(&mut s, goblin);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(s.game().state.stack_objects.is_empty());
    let bushwhacker = permanent_of(&s, goblin).unwrap();
    assert_eq!(s.game().characteristics(bushwhacker).pt(), (1, 1));
    assert!(!keywords(&s, bushwhacker).has(Keyword::Haste));
    assert_eq!(s.game().characteristics(artisan).pt(), (2, 2));
}

#[test]
fn death_rewards_and_selected_activation_costs() {
    let mut s = five_color_setup(&[
        "Bastion of Remembrance",
        "Callous Inspector",
        "Weaponize the Monsters",
    ]);
    play_and_settle(&mut s, "Bastion of Remembrance");
    assert_eq!(
        s.battlefield_permanents_named(0, "Human Soldier Token")
            .len(),
        1
    );
    let fodder = play_and_settle(&mut s, "Callous Inspector");
    play_and_settle(&mut s, "Weaponize the Monsters");
    let life = s.game().state.players[0].life;
    let weapon = permanent_named(&s, "Weaponize the Monsters");
    activate_first(&mut s, weapon);
    target_opponent(&mut s);
    assert_eq!(zone_of(&s, fodder), Some(ZoneType::Battlefield));
    select_card(&mut s, fodder);
    spend_colorless(&mut s);
    assert_eq!(zone_of(&s, fodder), Some(ZoneType::Graveyard));
    settle(&mut s);
    assert_eq!(s.game().state.players[1].life, 17);
    assert_eq!(s.game().state.players[0].life, life);
    assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 1);
}

#[test]
fn bastion_uses_a_sacrificed_lands_last_known_creature_type() {
    let mut s = five_color_setup(&["Bastion of Remembrance", "Cycle of Renewal"]);
    play_and_settle(&mut s, "Bastion of Remembrance");
    let land = s.force_permanent_on_battlefield(0, "Forest");
    animate(&mut s, land);
    let source = s.game_mut().state.permanents[land].as_mut().unwrap();
    source.change_counters(CounterKind::PlusOnePlusOne, 1);
    let object = source.object;
    cast(&mut s, "Cycle of Renewal");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, object);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(s.game().state.players[0].life, 21);
    assert_eq!(s.game().state.players[1].life, 19);
}

#[test]
fn weaponize_keeps_its_exact_damage_source_after_removal() {
    let mut s = five_color_setup(&["Weaponize the Monsters", "Callous Inspector"]);
    let weapon = play_and_settle(&mut s, "Weaponize the Monsters");
    let fodder = play_and_settle(&mut s, "Callous Inspector");
    let source = permanent_named(&s, "Weaponize the Monsters");
    until_end_of_turn(
        &mut s,
        source,
        Modification::AddKeywords(Keywords::of(&[Keyword::Lifelink])),
    );
    activate_first(&mut s, source);
    target_opponent(&mut s);
    select_card(&mut s, fodder);
    spend_colorless(&mut s);
    // Model a completed removal response before the activated ability resolves.
    move_card(&mut s, weapon, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(s.game().state.players[0].life, 21); // Inspector -1, Weaponize lifelink +2.
    assert_eq!(s.game().state.players[1].life, 18);
    assert!(s.game().state.events.iter().any(|event|matches!(event,managym::flow::event::GameEvent::DamageDealt {source:Some(object),target:managym::flow::event::DamageTarget::Player(PlayerId(1)),amount:2,..} if *object==weapon)));
}

#[test]
fn drannith_magistrate_stops_opponents_casting_from_the_graveyard() {
    use crate::support::{game::plant_in_graveyard, inspect::can_cast, play::castable};
    let mut s = five_color_setup(&["Drannith Magistrate", "Join the Dance"]);
    let dance = plant_in_graveyard(&mut s, 0, "Join the Dance");
    assert!(castable(&mut s, dance));
    // Your own Magistrate does not restrict you.
    let mine = s.force_permanent_on_battlefield(0, "Drannith Magistrate");
    assert!(castable(&mut s, dance));
    let theirs = s.force_permanent_on_battlefield(1, "Drannith Magistrate");
    assert!(!castable(&mut s, dance));
    // The restriction ends with the source.
    for magistrate in [mine, theirs] {
        let object = s.game().state.permanents[magistrate]
            .as_ref()
            .unwrap()
            .object;
        move_card(&mut s, object, managym::state::zone::ZoneType::Graveyard);
    }
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, dance));
}

#[test]
fn printed_creature_aegis_turtle() {
    crate::printed_creature_combat("Aegis Turtle", 0, 5, &[]);
}

/// "When this creature enters, counter target artifact or creature spell":
/// cast with flash over a creature spell and an instant, it offers only the
/// creature spell.
#[test]
fn foundations_5f_voracious_greatshark() {
    use crate::support::game::five_color_setup;
    use crate::support::inspect::{now, offered_targets, zone_of};
    use crate::support::play::{cast, pass_until, settle, spend_colorless};
    use managym::agent::action::ActionSpaceKind;
    use managym::state::game_object::{PlayerId, Target};
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Voracious Greatshark", "Gray Ogre", "Lightning Bolt"]);
    let ogre = cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    let bolt = cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    cast(&mut s, "Voracious Greatshark");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let offers = offered_targets(&s);
    assert_eq!(offers, [Target::StackSpell(now(&s, ogre))]);
    assert!(s.choose_target(Target::StackSpell(now(&s, ogre))));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Graveyard));
    s.assert_life(1, 17);
}

#[test]
fn voracious_greatshark_can_enter_without_a_spell_to_counter() {
    use crate::support::{
        game::five_color_setup,
        inspect::zone_of,
        play::{cast, settle},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Voracious Greatshark"]);
    let shark = cast(&mut s, "Voracious Greatshark");
    settle(&mut s);
    assert_eq!(zone_of(&s, shark), Some(ZoneType::Battlefield));
    assert!(s.game().state.stack_objects.is_empty());
}

#[test]
fn drannith_magistrate_allows_noncasting_actions_from_the_graveyard() {
    let mut s = five_color_setup(&[
        "Drannith Magistrate",
        "Muldrotha, the Gravetide",
        "Reassembling Skeleton",
    ]);
    s.force_permanent_on_battlefield(1, "Drannith Magistrate");
    s.force_permanent_on_battlefield(0, "Muldrotha, the Gravetide");
    let land = plant_in_graveyard(&mut s, 0, "Forest");
    let skeleton = plant_in_graveyard(&mut s, 0, "Reassembling Skeleton");
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(
        &mut s,
        |action| matches!(action, Action::PlayLand { object, .. } if *object == land),
    );
    assert_eq!(zone_of(&s, land), Some(ZoneType::Battlefield));
    crate::support::play::activate_card(&mut s, skeleton, 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, skeleton), Some(ZoneType::Battlefield));
}

#[test]
fn bastion_sees_each_creature_die_even_when_destroyed_in_the_same_batch() {
    use managym::state::{
        ability::{Effect, ObjectClause, ObjectSelector},
        predicate::CardPredicate,
    };
    let mut s = five_color_setup(&["Bastion of Remembrance", "Gray Ogre", "Day of Judgment"]);
    let bastion = s.force_permanent_on_battlefield(0, "Bastion of Remembrance");
    let victims = [
        bastion,
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
        s.force_permanent_on_battlefield(1, "Gray Ogre"),
    ]
    .map(|id| card_of(&s, id));
    let wrath = crate::support::game::move_to_hand(&mut s, "Day of Judgment");
    s.game_mut().state[wrath].spell_effects = vec![Effect::destroy(ObjectSelector::each(
        ObjectClause::permanent(CardPredicate::nonland()),
    ))]
    .into();
    crate::support::play::cast_card(&mut s, wrath);
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(victims
        .into_iter()
        .all(|id| zone_of(&s, id) == Some(ZoneType::Graveyard)));
    s.assert_life(0, 22);
    s.assert_life(1, 18);
}

#[test]
fn bastion_cannot_drain_before_lethal_damage_ends_the_game() {
    use managym::state::{
        ability::{Effect, ObjectClause, ObjectSelector},
        predicate::CardPredicate,
    };
    for life in [2, 3] {
        let mut s = five_color_setup(&["Bastion of Remembrance", "Gray Ogre", "Pyroclasm"]);
        s.force_permanent_on_battlefield(0, "Bastion of Remembrance");
        let creature = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let ogre = card_of(&s, creature);
        s.game_mut().scenario_set_life(PlayerId(0), life);
        let damage = crate::support::game::move_to_hand(&mut s, "Pyroclasm");
        s.game_mut().state[damage].spell_effects = vec![Effect::Simultaneously {
            effects: vec![
                Effect::deal_damage(
                    2,
                    ObjectSelector::each(ObjectClause::permanent(CardPredicate::creature())),
                ),
                Effect::deal_damage(2, ObjectSelector::you()),
            ],
        }]
        .into();
        crate::support::play::cast_card(&mut s, damage);
        spend_colorless(&mut s);
        settle(&mut s);
        assert!(s.game().state.events.iter().any(|event| matches!(
            event,
            GameEvent::DamageDealt { target: managym::flow::event::DamageTarget::Permanent(id), amount: 2, .. }
                if *id == creature
        )));
        assert!(s.game().state.stack_objects.is_empty());
        if life > 2 {
            assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
        }
        assert_eq!(s.game().is_game_over(), life == 2);
        s.assert_life(0, if life == 2 { 0 } else { 2 });
        s.assert_life(1, if life == 2 { 20 } else { 19 });
    }
}

/// Kinnan adds one mana of a type a nonland permanent produced, and never
/// for a land (CR 106.12, 605.1b).
#[test]
fn kinnan_doubles_a_mana_creature_but_not_a_land() {
    let mut s = five_color_unfunded_setup(&["Kinnan, Bonder Prodigy", "Llanowar Elves", "Forest"]);
    for permanent in s.game_mut().state.permanents.iter_mut().flatten() {
        permanent.tapped = true;
    }
    s.force_permanent_on_battlefield(0, "Kinnan, Bonder Prodigy");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    clear_summoning_sickness(&mut s, elves);
    s.allow_priority_floats();
    assert_eq!(
        s.game().producible_mana(PlayerId(0)),
        managym::state::mana::Mana::parse("GGG")
    );
    choose(
        &mut s,
        |a| matches!(a, Action::TapForMana { permanent, .. } if *permanent == forest),
    );
    assert_eq!(
        s.game().state.players[0].mana_pool,
        managym::state::mana::Mana::parse("G")
    );
    choose(
        &mut s,
        |a| matches!(a, Action::TapForMana { permanent, .. } if *permanent == elves),
    );
    assert_eq!(
        s.game().state.players[0].mana_pool,
        managym::state::mana::Mana::parse("GGG")
    );
}

/// Kinnan's activation looks at five cards, offers only non-Human creatures,
/// and sends the other four to the bottom of the library.
#[test]
fn kinnan_puts_a_non_human_creature_from_the_top_five_onto_the_battlefield() {
    use crate::support::game::pin_top;

    let mut s = five_color_unfunded_setup(&[
        "Kinnan, Bonder Prodigy",
        "Gray Ogre",
        "Llanowar Elves",
        "Opt",
        "Forest",
        "Island",
        "Plains",
    ]);
    let kinnan = s.force_permanent_on_battlefield(0, "Kinnan, Bonder Prodigy");
    let top = pin_top(
        &mut s,
        &[
            "Opt",
            "Gray Ogre",
            "Kinnan, Bonder Prodigy",
            "Llanowar Elves",
            "Forest",
            "Island",
        ],
    );
    s.set_player_mana_pool(0, "5GU");
    activate(&mut s, kinnan, 0);
    resolve_top(&mut s);
    let offered = offered_cards(&s);
    assert_eq!(
        offered.len(),
        2,
        "only the non-Human creatures: {offered:?}"
    );
    assert!(offered.contains(&top[1]) && offered.contains(&top[3]));
    select_card(&mut s, top[1]);
    settle(&mut s);
    assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Battlefield));
    for unchosen in [top[0], top[2], top[3], top[4]] {
        assert_eq!(zone_of(&s, unchosen), Some(ZoneType::Library));
    }
    assert_eq!(zone_of(&s, top[5]), Some(ZoneType::Library));
    assert_eq!(library_top(&s, 0), top[5]);
}

/// Kinnan also doubles a Treasure's mana, which is sacrificed as it is tapped
/// (CR 106.12): the second mana matches the color the Treasure produced.
#[test]
fn kinnan_doubles_a_treasure_tap_sacrifice() {
    use crate::support::{inspect::permanent_named, play::settle};
    let mut s = five_color_unfunded_setup(&["Kinnan, Bonder Prodigy"]);
    s.force_permanent_on_battlefield(0, "Kinnan, Bonder Prodigy");
    s.game_mut().create_token("token.treasure", PlayerId(0));
    let treasure = permanent_named(&s, "Treasure Token");
    s.allow_priority_floats();
    s.game_mut().scenario_refresh_priority().unwrap();
    crate::support::play::activate_first(&mut s, treasure);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { .. }));
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Treasure Token")
        .is_empty());
    let pool = &s.game().state.players[0].mana_pool;
    assert_eq!(pool.total(), 2, "one produced, one from Kinnan: {pool:?}");
}

/// Kinnan's extra mana carries none of the tapped source's restriction: a
/// Powerstone's restricted {C} is joined by one unrestricted mana.
#[test]
fn kinnan_adds_unrestricted_mana_to_a_restricted_source() {
    use crate::support::game::five_color_unfunded_setup;
    use managym::state::game_object::PlayerId;
    use managym::state::mana::Color;
    let mut s = five_color_unfunded_setup(&["Kinnan, Bonder Prodigy"]);
    for permanent in s.game_mut().state.permanents.iter_mut().flatten() {
        permanent.tapped = true;
    }
    s.force_permanent_on_battlefield(0, "Kinnan, Bonder Prodigy");
    let stone = s
        .game_mut()
        .create_token("token.powerstone", PlayerId(0))
        .unwrap();
    s.game_mut().state.permanents[stone]
        .as_mut()
        .unwrap()
        .tapped = false;
    s.game_mut().scenario_refresh_priority().unwrap();
    s.allow_priority_floats();
    crate::support::play::activate(&mut s, stone, 0);
    // A mana ability surfaces its single printed mode as a Modal choice.
    s.step_action(0);
    // Kinnan's bonus mana is the tapped permanent's own type: restricted
    // units stay restricted, and Kinnan's extra unit is unrestricted.
    let pool = &s.game().state.players[0].mana_pool;
    assert_eq!(pool.total(), 2);
    assert_eq!(pool.unrestricted_colors()[Color::Colorless as usize], 1);
}

/// Tapping for mana means a mana ability with {T} in its cost: Ramos's
/// counter-removal ability gives Kinnan nothing.
#[test]
fn kinnan_ignores_a_mana_ability_without_the_tap_symbol() {
    use crate::support::game::{five_color_unfunded_setup, set_counters};
    use managym::state::permanent::CounterKind;
    let mut s = five_color_unfunded_setup(&["Kinnan, Bonder Prodigy", "Ramos, Dragon Engine"]);
    s.force_permanent_on_battlefield(0, "Kinnan, Bonder Prodigy");
    let ramos = s.force_permanent_on_battlefield(0, "Ramos, Dragon Engine");
    set_counters(&mut s, ramos, CounterKind::PlusOnePlusOne, 5);
    s.allow_priority_floats();
    crate::support::play::activate(&mut s, ramos, 0);
    s.step_action(0);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 10);
}

/// Sol Ring's two {C} count as one produced type: Kinnan adds exactly one
/// more {C}, not one per unit (CR 106.12, 605.1b).
#[test]
fn kinnan_adds_one_mana_for_a_sol_ring_tap() {
    use crate::support::game::five_color_unfunded_setup;
    use managym::state::game_object::PlayerId;
    use managym::state::mana::Color;
    let mut s = five_color_unfunded_setup(&["Kinnan, Bonder Prodigy", "Sol Ring"]);
    for permanent in s.game_mut().state.permanents.iter_mut().flatten() {
        permanent.tapped = true;
    }
    s.force_permanent_on_battlefield(0, "Kinnan, Bonder Prodigy");
    let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
    s.game_mut().state.permanents[ring].as_mut().unwrap().tapped = false;
    s.allow_priority_floats();
    choose(
        &mut s,
        |a| matches!(a, Action::TapForMana { permanent, .. } if *permanent == ring),
    );
    let pool = &s.game().state.players[PlayerId(0).0 as usize].mana_pool;
    assert_eq!(pool.total(), 3, "{{C}}{{C}} plus Kinnan's one: {pool:?}");
    assert_eq!(pool.unrestricted_colors()[Color::Colorless as usize], 3);
}

/// 2020-04-17 rulings: the power check happens only as the ability is
/// activated.
#[test]
fn bonders_enclave_checks_power_only_on_activation() {
    use crate::support::{
        game::{five_color_setup, move_card},
        inspect::{card_of, hand},
        play::{activate, offers_ability, settle, spend_colorless},
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Bonders' Enclave", "Serra Angel", "Gray Ogre"]);
    let enclave = s.force_permanent_on_battlefield(0, "Bonders' Enclave");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "3");
    assert!(!offers_ability(&mut s, enclave, 0));
    let angel = s.force_permanent_on_battlefield(0, "Serra Angel");
    let angel = card_of(&s, angel);
    let before = hand(&s, 0).len();
    activate(&mut s, enclave, 0);
    spend_colorless(&mut s);
    move_card(&mut s, angel, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 1);
}

#[test]
fn ruinous_ultimatum_spares_your_board_and_every_land() {
    let mut s = five_color_setup(&["Ruinous Ultimatum", "Gray Ogre", "Sol Ring"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Sol Ring");
    let forest = s.force_permanent_on_battlefield(1, "Forest");
    play_and_settle(&mut s, "Ruinous Ultimatum");
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    assert!(s.battlefield_permanents_named(1, "Sol Ring").is_empty());
    assert!(s.game().state.permanents[forest].is_some());
}

#[test]
fn inspired_ultimatum_gains_burns_and_draws() {
    let mut s = five_color_setup(&["Inspired Ultimatum"]);
    cast(&mut s, "Inspired Ultimatum");
    let before = library(&s, 0).len();
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!((s.life(0), s.life(1)), (25, 15));
    let after = library(&s, 0).len();
    assert_eq!(before - after, 5);
}

#[test]
fn eerie_ultimatum_returns_one_permanent_card_of_each_name() {
    let mut s = five_color_setup(&["Eerie Ultimatum", "Gray Ogre", "Gray Ogre", "Sol Ring"]);
    let first = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let second = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let ring = plant_in_graveyard(&mut s, 0, "Sol Ring");
    cast(&mut s, "Eerie Ultimatum");
    resolve_top(&mut s);
    select_card(&mut s, first);
    assert!(!offered_cards(&s).contains(&second));
    select_card(&mut s, ring);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
    assert_eq!(s.battlefield_permanents_named(0, "Sol Ring").len(), 1);
}

#[test]
fn emergent_ultimatum_shuffles_the_opponents_pick_and_casts_the_rest_free() {
    let mut s = five_color_setup(&[
        "Emergent Ultimatum",
        "Gray Ogre",
        "Divination",
        "Llanowar Elves",
    ]);
    let found: Vec<_> = ["Gray Ogre", "Divination", "Llanowar Elves"]
        .into_iter()
        .map(|name| library_card(&s, 0, name))
        .collect();
    cast(&mut s, "Emergent Ultimatum");
    resolve_top(&mut s);
    for &card in &found {
        select_card(&mut s, card);
    }
    // The opponent shuffles the Ogre back.
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    let pick = offered_cards(&s)[0];
    select_card(&mut s, pick);
    let mut cast_count = 0;
    for _ in 0..30 {
        if s.action_space().kind == ActionSpaceKind::Priority {
            if s.game().state.stack_objects.is_empty() {
                break;
            }
            s.pass_priority();
            continue;
        }
        let cast = s
            .action_space()
            .actions
            .iter()
            .position(|action| !matches!(action, Action::Decline { .. }));
        cast_count += 1;
        s.step_action(cast.unwrap_or(0));
    }
    assert!(cast_count >= 2);
}

#[test]
fn genesis_ultimatum_deploys_permanents_and_draws_the_rest() {
    use crate::support::game::pin_top;
    let mut s = five_color_setup(&["Genesis Ultimatum", "Gray Ogre", "Divination"]);
    let top = pin_top(&mut s, &["Gray Ogre", "Divination"]);
    cast(&mut s, "Genesis Ultimatum");
    resolve_top(&mut s);
    assert!(!offered_cards(&s).contains(&top[1]));
    select_card(&mut s, top[0]);
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
    assert_eq!(zone_of(&s, now(&s, top[1])), Some(ZoneType::Hand));
}

/// Only monocolored cards can be found (CR 105.2a), and a lone find is the
/// opponent's pick: it shuffles back and nothing is cast.
#[test]
fn emergent_ultimatum_with_one_card_found_casts_nothing() {
    let mut s = five_color_setup(&[
        "Emergent Ultimatum",
        "Gray Ogre",
        "Sol Ring",
        "Kotis, the Fangkeeper",
    ]);
    let gold = library_card(&s, 0, "Kotis, the Fangkeeper");
    let ogre = library_card(&s, 0, "Gray Ogre");
    let ring = library_card(&s, 0, "Sol Ring");
    let ultimatum = cast(&mut s, "Emergent Ultimatum");
    resolve_top(&mut s);
    assert!(!offered_cards(&s).contains(&ring));
    assert!(!offered_cards(&s).contains(&gold));
    // The Ogre is the only monocolored card, so the search ends with it and
    // the opponent has one card to pick.
    select_card(&mut s, ogre);
    if s.action_space().player == Some(PlayerId(1)) {
        let pick = offered_cards(&s)[0];
        select_card(&mut s, pick);
    }
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, ogre)), Some(ZoneType::Library));
    assert_eq!(zone_of(&s, now(&s, ultimatum)), Some(ZoneType::Exile));
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
}

/// "The rest into your hand": an Aura with nothing it can enchant can't enter
/// (CR 303.4g), so it is part of the rest.
#[test]
fn genesis_ultimatum_draws_an_aura_with_nothing_to_enchant() {
    use crate::support::game::pin_top;
    let mut s = five_color_setup(&["Genesis Ultimatum", "Rancor"]);
    let aura = pin_top(&mut s, &["Rancor"])[0];
    cast(&mut s, "Genesis Ultimatum");
    resolve_top(&mut s);
    select_card(&mut s, aura);
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, aura)), Some(ZoneType::Hand));
}

/// Eerie Ultimatum rulings: one card alone may be returned, and it enters as
/// the spell resolves with no priority after the choice.
#[test]
fn eerie_ultimatum_may_return_just_one_card() {
    let mut s = five_color_setup(&["Eerie Ultimatum", "Gray Ogre", "Sol Ring"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let ring = plant_in_graveyard(&mut s, 0, "Sol Ring");
    cast(&mut s, "Eerie Ultimatum");
    resolve_top(&mut s);
    select_card(&mut s, ogre);
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
    assert_eq!(zone_of(&s, now(&s, ring)), Some(ZoneType::Graveyard));
}

/// Spells cast while Emergent Ultimatum resolves may target it, though it has
/// left the stack by the time they resolve.
#[test]
fn emergent_ultimatum_can_be_targeted_by_the_spells_it_casts() {
    let mut s = five_color_setup(&["Emergent Ultimatum", "Counterspell", "Gray Ogre"]);
    let counter = library_card(&s, 0, "Counterspell");
    let ogre = library_card(&s, 0, "Gray Ogre");
    let ultimatum = cast(&mut s, "Emergent Ultimatum");
    resolve_top(&mut s);
    select_card(&mut s, counter);
    select_card(&mut s, ogre);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    // The opponent shuffles the Ogre back.
    let pick = offered_cards(&s)
        .into_iter()
        .find(|&card| s.game().state[card].name == "Gray Ogre")
        .unwrap();
    select_card(&mut s, pick);
    let card = now(&s, counter);
    select_card(&mut s, card);
    let target = Target::StackSpell(now(&s, ultimatum));
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(offered_targets(&s).contains(&target));
        assert!(s.choose_target(target));
    }
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, counter)), Some(ZoneType::Graveyard));
    // Ultimatum exiled itself first, so Counterspell's target was gone.
    assert_eq!(zone_of(&s, now(&s, ultimatum)), Some(ZoneType::Exile));
}

/// "You may": every permanent card can be left for the hand.
#[test]
fn genesis_ultimatum_may_deploy_nothing() {
    use crate::support::game::pin_top;
    let mut s = five_color_setup(&["Genesis Ultimatum", "Gray Ogre"]);
    let ogre = pin_top(&mut s, &["Gray Ogre"])[0];
    cast(&mut s, "Genesis Ultimatum");
    resolve_top(&mut s);
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
    assert_eq!(zone_of(&s, now(&s, ogre)), Some(ZoneType::Hand));
}

/// Enters triggers wait until Genesis Ultimatum has exiled itself.
#[test]
fn genesis_ultimatum_is_exiled_before_enters_triggers_are_stacked() {
    use crate::support::game::pin_top;
    let mut s = five_color_setup(&["Genesis Ultimatum", "Wall of Omens"]);
    let wall = pin_top(&mut s, &["Wall of Omens"])[0];
    let genesis = cast(&mut s, "Genesis Ultimatum");
    resolve_top(&mut s);
    select_card(&mut s, wall);
    if offer_labels(&s)
        .iter()
        .any(|label| label.starts_with("Decline"))
    {
        choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    }
    assert_eq!(zone_of(&s, now(&s, genesis)), Some(ZoneType::Exile));
    assert_eq!(s.game().state.stack_objects.len(), 1);
}

/// An Aura put onto the battlefield picks its host without targeting, so
/// hexproof does not protect it.
#[test]
fn genesis_ultimatum_attaches_an_aura_to_a_hexproof_creature() {
    use crate::support::game::pin_top;
    let mut s = five_color_setup(&["Genesis Ultimatum", "Rancor", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::AddKeywords(Keywords::of(&[Keyword::Hexproof])),
    );
    let aura = pin_top(&mut s, &["Rancor"])[0];
    cast(&mut s, "Genesis Ultimatum");
    resolve_top(&mut s);
    select_card(&mut s, aura);
    for _ in 0..3 {
        let host = s
            .action_space()
            .actions
            .iter()
            .position(|action| !matches!(action, Action::Decline { .. }));
        if s.action_space().kind == ActionSpaceKind::Priority {
            break;
        }
        s.step_action(host.unwrap_or(0));
    }
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, aura)), Some(ZoneType::Battlefield));
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 2));
}

/// Inspired Ultimatum: you may be the player who gains life, one illegal
/// target leaves the rest, and with both illegal nothing happens.
#[test]
fn inspired_ultimatum_resolves_unless_every_target_is_illegal() {
    for both in [false, true] {
        let mut s = five_color_setup(&["Inspired Ultimatum", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        cast(&mut s, "Inspired Ultimatum");
        let before = library(&s, 0).len();
        let gainer = PlayerId(usize::from(both));
        assert!(s.choose_target(Target::Player(gainer)));
        assert!(s.choose_target(Target::Permanent(ogre)));
        if both {
            player_effect(&mut s, 1, Modification::Hexproof, EffectDuration::EndOfTurn);
        }
        let card = card_of(&s, ogre);
        move_card(&mut s, card, ZoneType::Graveyard);
        settle(&mut s);
        let drawn = before - library(&s, 0).len();
        if both {
            assert_eq!((s.life(1), drawn), (20, 0));
        } else {
            assert_eq!((s.life(0), drawn), (25, 5));
        }
    }
}

/// Reconnaissance Mission: cycling {2} draws a card from hand.
#[test]
fn reconnaissance_mission_cycles_for_two() {
    use crate::support::{game::force_new_card_in_hand, play::choose};
    use managym::{agent::action::Action, state::zone::ZoneType};

    let mut s = five_color_unfunded_setup(&["Reconnaissance Mission", "Forest"]);
    let card = force_new_card_in_hand(&mut s, 0, "Reconnaissance Mission");
    s.set_player_mana_pool(0, "2");
    s.game_mut().scenario_refresh_priority().unwrap();
    let hand = s.zone_size(0, ZoneType::Hand);
    choose(
        &mut s,
        |a| matches!(a, Action::ActivateCardAbility { object, .. } if *object == card),
    );
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

/// Extinction Event exiles every creature with the chosen mana-value parity;
/// zero counts as even.
#[test]
fn extinction_event_exiles_the_chosen_parity() {
    use crate::support::play::choose_entry_value;
    let mut s = five_color_setup(&["Extinction Event", "Gray Ogre", "Hill Giant", "Mountain"]);
    let odd = s.force_permanent_on_battlefield(0, "Gray Ogre"); // mana value 3
    let even = s.force_permanent_on_battlefield(1, "Hill Giant"); // mana value 4
    cast(&mut s, "Extinction Event");
    crate::support::play::spend_colorless(&mut s);
    s.pass_priority();
    s.pass_priority();
    choose_entry_value(&mut s, "odd");
    settle(&mut s);
    assert!(s.game().state.permanents[odd].is_none());
    assert!(s.game().state.permanents[even].is_some());
    assert_eq!(s.zone_size(0, ZoneType::Exile), 1);
}

/// A token that is not a copy has mana value 0, so it counts as even and
/// Extinction Event exiles it only when "even" is chosen (CR 202.3b).
#[test]
fn extinction_event_treats_a_noncopy_token_as_mana_value_zero() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{cast_card, choose_entry_value, settle},
    };
    let mut s = five_color_setup(&["Extinction Event", "Dragon Fodder", "Gray Ogre", "Mountain"]);
    s.set_player_mana_pool(0, "1R");
    let fodder = force_new_card_in_hand(&mut s, 0, "Dragon Fodder");
    cast_card(&mut s, fodder);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Goblin Token").len(), 2);
    let odd = s.force_permanent_on_battlefield(1, "Gray Ogre"); // mana value 3
    let event = force_new_card_in_hand(&mut s, 0, "Extinction Event");
    s.set_player_mana_pool(0, "3BB");
    cast_card(&mut s, event);
    crate::support::play::spend_colorless(&mut s);
    s.pass_priority();
    s.pass_priority();
    choose_entry_value(&mut s, "even");
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Goblin Token").is_empty());
    assert!(s.game().state.permanents[odd].is_some());
}

/// Reconnaissance Mission triggers once per creature that deals combat damage
/// to a player, and each resolution asks again whether to draw.
#[test]
fn reconnaissance_mission_triggers_per_creature_and_the_draw_is_optional_each_time() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::hand,
        play::{attack_with_group, choose_mode},
    };
    use managym::agent::action::ActionSpaceKind;

    let mut s = five_color_setup(&["Reconnaissance Mission", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Reconnaissance Mission");
    let ogres = [
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
    ];
    for ogre in ogres {
        clear_summoning_sickness(&mut s, ogre);
    }
    for _ in 0..4 {
        if s.action_space().kind == ActionSpaceKind::DeclareAttacker {
            break;
        }
        s.pass_priority();
    }
    attack_with_group(&mut s, &ogres);
    let before = hand(&s, 0).len();
    let mut asked = Vec::new();
    for _ in 0..40 {
        if s.action_space().kind == ActionSpaceKind::Modal {
            // Draw the first time, decline the second.
            let take = asked.is_empty();
            asked.push(take);
            choose_mode(&mut s, usize::from(!take));
        } else if s.action_space().kind == ActionSpaceKind::OrderTriggers {
            s.step_action(0);
        } else if s.life(1) < 20 && asked.len() == 2 {
            break;
        } else {
            s.pass_priority();
        }
    }
    assert_eq!(asked, [true, false], "one optional draw per creature");
    s.assert_life(1, 16);
    assert_eq!(hand(&s, 0).len(), before + 1);
}

/// Winota triggers for each attacking non-Human, not for a Human attacker;
/// the Human found among the top six enters tapped and attacking with
/// indestructible, and the other five go to the bottom.
#[test]
fn winota_puts_a_human_from_the_top_six_onto_the_battlefield_attacking() {
    use crate::support::play::{attack_with, select_card};
    use managym::flow::turn::StepKind;
    use managym::state::{card::Keyword, zone::ZoneType};

    let mut s = five_color_setup(&[
        "Winota, Joiner of Forces",
        "Gray Ogre",
        "Tymna the Weaver",
        "Craw Wurm",
    ]);
    let winota = s.force_permanent_on_battlefield(0, "Winota, Joiner of Forces");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, winota);
    clear_summoning_sickness(&mut s, ogre);
    let pinned = crate::support::game::pin_top(&mut s, &["Craw Wurm", "Tymna the Weaver"]);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    for _ in 0..4 {
        if !offered_cards(&s).is_empty() {
            break;
        }
        s.pass_priority();
    }
    let offered = offered_cards(&s);
    assert_eq!(
        offered,
        vec![now(&s, pinned[1])],
        "only the Human is offered"
    );
    select_card(&mut s, offered[0]);
    assert_eq!(zone_of(&s, pinned[0]), Some(ZoneType::Library));
    let tymna = permanent_named(&s, "Tymna the Weaver");
    assert!(tapped(&s, tymna));
    assert!(keywords(&s, tymna).has(Keyword::Indestructible));
}

#[test]
fn winota_ignores_a_human_attacker() {
    use crate::support::play::attack_with;
    use managym::flow::turn::StepKind;

    let mut s = five_color_setup(&["Winota, Joiner of Forces", "Tymna the Weaver"]);
    let winota = s.force_permanent_on_battlefield(0, "Winota, Joiner of Forces");
    clear_summoning_sickness(&mut s, winota);
    let pinned = crate::support::game::pin_top(&mut s, &["Tymna the Weaver"]);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, winota);
    s.pass_priority();
    assert!(offered_cards(&s).is_empty());
    assert_eq!(
        zone_of(&s, pinned[0]),
        Some(managym::state::zone::ZoneType::Library)
    );
}

/// Pass priority until Winota's trigger offers a Human to put onto the battlefield.
fn winota_offer(s: &mut crate::support::game::Scenario) {
    for _ in 0..4 {
        if !offered_cards(s).is_empty() {
            return;
        }
        if s.action_space().kind == managym::agent::action::ActionSpaceKind::Priority {
            s.pass_priority();
        } else {
            s.step_action(0);
        }
    }
    panic!("Winota's trigger offered no card");
}

/// Each attacking non-Human triggers Winota on its own: two Ogres put two
/// Humans onto the battlefield, one per trigger.
#[test]
fn winota_triggers_separately_for_each_attacking_non_human() {
    use crate::support::play::{attack_with_group, select_card};
    use managym::flow::turn::StepKind;

    let mut s = five_color_setup(&[
        "Winota, Joiner of Forces",
        "Gray Ogre",
        "Tymna the Weaver",
        "Adeline, Resplendent Cathar",
    ]);
    s.force_permanent_on_battlefield(0, "Winota, Joiner of Forces");
    let first = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let second = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, first);
    clear_summoning_sickness(&mut s, second);
    let top = crate::support::game::pin_top(&mut s, &["Tymna the Weaver"]);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[first, second]);
    winota_offer(&mut s);
    select_card(&mut s, top[0]);
    let next = crate::support::game::pin_top(&mut s, &["Adeline, Resplendent Cathar"]);
    winota_offer(&mut s);
    select_card(&mut s, next[0]);
    for name in ["Tymna the Weaver", "Adeline, Resplendent Cathar"] {
        assert!(
            tapped(&s, permanent_named(&s, name)),
            "{name} entered attacking"
        );
    }
}

/// The Human's controller chooses whether it attacks the player or a planeswalker.
#[test]
fn winota_human_chooses_which_defender_it_attacks() {
    use crate::support::{
        game::set_counters,
        inspect::offered_targets,
        play::{attack_with, select_card},
    };
    use managym::{
        flow::{combat::AttackTarget, turn::StepKind},
        state::{
            game_object::{PlayerId, Target},
            permanent::CounterKind,
        },
    };

    let mut s = five_color_setup(&[
        "Winota, Joiner of Forces",
        "Gray Ogre",
        "Tymna the Weaver",
        "Ajani Resolute",
    ]);
    s.force_permanent_on_battlefield(0, "Winota, Joiner of Forces");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let walker = s.force_permanent_on_battlefield(1, "Ajani Resolute");
    set_counters(&mut s, walker, CounterKind::Loyalty, 4);
    let walker_object = s.game().permanent_object(walker).unwrap();
    let top = crate::support::game::pin_top(&mut s, &["Tymna the Weaver"]);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    winota_offer(&mut s);
    select_card(&mut s, top[0]);
    let offered = offered_targets(&s);
    assert!(offered.contains(&Target::Player(PlayerId(1))));
    assert!(offered.contains(&Target::Permanent(walker)));
    assert!(s.choose_target(Target::Permanent(walker)));
    let human = permanent_named(&s, "Tymna the Weaver");
    assert_eq!(
        s.game().state.combat.as_ref().unwrap().defender(human),
        Some(AttackTarget::Permanent(walker_object))
    );
}

/// Dáin's attack tax applies when attackers are declared; a Human Winota
/// puts onto the battlefield attacking pays nothing (the ruling's Propaganda
/// case: attack restrictions and costs only affect the declaration).
#[test]
fn winota_human_enters_attacking_past_an_attack_tax() {
    use crate::support::play::{attack_with, select_card};
    use managym::{agent::action::ActionSpaceKind, flow::turn::StepKind};

    let mut s = five_color_setup(&[
        "Winota, Joiner of Forces",
        "Gray Ogre",
        "Tymna the Weaver",
        "Dáin, Lord of the Iron Hills",
        "Plains",
    ]);
    s.force_permanent_on_battlefield(0, "Winota, Joiner of Forces");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.force_permanent_on_battlefield(1, "Dáin, Lord of the Iron Hills");
    s.game_mut().state.players[1].enduring_story = true;
    let lands = [
        s.force_permanent_on_battlefield(0, "Plains"),
        s.force_permanent_on_battlefield(0, "Plains"),
    ];
    let top = crate::support::game::pin_top(&mut s, &["Tymna the Weaver"]);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    if s.action_space().kind == ActionSpaceKind::PayOrNot {
        s.step_action(0);
    }
    winota_offer(&mut s);
    select_card(&mut s, top[0]);
    let human = permanent_named(&s, "Tymna the Weaver");
    assert!(s
        .game()
        .state
        .combat
        .as_ref()
        .unwrap()
        .defender(human)
        .is_some());
    let tapped_lands = lands.iter().filter(|&&l| tapped(&s, l)).count();
    assert_eq!(tapped_lands, 1, "only the Ogre's declaration paid the tax");
}
