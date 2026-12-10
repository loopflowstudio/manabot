#[test]
fn printed_creature_bishops_soldier() {
    use managym::state::card::Keyword;
    crate::printed_creature_combat("Bishop's Soldier", 2, 2, &[Keyword::Lifelink]);
}

#[test]
fn foundations_spell_rivers_rebuke() {
    use crate::support::game::five_color_setup;
    use crate::support::inspect::{card_of, zone_of};
    use crate::support::play::{cast, settle};
    use managym::state::game_object::{PlayerId, Target};
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["River's Rebuke", "Sol Ring", "Island", "Gray Ogre"]);
    let artifact = s.force_permanent_on_battlefield(1, "Sol Ring");
    let land = s.force_permanent_on_battlefield(1, "Island");
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let object = card_of(&s, artifact);
    cast(&mut s, "River's Rebuke");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Hand));
    assert_eq!(s.game().characteristics(mine).pt(), (2, 2));
    assert!(s.game().state.permanents[land].is_some());
}

#[test]
fn foundations_spell_dive_down() {
    use crate::support::game::five_color_setup;
    use crate::support::play::{cast, settle};
    use managym::flow::turn::StepKind;
    use managym::state::card::Keyword;
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Dive Down", "Hill Giant"]);
    let subject = s.force_permanent_on_battlefield(0, "Hill Giant");
    cast(&mut s, "Dive Down");
    assert!(s.choose_target(Target::Permanent(subject)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(subject).pt(), (3, 6));
    assert!(s
        .game()
        .characteristics(subject)
        .keywords
        .has(Keyword::Hexproof));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(subject).pt(), (3, 3));
    assert!(!s
        .game()
        .characteristics(subject)
        .keywords
        .has(Keyword::Hexproof));
}

/// "When this Equipment enters, attach it to target Pirate you control":
/// only the controller's Pirate is offered, and it gets +2/+1; with no
/// Pirate the Cutlass enters unattached.
#[test]
fn foundations_5f_pirate_s_cutlass() {
    use crate::support::{
        game::five_color_setup,
        inspect::{offered_targets, permanent_named},
        play::{enter_until_target, play_and_settle, settle},
    };
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Pirate's Cutlass", "Kitesail Corsair", "Gray Ogre"]);
    let pirate = s.force_permanent_on_battlefield(0, "Kitesail Corsair");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Kitesail Corsair");
    let mut alone = s.clone();
    enter_until_target(&mut s, "Pirate's Cutlass");
    assert_eq!(offered_targets(&s), vec![Target::Permanent(pirate)]);
    assert!(s.choose_target(Target::Permanent(pirate)));
    settle(&mut s);
    let cutlass = permanent_named(&s, "Pirate's Cutlass");
    assert_eq!(
        s.game().state.permanents[cutlass]
            .as_ref()
            .unwrap()
            .attached_object(),
        Some(crate::support::inspect::card_of(&s, pirate))
    );
    assert_eq!(s.game().characteristics(pirate).pt(), (4, 2));

    let card = crate::support::inspect::card_of(&alone, pirate);
    crate::support::game::move_card(&mut alone, card, managym::state::zone::ZoneType::Graveyard);
    play_and_settle(&mut alone, "Pirate's Cutlass");
    let cutlass = permanent_named(&alone, "Pirate's Cutlass");
    assert_eq!(
        alone.game().state.permanents[cutlass]
            .as_ref()
            .unwrap()
            .attached_object(),
        None
    );
}

#[test]
fn entry_choice_sorcerous_spyglass() {
    use crate::support::{
        game::{five_color_setup, move_to_hand},
        inspect::{has_action, permanent_named},
        play::{cast, choose_entry_value, offers_ability, resolve_top, spend_colorless},
    };
    use managym::agent::action::Action;
    let mut s = five_color_setup(&["Sorcerous Spyglass", "Giant Koi", "Llanowar Elves"]);
    let koi = s.force_permanent_on_battlefield(0, "Giant Koi");
    let hand = move_to_hand(&mut s, "Giant Koi");
    let elf = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    crate::support::game::clear_summoning_sickness(&mut s, elf);
    cast(&mut s, "Sorcerous Spyglass");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let mut fork = s.clone();
    choose_entry_value(&mut fork, "Lightning Bolt");
    let glass = permanent_named(&fork, "Sorcerous Spyglass");
    assert_eq!(
        fork.game().state.permanents[glass]
            .as_ref()
            .unwrap()
            .chosen
            .as_deref(),
        Some(&managym::state::permanent::ValueChoice::CardName(
            "Lightning Bolt".into()
        ))
    );
    assert!(offers_ability(&mut fork, koi, 1));
    choose_entry_value(&mut s, "Giant Koi");
    assert!(!offers_ability(&mut s, koi, 1));
    assert!(!has_action(
        &s,
        |a| matches!(a,Action::ActivateCardAbility{object,..} if *object==hand)
    ));
    cast(&mut s, "Sorcerous Spyglass");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Llanowar Elves");
    s.allow_priority_floats();
    assert!(has_action(
        &s,
        |a| matches!(a,Action::TapForMana {permanent,..} if *permanent==elf)
    ));
}

#[test]
fn spyglass_naming_excludes_token_only_names_and_stops_equip_not_entry() {
    use crate::support::{
        game::five_color_setup,
        inspect::{card_of, permanent_named},
        play::{
            cast, choose_entry_value, offers_ability, pass_until, resolve_top, settle,
            spend_colorless,
        },
    };
    use managym::{
        agent::action::ActionSpaceKind,
        flow::decision::Decision,
        state::game_object::{PlayerId, Target},
    };
    let mut s = five_color_setup(&["Sorcerous Spyglass", "Pirate's Cutlass", "Kitesail Corsair"]);
    let pirate = s.force_permanent_on_battlefield(0, "Kitesail Corsair");
    let boulder = s
        .game_mut()
        .create_token("token.ballistic_boulder", PlayerId(0))
        .unwrap();
    let token_name = s.game().characteristics(boulder).name.clone();
    cast(&mut s, "Sorcerous Spyglass");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let Decision::NameCard { names, scope, .. } =
        &s.game().state.suspended_decision.as_ref().unwrap().decision
    else {
        panic!("Spyglass must offer a card name");
    };
    assert_eq!(*scope, names.root());
    assert!(!names.iter().any(|entry| entry.name == token_name));
    choose_entry_value(&mut s, "Pirate's Cutlass");
    cast(&mut s, "Pirate's Cutlass");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(pirate)));
    settle(&mut s);
    let cutlass = permanent_named(&s, "Pirate's Cutlass");
    assert_eq!(
        s.game().state.permanents[cutlass]
            .as_ref()
            .unwrap()
            .attached_object(),
        Some(card_of(&s, pirate))
    );
    assert!(!offers_ability(&mut s, cutlass, 0));
}

#[test]
fn spyglass_stops_nonmana_activation_in_the_graveyard() {
    use crate::support::{
        game::{five_color_setup, move_from_library},
        inspect::has_action,
        play::{cast, choose_entry_value, resolve_top, spend_colorless},
    };
    use managym::{agent::action::Action, state::zone::ZoneType};
    let name = "Merchant of Many Hats";
    let mut s = five_color_setup(&["Sorcerous Spyglass", name]);
    let merchant = move_from_library(&mut s, 0, name, ZoneType::Graveyard);
    let is_recovery =
        |a: &Action| matches!(a, Action::ActivateCardAbility { object, .. } if *object == merchant);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(has_action(&s, is_recovery));
    cast(&mut s, "Sorcerous Spyglass");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose_entry_value(&mut s, name);
    assert!(!has_action(&s, is_recovery));
}

/// Resolve Brought Back to the first of two pending entry choices.
fn spyglass_and_banner_entry() -> crate::support::game::Scenario {
    use crate::support::{
        game::{five_color_setup, move_card},
        inspect::card_of,
        play::{cast, resolve_top},
    };
    use managym::state::{game_object::Target, zone::ZoneType};

    let mut s = five_color_setup(&["Brought Back", "Sorcerous Spyglass", "Heraldic Banner"]);
    let buried = ["Sorcerous Spyglass", "Heraldic Banner"].map(|card| {
        let permanent = s.force_permanent_on_battlefield(0, card);
        let object = card_of(&s, permanent);
        move_card(&mut s, object, ZoneType::Graveyard)
    });
    s.force_card_in_hand(1, "Forest");
    cast(&mut s, "Brought Back");
    for object in buried {
        assert!(s.choose_target(Target::GraveyardCard(object)));
    }
    resolve_top(&mut s);
    s
}

#[test]
fn entry_choice_simultaneous_spyglass_and_banner() {
    use crate::support::{
        inspect::permanent_named,
        play::{choose_entry_value, settle},
    };
    let s = spyglass_and_banner_entry();
    crate::support::inspect::assert_choice_contract(&s);
    for first in [0, 1] {
        let mut fork = s.clone();
        assert_eq!(fork.action_space().actions.len(), 2);
        assert!(fork.game().state.players[1].known_hand.is_empty());
        choose_entry_value(
            &mut fork,
            ["for Sorcerous Spyglass", "for Heraldic Banner"][first],
        );
        assert_eq!(
            fork.game().state.players[1].known_hand.is_empty(),
            first == 1
        );
        for i in [first, 1 - first] {
            assert!(fork
                .battlefield_permanents_named(0, "Heraldic Banner")
                .is_empty());
            assert!(fork
                .battlefield_permanents_named(0, "Sorcerous Spyglass")
                .is_empty());
            choose_entry_value(&mut fork, ["Mountain", "Red"][i]);
        }
        settle(&mut fork);
        for name in ["Heraldic Banner", "Sorcerous Spyglass"] {
            assert!(fork.game().state.permanents[permanent_named(&fork, name)]
                .as_ref()
                .unwrap()
                .chosen
                .is_some());
        }
    }
}

#[test]
fn spyglass_keeps_a_fixture_only_name_in_text_but_not_policy_input() {
    use crate::support::{
        inspect::permanent_named,
        play::{choose_entry_value, settle},
    };
    use managym::{
        agent::{
            observation::Observation,
            observation_encoder::{FactKind, ObservationEncoderConfig},
            observation_layout::fact,
            observation_rows::InputRows,
        },
        cards::tokens::{name_value, TokenKind},
        state::{game_object::PlayerId, permanent::ValueChoice},
    };
    let viewer = PlayerId(0);
    let name = "70,000 Light-Years from Home";
    let mut s = spyglass_and_banner_entry();
    choose_entry_value(&mut s, "for Sorcerous Spyglass");
    s.game_mut().scenario_naming_vocabulary().unwrap();
    choose_entry_value(&mut s, name);

    // Banner's unanswered replacement keeps Spyglass's entry in the batch.
    assert!(s
        .battlefield_permanents_named(0, "Sorcerous Spyglass")
        .is_empty());
    let capture = s.game().capture_decision(viewer, 0).unwrap();
    let entry = [
        (TokenKind::Text as u16, name_value("chosen on entry")),
        (
            TokenKind::Variant as u16,
            name_value("EntryChoice::CardName"),
        ),
        (TokenKind::Null as u16, 0),
    ];
    let frame = capture
        .frames
        .iter()
        .find(|frame| {
            frame
                .effect_execution
                .windows(entry.len())
                .any(|part| part == entry)
        })
        .expect("suspended entry retains the chosen-name variant with a Null payload");
    assert!(frame
        .effect_execution_description
        .as_deref()
        .unwrap()
        .contains(&format!("chosen on entry: {name}")));

    choose_entry_value(&mut s, "Red");
    settle(&mut s);
    let spyglass = permanent_named(&s, "Sorcerous Spyglass");
    let chosen = ValueChoice::CardName(name.into());
    assert_eq!(
        s.game().state.permanents[spyglass]
            .as_ref()
            .unwrap()
            .chosen
            .as_deref(),
        Some(&chosen)
    );
    let obs = Observation::for_player(s.game(), viewer);
    assert!(obs
        .agent_permanents
        .iter()
        .any(|permanent| permanent.chosen.as_ref() == Some(&chosen)));
    let encoded = InputRows::read(&obs, &ObservationEncoderConfig::default()).unwrap();
    assert!(encoded
        .rows("facts")
        .iter()
        .all(|row| row[fact::KIND] != FactKind::ChosenName as u8 as f32));
}

#[test]
fn new_horizons_grants_the_land_two_mana_of_one_color() {
    use crate::support::{
        game::five_color_setup,
        inspect::{counters, permanent_named, tapped},
        play::{activate, cast, choose_mode, pass_until, settle},
    };
    use managym::{agent::action::ActionSpaceKind, state::game_object::Target};
    let mut s = five_color_setup(&["New Horizons", "Gray Ogre", "Leonin Skyhunter"]);
    s.allow_priority_floats();
    let land = s.force_permanent_on_battlefield(0, "Forest");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "2G");
    cast(&mut s, "New Horizons");
    assert!(s.choose_target(Target::Permanent(land)));
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(counters(&s, ogre), 1);
    s.set_player_mana_pool(0, "0");
    activate(&mut s, land, 0);
    choose_mode(&mut s, 0);
    assert!(tapped(&s, land));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 2);
    cast(&mut s, "Leonin Skyhunter");
    settle(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    assert_eq!(
        s.game()
            .characteristics(permanent_named(&s, "Leonin Skyhunter"))
            .pt(),
        (2, 2)
    );
}

#[test]
fn new_horizons_can_be_cast_without_creatures_but_needs_its_land_at_resolution() {
    use crate::support::{
        game::{five_color_setup, move_card},
        inspect::{card_of, counters, zone_of},
        play::{cast, settle, spend_colorless},
    };
    use managym::state::{game_object::Target, zone::ZoneType};
    for illegal in [false, true] {
        let mut s = five_color_setup(&["New Horizons", "Gray Ogre"]);
        let forest = s.force_permanent_on_battlefield(0, "Forest");
        let aura = cast(&mut s, "New Horizons");
        assert!(s.choose_target(Target::Permanent(forest)));
        spend_colorless(&mut s);
        let late = if illegal {
            let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
            let card = card_of(&s, forest);
            move_card(&mut s, card, ZoneType::Hand);
            Some(ogre)
        } else {
            None
        };
        settle(&mut s);
        if let Some(late) = late {
            assert_eq!(counters(&s, late), 0);
        }
        assert_eq!(
            zone_of(&s, aura),
            Some(if illegal {
                ZoneType::Graveyard
            } else {
                ZoneType::Battlefield
            })
        );
    }
}

#[test]
fn crushing_canopy_destroys_a_flier_or_an_enchantment() {
    use crate::support::game::five_color_setup;
    use crate::support::inspect::offered_targets;
    use crate::support::play::{cast, choose_mode, settle, spend_colorless};
    use managym::state::game_object::Target;
    for mode in [0, 1] {
        let mut s = five_color_setup(&[
            "Crushing Canopy",
            "Courier Bat",
            "Gray Ogre",
            "Crawling Infestation",
        ]);
        let bat = s.force_permanent_on_battlefield(1, "Courier Bat");
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let infestation = s.force_permanent_on_battlefield(1, "Crawling Infestation");
        cast(&mut s, "Crushing Canopy");
        choose_mode(&mut s, mode);
        let offered = offered_targets(&s);
        assert!(!offered.contains(&Target::Permanent(ogre)));
        let (hit, missed) = if mode == 0 {
            (bat, infestation)
        } else {
            (infestation, bat)
        };
        assert!(!offered.contains(&Target::Permanent(missed)));
        assert!(s.choose_target(Target::Permanent(hit)));
        spend_colorless(&mut s);
        settle(&mut s);
        assert!(s.game().state.permanents[hit].is_none());
        assert!(s.game().state.permanents[missed].is_some());
    }
}

/// Settle the Wreckage exiles every creature the target player attacks
/// with, including tokens, hexproof attackers (CR 702.11b) and animated lands.
/// The targeted player can decline the search or find fewer basics (CR 701.23b).
#[test]
fn settle_the_wreckage_exiles_attackers_and_offers_that_many_tapped_basics() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, move_card, until_end_of_turn},
        inspect::{
            card_of, library, now, offered_cards, offered_targets, permanent_of, tapped, zone_of,
        },
        play::{
            activate, attack_with_group, cast, choose_mode, command, pass_until, select_card,
            settle,
        },
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
        state::{
            card::{Keyword, Keywords},
            effect::Modification,
            game_object::{PlayerId, Target},
            zone::ZoneType,
        },
    };

    let mut s = five_color_setup(&[
        "Settle the Wreckage",
        "Gray Ogre",
        "Llanowar Elves",
        "Soulstone Sanctuary",
    ]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let token = s
        .game_mut()
        .create_token("token.cat_1_1_w", PlayerId(1))
        .unwrap();
    let home = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    let land = s.force_permanent_on_battlefield(1, "Soulstone Sanctuary");
    let ogre_card = card_of(&s, ogre);
    let home_card = card_of(&s, home);
    let land_card = card_of(&s, land);
    let basics: Vec<_> = library(&s, 1)
        .into_iter()
        .filter(|card| {
            s.game().state[*card]
                .supertypes
                .iter()
                .any(|t| t == "basic")
        })
        .collect();
    assert!(basics.len() > 3);

    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "4");
    activate(&mut s, land, 0);
    settle(&mut s);
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::AddKeywords(Keywords::of(&[Keyword::Hexproof])),
    );
    for creature in [ogre, token, home, land] {
        clear_summoning_sickness(&mut s, creature);
    }
    assert!(s
        .game()
        .characteristics(ogre)
        .keywords
        .has(Keyword::Hexproof));

    for (scarce, find_count) in [(false, 3), (false, 1), (true, 1)] {
        let mut s = s.clone();
        if scarce {
            for &card in &basics[1..] {
                move_card(&mut s, card, ZoneType::Graveyard);
            }
        }
        s.advance_to_active_step(1, StepKind::DeclareAttackers);
        attack_with_group(&mut s, &[ogre, token, land]);
        if s.action_space().player == Some(PlayerId(1)) {
            s.pass_priority();
        }
        s.set_player_mana_pool(0, "2WW");
        cast(&mut s, "Settle the Wreckage");
        let targets = offered_targets(&s);
        assert_eq!(targets.len(), 2);
        assert!(targets
            .iter()
            .all(|target| matches!(target, Target::Player(_))));
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        pass_until(&mut s, ActionSpaceKind::Modal);
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Exile));
        assert!(s.game().state.permanents[token].is_none());
        assert_eq!(zone_of(&s, land_card), Some(ZoneType::Exile));
        assert!(!s.game().state[now(&s, land_card)].types.is_creature());
        assert!(permanent_of(&s, home_card).is_some(), "not attacking");

        if find_count == 3 {
            let order = library(&s, 1);
            let mut decline = s.clone();
            choose_mode(&mut decline, 1);
            settle(&mut decline);
            assert_eq!(library(&decline, 1), order);
        }

        let library_size = library(&s, 1).len();
        choose_mode(&mut s, 0);
        let offered = offered_cards(&s);
        assert_eq!(offered.len(), if scarce { 1 } else { basics.len() });
        let found = &offered[..find_count];
        for &card in found {
            select_card(&mut s, card);
        }
        if !scarce && find_count == 1 {
            command(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        assert_ne!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
        settle(&mut s);
        assert_eq!(library(&s, 1).len(), library_size - find_count);
        for &card in found {
            let land = permanent_of(&s, card).expect("on the battlefield");
            assert!(tapped(&s, land));
            assert_eq!(
                s.game().state.permanents[land].as_ref().unwrap().controller,
                PlayerId(1)
            );
        }
    }
}

#[test]
fn storm_fleet_spy_draws_only_when_you_attacked_this_turn() {
    use crate::support::{
        game::{clear_summoning_sickness, enters_battlefield_with_triggers, five_color_setup},
        play::resolve_everything,
    };
    use managym::{flow::turn::StepKind, state::zone::ZoneType};

    for attacked in [false, true] {
        let mut s = five_color_setup(&["Storm Fleet Spy", "Gray Ogre"]);
        if attacked {
            let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
            clear_summoning_sickness(&mut s, ogre);
            s.advance_to_active_step(0, StepKind::DeclareAttackers);
            s.declare_attack();
        }
        s.advance_to_active_step(0, StepKind::PostcombatMain);
        enters_battlefield_with_triggers(&mut s, 0, "Storm Fleet Spy");
        let hand = s.zone_size(0, ZoneType::Hand);
        resolve_everything(&mut s);
        assert_eq!(s.zone_size(0, ZoneType::Hand), hand + usize::from(attacked));
    }
}

/// Every Treasure its controller sacrifices (here for mana) pumps Captain
/// Lannery Storm; the boost lasts through the turn.
#[test]
fn captain_lannery_storm_gets_plus_one_power_per_treasure_sacrificed() {
    use crate::support::{
        game::five_color_setup,
        inspect::permanent_named,
        play::{activate_first, choose, settle},
    };
    use managym::{agent::action::Action, state::game_object::PlayerId};
    let mut s = five_color_setup(&["Captain Lannery Storm"]);
    s.allow_priority_floats();
    let captain = s.force_permanent_on_battlefield(0, "Captain Lannery Storm");
    assert_eq!(s.game().characteristics(captain).pt(), (2, 2));
    s.game_mut().create_token("token.treasure", PlayerId(0));
    let treasure = permanent_named(&s, "Treasure Token");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate_first(&mut s, treasure);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { .. }));
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Treasure Token")
        .is_empty());
    assert_eq!(s.game().characteristics(captain).pt(), (3, 2));
}

/// Attacking with Captain Lannery Storm creates a Treasure for its controller.
#[test]
fn captain_lannery_storm_attack_trigger_creates_a_treasure() {
    use crate::support::{
        game::five_color_setup,
        play::{attack_with, resolve_top},
    };
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Captain Lannery Storm"]);
    let captain = s.force_permanent_on_battlefield(0, "Captain Lannery Storm");
    crate::support::game::clear_summoning_sickness(&mut s, captain);
    assert!(s
        .battlefield_permanents_named(0, "Treasure Token")
        .is_empty());
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, captain);
    resolve_top(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);
}

/// Treasures sacrificed to cast Lannery don't pump her: she isn't on the
/// battlefield yet.
#[test]
fn captain_lannery_storm_ignores_treasures_sacrificed_to_cast_her() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::permanent_named,
        play::{activate_first, cast, pay_rest, settle},
    };
    use managym::state::game_object::PlayerId;
    let mut s = five_color_unfunded_setup(&["Captain Lannery Storm"]);
    s.allow_priority_floats();
    for _ in 0..4 {
        s.game_mut().create_token("token.treasure", PlayerId(0));
    }
    s.game_mut().scenario_refresh_priority().unwrap();
    for _ in 0..4 {
        let treasure = permanent_named(&s, "Treasure Token");
        activate_first(&mut s, treasure);
        crate::support::play::choose_mode(&mut s, 3);
        s.game_mut().scenario_refresh_priority().unwrap();
    }
    cast(&mut s, "Captain Lannery Storm");
    pay_rest(&mut s);
    settle(&mut s);
    let captain = s.battlefield_permanents_named(0, "Captain Lannery Storm")[0];
    assert_eq!(s.game().characteristics(captain).pt(), (2, 2));
}

/// Lannery triggers on any Treasure sacrifice, not only for mana: the Treasure
/// sacrificed as Deadly Dispute's additional cost still gives +1/+0.
#[test]
fn captain_lannery_storm_pumps_for_a_treasure_sacrificed_as_a_cost() {
    use crate::support::{
        game::{five_color_setup, move_card},
        inspect::{library_card, permanent_named},
        play::{choose, settle},
    };
    use managym::{
        agent::action::Action,
        state::{game_object::PlayerId, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Captain Lannery Storm", "Deadly Dispute"]);
    let captain = s.force_permanent_on_battlefield(0, "Captain Lannery Storm");
    s.game_mut().create_token("token.treasure", PlayerId(0));
    let treasure = permanent_named(&s, "Treasure Token");
    let treasure_card = s.game().state.permanents[treasure].as_ref().unwrap().object;
    s.set_player_mana_pool(0, "BB");
    let dispute = library_card(&s, 0, "Deadly Dispute");
    let dispute = move_card(&mut s, dispute, ZoneType::Hand);
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(
        &mut s,
        |a| matches!(a, Action::CastSpell { object, .. } if *object == dispute),
    );
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == treasure_card),
    );
    settle(&mut s);
    assert!(s.game().state.permanents[treasure].is_none());
    assert_eq!(s.game().characteristics(captain).pt(), (3, 2));
}
