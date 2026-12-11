//! Tests for cards filed in `src/akh.rs`, in card order.
use crate::support::game::{
    five_color_setup, force_new_card_in_hand, move_card, plant_in_graveyard,
};
use crate::support::inspect::permanent_named;
use crate::support::play::{bolt, enter_and_settle, settle};
use managym::state::card::Keyword;
use managym::state::game_object::PlayerId;
use managym::state::zone::ZoneType;

/// Enigma Drake's power counts instant and sorcery cards in its
/// controller's graveyard only, on the battlefield and in hand; its
/// toughness stays the printed 4.
#[test]
fn enigma_drake_counts_instants_and_sorceries_in_your_graveyard() {
    let mut s = five_color_setup(&[
        "Enigma Drake",
        "Stroke of Midnight",
        "Feed the Swarm",
        "Gray Ogre",
    ]);
    let drake = s.force_permanent_on_battlefield(0, "Enigma Drake");
    assert_eq!(s.game().characteristics(drake).pt(), (0, 4));
    plant_in_graveyard(&mut s, 0, "Stroke of Midnight");
    plant_in_graveyard(&mut s, 0, "Feed the Swarm");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    plant_in_graveyard(&mut s, 1, "Stroke of Midnight");
    assert_eq!(s.game().characteristics(drake).pt(), (2, 4));
    let in_hand = force_new_card_in_hand(&mut s, 0, "Enigma Drake");
    assert_eq!(s.game().object_pt(in_hand), (2, 4));
    for zone in [ZoneType::Graveyard, ZoneType::Exile, ZoneType::Library] {
        let current = move_card(&mut s, in_hand, zone);
        assert_eq!(s.game().object_pt(current), (2, 4), "{zone:?}");
    }
}

#[test]
fn regal_caracal_tokens_keep_their_lifelink_after_the_lord_leaves() {
    let mut s = five_color_setup(&["Regal Caracal"]);
    let ordinary = s
        .game_mut()
        .create_token("token.cat_1_1_w", PlayerId(0))
        .unwrap();
    let opponent = s
        .game_mut()
        .create_token("token.cat_1_1_w", PlayerId(1))
        .unwrap();
    let source = enter_and_settle(&mut s, "Regal Caracal");
    let lord = s
        .game()
        .characteristics(permanent_named(&s, "Regal Caracal"));
    assert_eq!(lord.pt(), (3, 3));
    assert!(!lord.keywords.has(Keyword::Lifelink));
    assert!(!s
        .game()
        .characteristics(opponent)
        .keywords
        .has(Keyword::Lifelink));
    let cats = s.battlefield_permanents_named(0, "Cat Token");
    assert_eq!(cats.len(), 3);
    assert!(cats.contains(&ordinary));
    for &cat in &cats {
        let view = s.game().characteristics(cat);
        assert_eq!(view.pt(), (2, 2));
        assert!(view.keywords.has(Keyword::Lifelink));
    }
    move_card(&mut s, source, ZoneType::Graveyard);
    for cat in cats {
        let view = s.game().characteristics(cat);
        assert_eq!(view.pt(), (1, 1));
        assert_eq!(view.keywords.has(Keyword::Lifelink), cat != ordinary);
    }
}

#[test]
fn cr_201_4a_dispossess_names_printed_artifacts() {
    use crate::support::{
        inspect::{now, offered_cards, zone_of},
        play::{cast, choose, choose_mode, resolve_top, select_card},
    };
    use managym::{
        agent::{action::Action, observation::Observation, observation_rows::InputRows},
        cards::content_pack::default_content_pack,
        state::{
            card::CardType,
            effect::{Affected, EffectDuration, Modification},
            game_object::Target,
        },
    };

    let caster = PlayerId(0);
    let opponent = PlayerId(1);
    let mut s = five_color_setup(&["Dispossess", "Sol Ring"]);
    let island = s.force_permanent_on_battlefield(1, "Island");
    let island_object = s.game().permanent_object(island).unwrap();
    s.game_mut().apply_continuous(
        None,
        caster,
        [Affected::Object(island_object)],
        Modification::AddTypes(vec![CardType::Artifact]),
        EffectDuration::Indefinite,
    );
    assert!(s.game().characteristics(island).types.is_artifact());
    let graveyard_ring = plant_in_graveyard(&mut s, 1, "Sol Ring");
    let hand_ring = force_new_card_in_hand(&mut s, 1, "Sol Ring");
    s.set_player_mana_pool(0, "2B");
    cast(&mut s, "Dispossess");
    if s.action_space().actions.iter().any(|a| {
        matches!(a, Action::ChooseTarget { target: Target::Player(player), .. } if *player == opponent)
    }) {
        assert!(s.choose_target(Target::Player(opponent)));
    }
    resolve_top(&mut s);

    let pack = default_content_pack();
    let names = pack.name_candidates();
    let artifacts: Vec<_> = names
        .iter()
        .enumerate()
        .filter(|(_, candidate)| {
            candidate
                .definition
                .is_some_and(|id| pack.definition(id).unwrap().types.is_artifact())
        })
        .map(|(row, _)| row)
        .collect();
    let group = Observation::for_player(s.game(), caster);
    let group_rows = InputRows::read(&group, &Default::default()).unwrap();
    let mut reachable = Vec::new();
    let mut ring = None;
    for (mode, action) in group.action_space.actions.iter().enumerate() {
        let [first, last] = action.name_group.unwrap();
        assert!(action.name_group_artifact_only);
        assert_eq!(
            group_rows.row("name_candidates", mode),
            [0.0, 0.0, (first + 1) as f32, (last + 1) as f32, 1.0]
        );
        let mut branch = s.clone();
        choose_mode(&mut branch, mode);
        let leaf = Observation::for_player(branch.game(), caster);
        let offers = leaf.action_space.actions;
        assert!(offers.len() <= managym::cards::names::NAME_BRANCHING);
        for (choice, action) in offers.iter().enumerate() {
            let row = action.name_index.unwrap();
            assert!((first..=last).contains(&row));
            reachable.push(row);
            if names.get(row).unwrap().name == "Sol Ring" {
                ring = Some((branch.clone(), choice));
            }
        }
    }
    assert_eq!(reachable, artifacts);

    // Sol Ring is outside Standard. Dispossess can name it and can stop
    // before taking even a public match because it says "any number."
    let (mut s, choice) = ring.expect("Sol Ring is a legal name");
    choose_mode(&mut s, choice);
    assert!(offered_cards(&s).contains(&graveyard_ring));
    assert!(offered_cards(&s).contains(&hand_ring));
    let mut none = s.clone();
    choose(&mut none, |a| matches!(a, Action::Decline { .. }));
    assert_eq!(zone_of(&none, graveyard_ring), Some(ZoneType::Graveyard));
    select_card(&mut s, graveyard_ring);
    select_card(&mut s, hand_ring);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert_eq!(zone_of(&s, now(&s, graveyard_ring)), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, now(&s, hand_ring)), Some(ZoneType::Exile));
}

/// Doomed Dissenter leaves a 2/2 black Zombie behind.
#[test]
fn doomed_dissenter_leaves_a_zombie() {
    let mut s = five_color_setup(&["Doomed Dissenter", "Lightning Bolt"]);
    let dissenter = s.force_permanent_on_battlefield(0, "Doomed Dissenter");
    bolt(&mut s, dissenter);
    settle(&mut s);
    let zombies = s.battlefield_permanents_named(0, "Zombie Token");
    assert_eq!(zombies.len(), 1);
    assert_eq!(s.game().characteristics(zombies[0]).pt(), (2, 2));
}

/// Vizier lets its controller cast the top creature card only at that card's
/// own timing: a flash creature, or one granted flash by a static ability, at
/// instant speed; any other creature card waits for a main phase (XMage
/// `VizierOfTheMenagerieTest` flash cases; Whirlwing Stormbrood's Dragon grant
/// stands in for Yeva's green grant, Ambush Wolf for Skylasher).
#[test]
fn vizier_casts_the_top_creature_at_instant_speed_only_with_flash() {
    use crate::support::{
        game::{five_color_unfunded_setup, pin_top},
        inspect::can_cast,
        play::cast_card,
    };
    use managym::flow::turn::StepKind;

    for (top, grant, castable) in [
        ("Shivan Dragon", true, true),
        ("Gray Ogre", true, false),
        ("Ambush Wolf", false, true),
        ("Gray Ogre", false, false),
    ] {
        let mut s = five_color_unfunded_setup(&[
            "Vizier of the Menagerie",
            "Whirlwing Stormbrood",
            "Shivan Dragon",
            "Gray Ogre",
            "Ambush Wolf",
        ]);
        s.force_permanent_on_battlefield(0, "Vizier of the Menagerie");
        if grant {
            s.force_permanent_on_battlefield(0, "Whirlwing Stormbrood");
        }
        let [card] = pin_top(&mut s, &[top]).try_into().unwrap();
        s.set_player_mana_pool(0, "WWWWWW");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(can_cast(&s, card), "{top} at sorcery timing");
        s.advance_to_step(StepKind::BeginningOfCombat);
        s.set_player_mana_pool(0, "WWWWWW");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert_eq!(can_cast(&s, card), castable, "{top}, grant={grant}");
        let mut opponent_turn = s.clone();
        opponent_turn.advance_to_active_step(1, StepKind::Main);
        opponent_turn.set_player_mana_pool(0, "WWWWWW");
        opponent_turn.pass_priority();
        assert_eq!(opponent_turn.action_space().player, Some(PlayerId(0)));
        assert_eq!(
            can_cast(&opponent_turn, card),
            castable,
            "{top} on the opponent's turn"
        );
        if castable {
            cast_card(&mut s, card);
            settle(&mut s);
            assert_eq!(s.battlefield_permanents_named(0, top).len(), 1);
        }
    }
}

/// Mana of any type pays for creature spells only, and only while Vizier is
/// on the battlefield (XMage `testCanCastCreaturesWithAnyMana`,
/// `testCantCastNonCreatureWithAnyMana`, `testCanCastNonCreatureWithCorrectMana`,
/// `testOtherZones`; Raging Goblin and Lightning Bolt stand in for Bloodcrazed
/// Goblin and Banners Raised).
#[test]
fn vizier_spends_any_mana_only_on_creature_spells_from_the_battlefield() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand},
        inspect::can_cast,
        play::cast_card,
    };

    let mut s = five_color_unfunded_setup(&[
        "Vizier of the Menagerie",
        "Raging Goblin",
        "Lightning Bolt",
        "Llanowar Elves",
    ]);
    // Vizier in hand, library and graveyard grants nothing.
    let elves = move_to_hand(&mut s, "Llanowar Elves");
    move_to_hand(&mut s, "Vizier of the Menagerie");
    plant_in_graveyard(&mut s, 0, "Vizier of the Menagerie");
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, elves));

    s.force_permanent_on_battlefield(0, "Vizier of the Menagerie");
    let goblin = move_to_hand(&mut s, "Raging Goblin");
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    s.set_player_mana_pool(0, "G");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, goblin) && can_cast(&s, elves));
    assert!(
        !can_cast(&s, bolt),
        "a noncreature spell needs its own color"
    );
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, bolt));
    s.set_player_mana_pool(0, "G");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, goblin);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Raging Goblin").len(), 1);
}

#[test]
fn vizier_keeps_the_next_library_card_private_until_casting_finishes() {
    use crate::support::{
        game::{five_color_unfunded_setup, pin_top},
        inspect::{can_cast, card_of, library_top, top_spell, zone_of},
        play::{cast_card, select_card},
    };
    use managym::{
        agent::observation::Observation,
        state::{
            ability::Condition, card::AlternativeCost, game_object::ObjectId, mana::ManaCost,
            player::ManaPayment,
        },
    };

    for alternative in [false, true] {
        let mut s = five_color_unfunded_setup(&[
            "Vizier of the Menagerie",
            "Arbiter of Woe",
            "Gray Ogre",
            "Bear Cub",
        ]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.force_permanent_on_battlefield(0, "Vizier of the Menagerie");
        let [arbiter, next] = pin_top(&mut s, &["Arbiter of Woe", "Bear Cub"])
            .try_into()
            .unwrap();
        if alternative {
            // Give the real spell an alternate mana payment. Its printed
            // sacrifice is still owed on either payment path (CR 118.9d).
            s.game_mut().state[arbiter]
                .alternative_costs
                .push(AlternativeCost::pay_mana(
                    ManaCost::parse("{1}{B}"),
                    Condition::YourTurn,
                ));
        }
        let looks = |s: &crate::support::game::Scenario, viewer, card: ObjectId| {
            let obs = Observation::for_player(s.game(), PlayerId(viewer));
            obs.agent_cards
                .iter()
                .chain(&obs.opponent_cards)
                .any(|o| o.zone == ZoneType::Library && o.id == s.game().state[card].id.0 as i32)
        };
        let mut without_priority = s.clone();
        without_priority.pass_priority();
        assert_eq!(without_priority.action_space().player, Some(PlayerId(1)));
        assert!(without_priority.game().state.stack_objects.is_empty());
        assert!(looks(&without_priority, 0, arbiter));
        assert!(!looks(&without_priority, 1, arbiter));

        s.set_player_mana_pool(0, if alternative { "B" } else { "3BB" });
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(!can_cast(&s, arbiter), "mana is still owed");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let spare = s.force_permanent_on_battlefield(0, "Bear Cub");
        let sacrifice = card_of(&s, ogre);
        s.set_player_mana_pool(0, if alternative { "1B" } else { "4BB" });
        cast_card(&mut s, arbiter);
        assert_eq!(library_top(&s, 0), next);
        assert!(!looks(&s, 0, next));
        assert!(!looks(&s, 1, next));
        select_card(&mut s, sacrifice);
        assert_eq!(zone_of(&s, sacrifice), Some(ZoneType::Graveyard));
        assert_eq!(top_spell(&s).spent.total(), if alternative { 2 } else { 6 });
        assert!(looks(&s, 0, next), "cast, not resolution, unlocks the look");
        assert!(!looks(&s, 1, next));
        assert!(s.game().state.permanents[spare].is_some());
    }
}

#[test]
fn vizier_does_not_make_the_library_top_a_card_in_hand() {
    use crate::support::{
        game::{five_color_unfunded_setup, pin_top},
        inspect::{can_activate_card, can_cast, offered_cards},
        play::{cast_card, pass_until},
    };
    use managym::agent::action::ActionSpaceKind;

    let mut s = five_color_unfunded_setup(&[
        "Vizier of the Menagerie",
        "Saber-Tooth Moose-Lion",
        "Burglar Rat",
        "Gray Ogre",
        "Bear Cub",
        "Hill Giant",
    ]);
    s.force_permanent_on_battlefield(0, "Vizier of the Menagerie");
    let rat = crate::support::game::move_from_library(&mut s, 1, "Burglar Rat", ZoneType::Hand);
    for name in ["Gray Ogre", "Bear Cub", "Hill Giant"] {
        crate::support::game::move_to_hand(&mut s, name);
    }
    let lion = pin_top(&mut s, &["Saber-Tooth Moose-Lion"])[0];
    s.set_player_mana_pool(0, "7");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, lion));
    assert!(!can_activate_card(&s, lion));

    s.advance_to_active_step(1, managym::flow::turn::StepKind::Main);
    s.set_player_mana_pool(1, "1B");
    cast_card(&mut s, rat);
    pass_until(&mut s, ActionSpaceKind::Discard);
    assert!(offered_cards(&s).len() >= 2);
    assert!(!offered_cards(&s).contains(&lion));
}

/// Vizier of the Menagerie lets its controller cast the top creature card,
/// but Dryad Arbor is a land and can't be cast (CR 305.9, 601.2), nor does
/// the permission let it be played.
#[test]
fn vizier_cannot_cast_or_play_a_land_creature_from_the_top() {
    use crate::support::{
        game::{five_color_unfunded_setup, pin_top},
        inspect::{can_cast, has_action},
    };
    use managym::agent::action::Action;

    for top in ["Dryad Arbor", "Gray Ogre"] {
        let mut s =
            five_color_unfunded_setup(&["Vizier of the Menagerie", "Dryad Arbor", "Gray Ogre"]);
        s.force_permanent_on_battlefield(0, "Vizier of the Menagerie");
        let [card] = pin_top(&mut s, &[top]).try_into().unwrap();
        s.set_player_mana_pool(0, "GGGGGG");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert_eq!(can_cast(&s, card), top == "Gray Ogre", "{top}");
        assert!(!has_action(
            &s,
            |a| matches!(a, Action::PlayLand { object, .. } if *object == card)
        ));
    }
}

/// Anointed Procession doubles tokens created under its controller's control
/// and leaves the opponent's token creation alone.
#[test]
fn anointed_procession_doubles_only_its_controllers_tokens() {
    use crate::support::play::play_and_settle;
    for (owner, copies, goblins) in [(0, 1, 4), (0, 2, 8), (0, 3, 16), (1, 1, 2)] {
        let mut s = five_color_setup(&["Anointed Procession", "Dragon Fodder"]);
        for _ in 0..copies {
            s.force_permanent_on_battlefield(owner, "Anointed Procession");
        }
        play_and_settle(&mut s, "Dragon Fodder");
        crate::assert_creature_tokens(
            &s,
            "Goblin",
            goblins,
            (1, 1),
            &[managym::state::mana::Color::Red],
            &[],
        );
    }
}

#[test]
fn anointed_procession_doubles_each_kind_in_one_entry_batch() {
    use crate::support::{
        inspect::{counters, keywords},
        play::{cast, spend_colorless, target_opponent},
    };

    for copies in 0..=1 {
        let mut s = five_color_setup(&[
            "Anointed Procession",
            "Face Yourself",
            "Good-Fortune Unicorn",
            "Gray Ogre",
        ]);
        for _ in 0..copies {
            s.force_permanent_on_battlefield(0, "Anointed Procession");
        }
        s.force_permanent_on_battlefield(1, "Good-Fortune Unicorn");
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        cast(&mut s, "Face Yourself");
        target_opponent(&mut s);
        spend_colorless(&mut s);
        settle(&mut s);

        for (name, expected_counters) in [
            ("Good-Fortune Unicorn", (1 << copies) - 1),
            ("Gray Ogre", 1 << copies),
        ] {
            let tokens = s.battlefield_permanents_named(0, name);
            assert_eq!(tokens.len(), 1 << copies, "{name}");
            let view = s.game().characteristics(tokens[0]);
            for token in tokens {
                assert_eq!(s.game().characteristics(token), view);
                assert!(keywords(&s, token).has(Keyword::Haste));
                // Every Unicorn can see every other member of the batch enter.
                assert_eq!(counters(&s, token), expected_counters);
            }
        }
    }
}

#[test]
fn regal_caracal_does_not_duplicate_lifelink() {
    let mut s = five_color_setup(&["Regal Caracal"]);
    enter_and_settle(&mut s, "Regal Caracal");
    let attacker = s.battlefield_permanents_named(0, "Cat Token")[0];
    crate::support::cards::assert_one_lifelink_gain(&mut s, attacker, 2);
}

/// Indestructible, and {5} makes any five colors, all at once.
#[test]
fn cascading_cataracts_survives_and_filters_into_five_mana() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::can_cast,
        play::{cast_card, settle},
    };
    use managym::state::{card::Keyword, player::ManaPayment};

    let mut s = five_color_unfunded_setup(&["Cascading Cataracts", "Sliver Overlord"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let land = s.force_permanent_on_battlefield(0, "Cascading Cataracts");
    assert!(s
        .game()
        .characteristics(land)
        .keywords
        .has(Keyword::Indestructible));
    let overlord = force_new_card_in_hand(&mut s, 0, "Sliver Overlord");
    s.set_player_mana_pool(0, "4");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, overlord), "{{4}} cannot pay the {{5}}");
    s.set_player_mana_pool(0, "5");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, overlord));
    cast_card(&mut s, overlord);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Sliver Overlord").len(),
        1
    );
}
