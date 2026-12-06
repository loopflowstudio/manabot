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
    for (owner, goblins) in [(0, 4), (1, 2)] {
        let mut s = five_color_setup(&["Anointed Procession", "Dragon Fodder"]);
        s.force_permanent_on_battlefield(owner, "Anointed Procession");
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
