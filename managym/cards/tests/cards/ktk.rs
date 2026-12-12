//! Tests for cards filed in `src/ktk.rs`, in card order.

use crate::support::{
    game::{five_color_setup, force_new_card_in_hand, until_end_of_turn},
    inspect::{offered_cards, top_spell},
    play::{
        attack_with, cast, cast_card, select_card, settle, spend_colorless, spend_named,
        tapped_dual_land_pays_either_color,
    },
};
use managym::agent::action::ActionSpaceKind;
use managym::state::{
    card::{Keyword, Keywords},
    effect::Modification,
    game_object::{PermanentId, PlayerId, Target},
};

#[test]
fn prowess_resolves_above_the_noncreature_spell() {
    let mut s = five_color_setup(&["Monastery Swiftspear", "Abandon Attachments"]);
    let swift = s.force_permanent_on_battlefield(0, "Monastery Swiftspear");
    cast(&mut s, "Abandon Attachments");
    spend_named(&mut s, |label| label.starts_with("Spend {U}"));
    spend_colorless(&mut s);
    assert_eq!(top_spell(&s).spent.amounts(), [0, 1, 0, 0, 0, 1]);
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.game().characteristics(swift).power, 2);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);
}

#[test]
fn prowess_ignores_artifact_creatures_and_land_plays() {
    use crate::support::play::play_land;
    let mut s = five_color_setup(&["Monastery Swiftspear", "Juggernaut", "Abandon Attachments"]);
    let swift = s.force_permanent_on_battlefield(0, "Monastery Swiftspear");
    play_land(&mut s, "Mountain");
    assert!(s.game().state.stack_objects.is_empty());
    s.set_player_mana_pool(0, "4");
    cast(&mut s, "Juggernaut");
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);
    assert_eq!(s.game().characteristics(swift).pt(), (1, 2));

    s.set_player_mana_pool(0, "1U");
    cast(&mut s, "Abandon Attachments");
    settle(&mut s);
    assert_eq!(s.game().characteristics(swift).pt(), (2, 3));
}

#[test]
fn prowess_still_resolves_if_the_noncreature_spell_is_countered() {
    use crate::support::cards::counter_pending_spell;
    let mut s = five_color_setup(&[
        "Monastery Swiftspear",
        "Abandon Attachments",
        "Counterspell",
    ]);
    let swift = s.force_permanent_on_battlefield(0, "Monastery Swiftspear");
    s.set_player_mana_pool(0, "1U");
    let spell = cast(&mut s, "Abandon Attachments");
    s.set_player_mana_pool(1, "UU");
    counter_pending_spell(&mut s, spell, 1);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert_eq!(s.game().characteristics(swift).pt(), (1, 2));
    settle(&mut s);
    assert_eq!(s.game().characteristics(swift).pt(), (2, 3));
}

/// The ten gain-lands enter tapped, gain 1 life as they enter and pay either
/// of their two colors, and no other.
#[test]
fn gain_lands_enter_tapped_gain_one_life_and_supply_either_color() {
    let lands = [
        ("Bloodfell Caves", "BR"),
        ("Blossoming Sands", "GW"),
        ("Dismal Backwater", "UB"),
        ("Jungle Hollow", "BG"),
        ("Rugged Highlands", "RG"),
        ("Scoured Barrens", "WB"),
        ("Swiftwater Cliffs", "UR"),
        ("Thornwood Falls", "GU"),
        ("Tranquil Cove", "WU"),
        ("Wind-Scarred Crag", "RW"),
    ];
    for (name, colors) in lands {
        tapped_dual_land_pays_either_color(name, colors, |s, _| {
            settle(s);
            s.assert_life(0, 21);
        });
    }
}

/// The clan tri-lands enter tapped and pay any one of their three colors.
#[test]
fn tri_lands_enter_tapped_and_supply_any_of_three_colors() {
    for (name, colors) in [
        ("Frontier Bivouac", "GUR"),
        ("Opulent Palace", "BGU"),
        ("Sandsteppe Citadel", "WBG"),
    ] {
        crate::support::play::tapped_dual_land_pays_either_color(name, colors, |_, _| {});
    }
}

// Morph (CR 702.37) and face-down spells (CR 708) through Grim Haruspex.
use crate::support::{
    game::Scenario,
    play::{cast_profile, cast_profiles},
};
use managym::{
    agent::{action::Action, observation::Observation},
    flow::event::GameEvent,
    state::{card::SpellProfile, game_object::ObjectId, zone::ZoneType},
    Game,
};

const HARUSPEX: &str = "Grim Haruspex";

fn hand_haruspex(s: &mut Scenario) -> ObjectId {
    crate::support::game::move_to_hand(s, HARUSPEX)
}

/// Cast Haruspex face down for {3} and leave the spell on the stack.
fn cast_face_down(s: &mut Scenario) -> ObjectId {
    let card = hand_haruspex(s);
    s.set_player_mana_pool(0, "3");
    cast_profile(s, card, SpellProfile::FaceDown);
    spend_colorless(s);
    s.game()
        .state
        .stack_objects
        .last()
        .and_then(|item| item.source_object())
        .unwrap()
}

fn face_down_haruspex(s: &mut Scenario) -> managym::state::game_object::PermanentId {
    let spell = cast_face_down(s);
    settle(s);
    let spell = crate::support::inspect::now(s, spell);
    s.game().state.permanent_of(spell).expect("entered")
}

fn turn_up(game: &mut Game) -> Option<usize> {
    game.action_space()
        .unwrap()
        .actions
        .iter()
        .position(|action| matches!(action, Action::TurnFaceUp { .. }))
}

fn turn_face_up(s: &mut Scenario) {
    s.set_player_mana_pool(0, "B");
    s.game_mut().scenario_refresh_priority().unwrap();
    let index = turn_up(s.game_mut()).expect("turn face up offered");
    s.step_action(index);
    while s.action_space().kind == ActionSpaceKind::PayOrNot {
        let pay = s
            .action_space()
            .actions
            .iter()
            .position(|a| matches!(a, Action::PayCost { .. }))
            .expect("a payment");
        s.step_action(pay);
    }
}

#[test]
fn morph_is_castable_face_down_without_the_printed_colors() {
    let mut s = five_color_setup(&["Grim Haruspex"]);
    let card = hand_haruspex(&mut s);
    s.set_player_mana_pool(0, "3");
    assert_eq!(cast_profiles(&mut s, card), [SpellProfile::FaceDown]);
}

#[test]
fn morph_spell_and_permanent_are_nameless_two_twos_with_no_mana_value() {
    let mut s = five_color_setup(&[HARUSPEX]);
    let spell = cast_face_down(&mut s);
    assert_eq!(s.game().state[spell].name, "");
    let observed = Observation::new(s.game(), &[]);
    let row = observed.stack_objects[0].spell.as_ref().unwrap();
    assert_eq!(row.effective_mana_value, 0);
    settle(&mut s);
    let spell = crate::support::inspect::now(&s, spell);
    let permanent = s.game().state.permanent_of(spell).unwrap();
    let view = s.game().characteristics(permanent);
    assert_eq!((view.power, view.toughness), (2, 2));
    assert!(view.colors.is_empty());
    assert!(view.name.is_empty());
}

#[test]
fn morph_turns_face_up_for_its_morph_cost_without_using_the_stack() {
    let mut s = five_color_setup(&[HARUSPEX]);
    let permanent = face_down_haruspex(&mut s);
    turn_face_up(&mut s);
    assert!(s.game().state.stack_objects.is_empty());
    let view = s.game().characteristics(permanent);
    assert_eq!(view.name, HARUSPEX);
    assert_eq!((view.power, view.toughness), (3, 2));
}

#[test]
fn haruspex_draws_only_while_face_up_and_never_for_itself() {
    for face_up in [false, true] {
        let mut s = five_color_setup(&[HARUSPEX, "Gray Ogre", "Day of Judgment"]);
        face_down_haruspex(&mut s);
        if face_up {
            turn_face_up(&mut s);
        }
        s.force_permanent_on_battlefield(0, "Gray Ogre");
        let hand = s.game().state.zones.size(ZoneType::Hand, PlayerId(0));
        s.set_player_mana_pool(0, "2WW");
        cast(&mut s, "Day of Judgment");
        spend_colorless(&mut s);
        settle(&mut s);
        let drawn = s.game().state.zones.size(ZoneType::Hand, PlayerId(0)) - hand;
        assert_eq!(drawn, usize::from(face_up), "face up: {face_up}");
    }
}

#[test]
fn only_its_controller_sees_which_card_a_face_down_spell_is() {
    let mut s = five_color_setup(&[HARUSPEX]);
    let spell = cast_face_down(&mut s);
    let definition = s.game().state[spell].retained_base().0;
    let physical = s.game().state[spell].id.0 as i32;
    let own = Observation::new(s.game(), &[]);
    let row = own.stack_objects[0].spell.as_ref().unwrap();
    assert_eq!(row.registry_key, definition.0 as i32);

    s.pass_priority();
    let theirs = Observation::new(s.game(), &[]);
    let row = theirs.stack_objects[0].spell.as_ref().unwrap();
    assert_eq!(row.registry_key, -1);
    assert_ne!(row.object_id, physical);
    assert!(!theirs.to_json().contains(HARUSPEX));
    assert_eq!(
        theirs.stack_objects[0].description.as_deref(),
        Some("Face-down spell")
    );
}

/// CR 708.9: the game ending reveals face-down spells and permanents.
#[test]
fn the_game_ending_reveals_face_down_spells_and_permanents() {
    for resolved in [false, true] {
        let mut s = five_color_setup(&[HARUSPEX]);
        let spell = cast_face_down(&mut s);
        let definition = s.game().state[spell].retained_base().0;
        if resolved {
            settle(&mut s);
        }
        s.game_mut().take_observation_events();
        s.game_mut().win_game(PlayerId(0));
        let revealed = s.game_mut().take_observation_events().iter().any(|event| {
            matches!(event, GameEvent::CardRevealed { definition: shown, .. }
                if Some(*shown) == definition.catalog_id())
        });
        assert!(revealed, "resolved: {resolved}");
    }
}

/// CR 708.8: turning face up keeps the same permanent, so a spell already
/// targeting it still does, and a face-down spell can't be turned up.
#[test]
fn turning_face_up_keeps_a_spell_targeting_the_permanent() {
    let mut s = five_color_setup(&[HARUSPEX, "Unsummon"]);
    let spell = cast_face_down(&mut s);
    s.set_player_mana_pool(0, "B");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(turn_up(s.game_mut()), None, "a spell can't be turned up");
    settle(&mut s);
    let spell = crate::support::inspect::now(&s, spell);
    let permanent = s.game().state.permanent_of(spell).unwrap();
    s.set_player_mana_pool(0, "U");
    cast(&mut s, "Unsummon");
    assert!(s.choose_target(managym::state::game_object::Target::Permanent(permanent)));
    spend_colorless(&mut s);
    turn_face_up(&mut s);
    assert_eq!(s.game().characteristics(permanent).name, HARUSPEX);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);
    assert!(s.game().state.permanents[permanent].is_none());
}

#[test]
fn bouncing_a_face_down_permanent_reveals_it() {
    let mut s = five_color_setup(&[HARUSPEX, "Unsummon"]);
    let target = face_down_haruspex(&mut s);
    let object = s.game().state.permanents[target].as_ref().unwrap().object;
    let definition = s.game().state[object].retained_base().0;
    s.set_player_mana_pool(0, "U");
    cast(&mut s, "Unsummon");
    assert!(s.choose_target(managym::state::game_object::Target::Permanent(target)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(
        s.game().state.players[0].known_hand.get(&definition),
        Some(&1)
    );
}

#[test]
fn a_sampled_world_backs_a_cast_face_down_object_only_with_a_morph_card() {
    for on_battlefield in [false, true] {
        let mut s = five_color_setup(&[HARUSPEX, "Gray Ogre", "Day of Judgment"]);
        if on_battlefield {
            face_down_haruspex(&mut s);
        } else {
            cast_face_down(&mut s);
        }
        for seed in 0..20 {
            let mut world = s.game().clone();
            world.determinize(PlayerId(1), seed).unwrap();
            let cards: Vec<_> = world
                .state
                .latest_objects()
                .filter(|(_, object)| object.is_face_down())
                .map(|(_, object)| object.retained_base().1.name.clone())
                .collect();
            assert_eq!(cards, [HARUSPEX], "seed {seed}");
        }
    }
}

const PALM: &str = "Deflecting Palm";

/// Give `player` priority with a fresh copy of `name` and cast it.
fn respond(s: &mut Scenario, player: usize, name: &str) -> ObjectId {
    s.advance_until(
        |s| {
            s.action_space().kind == ActionSpaceKind::Priority
                && s.action_space().player == Some(PlayerId(player))
        },
        "no priority".into(),
    );
    let card = force_new_card_in_hand(s, player, name);
    s.set_player_mana_pool(player, "RWRR");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(s, card);
    top_spell(s).object
}

/// Resolve the top spell up to its source choice, then make it.
fn choose_source(s: &mut Scenario, source: ObjectId) {
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::LookAndSelect,
        "no source choice".into(),
    );
    select_card(s, source);
}

/// Player 1's creature attacks and player 0 palms it before damage.
fn palm_the_attacker(s: &mut Scenario, attacker: PermanentId) {
    let source = crate::support::inspect::card_of(s, attacker);
    s.advance_until(
        |s| s.active_player() == 1 && s.action_space().kind == ActionSpaceKind::DeclareAttacker,
        "never attacked".into(),
    );
    attack_with(s, attacker);
    respond(s, 0, PALM);
    choose_source(s, source);
}

#[test]
fn deflecting_palm_turns_a_burn_spell_back_on_its_controller() {
    let mut s = crate::support::game::five_color_setup(&[PALM, "Lightning Bolt"]);
    let bolt = cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    let palm_holder = 1;
    respond(&mut s, palm_holder, PALM);
    choose_source(&mut s, bolt);
    settle(&mut s);
    s.assert_life(1, 20);
    s.assert_life(0, 17);
}

#[test]
fn deflecting_palm_stops_only_the_next_damage_from_a_double_striker() {
    let mut s = crate::support::game::five_color_setup(&[PALM, "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::AddKeywords(Keywords::of(&[Keyword::DoubleStrike])),
    );
    // Granted for the attacking turn as well.
    s.advance_until(|s| s.active_player() == 1, "no turn".into());
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::AddKeywords(Keywords::of(&[Keyword::DoubleStrike])),
    );
    palm_the_attacker(&mut s, ogre);
    s.advance_until(
        |s| s.current_step() == managym::flow::turn::StepKind::EndOfCombat,
        "combat never ended".into(),
    );
    s.assert_life(0, 18);
    s.assert_life(1, 18);
}

#[test]
fn deflecting_palm_offers_every_permanent_without_targeting() {
    let mut s = crate::support::game::five_color_setup(&[PALM, "Gigantic Big Bear"]);
    let scout = s.force_permanent_on_battlefield(1, "Gigantic Big Bear");
    let scout = crate::support::inspect::card_of(&s, scout);
    cast(&mut s, PALM);
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::LookAndSelect,
        "no source choice".into(),
    );
    assert!(offered_cards(&s).contains(&scout), "hexproof is no bar");
}

#[test]
fn deflecting_palm_can_prevent_another_palms_damage() {
    let mut s = crate::support::game::five_color_setup(&[PALM, "Lightning Bolt"]);
    let bolt = cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    let theirs = respond(&mut s, 1, PALM);
    respond(&mut s, 0, PALM);
    // Player 0's Palm resolves first and watches player 1's Palm.
    choose_source(&mut s, theirs);
    choose_source(&mut s, bolt);
    settle(&mut s);
    // Their Palm's 3 damage to player 0 is prevented and sent back.
    s.assert_life(0, 20);
    s.assert_life(1, 17);
}

#[test]
fn deflecting_palm_follows_a_chosen_permanent_spell_onto_the_battlefield() {
    let mut s = crate::support::game::five_color_setup(&[PALM, "Raging Goblin"]);
    s.advance_until(
        |s| s.active_player() == 1 && s.current_step() == managym::flow::turn::StepKind::Main,
        "no turn".into(),
    );
    let goblin = respond(&mut s, 1, "Raging Goblin");
    respond(&mut s, 0, PALM);
    choose_source(&mut s, goblin);
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::DeclareAttacker,
        "never attacked".into(),
    );
    let permanent = s.battlefield_permanents_named(1, "Raging Goblin")[0];
    attack_with(&mut s, permanent);
    s.advance_until(
        |s| s.current_step() == managym::flow::turn::StepKind::EndOfCombat,
        "combat never ended".into(),
    );
    s.assert_life(0, 20);
    s.assert_life(1, 19);
}

#[test]
fn deflecting_palm_expires_with_the_turn() {
    let mut s = five_color_setup(&["Deflecting Palm", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let source = crate::support::inspect::card_of(&s, ogre);
    cast(&mut s, "Deflecting Palm");
    choose_source(&mut s, source);
    settle(&mut s);
    s.advance_until(
        |s| s.active_player() == 1 && s.action_space().kind == ActionSpaceKind::DeclareAttacker,
        "never attacked".into(),
    );
    crate::support::play::attack_with(&mut s, ogre);
    s.advance_until(
        |s| s.current_step() == managym::flow::turn::StepKind::EndOfCombat,
        "combat never ended".into(),
    );
    s.assert_life(0, 18);
    s.assert_life(1, 20);
}

/// Two shields on one source: the player being damaged picks which applies.
#[test]
fn deflecting_palm_shields_let_the_damaged_player_order_them() {
    let mut s = five_color_setup(&["Deflecting Palm", "Lightning Bolt"]);
    let bolt = cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    for _ in 0..2 {
        respond(&mut s, 1, "Deflecting Palm");
        choose_source(&mut s, bolt);
    }
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::Modal,
        "no replacement order".into(),
    );
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert_eq!(s.action_space().actions.len(), 2);
    s.step_action(0);
    settle(&mut s);
    s.assert_life(1, 20);
    s.assert_life(0, 17);
}

#[test]
fn deflecting_palm_names_its_chosen_source_to_both_viewers() {
    let mut s = crate::support::game::five_color_setup(&[PALM, "Lightning Bolt"]);
    let bolt = cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    respond(&mut s, 1, PALM);
    choose_source(&mut s, bolt);
    let observed = Observation::new(s.game(), &[]);
    let shields: Vec<_> = observed
        .agent
        .effects
        .iter()
        .chain(&observed.opponent.effects)
        .filter_map(|effect| effect.description.as_deref())
        .collect();
    assert_eq!(shields.len(), 1);
    assert!(
        shields[0].starts_with("The next time Lightning Bolt would deal damage"),
        "{shields:?}"
    );
}

#[test]
fn disdainful_stroke_only_targets_spells_with_mana_value_four_or_more() {
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Lightning Bolt", "Disdainful Stroke", "Craw Wurm"]);
    s.force_card_in_hand(1, "Disdainful Stroke");
    s.game_mut().scenario_refresh_priority().unwrap();
    let bolt = cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(managym::state::game_object::PlayerId(1))));
    spend_colorless(&mut s);
    s.pass_priority();
    // The opponent holds Stroke, but Bolt has mana value one: no legal target.
    assert!(!crate::support::inspect::can_cast(
        &s,
        crate::support::inspect::find_owned_card_off_battlefield(&s, 1, "Disdainful Stroke")
    ));
    let _ = bolt;
}

#[test]
fn disdainful_stroke_counters_a_spell_with_mana_value_four() {
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Craw Wurm", "Disdainful Stroke"]);
    let wurm = cast(&mut s, "Craw Wurm");
    spend_colorless(&mut s);
    s.force_card_in_hand(1, "Disdainful Stroke");
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    crate::support::play::cast_only(&mut s);
    assert!(s.choose_target(Target::StackSpell(wurm)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(
        crate::support::inspect::zone_of(&s, wurm),
        Some(managym::state::zone::ZoneType::Graveyard)
    );
}

/// Dig Through Time: two of the top seven cards go to hand, the other five
/// to the bottom of the library.
#[test]
fn dig_through_time_takes_two_of_the_top_seven() {
    use crate::support::game::{five_color_unfunded_setup, pin_library_top};
    use crate::support::inspect::zone_of;
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&[
        "Dig Through Time",
        "Forest",
        "Island",
        "Swamp",
        "Mountain",
        "Plains",
    ]);
    let top = pin_library_top(
        &mut s,
        0,
        &[
            "Forest", "Island", "Swamp", "Mountain", "Plains", "Forest", "Island",
        ],
    );
    s.set_player_mana_pool(0, "6UU");
    cast(&mut s, "Dig Through Time");
    spend_colorless(&mut s);
    crate::support::play::resolve_top(&mut s);
    select_card(&mut s, top[1]);
    select_card(&mut s, top[5]);
    settle(&mut s);
    assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, top[5]), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Library));
}

/// Delve pays only the generic {6}: with {U}{U} floating, six graveyard
/// cards fund Dig Through Time and a seventh stays. Delve changes what is
/// paid, not the spell's mana value (CR 702.66a, 202.3).
#[test]
fn dig_through_time_delve_exiles_at_most_its_generic_cost_and_keeps_mana_value() {
    use crate::support::game::{five_color_unfunded_setup, plant_in_graveyard};
    use crate::support::inspect::{can_cast, now};
    use managym::state::{
        payment::{How, Toward},
        player::ManaPayment,
        zone::ZoneType,
    };
    let mut s = five_color_unfunded_setup(&[
        "Dig Through Time",
        "Hill Giant",
        "Gray Ogre",
        "Savannah Lions",
        "Llanowar Elves",
        "Wall of Stone",
        "Forest",
        "Island",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "UU");
    let dig = force_new_card_in_hand(&mut s, 0, "Dig Through Time");
    let names = [
        "Hill Giant",
        "Gray Ogre",
        "Savannah Lions",
        "Llanowar Elves",
        "Wall of Stone",
        "Forest",
        "Island",
    ];
    let graveyard: Vec<_> = names
        .into_iter()
        .map(|name| {
            let card = plant_in_graveyard(&mut s, 0, name);
            now(&s, card)
        })
        .collect();
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, dig));
    cast_card(&mut s, dig);
    for card in &graveyard[..6] {
        select_card(&mut s, *card);
    }
    let spell = top_spell(&s);
    assert_eq!(
        spell.spent.contributed(How::Exiled, Toward::Delve).count(),
        6
    );
    assert_eq!(s.game().state[spell.object].mana_value_with_x(spell.x), 8);
    s.assert_zone_size(0, ZoneType::Graveyard, 1);
}
