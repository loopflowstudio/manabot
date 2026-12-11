//! Tests for cards filed in `src/ktk.rs`, in card order.

use crate::support::{
    game::five_color_setup,
    inspect::top_spell,
    play::{cast, settle, spend_colorless, spend_named, tapped_dual_land_pays_either_color},
};
use managym::agent::action::ActionSpaceKind;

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
    state::{card::SpellProfile, game_object::ObjectId, game_object::PlayerId, zone::ZoneType},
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
