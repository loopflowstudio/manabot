//! Tests for cards filed in `src/lci.rs`, in card order.

use crate::support::{
    game::five_color_setup,
    inspect::observed,
    play::{cast, settle},
};
use crate::support::{
    game::{force_new_card_in_hand, plant_in_graveyard, Scenario},
    inspect::{counters_of, now, permanent_of, tapped},
    play::choose,
};
use managym::state::{
    card::{CardType, Keyword},
    game_object::Target,
    mana::Color,
};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    state::{
        game_object::{ObjectId, PermanentId},
        permanent::CounterKind,
    },
};

/// "Return up to one other target permanent you control to its owner's
/// hand": a land or creature of its controller is offered, never the Pup
/// or an opponent's permanent, and the target may be declined.
#[test]
fn foundations_5f_mischievous_pup() {
    use crate::support::game::five_color_setup;
    use crate::support::inspect::{card_of, offered_targets, permanent_of, zone_of};
    use crate::support::play::{choose, enter_until_target, settle};
    use managym::agent::action::Action;
    use managym::state::game_object::Target;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Mischievous Pup", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let pup = enter_until_target(&mut s, "Mischievous Pup");
    let source = permanent_of(&s, pup).unwrap();
    let offers = offered_targets(&s);
    assert!(offers.contains(&Target::Permanent(ogre)));
    assert!(offers.contains(&Target::Permanent(forest)));
    assert!(!offers.contains(&Target::Permanent(theirs)));
    assert!(!offers.contains(&Target::Permanent(source)));
    let mut declined = s.clone();
    choose(&mut declined, |a| matches!(a, Action::Decline { .. }));
    settle(&mut declined);
    assert!(declined.game().state.permanents[ogre].is_some());
    let card = card_of(&s, ogre);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
    assert!(s
        .game()
        .characteristics(source)
        .keywords
        .has(managym::state::card::Keyword::Flash));
}

/// Eaten by Piranhas on Juggernaut: a black 1/1 Skeleton creature with no
/// abilities that keeps its name; removing the Aura restores it.
#[test]
fn foundations_5f_eaten_by_piranhas() {
    crate::assert_sets_juggernaut_characteristics(
        "Eaten by Piranhas",
        "Juggernaut",
        "Skeleton",
        &[managym::state::mana::Color::Black],
    );
}

#[test]
fn eaten_by_piranhas_base_setter_respects_other_power_toughness_layers() {
    crate::assert_aura_power_toughness_layers("Eaten by Piranhas");
}

/// The Skeleton loses its other creature types, colors and abilities
/// (CR 205.1a): Llanowar Elves becomes a black 1/1 that taps for nothing.
#[test]
fn eaten_by_piranhas_makes_a_black_skeleton_without_its_other_types() {
    let mut s = five_color_setup(&["Eaten by Piranhas", "Llanowar Elves"]);
    let elves = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    cast(&mut s, "Eaten by Piranhas");
    assert!(s.choose_target(Target::Permanent(elves)));
    settle(&mut s);
    let view = s.game().characteristics(elves);
    assert_eq!(view.subtypes, vec!["Skeleton".to_string()]);
    assert_eq!(
        view.types.types.iter().copied().collect::<Vec<_>>(),
        vec![CardType::Creature]
    );
    assert_eq!(
        view.colors.iter().copied().collect::<Vec<_>>(),
        vec![Color::Black]
    );
    assert_eq!(view.pt(), (1, 1));
    assert!(view.activated_abilities.is_empty(), "no mana ability");
    assert!(!view.keywords.has(Keyword::Flash));
    let row = observed(&s, elves);
    assert_eq!(row.creature_types, Some(vec!["Skeleton".to_string()]));
    assert!(row.temp_subtypes.is_empty(), "set, not added");
    assert_eq!(row.name, None);
}

/// A hasty creature that loses haste on the turn it entered is summoning
/// sick again (CR 302.6): the Skeleton can't attack until its controller's
/// next turn.
#[test]
fn eaten_by_piranhas_stops_a_hasty_creature_attacking_the_turn_it_entered() {
    use crate::support::{inspect::permanent_of, play::enter_and_settle};
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
    };
    let mut s = five_color_setup(&["Eaten by Piranhas", "Raging Goblin"]);
    let object = enter_and_settle(&mut s, "Raging Goblin");
    let goblin = permanent_of(&s, object).unwrap();
    assert!(!observed(&s, goblin).is_summoning_sick, "haste");
    cast(&mut s, "Eaten by Piranhas");
    assert!(s.choose_target(Target::Permanent(goblin)));
    settle(&mut s);
    assert!(observed(&s, goblin).is_summoning_sick);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::DeclareAttacker { permanent, .. } if *permanent == goblin)));
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert_eq!(s.action_space().kind, ActionSpaceKind::DeclareAttacker);
}

/// Self-Reflection copies a creature you control (not an opponent's), and
/// flashback casts it from the graveyard and exiles it.
#[test]
fn self_reflection_copies_your_creature_and_flashback_exiles_it() {
    use crate::support::{
        game::five_color_setup,
        inspect::{now, zone_of},
        play::{cast, cast_card, settle},
    };
    use managym::state::{game_object::Target, zone::ZoneType};
    let mut s = five_color_setup(&["Self-Reflection", "Gray Ogre", "Craw Wurm"]);
    s.set_player_mana_pool(0, "20WWWWUUUUUUBBBBBBRRRRRRGGGGGG");
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let spell = cast(&mut s, "Self-Reflection");
    assert!(!s.choose_target(Target::Permanent(theirs)));
    assert!(s.choose_target(Target::Permanent(mine)));
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 2);
    assert_eq!(zone_of(&s, now(&s, spell)), Some(ZoneType::Graveyard));

    let card = now(&s, spell);
    cast_card(&mut s, card);
    assert!(s.choose_target(Target::Permanent(mine)));
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 3);
    assert_eq!(zone_of(&s, now(&s, spell)), Some(ZoneType::Exile));
}

#[test]
fn self_reflection_copies_values_and_replays_entry() {
    crate::support::cards::check_creature_token_copy("Self-Reflection", false);
}

#[test]
fn eaten_by_piranhas_strips_an_animated_vehicles_artifact_subtype() {
    crate::assert_vehicle_subtype_replaced("Eaten by Piranhas", "Skeleton");
}

#[test]
fn sunken_citadel_enters_tapped_and_adds_two_only_for_land_abilities() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand},
        inspect::{permanent, permanent_named},
        play::{choose, choose_entry_value},
    };
    use managym::{
        agent::action::Action,
        state::mana::{ManaRestriction, SpendingContext},
    };

    let mut s = five_color_unfunded_setup(&["Sunken Citadel", "Eldrazi Temple", "Gray Ogre"]);
    move_to_hand(&mut s, "Sunken Citadel");
    choose(&mut s, |a| matches!(a, Action::PlayLand { .. }));
    choose_entry_value(&mut s, "Red");
    let citadel = permanent_named(&s, "Sunken Citadel");
    assert!(permanent(&s, citadel).tapped);
    let view = s.game().characteristics(citadel);
    let two = view.activated_abilities[1].mana_choices().unwrap();
    let (class, amounts) = two[0].amounts_by_class().nth(1).unwrap();
    assert_eq!(amounts[3], 2);
    let restriction: ManaRestriction = class.unwrap().restriction.clone().unwrap();
    assert_eq!(restriction.describe(), "abilities of land sources");
    // A land source in any zone qualifies (CR 109.2c); a spell does not.
    let land = view.activated_abilities[0].mana_cost.purpose.clone();
    assert!(restriction.allows(&land));
    assert!(!restriction.allows(&SpendingContext::cast(
        [],
        [managym::state::card::CardType::Land]
    )));
}

#[test]
fn sunken_citadel_two_mana_can_pay_two_land_abilities() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::permanent,
        play::{activate, choose, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{game_object::Target, mana::Color, permanent::ValueChoice},
    };

    let mut s =
        five_color_unfunded_setup(&["Sunken Citadel", "Rishadan Port", "Mountain", "Forest"]);
    let citadel = s.force_permanent_on_battlefield(0, "Sunken Citadel");
    s.game_mut().state.permanents[citadel]
        .as_mut()
        .unwrap()
        .chosen = Some(Box::new(ValueChoice::Color(Color::Red)).into());
    let first = s.force_permanent_on_battlefield(0, "Rishadan Port");
    let second = s.force_permanent_on_battlefield(0, "Rishadan Port");
    let targets = [
        s.force_permanent_on_battlefield(1, "Mountain"),
        s.force_permanent_on_battlefield(1, "Forest"),
    ];
    s.allow_priority_floats();
    activate(&mut s, citadel, 1);
    if s.action_space().kind == ActionSpaceKind::Modal {
        choose(&mut s, |a| matches!(a, Action::ChooseMode { .. }));
    }
    for (port, target) in [first, second].into_iter().zip(targets) {
        activate(&mut s, port, 0);
        assert!(s.choose_target(Target::Permanent(target)));
        crate::support::play::pay_rest(&mut s);
        settle(&mut s);
        assert!(permanent(&s, target).tapped);
    }
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
}

#[test]
fn sunken_citadel_two_mana_pays_a_land_card_in_hand() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand},
        inspect::can_activate_card,
    };
    use managym::state::{mana::Color, permanent::ValueChoice};

    let mut s = five_color_unfunded_setup(&["Sunken Citadel", "Night Market", "Forest"]);
    let citadel = s.force_permanent_on_battlefield(0, "Sunken Citadel");
    s.game_mut().state.permanents[citadel]
        .as_mut()
        .unwrap()
        .chosen = Some(Box::new(ValueChoice::Color(Color::Red)).into());
    s.force_permanent_on_battlefield(0, "Forest");
    let market = move_to_hand(&mut s, "Night Market");
    s.game_mut().scenario_refresh_priority().unwrap();
    // Cycling {3}: only the Citadel's two plus the Forest's one reach it.
    assert!(can_activate_card(&s, market));
}

const DEEPS: &str = "Echoing Deeps";

/// Play Echoing Deeps from hand, stopping at any choice it makes.
fn play_deeps(s: &mut Scenario) -> ObjectId {
    let deeps = force_new_card_in_hand(s, 0, DEEPS);
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(s, |a| {
        matches!(a, Action::PlayLand { .. }) && land_of(a) == Some(deeps)
    });
    deeps
}

fn land_of(action: &Action) -> Option<ObjectId> {
    match action {
        Action::PlayLand { object, .. } => Some(*object),
        _ => None,
    }
}

/// Echoing Deeps about to enter, with `model` in `owner`'s graveyard.
fn deeps_entering(model: &str, owner: usize) -> (Scenario, ObjectId, ObjectId) {
    let mut s = five_color_setup(&[DEEPS, model]);
    let card = plant_in_graveyard(&mut s, owner, model);
    let deeps = play_deeps(&mut s);
    (s, deeps, card)
}

fn deeps_entered(s: &Scenario, deeps: ObjectId) -> PermanentId {
    permanent_of(s, now(s, deeps)).expect("Echoing Deeps entered")
}

fn is_cave(s: &Scenario, id: PermanentId) -> bool {
    let view = s.game().characteristics(id);
    view.subtypes.iter().any(|subtype| subtype == "Cave")
}

/// Oracle ruling (2023-11-10): the printed "enters with" abilities of the
/// copied card work, whichever graveyard it is in.
#[test]
fn echoing_deeps_enters_tapped_as_a_cave_copy_from_either_graveyard() {
    for owner in [0, 1] {
        let (mut s, deeps, card) = deeps_entering("Dark Depths", owner);
        assert!(s.choose_target(Target::GraveyardCard(card)));
        let id = deeps_entered(&s, deeps);
        assert_eq!(s.game().characteristics(id).name, "Dark Depths");
        assert!(tapped(&s, id));
        assert!(is_cave(&s, id));
        assert_eq!(counters_of(&s, id, CounterKind::Ice), 10);
    }
}

/// Oracle ruling (2023-11-10): the copied land's "when it enters"
/// abilities trigger.
#[test]
fn echoing_deeps_copy_triggers_the_lands_enters_ability() {
    let (mut s, deeps, card) = deeps_entering("Bloodfell Caves", 0);
    let life = s.life(0);
    assert!(s.choose_target(Target::GraveyardCard(card)));
    settle(&mut s);
    assert_eq!(s.life(0), life + 1);
    assert!(tapped(&s, deeps_entered(&s, deeps)));
}

/// Oracle ruling (2023-11-10): copying nothing, it enters untapped.
#[test]
fn echoing_deeps_declining_the_copy_enters_untapped() {
    let (mut s, deeps, _) = deeps_entering("Dark Depths", 0);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    let id = deeps_entered(&s, deeps);
    assert_eq!(s.game().characteristics(id).name, DEEPS);
    assert!(!tapped(&s, id));
}

#[test]
fn echoing_deeps_offers_nothing_without_a_land_card() {
    let (s, deeps, _) = deeps_entering("Gray Ogre", 0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(!tapped(&s, deeps_entered(&s, deeps)));
}

#[test]
fn helping_hand_returns_a_cheap_creature_tapped_and_ignores_expensive_ones() {
    use crate::support::game::plant_in_graveyard;
    let mut s = five_color_setup(&["Helping Hand", "Gray Ogre", "Craw Wurm"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    plant_in_graveyard(&mut s, 0, "Craw Wurm");
    cast(&mut s, "Helping Hand");
    let offered = crate::support::inspect::offered_targets(&s);
    assert_eq!(
        offered,
        vec![managym::state::game_object::Target::GraveyardCard(ogre)]
    );
    assert!(s.choose_target(managym::state::game_object::Target::GraveyardCard(ogre)));
    crate::support::play::spend_colorless(&mut s);
    settle(&mut s);
    let back = s.battlefield_permanents_named(0, "Gray Ogre");
    assert_eq!(back.len(), 1);
    assert!(tapped(&s, back[0]));
    assert!(s.battlefield_permanents_named(0, "Craw Wurm").is_empty());
}

#[test]
fn bitter_triumph_pays_three_life_when_the_hand_has_nothing_to_discard() {
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Bitter Triumph", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    crate::support::game::clear_hand(&mut s, 0);
    crate::support::game::force_new_card_in_hand(&mut s, 0, "Bitter Triumph");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast(&mut s, "Bitter Triumph");
    crate::support::play::choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(ogre)));
    crate::support::play::spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.life(0), 17);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
}

/// Roaming Throne makes another chosen-type creature's triggered abilities
/// trigger an additional time (CR 603.2d); it does not affect other types.
#[test]
fn roaming_throne_doubles_triggers_of_other_creatures_of_the_chosen_type() {
    use crate::support::{
        game::five_color_setup,
        inspect::permanent_named,
        play::{cast, choose_entry_value, enter_and_settle, resolve_top, spend_colorless},
    };
    let mut s = five_color_setup(&["Roaming Throne", "Wall of Omens", "Gray Ogre"]);
    cast(&mut s, "Roaming Throne");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Wall");
    let throne = permanent_named(&s, "Roaming Throne");
    assert!(s.game().characteristics(throne).has_subtype("Wall"));
    let hand = s
        .game()
        .state
        .zone_cards(
            managym::state::zone::ZoneType::Hand,
            managym::state::game_object::PlayerId(0),
        )
        .count();
    enter_and_settle(&mut s, "Wall of Omens");
    let after = s
        .game()
        .state
        .zone_cards(
            managym::state::zone::ZoneType::Hand,
            managym::state::game_object::PlayerId(0),
        )
        .count();
    // Wall of Omens entered without a hand slot and drew twice.
    assert_eq!(after, hand + 2);
    enter_and_settle(&mut s, "Gray Ogre");
    let last = s
        .game()
        .state
        .zone_cards(
            managym::state::zone::ZoneType::Hand,
            managym::state::game_object::PlayerId(0),
        )
        .count();
    assert_eq!(last, after);
}

/// A triggered mana ability of another chosen-type creature triggers an
/// additional time (CR 603.2d, 605.1b); two Thrones make it three.
#[test]
fn roaming_throne_doubles_a_triggered_mana_ability_of_the_chosen_type() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{activate, cast, choose_entry_value, choose_mode, resolve_top, spend_colorless},
    };
    let mut s = five_color_setup(&[
        "Roaming Throne",
        "Roaming Throne",
        "Badgermole Cub",
        "Hermitic Herbalist",
    ]);
    cast(&mut s, "Roaming Throne");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Badger");
    s.force_permanent_on_battlefield(0, "Badgermole Cub");
    s.allow_priority_floats();
    let green = |s: &crate::support::game::Scenario| s.game().state.players[0].mana_pool.mana[4];
    let tap_herbalist = |s: &mut crate::support::game::Scenario| {
        let herbalist = s.force_permanent_on_battlefield(0, "Hermitic Herbalist");
        clear_summoning_sickness(s, herbalist);
        let before = green(s);
        activate(s, herbalist, 0);
        choose_mode(s, 1);
        green(s) - before
    };
    // The Cub's {G} triggers once, plus once for the Throne.
    assert_eq!(tap_herbalist(&mut s), 2, "one Throne");
    cast(&mut s, "Roaming Throne");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Badger");
    assert_eq!(tap_herbalist(&mut s), 3, "two Thrones stack (d485ecd70243)");
}

/// The extra trigger is not a copy: targets are chosen separately for each
/// instance, so two Utrom Scientists triggers tap two different creatures.
#[test]
fn roaming_throne_chooses_targets_separately_for_each_trigger() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, choose_entry_value, enter_until_target, resolve_top, spend_colorless},
    };
    let mut s = five_color_setup(&["Roaming Throne", "Utrom Scientists", "Gray Ogre"]);
    let first = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let second = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Roaming Throne");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Utrom");
    enter_until_target(&mut s, "Utrom Scientists");
    assert!(s.choose_target(Target::Permanent(first)));
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(second)));
    }
    settle(&mut s);
    assert!(tapped(&s, first));
    assert!(tapped(&s, second));
}

/// CR 603.10a, 603.2d: a leaves-the-battlefield trigger looks back, so a
/// Roaming Throne that dies simultaneously with another creature of the
/// chosen type still makes its dies trigger happen an additional time.
#[test]
fn roaming_throne_doubles_a_dies_trigger_when_both_die_together() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, choose_entry_value, resolve_top, settle, spend_colorless},
    };
    use managym::state::{game_object::PlayerId, zone::ZoneType};
    let mut s = five_color_setup(&["Roaming Throne", "Summit Sentinel", "Day of Judgment"]);
    cast(&mut s, "Roaming Throne");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Elemental");
    s.force_permanent_on_battlefield(0, "Summit Sentinel");
    let hand = |s: &crate::support::game::Scenario| {
        s.game()
            .state
            .zone_cards(ZoneType::Hand, PlayerId(0))
            .count()
    };
    s.set_player_mana_pool(0, "2WW");
    cast(&mut s, "Day of Judgment");
    // Day of Judgment leaves the hand before it resolves.
    let before = hand(&s);
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Summit Sentinel")
        .is_empty());
    assert!(s
        .battlefield_permanents_named(0, "Roaming Throne")
        .is_empty());
    assert_eq!(hand(&s), before + 2);
}
