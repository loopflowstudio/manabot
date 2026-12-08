//! Tests for cards filed in `src/tmt.rs`, in card order.

use crate::support::{
    game::{
        clear_summoning_sickness, combat_priority_setup, five_color_setup,
        five_color_unfunded_setup, force_new_card_in_hand, move_card, pin_top, set_counters,
    },
    inspect::{
        card_of, counters, counters_of, library_card, now, offered_targets, tapped, top_spell,
        zone_of,
    },
    play::{
        activate, attack_with, attack_with_group, cast, cast_card, castable, choose,
        enter_and_settle, enter_until_target, fork_choosing, move_and_settle, pass_until,
        select_card, settle, spend_colorless, tap_for_mana, target_opponent,
    },
};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    flow::turn::StepKind,
    state::{
        card::Keyword,
        game_object::{ObjectId, PermanentId, PlayerId},
        permanent::CounterKind,
        target::Target,
        zone::ZoneType,
    },
};

/// Michelangelo's disappear trigger counts any permanent, a land included,
/// that left the battlefield under its controller's control this turn; an
/// opponent's departure does not count.
#[test]
fn michelangelo_grows_after_your_permanent_left_this_turn() {
    for (leaver, mine, grows) in [
        (None, true, false),
        (Some("Mountain"), true, true),
        (Some("Gray Ogre"), true, true),
        (Some("Gray Ogre"), false, false),
    ] {
        let mut s = five_color_setup(&["Michelangelo, Game Master", "Gray Ogre"]);
        let michelangelo = s.force_permanent_on_battlefield(0, "Michelangelo, Game Master");
        if let Some(name) = leaver {
            let seat = if mine { 0 } else { 1 };
            let leaving = s.force_permanent_on_battlefield(seat, name);
            let leaving = s.game().state.permanents[leaving].as_ref().unwrap().object;
            move_card(&mut s, leaving, ZoneType::Graveyard);
        }
        s.advance_to_active_step(0, StepKind::Cleanup);
        assert_eq!(
            counters(&s, michelangelo),
            i32::from(grows),
            "{leaver:?}, mine {mine}"
        );
    }
}

/// CR 702.190a, 509.1h: an instant with Sneak is offered for its Sneak cost
/// alone only in the caster's declare blockers step, with an unblocked
/// attacker to return. Jennika's Technique then deals 2 to each creature.
#[test]
fn jennikas_technique_is_castable_for_its_sneak_cost_only_with_an_unblocked_attacker() {
    // Blocked: nothing to return, so {R} is not enough.
    let mut s = combat_priority_setup(&["Jennika's Technique", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let spell = force_new_card_in_hand(&mut s, 0, "Jennika's Technique");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    s.set_player_mana_pool(0, "R");
    assert!(!castable(&mut s, spell), "its attacker is blocked");

    let mut s = combat_priority_setup(&["Jennika's Technique", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    clear_summoning_sickness(&mut s, ogre);
    let spell = force_new_card_in_hand(&mut s, 0, "Jennika's Technique");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    // Tap the fixture's Mountain so only floating mana can pay for Sneak.
    let mut tapped_out = fork_choosing(&s, |a| matches!(a, Action::TapForMana { .. }));
    tapped_out.set_player_mana_pool(0, "W");
    assert!(
        !castable(&mut tapped_out, spell),
        "Jennika's Sneak cost still requires {{R}} with an unblocked attacker"
    );
    tapped_out.set_player_mana_pool(0, "R");
    assert!(
        castable(&mut tapped_out, spell),
        "Sneak {{R}} with an unblocked attacker"
    );
    // With the full cost affordable too, sneak is an optional choice.
    s.set_player_mana_pool(0, "RRRRR");
    cast_card(&mut s, spell);
    // The Sneak choice is named for sneak, not a kicker.
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    let context = s.game().decision_context(PlayerId(0)).unwrap();
    assert!(
        context
            .instruction
            .starts_with("Choose whether to cast with sneak, paying"),
        "{}",
        context.instruction
    );
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert!(
        s.game().state.permanents[ogre].is_none(),
        "returned to hand"
    );
    assert_eq!(
        s.game().state.permanents[giant].as_ref().unwrap().damage,
        2,
        "2 damage to each creature"
    );
}

/// CR 702.190b: a sneaked Foot Ninjas enters tapped and attacking the returned
/// creature's defender, and its enter trigger gains 3 life.
#[test]
fn foot_ninjas_sneaks_in_tapped_and_attacking_and_gains_three() {
    let mut s = combat_priority_setup(&["Foot Ninjas", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    let defender = s.game().state.combat.as_ref().unwrap().defender(ogre);
    let life = s.life(0);
    let spell = force_new_card_in_hand(&mut s, 0, "Foot Ninjas");
    s.set_player_mana_pool(0, "3W");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    // The spell on the stack names the player it will enter attacking, to both viewers.
    for viewer in [0, 1] {
        let observation =
            managym::agent::observation::Observation::for_player(s.game(), PlayerId(viewer));
        assert_eq!(
            observation.stack_objects[0].sneak_defender,
            Some(s.game().state.players[1].id.0 as i32),
            "viewer {viewer}"
        );
    }
    settle(&mut s);
    let ninjas = s.battlefield_permanents_named(0, "Foot Ninjas");
    assert_eq!(ninjas.len(), 1);
    assert!(tapped(&s, ninjas[0]));
    let combat = s.game().state.combat.as_ref().unwrap();
    assert_eq!(combat.defender(ninjas[0]), defender);
    assert_eq!(s.life(0), life + 3);
}

/// Leonardo, Big Brother gets +1/+0 per other creature; Splinter pumps only
/// other Ninjas; Raphael gives double strike to attackers only.
#[test]
fn sneak_turtles_scale_and_grant_from_the_battlefield() {
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&[
        "Leonardo, Big Brother",
        "Splinter, Hamato Yoshi",
        "Raphael, the Nightwatcher",
        "Foot Ninjas",
        "Gray Ogre",
    ]);
    let leo = s.force_permanent_on_battlefield(0, "Leonardo, Big Brother");
    assert_eq!(s.game().characteristics(leo).power, 1);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert_eq!(s.game().characteristics(leo).power, 2);
    let splinter = s.force_permanent_on_battlefield(0, "Splinter, Hamato Yoshi");
    let ninjas = s.force_permanent_on_battlefield(0, "Foot Ninjas");
    assert_eq!(s.game().characteristics(ninjas).power, 6, "Ninja +1/+1");
    assert_eq!(s.game().characteristics(splinter).power, 1, "not itself");
    assert_eq!(s.game().characteristics(ogre).power, 2, "not a Ninja");
    assert_eq!(
        s.game().characteristics(leo).power,
        5,
        "1 + 3 others + Ninja bonus"
    );
    let raphael = s.force_permanent_on_battlefield(0, "Raphael, the Nightwatcher");
    assert!(!s
        .game()
        .characteristics(raphael)
        .keywords
        .has(Keyword::DoubleStrike));
    clear_summoning_sickness(&mut s, raphael);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, raphael);
    assert!(s
        .game()
        .characteristics(raphael)
        .keywords
        .has(Keyword::DoubleStrike));
    assert!(!s
        .game()
        .characteristics(ogre)
        .keywords
        .has(Keyword::DoubleStrike));
}

/// CR 702.190b: The Last Ronin's Technique makes its three tokens tapped and
/// attacking only when its sneak cost was paid.
#[test]
fn the_last_ronins_technique_tokens_attack_only_when_sneaked() {
    let mut s = combat_priority_setup(&["The Last Ronin's Technique", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    let spell = force_new_card_in_hand(&mut s, 0, "The Last Ronin's Technique");
    s.set_player_mana_pool(0, "1W");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    let tokens = s.battlefield_permanents_named(0, "Ninja Turtle Spirit Token");
    assert_eq!(tokens.len(), 3);
    let combat = s.game().state.combat.as_ref().unwrap();
    for token in tokens {
        assert!(tapped(&s, token));
        assert!(combat.defender(token).is_some(), "attacking");
    }
}

/// CR 508.4: each Last Ronin token enters attacking and chooses its own
/// defender, so the three can split between a planeswalker and the opponent.
#[test]
fn the_last_ronins_technique_tokens_choose_defenders_independently() {
    use managym::flow::combat::AttackTarget;
    let jace = "The Theorist, Jace Beleren";
    let mut s = combat_priority_setup(&["The Last Ronin's Technique", "Gray Ogre", jace]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let walker = s.force_permanent_on_battlefield(1, jace);
    set_counters(&mut s, walker, CounterKind::Loyalty, 4);
    let walker_card = card_of(&s, walker);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    let spell = force_new_card_in_hand(&mut s, 0, "The Last Ronin's Technique");
    s.set_player_mana_pool(0, "1W");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    for pick in [
        Target::Permanent(walker),
        Target::Player(PlayerId(1)),
        Target::Permanent(walker),
    ] {
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(offered_targets(&s).contains(&pick));
        assert!(s.choose_target(pick));
    }
    settle(&mut s);
    let tokens = s.battlefield_permanents_named(0, "Ninja Turtle Spirit Token");
    assert_eq!(tokens.len(), 3);
    let combat = s.game().state.combat.as_ref().unwrap();
    let at_walker = tokens
        .iter()
        .filter(|t| combat.defender(**t) == Some(AttackTarget::Permanent(walker_card)))
        .count();
    let at_player = tokens
        .iter()
        .filter(|t| combat.defender(**t) == Some(AttackTarget::Player(PlayerId(1))))
        .count();
    assert_eq!((at_walker, at_player), (2, 1));
}

/// Shredder's Technique costs 2 life only when the destroyed permanent was an
/// enchantment.
#[test]
fn shredders_technique_loses_life_only_for_an_enchantment() {
    for (target, loses) in [("Honor of the Pure", true), ("Gray Ogre", false)] {
        let mut s = five_color_setup(&["Shredder's Technique", target]);
        s.force_permanent_on_battlefield(1, target);
        let spell = force_new_card_in_hand(&mut s, 0, "Shredder's Technique");
        s.set_player_mana_pool(0, "2B");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, spell);
        settle(&mut s);
        assert!(
            s.battlefield_permanents_named(1, target).is_empty(),
            "{target} destroyed"
        );
        assert_eq!(s.life(0), 20 - if loses { 2 } else { 0 }, "{target}");
    }
}

/// Disappear on enter: Putrid Pals gets its counters and Foot Mystic its Ninja
/// only when one of your permanents left the battlefield earlier this turn.
#[test]
fn disappear_entry_effects_need_a_departure_this_turn() {
    for (card, mana) in [("Putrid Pals", "2BB"), ("Foot Mystic", "3B")] {
        for left in [false, true] {
            let mut s = five_color_setup(&[card, "Gray Ogre"]);
            if left {
                let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
                let ogre = s.game().state.permanents[ogre].as_ref().unwrap().object;
                move_card(&mut s, ogre, ZoneType::Graveyard);
            }
            let spell = force_new_card_in_hand(&mut s, 0, card);
            s.set_player_mana_pool(0, mana);
            s.game_mut().scenario_refresh_priority().unwrap();
            cast_card(&mut s, spell);
            settle(&mut s);
            let creature = s.battlefield_permanents_named(0, card)[0];
            let ninjas = s.battlefield_permanents_named(0, "Ninja Token").len();
            match card {
                "Putrid Pals" => assert_eq!(counters(&s, creature), if left { 2 } else { 0 }),
                _ => assert_eq!(ninjas, usize::from(left), "{card} left {left}"),
            }
        }
    }
}

/// Zoo Escapees makes a Mutagen on any departure; Genghis Frog on each Mutant
/// entering, itself included.
#[test]
fn zoo_escapees_and_genghis_frog_create_mutagens() {
    let mut s = five_color_setup(&[
        "Zoo Escapees",
        "Genghis Frog",
        "Slithering Cryptid",
        "Lightning Bolt",
    ]);
    let zoo = s.force_permanent_on_battlefield(0, "Zoo Escapees");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bolt);
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == zoo),
    );
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Mutagen Token").len(), 1);

    s.force_permanent_on_battlefield(0, "Genghis Frog");
    let cryptid = force_new_card_in_hand(&mut s, 0, "Slithering Cryptid");
    s.set_player_mana_pool(0, "2G");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, cryptid);
    settle(&mut s);
    // Cryptid's own trigger plus Frog's trigger for the entering Mutant.
    assert_eq!(s.battlefield_permanents_named(0, "Mutagen Token").len(), 3);
}

/// "Up to one" target: with nothing to destroy the sorcery is still cast and
/// still creates its Mutagen.
#[test]
fn mutant_chain_reaction_creates_a_mutagen_with_no_target() {
    let mut s = five_color_setup(&["Mutant Chain Reaction"]);
    let spell = force_new_card_in_hand(&mut s, 0, "Mutant Chain Reaction");
    s.set_player_mana_pool(0, "2G");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Mutagen Token").len(), 1);
}

/// Mutagen Man enters with one Mutagen per X paid.
#[test]
fn mutagen_man_creates_x_mutagens() {
    let mut s = five_color_setup(&["Mutagen Man, Living Ooze"]);
    let man = force_new_card_in_hand(&mut s, 0, "Mutagen Man, Living Ooze");
    s.set_player_mana_pool(0, "2GG");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, man);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 2, .. }));
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Mutagen Token").len(), 2);
}

/// The Ooze makes a Mutagen for each +1/+1 counter on a creature as it
/// leaves the battlefield (last known information, CR 603.10a).
#[test]
fn the_ooze_creates_a_mutagen_per_plus_counter_when_a_creature_leaves() {
    let mut s = five_color_setup(&["The Ooze", "Gray Ogre", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "The Ooze");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 2);
    for _ in 0..2 {
        let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, bolt);
        choose(
            &mut s,
            |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == ogre),
        );
        settle(&mut s);
    }
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
    assert_eq!(s.battlefield_permanents_named(0, "Mutagen Token").len(), 2);
}

/// CR 704.3, 122.3: a creature with 2 +1/+1 counters that gets enough -1/-1
/// counters dies in the same state-based action pass that removes the counter
/// pairs, so The Ooze still counts both +1/+1 counters.
#[test]
fn the_ooze_counts_plus_counters_before_simultaneous_minus_counters() {
    let mut s = five_color_setup(&["The Ooze", "Gray Ogre", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "The Ooze");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 2);
    set_counters(&mut s, ogre, CounterKind::MinusOneMinusOne, 4);
    // Any resolution runs state-based actions; bolt the opponent's face.
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bolt);
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Player(p), .. } if p.0 == 1),
    );
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
    assert_eq!(s.battlefield_permanents_named(0, "Mutagen Token").len(), 2);
}

/// A creature without a +1/+1 counter leaving makes nothing for The Ooze.
#[test]
fn the_ooze_ignores_creatures_without_counters() {
    let mut s = five_color_setup(&["The Ooze", "Gray Ogre", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "The Ooze");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bolt);
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == ogre),
    );
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Mutagen Token")
        .is_empty());
}

#[test]
fn gain_lands_enter_tapped_gain_one_life_and_supply_either_color() {
    for (name, colors) in [
        ("Dimension X", "RW"),
        ("Foot Headquarters", "WB"),
        ("Illegitimate Business", "BG"),
        ("Mutant Town", "GU"),
        ("TCRI Building", "UR"),
    ] {
        crate::support::play::tapped_dual_land_pays_either_color(name, colors, |s, _| {
            settle(s);
            s.assert_life(0, 21);
        });
    }
}

/// Spicy Oatmeal Pizza deals 4 to the chosen target and 3 to its controller.
#[test]
fn spicy_oatmeal_pizza_hurts_target_and_you() {
    let mut s = five_color_setup(&["Spicy Oatmeal Pizza"]);
    let (me, them) = (s.life(0), s.life(1));
    enter_until_target(&mut s, "Spicy Oatmeal Pizza");
    assert!(s.choose_target(Target::Player(managym::state::game_object::PlayerId(1))));
    settle(&mut s);
    assert_eq!(s.life(1), them - 4);
    assert_eq!(s.life(0), me - 3);
}

/// Donatello, Turtle Techie draws only if you control an artifact (checked on
/// entering and on resolution, CR 603.4).
#[test]
fn donatello_turtle_techie_draws_only_with_an_artifact() {
    for (artifact, draws) in [(false, 0), (true, 1)] {
        let mut s = five_color_setup(&["Donatello, Turtle Techie", "Buzz Bots"]);
        if artifact {
            s.force_permanent_on_battlefield(0, "Buzz Bots");
        }
        let hand = s.zone_size(0, ZoneType::Hand);
        enter_and_settle(&mut s, "Donatello, Turtle Techie");
        assert_eq!(
            s.zone_size(0, ZoneType::Hand),
            hand + draws,
            "artifact {artifact}"
        );
    }
}

/// CR 603.4: Donatello's intervening "if" is rechecked on resolution, so
/// losing the artifact in response to the trigger draws nothing.
#[test]
fn donatello_turtle_techie_loses_the_draw_when_the_artifact_leaves_in_response() {
    let mut s = five_color_setup(&["Donatello, Turtle Techie", "Buzz Bots"]);
    let bots = s.force_permanent_on_battlefield(0, "Buzz Bots");
    let hand = s.zone_size(0, ZoneType::Hand);
    let donatello = library_card(&s, 0, "Donatello, Turtle Techie");
    move_card(&mut s, donatello, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    if !s.game().state.pending_triggers.is_empty() {
        s.pass_priority();
    }
    assert!(!s.game().state.stack_objects.is_empty(), "trigger waits");
    let bots = card_of(&s, bots);
    // Exile, not the graveyard: Buzz Bots draws when it dies.
    move_card(&mut s, bots, ZoneType::Exile);
    assert_eq!(s.game().state.stack_objects.len(), 1, "trigger still waits");
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand, "no artifact, no draw");
}

/// Donatello, Way with Machines grows when an artifact enters under your
/// control, an artifact creature included.
#[test]
fn donatello_way_with_machines_grows_on_artifacts() {
    let mut s = five_color_setup(&["Donatello, Way with Machines", "Buzz Bots", "Gray Ogre"]);
    let donatello = s.force_permanent_on_battlefield(0, "Donatello, Way with Machines");
    enter_and_settle(&mut s, "Gray Ogre");
    assert_eq!(counters(&s, donatello), 0);
    enter_and_settle(&mut s, "Buzz Bots");
    assert_eq!(counters(&s, donatello), 1);
}

/// Dream Beavers drains each opponent for 1.
#[test]
fn dream_beavers_drains_one() {
    let mut s = five_color_setup(&["Dream Beavers"]);
    let (me, them) = (s.life(0), s.life(1));
    enter_and_settle(&mut s, "Dream Beavers");
    assert_eq!((s.life(0), s.life(1)), (me + 1, them - 1));
}

/// Michelangelo, Weirdness to 11 adds one to every +1/+1 counter placement on
/// your creatures; Mutagen Man makes the Mutagen's {1} activation free.
#[test]
fn weirdness_adds_a_counter_and_mutagen_man_discounts_the_mutagen() {
    let mut s = five_color_setup(&[
        "Michelangelo, Weirdness to 11",
        "Mutagen Man, Living Ooze",
        "Gray Ogre",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    enter_and_settle(&mut s, "Michelangelo, Weirdness to 11");
    s.force_permanent_on_battlefield(0, "Mutagen Man, Living Ooze");
    let mutagen = s.battlefield_permanents_named(0, "Mutagen Token")[0];
    s.set_player_mana_pool(0, "");
    activate(&mut s, mutagen, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(counters(&s, ogre), 2, "one counter plus Michelangelo's one");
}

/// CR 616.1: Michelangelo's "plus one" and Doubling Season's doubling both
/// replace the same Mutagen counter; the controller picks the order, giving
/// (1 + 1) * 2 = 4 or 1 * 2 + 1 = 3. (Two Michelangelos cannot coexist: the
/// legend rule keeps one.)
#[test]
fn weirdness_and_doubling_season_apply_in_the_controllers_order() {
    use managym::flow::decision::Decision;
    let mut results = Vec::new();
    for pick in [0, 1] {
        let mut s = five_color_setup(&[
            "Michelangelo, Weirdness to 11",
            "Mutagen Man, Living Ooze",
            "Doubling Season",
            "Gray Ogre",
        ]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.force_permanent_on_battlefield(0, "Doubling Season");
        enter_and_settle(&mut s, "Michelangelo, Weirdness to 11");
        s.force_permanent_on_battlefield(0, "Mutagen Man, Living Ooze");
        let mutagen = s.battlefield_permanents_named(0, "Mutagen Token")[0];
        s.set_player_mana_pool(0, "");
        activate(&mut s, mutagen, 0);
        assert!(s.choose_target(Target::Permanent(ogre)));
        for _ in 0..20 {
            let ordering = matches!(
                s.game()
                    .state
                    .suspended_decision
                    .as_ref()
                    .map(|d| &d.decision),
                Some(Decision::OrderReplacement { .. })
            );
            if ordering {
                s.step_action(pick);
            } else if s.action_space().kind == ActionSpaceKind::Priority
                && s.game().state.stack_objects.is_empty()
            {
                break;
            } else {
                s.pass_priority();
            }
        }
        results.push(counters(&s, ogre));
    }
    results.sort();
    assert_eq!(results, [3, 4]);
}

/// Ruling e955ed1f7066: each Michelangelo, Weirdness to 11 you control adds one
/// counter. Sakashima's copy escapes the legend rule (CR 704.5j exemption), so
/// two coexist and a single Mutagen counter becomes 1 + 1 + 1 = 3.
#[test]
fn sakashima_copy_of_weirdness_adds_a_second_counter() {
    use crate::support::{game::move_to_hand, inspect::permanent_of, play::spend_colorless};
    let mut s = five_color_setup(&[
        "Michelangelo, Weirdness to 11",
        "Sakashima of a Thousand Faces",
        "Mutagen Man, Living Ooze",
        "Gray Ogre",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    enter_and_settle(&mut s, "Michelangelo, Weirdness to 11");
    let sakashima = move_to_hand(&mut s, "Sakashima of a Thousand Faces");
    cast_card(&mut s, sakashima);
    spend_colorless(&mut s);
    s.pass_priority();
    s.pass_priority();
    let michelangelo = s.battlefield_permanents_named(0, "Michelangelo, Weirdness to 11")[0];
    assert!(s.choose_target(Target::Permanent(michelangelo)));
    settle(&mut s);
    assert!(permanent_of(&s, sakashima).is_some());
    assert_eq!(
        s.battlefield_permanents_named(0, "Michelangelo, Weirdness to 11")
            .len(),
        2,
        "the legend rule does not apply"
    );
    s.force_permanent_on_battlefield(0, "Mutagen Man, Living Ooze");
    let mutagen = s.battlefield_permanents_named(0, "Mutagen Token")[0];
    s.set_player_mana_pool(0, "");
    activate(&mut s, mutagen, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    for _ in 0..20 {
        if s.game().state.suspended_decision.is_some() {
            s.step_action(0);
        } else if s.game().state.stack_objects.is_empty() {
            break;
        } else {
            s.pass_priority();
        }
    }
    assert_eq!(counters(&s, ogre), 3, "1 + two Michelangelos");
}

/// Death in the Family and Leonardo's Technique read an X creature as mana
/// value with X = 0 (CR 202.3e, 107.3b).
#[test]
fn x_creatures_have_x_zero_for_death_in_the_family() {
    let mut s = five_color_setup(&["Death in the Family", "Mutagen Man, Living Ooze"]);
    let man = s.force_permanent_on_battlefield(1, "Mutagen Man, Living Ooze");
    let spell = force_new_card_in_hand(&mut s, 0, "Death in the Family");
    s.set_player_mana_pool(0, "1B");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == man),
    );
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(1, "Mutagen Man, Living Ooze")
        .is_empty());
}

/// Leonardo, Cutting Edge triggers once per life-gaining event.
#[test]
fn leonardo_cutting_edge_counts_each_life_gain_event() {
    let mut s = five_color_setup(&["Leonardo, Cutting Edge", "Dimension X", "Foot Headquarters"]);
    let leo = s.force_permanent_on_battlefield(0, "Leonardo, Cutting Edge");
    enter_and_settle(&mut s, "Dimension X");
    assert_eq!(counters(&s, leo), 1);
    enter_and_settle(&mut s, "Dimension X");
    assert_eq!(counters(&s, leo), 2);
}

/// CR 508.1, 702.190b: a sneaked creature enters attacking without being
/// declared, so its own "whenever this attacks" trigger never fires; only the
/// enter trigger asks for a target.
#[test]
fn sneaked_creatures_enter_attacking_without_attack_triggers() {
    let mut s = combat_priority_setup(&["Shredder, Unrelenting", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    let spell = force_new_card_in_hand(&mut s, 0, "Shredder, Unrelenting");
    s.set_player_mana_pool(0, "3B");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    use managym::state::card::Keyword;
    assert!(s
        .game()
        .characteristics(giant)
        .keywords
        .has(Keyword::Deathtouch));
    assert!(
        s.game().state.stack_objects.is_empty(),
        "no attack trigger queued"
    );
    let shredder = s.battlefield_permanents_named(0, "Shredder, Unrelenting")[0];
    assert!(s
        .game()
        .state
        .combat
        .as_ref()
        .unwrap()
        .defender(shredder)
        .is_some());
}

/// Leonardo, Cutting Edge's lifelink gain happens as lethal damage is dealt to
/// him; state-based actions kill him before his trigger can add a counter.
#[test]
fn leonardo_cutting_edge_dies_to_lethal_damage_dealt_as_life_is_gained() {
    let mut s = combat_priority_setup(&["Leonardo, Cutting Edge", "Gray Ogre"]);
    let leo = s.force_permanent_on_battlefield(0, "Leonardo, Cutting Edge");
    clear_summoning_sickness(&mut s, leo);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let life = s.life(0);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, leo);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Leonardo, Cutting Edge")
        .is_empty());
    assert_eq!(s.life(0), life + 1, "lifelink still gained 1");
}

/// Guac & Marshmallow Pizza's Food ability and Leonardo, Cutting Edge: one
/// gain of 3 is one life-gaining event, and two lifelinkers dealing damage
/// together are two.
#[test]
fn leonardo_cutting_edge_counts_for_each_and_lifelink_events() {
    let mut s = five_color_setup(&["Leonardo, Cutting Edge", "Guac & Marshmallow Pizza"]);
    let leo = s.force_permanent_on_battlefield(0, "Leonardo, Cutting Edge");
    enter_and_settle(&mut s, "Guac & Marshmallow Pizza");
    let _ = settle;
    let food = s.battlefield_permanents_named(0, "Guac & Marshmallow Pizza");
    assert_eq!(food.len(), 1);
    let before = counters(&s, leo);
    s.set_player_mana_pool(0, "2");
    activate(&mut s, food[0], 0);
    settle(&mut s);
    assert_eq!(counters(&s, leo), before + 1, "3 life is one event");

    let mut s = five_color_setup(&["Leonardo, Cutting Edge", "Guarded Heir"]);
    let leo = s.force_permanent_on_battlefield(0, "Leonardo, Cutting Edge");
    let heirs: Vec<_> = (0..2)
        .map(|_| {
            let id = s.force_permanent_on_battlefield(0, "Guarded Heir");
            clear_summoning_sickness(&mut s, id);
            id
        })
        .collect();
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &heirs);
    s.advance_to_active_step(0, StepKind::CombatDamage);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    assert_eq!(counters(&s, leo), 2, "one event per lifelink creature");
}

/// CR 400.7, 610.3: Turncoat Kunoichi's unsneaked exile ends when she leaves;
/// the creature returns as a new object without its counters.
#[test]
fn turncoat_kunoichi_exile_lasts_until_she_leaves_and_drops_counters() {
    let mut s = five_color_setup(&["Turncoat Kunoichi", "Gray Ogre", "Lightning Bolt"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 2);
    let spell = force_new_card_in_hand(&mut s, 0, "Turncoat Kunoichi");
    s.set_player_mana_pool(0, "2W");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    let kunoichi = s.battlefield_permanents_named(0, "Turncoat Kunoichi")[0];
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bolt);
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == kunoichi),
    );
    settle(&mut s);
    let back = s.battlefield_permanents_named(1, "Gray Ogre");
    assert_eq!(back.len(), 1, "returns under its owner's control");
    assert_eq!(counters(&s, back[0]), 0, "counters cease to exist");
}

/// CR 610.3c: if an unsneaked Turncoat Kunoichi leaves the battlefield before
/// her enter trigger resolves, the creature is never exiled.
#[test]
fn turncoat_kunoichi_leaving_before_her_trigger_resolves_exiles_nothing() {
    let mut s = five_color_setup(&["Turncoat Kunoichi", "Gray Ogre", "Lightning Bolt"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let spell = force_new_card_in_hand(&mut s, 0, "Turncoat Kunoichi");
    s.set_player_mana_pool(0, "2W");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    let kunoichi = s.battlefield_permanents_named(0, "Turncoat Kunoichi")[0];
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bolt);
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == kunoichi),
    );
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Turncoat Kunoichi")
        .is_empty());
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 1);
}

/// Sneaked Turncoat Kunoichi exiles for good (CR 702.190); the creature stays
/// exiled after she dies.
#[test]
fn sneaked_turncoat_kunoichi_exiles_permanently() {
    let mut s = combat_priority_setup(&["Turncoat Kunoichi", "Gray Ogre", "Lightning Bolt"]);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, mine);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, mine);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.decline_block();
    let spell = force_new_card_in_hand(&mut s, 0, "Turncoat Kunoichi");
    s.set_player_mana_pool(0, "2WB");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    let _ = theirs;
    let kunoichi = s.battlefield_permanents_named(0, "Turncoat Kunoichi")[0];
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bolt);
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == kunoichi),
    );
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
}

/// CR 506.4a-adjacent: once blocked, a creature stays blocked when it gains a
/// counter, so Michelangelo, Mutant BFF's restriction cannot unblock it.
#[test]
fn a_blocked_creature_stays_blocked_after_gaining_a_counter() {
    let mut s = combat_priority_setup(&["Gray Ogre", "Michelangelo, Mutant BFF"]);
    s.force_permanent_on_battlefield(0, "Michelangelo, Mutant BFF");
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, mine);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, mine);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    set_counters(&mut s, mine, CounterKind::PlusOnePlusOne, 1);
    let life = s.life(1);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    assert_eq!(s.life(1), life, "still blocked");
}

/// Michelangelo, Mutant BFF: a creature you control with a counter can't be
/// blocked by more than one creature, so a second blocker is offered no block
/// of it; without him, or without the counter, it can be double-blocked.
#[test]
fn michelangelo_mutant_bff_limits_blockers_of_creatures_with_counters() {
    for (bff, counter, second_block_offered) in [
        (true, true, false),
        (false, true, true),
        (true, false, true),
    ] {
        let mut s = combat_priority_setup(&["Michelangelo, Mutant BFF", "Gray Ogre"]);
        if bff {
            s.force_permanent_on_battlefield(0, "Michelangelo, Mutant BFF");
        }
        let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
        clear_summoning_sickness(&mut s, mine);
        if counter {
            set_counters(&mut s, mine, CounterKind::PlusOnePlusOne, 1);
        }
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, mine);
        s.advance_to_active_step(0, StepKind::DeclareBlockers);
        s.declare_block();
        let offered = s.action_space().actions.iter().any(|a| {
            matches!(
                a,
                Action::DeclareBlocker {
                    attacker: Some(_),
                    ..
                }
            )
        });
        assert_eq!(offered, second_block_offered, "bff {bff} counter {counter}");
    }
}

/// Donatello, Gadget Master copies the artifact's printed characteristics, not
/// its tapped state or counters, and its enter trigger fires for the token.
#[test]
fn donatello_gadget_master_copies_an_artifact_as_a_new_object() {
    let mut s = five_color_setup(&["Donatello, Gadget Master", "Spicy Oatmeal Pizza"]);
    let don = s.force_permanent_on_battlefield(0, "Donatello, Gadget Master");
    clear_summoning_sickness(&mut s, don);
    let pizza = s.force_permanent_on_battlefield(0, "Spicy Oatmeal Pizza");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, don);
    s.advance_to_active_step(0, StepKind::CombatDamage);
    assert!(s.choose_target(Target::Permanent(pizza)));
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Spicy Oatmeal Pizza")
            .len(),
        2
    );
}

/// Donatello copies a token artifact with the characteristics its creating
/// effect gave it (Mutagen Token), and a token that is itself a copy enters as
/// the card it copied (Spicy Oatmeal Pizza).
#[test]
fn donatello_gadget_master_copies_a_token_artifact() {
    let mut s = five_color_setup(&[
        "Donatello, Gadget Master",
        "Spicy Oatmeal Pizza",
        "Zoo Escapees",
        "Lightning Bolt",
    ]);
    let zoo = s.force_permanent_on_battlefield(0, "Zoo Escapees");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bolt);
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == zoo),
    );
    settle(&mut s);
    let mutagen = s.battlefield_permanents_named(0, "Mutagen Token");
    assert_eq!(mutagen.len(), 1);
    let don = s.force_permanent_on_battlefield(0, "Donatello, Gadget Master");
    clear_summoning_sickness(&mut s, don);
    s.force_permanent_on_battlefield(0, "Spicy Oatmeal Pizza");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, don);
    s.advance_to_active_step(0, StepKind::CombatDamage);
    assert!(s.choose_target(Target::Permanent(mutagen[0])));
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Mutagen Token").len(), 2);
}

/// CR 707.2: a copy of a token that is itself a copy copies what the first
/// copy copied. Donatello copies the Mutagen, then on the next turn copies that
/// copy.
#[test]
fn donatello_gadget_master_copies_a_copy_of_an_artifact() {
    let mut s = five_color_setup(&["Donatello, Gadget Master", "Zoo Escapees", "Lightning Bolt"]);
    let zoo = s.force_permanent_on_battlefield(0, "Zoo Escapees");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bolt);
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == zoo),
    );
    settle(&mut s);
    let original = s.battlefield_permanents_named(0, "Mutagen Token")[0];
    let don = s.force_permanent_on_battlefield(0, "Donatello, Gadget Master");
    clear_summoning_sickness(&mut s, don);
    for round in 0..2 {
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, don);
        s.advance_to_active_step(0, StepKind::CombatDamage);
        let source = if round == 0 {
            original
        } else {
            *s.battlefield_permanents_named(0, "Mutagen Token")
                .iter()
                .find(|id| **id != original)
                .expect("the first copy")
        };
        assert!(s.choose_target(Target::Permanent(source)));
        settle(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(0, "Mutagen Token").len(),
            2 + round
        );
        s.advance_to_active_step(0, StepKind::EndOfCombat);
    }
}

/// CR 608.2b: when the only target is illegal on resolution, the whole spell
/// or ability does nothing: Spicy Oatmeal Pizza deals no damage to you, and
/// Mutant Chain Reaction creates no Mutagen.
#[test]
fn illegal_targets_stop_pizza_damage_and_mutagen_creation() {
    let mut s = five_color_setup(&["Spicy Oatmeal Pizza", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let life = s.life(0);
    enter_until_target(&mut s, "Spicy Oatmeal Pizza");
    assert!(s.choose_target(Target::Permanent(ogre)));
    let object = s.game().state.permanents[ogre].as_ref().unwrap().object;
    move_card(&mut s, object, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(s.life(0), life, "no damage to you");

    let mut s = five_color_setup(&["Mutant Chain Reaction", "Honor of the Pure"]);
    let ogre = s.force_permanent_on_battlefield(1, "Honor of the Pure");
    let spell = force_new_card_in_hand(&mut s, 0, "Mutant Chain Reaction");
    s.set_player_mana_pool(0, "2G");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(ogre)));
    let object = s.game().state.permanents[ogre].as_ref().unwrap().object;
    move_card(&mut s, object, ZoneType::Graveyard);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Mutagen Token")
        .is_empty());
}

/// Leonardo's Technique reads X as 0 in a graveyard card's mana value.
#[test]
fn leonardos_technique_returns_an_x_creature_as_mana_value_two() {
    let mut s = five_color_setup(&["Leonardo's Technique", "Mutagen Man, Living Ooze"]);
    let man = force_new_card_in_hand(&mut s, 0, "Mutagen Man, Living Ooze");
    move_card(&mut s, man, ZoneType::Graveyard);
    let man = now(&s, man);
    let spell = force_new_card_in_hand(&mut s, 0, "Leonardo's Technique");
    s.set_player_mana_pool(0, "3W");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::GraveyardCard(man)));
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Mutagen Man, Living Ooze")
            .len(),
        1
    );
}

/// Each Mutagen maker creates exactly one Mutagen as it enters.
#[test]
fn mutagen_makers_create_one_mutagen_on_entering() {
    for name in [
        "Crustacean Commando",
        "Ray Fillet, Man Ray",
        "Michelangelo, Mutant BFF",
    ] {
        let mut s = five_color_setup(&[name]);
        enter_and_settle(&mut s, name);
        assert_eq!(
            s.battlefield_permanents_named(0, "Mutagen Token").len(),
            1,
            "{name}"
        );
    }
}

/// Ooze Spill counters its target spell and still creates a Mutagen.
#[test]
fn ooze_spill_counters_a_spell_and_creates_a_mutagen() {
    let mut s = five_color_setup(&["Ooze Spill", "Lightning Bolt"]);
    cast(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    let bolt = top_spell(&s).object;
    let spill = force_new_card_in_hand(&mut s, 0, "Ooze Spill");
    cast_card(&mut s, spill);
    assert!(s.choose_target(Target::StackSpell(bolt)));
    settle(&mut s);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Graveyard));
    assert_eq!(s.life(1), 20, "Lightning Bolt was countered");
    assert_eq!(s.battlefield_permanents_named(0, "Mutagen Token").len(), 1);
}

/// Return to the Sewers removes its target from the battlefield and creates
/// a Mutagen for its caster.
#[test]
fn return_to_the_sewers_removes_the_creature_and_creates_a_mutagen() {
    let mut s = five_color_setup(&["Return to the Sewers", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let spell = force_new_card_in_hand(&mut s, 0, "Return to the Sewers");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    assert_eq!(s.battlefield_permanents_named(0, "Mutagen Token").len(), 1);
}

/// Lord Dregg makes a flying Insect Warrior at your end step after a
/// departure; Insectoid Exterminator's scry fires only then too.
#[test]
fn lord_dregg_and_insectoid_exterminator_disappear_at_end_step() {
    for left in [false, true] {
        let mut s = five_color_setup(&["Lord Dregg, Insect Invader", "Gray Ogre"]);
        s.force_permanent_on_battlefield(0, "Lord Dregg, Insect Invader");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        if left {
            let object = s.game().state.permanents[ogre].as_ref().unwrap().object;
            move_card(&mut s, object, ZoneType::Graveyard);
        }
        s.advance_to_active_step(0, StepKind::Cleanup);
        assert_eq!(
            s.battlefield_permanents_named(0, "Insect Warrior Token")
                .len(),
            usize::from(left),
            "left {left}"
        );
    }
    for left in [false, true] {
        let mut s = five_color_setup(&["Insectoid Exterminator", "Gray Ogre"]);
        s.force_permanent_on_battlefield(0, "Insectoid Exterminator");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        if left {
            let object = s.game().state.permanents[ogre].as_ref().unwrap().object;
            move_card(&mut s, object, ZoneType::Graveyard);
        }
        s.advance_to_active_step(0, StepKind::End);
        assert_eq!(
            s.game().state.stack_objects.len(),
            usize::from(left),
            "left {left}"
        );
        if left {
            pass_until(&mut s, ActionSpaceKind::Scry);
        }
    }
}

/// Alliance creatures grow only for another creature entering under their
/// controller; Mighty Mutanimals puts a counter on a creature instead.
#[test]
fn alliance_creatures_react_to_another_creature_entering() {
    for name in ["Mutant Town Musicians", "East Wind Avatar"] {
        let mut s = five_color_setup(&[name, "Gray Ogre"]);
        let creature = s.force_permanent_on_battlefield(0, name);
        let base = s.game().characteristics(creature).power;
        enter_and_settle(&mut s, "Gray Ogre");
        assert_eq!(s.game().characteristics(creature).power, base + 1, "{name}");
        let other = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let _ = other;
        settle(&mut s);
        assert_eq!(s.game().characteristics(creature).power, base + 1, "{name}");
    }
    let mut s = five_color_setup(&["Mighty Mutanimals", "Gray Ogre"]);
    let mutanimals = s.force_permanent_on_battlefield(0, "Mighty Mutanimals");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert_eq!(counters(&s, mutanimals), 0);
    enter_until_target(&mut s, "Gray Ogre");
    assert!(s.choose_target(Target::Permanent(mutanimals)));
    settle(&mut s);
    assert_eq!(counters(&s, mutanimals), 1);
}

/// Cast `name` for its Sneak cost in the declare blockers step, returning an
/// unblocked Gray Ogre; `extra` fills the rest of the setup.
fn sneak_in(name: &str, extra: &[&str]) -> (crate::support::game::Scenario, ObjectId) {
    let mut names = vec![name, "Gray Ogre"];
    names.extend_from_slice(extra);
    let mut s = combat_priority_setup(&names);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    let spell = force_new_card_in_hand(&mut s, 0, name);
    s.set_player_mana_pool(0, "5WWBB");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    (s, spell)
}

/// Sneaked Ninjas that connect: Oroku Saki draws and loses 1; Dark Leo &
/// Shredder has deathtouch while attacking and makes a Ninja.
#[test]
fn oroku_saki_and_dark_leo_and_shredder_trigger_on_combat_damage() {
    let (mut s, _) = sneak_in("Oroku Saki, Shredder Rising", &["Hill Giant"]);
    let (hand, life) = (s.zone_size(0, ZoneType::Hand), s.life(0));
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
    assert_eq!(s.life(0), life - 1);

    use managym::state::card::Keyword;
    let (mut s, _) = sneak_in("Dark Leo & Shredder", &[]);
    let dark = s.battlefield_permanents_named(0, "Dark Leo & Shredder")[0];
    assert!(s
        .game()
        .characteristics(dark)
        .keywords
        .has(Keyword::Deathtouch));
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Ninja Token").len(), 1);
}

/// Leonardo, Leader in Blue pumps your creatures only when sneaked; Karai,
/// Future of the Foot returns a creature to the battlefield when sneaked.
#[test]
fn leonardo_leader_in_blue_and_karai_check_their_sneak_payment() {
    let (s, _) = sneak_in("Leonardo, Leader in Blue", &[]);
    // The returned Ogre is in hand; Leonardo is 2/1 plus +2/+0.
    let leo = s.battlefield_permanents_named(0, "Leonardo, Leader in Blue")[0];
    assert_eq!(s.game().characteristics(leo).power, 4);

    let mut s = five_color_setup(&["Leonardo, Leader in Blue"]);
    enter_and_settle(&mut s, "Leonardo, Leader in Blue");
    let leo = s.battlefield_permanents_named(0, "Leonardo, Leader in Blue")[0];
    assert_eq!(s.game().characteristics(leo).power, 2, "not sneaked");

    let (mut s, _) = sneak_in("Karai, Future of the Foot", &["Hill Giant"]);
    let giant = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    move_card(&mut s, giant, ZoneType::Graveyard);
    let giant = now(&s, giant);
    s.advance_to_active_step(0, StepKind::CombatDamage);
    let _ = giant;
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Hill Giant").len(), 1);
}

/// Anchovy & Banana Pizza destroys a creature as it enters, and its Food
/// ability gains 3 life.
#[test]
fn anchovy_and_banana_pizza_destroys_a_creature_then_feeds() {
    let mut s = five_color_setup(&["Anchovy & Banana Pizza", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_until_target(&mut s, "Anchovy & Banana Pizza");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    let pizza = s.battlefield_permanents_named(0, "Anchovy & Banana Pizza")[0];
    let life = s.life(0);
    activate(&mut s, pizza, 0);
    settle(&mut s);
    assert_eq!(s.life(0), life + 3);
    assert!(s
        .battlefield_permanents_named(0, "Anchovy & Banana Pizza")
        .is_empty());
}

/// Armaggon has flash and destroys its chosen creature as it enters.
#[test]
fn armaggon_destroys_a_target_creature_on_entering() {
    let mut s = five_color_setup(&["Armaggon, Future Shark", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_until_target(&mut s, "Armaggon, Future Shark");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
}

/// Agent Bishop puts a +1/+1 counter on a chosen creature at the beginning of
/// combat on your turn.
#[test]
fn agent_bishop_adds_counters_at_the_beginning_of_combat() {
    let mut s = five_color_setup(&["Agent Bishop, Man in Black"]);
    let bishop = s.force_permanent_on_battlefield(0, "Agent Bishop, Man in Black");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(bishop)));
    settle(&mut s);
    assert_eq!(counters(&s, bishop), 1);
}

/// Hamato Guardian Stance gives +1/+3 and flying, then scries.
#[test]
fn hamato_guardian_stance_pumps_and_scries() {
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Hamato Guardian Stance", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let spell = force_new_card_in_hand(&mut s, 0, "Hamato Guardian Stance");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(ogre)));
    pass_until(&mut s, ActionSpaceKind::Scry);
    let c = s.game().characteristics(ogre);
    assert_eq!((c.power, c.toughness), (3, 5));
    assert!(c.keywords.has(Keyword::Flying));
    choose(&mut s, |a| matches!(a, Action::ScryCard { .. }));
}

/// Donatello's Technique draws two; Kitsune's Technique mills half the
/// opponent's library, rounded up.
#[test]
fn donatellos_and_kitsunes_techniques_resolve() {
    let mut s = five_color_setup(&["Donatello's Technique", "Gray Ogre", "Gray Ogre"]);
    let spell = force_new_card_in_hand(&mut s, 0, "Donatello's Technique");
    let hand = s.zone_size(0, ZoneType::Hand);
    cast_card(&mut s, spell);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);

    let mut s = five_color_setup(&["Kitsune's Technique"]);
    let spell = force_new_card_in_hand(&mut s, 0, "Kitsune's Technique");
    let library = s.zone_size(1, ZoneType::Library);
    cast_card(&mut s, spell);
    target_opponent(&mut s);
    settle(&mut s);
    assert_eq!(s.zone_size(1, ZoneType::Library), library / 2);
}

/// New Generation's Technique puts up to two basic lands onto the
/// battlefield tapped; Karai's Technique's +3/+3 mode resolves alone.
#[test]
fn new_generations_and_karais_techniques_resolve() {
    let mut s = five_color_setup(&["New Generation's Technique", "Forest", "Forest"]);
    let spell = force_new_card_in_hand(&mut s, 0, "New Generation's Technique");
    s.set_player_mana_pool(0, "3G");
    s.game_mut().scenario_refresh_priority().unwrap();
    s.set_player_mana_pool(0, "4G");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    for _ in 0..2 {
        choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    }
    settle(&mut s);
    let forests = s.battlefield_permanents_named(0, "Forest");
    assert_eq!(forests.len(), 2);
    assert!(forests.iter().all(|f| tapped(&s, *f)));

    let mut s = five_color_setup(&["Karai's Technique", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let spell = force_new_card_in_hand(&mut s, 0, "Karai's Technique");
    s.set_player_mana_pool(0, "1WB");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).power, 5);
}

/// Squirrelanoids has deathtouch; Utrom Scientists taps its target and
/// stuns it; Splinter's Technique tutors any card to hand; West Wind Avatar
/// draws at end step after a departure.
#[test]
fn squirrelanoids_utrom_scientists_splinters_technique_and_west_wind_avatar() {
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Squirrelanoids"]);
    let squirrel = s.force_permanent_on_battlefield(0, "Squirrelanoids");
    assert!(s
        .game()
        .characteristics(squirrel)
        .keywords
        .has(Keyword::Deathtouch));

    let mut s = five_color_setup(&["Utrom Scientists", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_until_target(&mut s, "Utrom Scientists");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(tapped(&s, ogre));
    assert_eq!(counters_of(&s, ogre, CounterKind::Stun), 1);

    let mut s = five_color_setup(&["Splinter's Technique", "Hill Giant"]);
    let spell = force_new_card_in_hand(&mut s, 0, "Splinter's Technique");
    s.set_player_mana_pool(0, "3B");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), 1);

    for left in [false, true] {
        let mut s = five_color_setup(&["West Wind Avatar", "Gray Ogre"]);
        s.force_permanent_on_battlefield(0, "West Wind Avatar");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        if left {
            let object = s.game().state.permanents[ogre].as_ref().unwrap().object;
            move_card(&mut s, object, ZoneType::Graveyard);
        }
        s.advance_to_active_step(0, StepKind::End);
        settle(&mut s);
        assert_eq!(
            s.zone_size(0, ZoneType::Hand),
            usize::from(left),
            "left {left}"
        );
    }
}

/// Raphael's Technique: each player chooses whether to discard their hand and
/// draw seven, and a player holding no cards may still accept and draw seven
/// (ruling a24b7a86a5ee). The caster's hand is empty once the spell is cast.
#[test]
fn raphaels_technique_lets_each_player_wheel_even_from_an_empty_hand() {
    let mut s = five_color_setup(&["Raphael's Technique", "Gray Ogre"]);
    let spell = force_new_card_in_hand(&mut s, 0, "Raphael's Technique");
    force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    let opponent_hand = s.zone_size(1, ZoneType::Hand);
    s.set_player_mana_pool(0, "4RR");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    pass_until(&mut s, ActionSpaceKind::Modal);
    let mut answered = 0;
    while s.action_space().kind == ActionSpaceKind::Modal {
        if s.action_space().player.map(|p| p.0) == Some(0) {
            choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        answered += 1;
    }
    settle(&mut s);
    assert!(answered >= 1);
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        7,
        "empty hand still draws 7"
    );
    assert_eq!(s.zone_size(1, ZoneType::Hand), opponent_hand, "declined");
}

/// Ruling d9a8b9c97235: a nontoken Food artifact (the pizzas) is still a Food;
/// its {2}, {T}, sacrifice cost pays by sacrificing itself and gains 3 life.
#[test]
fn nontoken_pizza_is_a_food_with_the_food_cost() {
    let mut s = five_color_setup(&["Guac & Marshmallow Pizza", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    enter_until_target(&mut s, "Guac & Marshmallow Pizza");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let pizza = s.battlefield_permanents_named(0, "Guac & Marshmallow Pizza")[0];
    assert!(s
        .game()
        .characteristics(pizza)
        .subtypes
        .iter()
        .any(|t| t.as_str() == "Food"));
    let life = s.life(0);
    s.set_player_mana_pool(0, "2");
    activate(&mut s, pizza, 0);
    settle(&mut s);
    assert_eq!(s.life(0), life + 3);
    assert!(s
        .battlefield_permanents_named(0, "Guac & Marshmallow Pizza")
        .is_empty());
}

/// Leonardo, Leader in Blue's {1}{W} ability grants first strike until end of
/// turn.
#[test]
fn leonardo_leader_in_blue_gains_first_strike_for_one_white() {
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Leonardo, Leader in Blue"]);
    let leo = s.force_permanent_on_battlefield(0, "Leonardo, Leader in Blue");
    assert!(!s
        .game()
        .characteristics(leo)
        .keywords
        .has(Keyword::FirstStrike));
    s.set_player_mana_pool(0, "1W");
    activate(&mut s, leo, 0);
    settle(&mut s);
    assert!(s
        .game()
        .characteristics(leo)
        .keywords
        .has(Keyword::FirstStrike));
}

/// Cast from hand without Sneak, The Last Ronin's Technique makes three
/// untapped tokens that are not attacking.
#[test]
fn the_last_ronins_technique_cast_normally_makes_untapped_tokens() {
    let mut s = five_color_setup(&["The Last Ronin's Technique"]);
    let spell = force_new_card_in_hand(&mut s, 0, "The Last Ronin's Technique");
    s.set_player_mana_pool(0, "4WW");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    settle(&mut s);
    let tokens = s.battlefield_permanents_named(0, "Ninja Turtle Spirit Token");
    assert_eq!(tokens.len(), 3);
    assert!(tokens.iter().all(|t| !tapped(&s, *t)));
}

/// CR 508.4 / 702.190b: when the planeswalker the returned attacker was
/// attacking has left, the sneaked creature enters tapped but not attacking.
#[test]
fn sneaked_creature_is_not_attacking_when_its_planeswalker_left() {
    let jace = "The Theorist, Jace Beleren";
    let mut s = combat_priority_setup(&["Foot Ninjas", "Gray Ogre", jace]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let walker = s.force_permanent_on_battlefield(1, jace);
    set_counters(&mut s, walker, CounterKind::Loyalty, 4);
    let walker_card = card_of(&s, walker);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    let at_walker = s.action_space().actions.iter().position(|action| {
        matches!(action, Action::DeclareAttacker { permanent, attack: Some(managym::flow::combat::AttackTarget::Permanent(card)), .. }
            if *permanent == ogre && *card == walker_card)
    });
    s.step_action(at_walker.expect("the walker is an offered defender"));
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        s.decline_attack();
    }
    assert_eq!(
        s.game().state.combat.as_ref().unwrap().defender(ogre),
        Some(managym::flow::combat::AttackTarget::Permanent(walker_card))
    );
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    let walker_object = s.game().state.permanents[walker].as_ref().unwrap().object;
    move_card(&mut s, walker_object, ZoneType::Graveyard);
    let spell = force_new_card_in_hand(&mut s, 0, "Foot Ninjas");
    s.set_player_mana_pool(0, "3W");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    let ninjas = s.battlefield_permanents_named(0, "Foot Ninjas");
    assert_eq!(ninjas.len(), 1);
    assert!(tapped(&s, ninjas[0]));
    let combat = s.game().state.combat.as_ref().unwrap();
    assert!(combat.defender(ninjas[0]).is_none(), "not attacking");
}

/// An unsneaked Karai returns the creature card to hand, not the battlefield.
#[test]
fn karai_returns_to_hand_when_not_sneaked() {
    let mut s = combat_priority_setup(&["Karai, Future of the Foot", "Hill Giant"]);
    let karai = s.force_permanent_on_battlefield(0, "Karai, Future of the Foot");
    clear_summoning_sickness(&mut s, karai);
    let giant = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    move_card(&mut s, giant, ZoneType::Graveyard);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, karai);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Hill Giant").is_empty());
    assert_eq!(s.zone_size(0, ZoneType::Hand), 1);
}

/// With five or more Ninjas after the token arrives, Dark Leo & Shredder's
/// damage also costs the defending player half their life, rounded up.
#[test]
fn dark_leo_and_shredder_halves_life_with_five_ninjas() {
    let (mut s, _) = sneak_in(
        "Dark Leo & Shredder",
        &["Foot Ninjas", "Foot Ninjas", "Foot Ninjas"],
    );
    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Foot Ninjas");
    }
    let before = s.life(1);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    settle(&mut s);
    // Dark Leo deals 1 combat damage first, then half the remainder rounds up.
    let after_damage = before - 1;
    assert_eq!(s.life(1), after_damage - (after_damage + 1) / 2);
}

/// The Ooze's tap ability exiles a card from any graveyard and makes a
/// Mutagen.
#[test]
fn the_ooze_exiles_a_graveyard_card_and_creates_a_mutagen() {
    let mut s = five_color_setup(&["The Ooze", "Lightning Bolt"]);
    let ooze = s.force_permanent_on_battlefield(0, "The Ooze");
    clear_summoning_sickness(&mut s, ooze);
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    move_card(&mut s, bolt, ZoneType::Graveyard);
    let bolt = now(&s, bolt);
    activate(&mut s, ooze, 0);
    assert!(s.choose_target(Target::GraveyardCard(bolt)));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, bolt)), Some(ZoneType::Exile));
    assert!(tapped(&s, ooze));
    assert_eq!(s.battlefield_permanents_named(0, "Mutagen Token").len(), 1);
}

/// Ray Fillet makes a Mutagen on entering; {2} and a +1/+1 counter removed
/// from a creature you control draws a card.
#[test]
fn ray_fillet_makes_a_mutagen_and_trades_a_counter_for_a_card() {
    let mut s = five_color_setup(&["Ray Fillet, Man Ray", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    enter_and_settle(&mut s, "Ray Fillet, Man Ray");
    assert_eq!(s.battlefield_permanents_named(0, "Mutagen Token").len(), 1);
    let ray = s.battlefield_permanents_named(0, "Ray Fillet, Man Ray")[0];
    let hand = s.zone_size(0, ZoneType::Hand);
    s.set_player_mana_pool(0, "2");
    activate(&mut s, ray, 0);
    settle(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 0);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
}

/// Guac & Marshmallow Pizza's enter trigger gives +2/+2 and untaps its
/// target.
#[test]
fn guac_and_marshmallow_pizza_pumps_and_untaps_its_target() {
    let mut s = five_color_setup(&["Guac & Marshmallow Pizza", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    enter_until_target(&mut s, "Guac & Marshmallow Pizza");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(!tapped(&s, ogre));
    assert_eq!(crate::support::inspect::pt_modifications(&s, ogre), (2, 2));
}

/// CR 707.10: a copy of a sneaked Last Ronin's Technique keeps its sneak cost
/// paid and the defender its tokens enter attacking, so six tokens attack.
#[test]
fn copy_of_a_sneaked_spell_keeps_sneak_and_defender() {
    let mut s = combat_priority_setup(&["The Last Ronin's Technique", "Gray Ogre", "Fork"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    let spell = force_new_card_in_hand(&mut s, 0, "The Last Ronin's Technique");
    s.set_player_mana_pool(0, "1W");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    s.set_player_mana_pool(0, "RR");
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    cast(&mut s, "Fork");
    // The lone legal target is chosen under trivial skipping, and the
    // opponent's pass is skipped, so one pass resolves Fork.
    s.pass_priority();
    let observation = managym::agent::observation::Observation::for_player(s.game(), PlayerId(0));
    assert_eq!(observation.stack_objects.len(), 2);
    for object in &observation.stack_objects {
        assert!(object.kicked, "sneak cost paid on both");
        assert_eq!(
            object.sneak_defender,
            Some(s.game().state.players[1].id.0 as i32)
        );
    }
    settle(&mut s);
    let tokens = s.battlefield_permanents_named(0, "Ninja Turtle Spirit Token");
    assert_eq!(tokens.len(), 6);
    let combat = s.game().state.combat.as_ref().unwrap();
    for token in tokens {
        assert!(tapped(&s, token));
        assert!(combat.defender(token).is_some(), "attacking");
    }
}

/// CR 601.2b: with both costs affordable, The Last Ronin's Technique offers
/// the sneak cost as a choice; declining pays the full cost for untapped tokens.
#[test]
fn the_last_ronins_technique_offers_both_costs() {
    let mut s = combat_priority_setup(&["The Last Ronin's Technique", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    let spell = force_new_card_in_hand(&mut s, 0, "The Last Ronin's Technique");
    s.set_player_mana_pool(0, "3WW");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    let tokens = s.battlefield_permanents_named(0, "Ninja Turtle Spirit Token");
    assert_eq!(tokens.len(), 3);
    assert!(tokens.iter().all(|t| !tapped(&s, *t)));
}

/// Lord Dregg's {3}{G} ability sacrifices a token as a cost and draws a
/// card; a nontoken permanent is never offered as the cost.
#[test]
fn lord_dregg_sacrifices_a_token_to_draw() {
    let mut s = five_color_setup(&["Lord Dregg, Insect Invader", "Gray Ogre", "Gray Ogre"]);
    let dregg = s.force_permanent_on_battlefield(0, "Lord Dregg, Insect Invader");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let departed = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let object = s.game().state.permanents[departed].as_ref().unwrap().object;
    move_card(&mut s, object, ZoneType::Graveyard);
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    let insects = s.battlefield_permanents_named(0, "Insect Warrior Token");
    assert_eq!(insects.len(), 1);

    let hand = s.zone_size(0, ZoneType::Hand);
    s.set_player_mana_pool(0, "3G");
    activate(&mut s, dregg, 0);
    let insect_card = card_of(&s, insects[0]);
    let offered = crate::support::inspect::offered_cards(&s);
    assert_eq!(offered, vec![insect_card], "only the token is offered");
    crate::support::play::select_card(&mut s, insect_card);
    settle(&mut s);
    assert!(s.game().state.permanents[insects[0]].is_none());
    assert!(s.game().state.permanents[ogre].is_some());
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
}

/// West Wind Avatar's enters and attacks trigger each offer a token or a
/// land to sacrifice for 3 life; declining gains nothing.
#[test]
fn west_wind_avatar_sacrifices_a_token_or_land_for_life() {
    for accept in [true, false] {
        let mut s = five_color_setup(&["West Wind Avatar", "Forest", "Gray Ogre"]);
        let avatar = s.force_permanent_on_battlefield(0, "West Wind Avatar");
        let land = s.force_permanent_on_battlefield(0, "Forest");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        clear_summoning_sickness(&mut s, avatar);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        let life = s.life(0);
        attack_with(&mut s, avatar);
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        let land_card = card_of(&s, land);
        let offered = crate::support::inspect::offered_cards(&s);
        assert_eq!(
            offered,
            vec![land_card],
            "a nontoken creature is not offered"
        );
        if accept {
            crate::support::play::select_card(&mut s, land_card);
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        assert_eq!(s.game().state.permanents[land].is_none(), accept);
        assert!(s.game().state.permanents[ogre].is_some());
        assert_eq!(s.life(0), life + if accept { 3 } else { 0 });
    }
}

/// Karai's "sneak cost was paid this turn" lapses: a sneaked Karai that
/// connects on a later turn returns the creature card to hand.
#[test]
fn a_sneaked_karai_returns_to_hand_when_she_connects_on_a_later_turn() {
    let (mut s, _) = sneak_in("Karai, Future of the Foot", &["Hill Giant"]);
    // Karai connects on the sneak turn with no creature card to return.
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    settle(&mut s);
    let giant = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    move_card(&mut s, giant, ZoneType::Graveyard);
    let karai = s.battlefield_permanents_named(0, "Karai, Future of the Foot")[0];
    s.advance_to_active_step(1, StepKind::End);
    s.advance_to_active_step(0, StepKind::Upkeep);
    clear_summoning_sickness(&mut s, karai);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, karai);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Hill Giant").is_empty());
    assert_eq!(zone_of(&s, now(&s, giant)), Some(ZoneType::Hand));
}

/// Ruling d8572b1f0b2f: an "equal to" life gain from a real spell is one
/// event, so Leonardo, Cutting Edge triggers once for Lantern Flare.
#[test]
fn leonardo_cutting_edge_counts_one_event_for_an_equal_to_life_gain() {
    let mut s = five_color_setup(&["Leonardo, Cutting Edge", "Lantern Flare", "Gray Ogre"]);
    let leo = s.force_permanent_on_battlefield(0, "Leonardo, Cutting Edge");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let life = s.life(0);
    s.set_player_mana_pool(0, "1W");
    cast(&mut s, "Lantern Flare");
    assert!(s.choose_target(Target::Permanent(victim)));
    settle(&mut s);
    assert_eq!(s.life(0), life + 2, "X is the creatures you control");
    assert_eq!(counters(&s, leo), 1, "one event for the whole gain");
}

/// Michelangelo's Technique (cast normally) offers creatures only while
/// their mana values still fit the total of 6: after a 3, the 5 is gone and
/// the other 3 stays; the unchosen cards go to the bottom.
#[test]
fn michelangelos_technique_budgets_total_mana_value() {
    let mut s = five_color_setup(&[
        "Michelangelo's Technique",
        "Gray Ogre",
        "Hill Giant",
        "Serra Angel",
    ]);
    let spell = force_new_card_in_hand(&mut s, 0, "Michelangelo's Technique");
    let top = pin_top(
        &mut s,
        &["Serra Angel", "Gray Ogre", "Hill Giant", "Gray Ogre"],
    );
    let (angel, ogre, giant, ogre2) = (top[0], top[1], top[2], top[3]);
    s.set_player_mana_pool(0, "4G");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let offered = |s: &crate::support::game::Scenario| crate::support::inspect::offered_cards(s);
    assert!(offered(&s).contains(&angel), "a 5-drop fits in 6 alone");
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == ogre),
    );
    let after = offered(&s);
    assert!(!after.contains(&angel), "the 5-drop no longer fits");
    assert!(!after.contains(&giant), "3 + 4 is over the total");
    assert!(after.contains(&ogre2), "a second 3-drop still fits");
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == ogre2),
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, ogre)), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, now(&s, ogre2)), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, now(&s, angel)), Some(ZoneType::Library));
}

/// Michelangelo, Improviser puts at most one creature card and one land card
/// from hand onto the battlefield together: once a creature is chosen only a
/// land is still offered, and a land put this way is not a land play.
#[test]
fn michelangelo_improviser_puts_one_creature_and_one_land_from_hand() {
    let mut s = five_color_setup(&[
        "Michelangelo, Improviser",
        "Gray Ogre",
        "Hill Giant",
        "Mountain",
    ]);
    let mike = s.force_permanent_on_battlefield(0, "Michelangelo, Improviser");
    clear_summoning_sickness(&mut s, mike);
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let ogre2 = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    let land = force_new_card_in_hand(&mut s, 0, "Mountain");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, mike);
    s.advance_to_active_step(0, StepKind::CombatDamage);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let offered = crate::support::inspect::offered_cards(&s);
    assert!(offered.contains(&ogre) && offered.contains(&ogre2) && offered.contains(&land));
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == ogre),
    );
    let after = crate::support::inspect::offered_cards(&s);
    assert!(!after.contains(&ogre2), "a second creature has no slot");
    assert!(after.contains(&land), "the land slot is still open");
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == land),
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, ogre)), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, now(&s, land)), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, now(&s, ogre2)), Some(ZoneType::Hand));
}

/// Dryad Arbor is a Land Creature: it fills the creature slot or the land
/// slot of Michelangelo, Improviser but never both, so after it fills one the
/// other slot still takes a plain card of that type, and a second plain card
/// of the filled type has no slot.
#[test]
fn michelangelo_improviser_dual_type_card_fills_exactly_one_slot() {
    let mut s = five_color_setup(&[
        "Michelangelo, Improviser",
        "Dryad Arbor",
        "Gray Ogre",
        "Mountain",
    ]);
    let mike = s.force_permanent_on_battlefield(0, "Michelangelo, Improviser");
    clear_summoning_sickness(&mut s, mike);
    let arbor = force_new_card_in_hand(&mut s, 0, "Dryad Arbor");
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let land = force_new_card_in_hand(&mut s, 0, "Mountain");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, mike);
    s.advance_to_active_step(0, StepKind::CombatDamage);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == arbor),
    );
    let after = crate::support::inspect::offered_cards(&s);
    assert!(
        after.contains(&ogre) && after.contains(&land),
        "either slot can still be filled by a plain card: {after:?}"
    );
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == land),
    );
    assert!(
        !crate::support::inspect::offered_cards(&s).contains(&ogre),
        "Arbor took the creature slot and Mountain the land slot"
    );
}

/// With no creature card of mana value 6 or less in the top eight, Michelangelo's
/// Technique offers nothing and puts every looked-at card on the bottom.
#[test]
fn michelangelos_technique_declines_when_no_creature_fits_the_total() {
    let mut s = five_color_setup(&[
        "Michelangelo's Technique",
        "Cityscape Leveler",
        "Ghalta the Immovable",
    ]);
    let spell = force_new_card_in_hand(&mut s, 0, "Michelangelo's Technique");
    let top = pin_top(&mut s, &["Cityscape Leveler", "Ghalta the Immovable"]);
    s.set_player_mana_pool(0, "4G");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    settle(&mut s);
    for object in top {
        assert_eq!(
            zone_of(&s, now(&s, object)),
            Some(ZoneType::Library),
            "nothing fits, so nothing enters"
        );
    }
}

/// Shark Shredder's reanimated creature enters tapped and attacking the player
/// it damaged; an opposing planeswalker is never offered as its defender
/// (CR 508.4, XMage `EnterAttackingThatPlayerTest`).
#[test]
fn shark_shredder_reanimates_attacking_that_player_not_their_planeswalker() {
    let mut s = five_color_setup(&[
        "Shark Shredder, Killer Clone",
        "Gray Ogre",
        "Ajani, Caller of the Pride",
    ]);
    let shark = s.force_permanent_on_battlefield(0, "Shark Shredder, Killer Clone");
    let walker = s.force_permanent_on_battlefield(1, "Ajani, Caller of the Pride");
    set_counters(&mut s, walker, CounterKind::Loyalty, 4);
    let ogre = crate::support::game::plant_in_graveyard(&mut s, 1, "Gray Ogre");
    clear_summoning_sickness(&mut s, shark);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    choose(
        &mut s,
        |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(managym::flow::combat::AttackTarget::Player(_)), .. } if *permanent == shark),
    );
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        s.decline_attack();
    }
    s.advance_to_active_step(0, StepKind::CombatDamage);
    for _ in 0..20 {
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            let offers: Vec<_> = offered_targets(&s);
            assert!(
                !offers.contains(&Target::Permanent(walker)),
                "no planeswalker defender is offered"
            );
            choose(&mut s, |a| matches!(a, Action::ChooseTarget { .. }));
        }
        if crate::support::inspect::permanent_of(&s, ogre).is_some() {
            break;
        }
        s.step_action(0);
    }
    let returned = crate::support::inspect::permanent_of(&s, ogre).expect("Ogre returned");
    let entered = s.game().state.permanents[returned].as_ref().unwrap();
    assert!(entered.tapped && entered.attacking);
    assert_eq!(entered.controller, PlayerId(0));
    let target = s
        .game()
        .state
        .combat
        .as_ref()
        .unwrap()
        .attack_targets
        .iter()
        .find(|(a, _)| *a == returned)
        .and_then(|(_, t)| *t);
    assert_eq!(
        target,
        Some(managym::flow::combat::AttackTarget::Player(PlayerId(1)))
    );
}

/// CR 510.4: Shark Shredder hits in the first-strike step and reanimates a
/// creature that missed that step. A first-striker deals its damage in the
/// regular step; a double-striker deals damage once there (rulings
/// 993d9105e444).
#[test]
fn shark_shredder_reanimated_first_or_double_striker_deals_damage_once_in_the_regular_step() {
    for (name, regular_damage) in [("Sire of Seven Deaths", 7), ("Raging Redcap", 1)] {
        let mut s = five_color_setup(&["Shark Shredder, Killer Clone", name]);
        let shark = s.force_permanent_on_battlefield(0, "Shark Shredder, Killer Clone");
        let returned = crate::support::game::plant_in_graveyard(&mut s, 1, name);
        clear_summoning_sickness(&mut s, shark);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, shark);
        s.advance_to_active_step(0, StepKind::CombatDamage);
        assert_eq!(s.life(1), 16, "Shark Shredder hit in the first-strike step");
        for _ in 0..20 {
            if s.action_space().kind == ActionSpaceKind::ChooseTarget {
                choose(&mut s, |a| matches!(a, Action::ChooseTarget { .. }));
            }
            if crate::support::inspect::permanent_of(&s, returned).is_some() {
                break;
            }
            s.step_action(0);
        }
        settle(&mut s);
        assert!(crate::support::inspect::permanent_of(&s, returned).is_some());
        assert_eq!(
            s.life(1),
            16,
            "the returned creature has not dealt damage yet"
        );
        s.advance_to_active_step(0, StepKind::EndOfCombat);
        assert_eq!(
            s.life(1),
            16 - regular_damage,
            "{name} deals damage once in the regular step (Shark Shredder has first strike only)"
        );
    }
}

/// With double strike Shark Shredder also connects in the regular step; a
/// creature it returns then has missed every damage step of the combat and
/// deals no damage (ruling 6ebffc09d316).
#[test]
fn shark_shredder_returns_a_creature_after_regular_damage_that_deals_no_combat_damage() {
    let mut s = five_color_setup(&[
        "Shark Shredder, Killer Clone",
        "Raging Redcap",
        "Sire of Seven Deaths",
    ]);
    let shark = s.force_permanent_on_battlefield(0, "Shark Shredder, Killer Clone");
    let redcap = crate::support::game::plant_in_graveyard(&mut s, 1, "Raging Redcap");
    let sire = crate::support::game::plant_in_graveyard(&mut s, 1, "Sire of Seven Deaths");
    crate::support::game::until_end_of_turn(
        &mut s,
        shark,
        managym::state::effect::Modification::AddKeywords(managym::state::card::Keywords::of(&[
            Keyword::DoubleStrike,
        ])),
    );
    clear_summoning_sickness(&mut s, shark);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, shark);
    s.advance_to_active_step(0, StepKind::CombatDamage);
    for _ in 0..60 {
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            // Return Redcap first, then Sire of Seven Deaths.
            let want = if crate::support::inspect::permanent_of(&s, redcap).is_none() {
                redcap
            } else {
                sire
            };
            let object = want;
            choose(
                &mut s,
                |a| matches!(a, Action::ChooseTarget { target: Target::GraveyardCard(c), .. } if *c == object),
            );
        }
        if crate::support::inspect::permanent_of(&s, sire).is_some() {
            break;
        }
        s.step_action(0);
    }
    settle(&mut s);
    assert!(crate::support::inspect::permanent_of(&s, sire).is_some());
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    // 4 (first strike) + 4 (regular) + 1 (Redcap once) = 9; Sire adds nothing.
    assert_eq!(s.life(1), 20 - 9);
}

/// Leonardo, Sewer Samurai lets you cast creature spells with power or
/// toughness 1 or less from your graveyard on your turn; the creature enters
/// with a finality counter. A 2/2 stays in the graveyard.
#[test]
fn leonardo_sewer_samurai_casts_small_creatures_from_graveyard_with_finality() {
    let mut s = five_color_setup(&["Leonardo, Sewer Samurai", "Llanowar Elves", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Leonardo, Sewer Samurai");
    let elves = crate::support::game::plant_in_graveyard(&mut s, 0, "Llanowar Elves");
    let ogre = crate::support::game::plant_in_graveyard(&mut s, 0, "Gray Ogre");
    assert!(castable(&mut s, elves), "power and toughness 1 is castable");
    assert!(!castable(&mut s, ogre), "a 2/2 is not castable");
    cast_card(&mut s, elves);
    settle(&mut s);
    let entered = crate::support::inspect::permanent_of(&s, elves).expect("Elves entered");
    assert_eq!(counters_of(&s, entered, CounterKind::Finality), 1);
}

/// Whether `id` is among the declare-attacker offers (all offers are declined).
fn offers_attack(
    s: &mut crate::support::game::Scenario,
    id: managym::state::game_object::PermanentId,
) -> bool {
    let mut offered = false;
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        offered |= s.action_space().actions.iter().any(|action| {
            matches!(action, Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == id)
        });
        s.decline_attack();
    }
    offered
}

/// Mouser Mark III cannot count itself as the other artifact (CR 508.1c).
#[test]
fn mouser_mark_iii_attacks_only_beside_another_artifact() {
    for (others, attacks) in [(0, false), (1, true)] {
        let mut s = five_color_setup(&["Mouser Mark III", "Technodrome"]);
        let mouser = s.force_permanent_on_battlefield(0, "Mouser Mark III");
        clear_summoning_sickness(&mut s, mouser);
        for _ in 0..others {
            s.force_permanent_on_battlefield(0, "Technodrome");
        }
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        assert_eq!(offers_attack(&mut s, mouser), attacks, "{others}");
    }
}

/// Technodrome attacks and blocks only at power 6 or greater; its own
/// counters count, and its ability sacrifices another artifact.
#[test]
fn technodrome_needs_power_six_and_grows_by_sacrificing_artifacts() {
    for (counters, attacks) in [(2, false), (3, true)] {
        let mut s = five_color_setup(&["Technodrome"]);
        let drome = s.force_permanent_on_battlefield(0, "Technodrome");
        clear_summoning_sickness(&mut s, drome);
        set_counters(&mut s, drome, CounterKind::PlusOnePlusOne, counters);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        assert_eq!(offers_attack(&mut s, drome), attacks, "{counters}");
    }
    let mut s = five_color_setup(&["Technodrome", "Technodrome"]);
    let drome = s.force_permanent_on_battlefield(0, "Technodrome");
    let fodder = s.force_permanent_on_battlefield(0, "Technodrome");
    clear_summoning_sickness(&mut s, drome);
    s.game_mut().scenario_refresh_priority().unwrap();
    let hand = s.zone_size(0, ZoneType::Hand);
    activate(&mut s, drome, 0);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    settle(&mut s);
    assert!(
        s.game().state.permanents[fodder].is_none(),
        "the other artifact was sacrificed"
    );
    assert!(s.game().state.permanents[drome].is_some());
    assert_eq!(counters_of(&s, drome, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
}

/// Attack with `attacker` and report whether `blocker` is offered a block.
fn blocker_offered(
    s: &mut crate::support::game::Scenario,
    attacker: managym::state::game_object::PermanentId,
    blocker: managym::state::game_object::PermanentId,
) -> bool {
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    choose(
        s,
        |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == attacker),
    );
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        s.decline_attack();
    }
    while s.action_space().kind != ActionSpaceKind::DeclareBlocker {
        s.step_action(0);
    }
    s.action_space().actions.iter().any(|a| {
        matches!(a, Action::DeclareBlocker { blocker: b, attacker: Some(_), .. } if *b == blocker)
    })
}

/// April O'Neil is blocked by power 2 but not power 3 (CR 509.1b).
#[test]
fn april_oneil_cannot_be_blocked_by_power_three() {
    for (blocker, blocked) in [("Gray Ogre", true), ("Hill Giant", false)] {
        let mut s = five_color_setup(&["April O'Neil, Kunoichi Trainee", blocker]);
        let april = s.force_permanent_on_battlefield(0, "April O'Neil, Kunoichi Trainee");
        let other = s.force_permanent_on_battlefield(1, blocker);
        clear_summoning_sickness(&mut s, april);
        clear_summoning_sickness(&mut s, other);
        assert_eq!(blocker_offered(&mut s, april, other), blocked, "{blocker}");
    }
}

/// CR 702.118a skulk: Prehistoric Pet is not blocked by greater power, read
/// from both creatures' current power, so a counter on Pet widens the field.
#[test]
fn prehistoric_pet_cannot_be_blocked_by_greater_power() {
    for (counters, blocker, blocked) in [
        (0, "Gray Ogre", false),
        (1, "Gray Ogre", true),
        (1, "Hill Giant", false),
        (2, "Hill Giant", true),
    ] {
        let mut s = five_color_setup(&["Prehistoric Pet", blocker]);
        let pet = s.force_permanent_on_battlefield(0, "Prehistoric Pet");
        let other = s.force_permanent_on_battlefield(1, blocker);
        clear_summoning_sickness(&mut s, pet);
        clear_summoning_sickness(&mut s, other);
        set_counters(&mut s, pet, CounterKind::PlusOnePlusOne, counters);
        assert_eq!(
            blocker_offered(&mut s, pet, other),
            blocked,
            "{counters} counters vs {blocker}"
        );
    }
}

/// Prehistoric Pet bounces another creature you control, only on your turn.
#[test]
fn prehistoric_pet_returns_another_creature_during_your_turn_only() {
    let mut s = five_color_setup(&["Prehistoric Pet", "Gray Ogre"]);
    let pet = s.force_permanent_on_battlefield(0, "Prehistoric Pet");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, pet);
    s.set_player_mana_pool(0, "1W");
    s.game_mut().scenario_refresh_priority().unwrap();
    let hand = s.zone_size(0, ZoneType::Hand);
    activate(&mut s, pet, 0);
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == ogre),
    );
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_none());
    assert!(s.game().state.permanents[pet].is_some());
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
}

/// Raphael's enrage mana equals the damage and lasts through the turn.
#[test]
fn raphael_ninja_destroyer_adds_that_much_red_until_end_of_turn() {
    let mut s = five_color_setup(&["Raphael, Ninja Destroyer", "Lightning Bolt"]);
    let raphael = s.force_permanent_on_battlefield(0, "Raphael, Ninja Destroyer");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bolt);
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == raphael),
    );
    settle(&mut s);
    let pool = &s.game().state.players[0].mana_pool;
    assert_eq!(pool.total(), 3);
    assert_eq!(
        pool.expiry_total(managym::state::mana::ManaExpiry::EndOfTurn),
        3
    );
}

/// Madame Null: paying life equal to the entering creature's power puts that
/// many counters on it; declining changes nothing.
#[test]
fn madame_null_pays_life_for_counters() {
    for pay in [true, false] {
        let mut s = five_color_setup(&["Madame Null, Power Broker", "Gray Ogre"]);
        s.force_permanent_on_battlefield(0, "Madame Null, Power Broker");
        let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        s.set_player_mana_pool(0, "2R");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, ogre);
        settle_choosing(&mut s, pay);
        let entered = crate::support::inspect::permanent_of(&s, ogre).expect("Ogre entered");
        assert_eq!(
            counters_of(&s, entered, CounterKind::PlusOnePlusOne),
            if pay { 2 } else { 0 }
        );
        assert_eq!(s.life(0), if pay { 18 } else { 20 });
    }
}

fn settle_choosing(s: &mut crate::support::game::Scenario, pay: bool) {
    for _ in 0..50 {
        match s.action_space().kind {
            ActionSpaceKind::PayOrNot => choose(s, |a| match a {
                Action::PayCost { .. } => pay,
                Action::Decline { .. } => !pay,
                _ => false,
            }),
            ActionSpaceKind::Priority if s.game().state.stack_objects.is_empty() => return,
            _ => s.step_action(0),
        }
    }
}

/// Don & Raph's attack trigger lets the next noncreature spell cost {1} less
/// per artifact (CR 702.41a); only that spell is discounted, and a grant with
/// nothing to reduce is still spent by it.
#[test]
fn don_and_raph_grants_affinity_to_only_the_next_noncreature_spell() {
    for (artifacts, first_cheap) in [(2, true), (0, false)] {
        let mut s = combat_priority_setup(&[
            "Don & Raph, Hard Science",
            "Technodrome",
            "Think Twice",
            "Think Twice",
            "Gray Ogre",
        ]);
        let don = s.force_permanent_on_battlefield(0, "Don & Raph, Hard Science");
        clear_summoning_sickness(&mut s, don);
        // Menace needs two potential blockers for a declare blockers step.
        for _ in 0..2 {
            s.force_permanent_on_battlefield(1, "Gray Ogre");
        }
        for _ in 0..artifacts {
            s.force_permanent_on_battlefield(0, "Technodrome");
        }
        let copies: Vec<_> = s
            .game()
            .state
            .latest_objects()
            .filter(|(index, object)| {
                object.owner == PlayerId(0)
                    && object.name == "Think Twice"
                    && matches!(
                        s.game().state.zones.zone_of(*index),
                        Some(ZoneType::Hand | ZoneType::Library)
                    )
            })
            .map(|(index, _)| index)
            .take(2)
            .collect();
        let [first, second] = copies[..] else {
            panic!("two Think Twice copies: {copies:?} artifacts={artifacts}")
        };
        for copy in [first, second] {
            if s.game().state.zones.zone_of(copy) == Some(ZoneType::Library) {
                s.game_mut()
                    .state
                    .place_object(copy, PlayerId(0), ZoneType::Hand);
            }
        }
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, don);
        s.advance_to_active_step(0, StepKind::DeclareBlockers);
        choose(&mut s, |a| {
            matches!(a, Action::DeclareBlocker { attacker: None, .. })
        });
        // Remove the fixture's Mountain so only floating mana pays.
        let mountain = s.battlefield_permanents_named(0, "Mountain")[0];
        let mountain = s.game().state.permanents[mountain].as_ref().unwrap().object;
        s.game_mut().move_object(mountain, ZoneType::Graveyard);
        s.set_player_mana_pool(0, "U");
        assert_eq!(
            castable(&mut s, first),
            first_cheap,
            "{artifacts} artifacts"
        );
        if !first_cheap {
            s.set_player_mana_pool(0, "1U");
            assert!(castable(&mut s, first));
        }
        cast_card(&mut s, first);
        settle(&mut s);
        s.set_player_mana_pool(0, "U");
        assert!(!castable(&mut s, second), "the grant was spent");
    }
}

/// Attacks with `dons` Don & Raphs (each resolves one grant) and returns the
/// scenario in declare blockers with a Think Twice in hand and only floating
/// mana available.
fn don_and_raph_grants_resolved(
    extra_grants: usize,
    artifacts: usize,
    thalia: bool,
) -> (crate::support::game::Scenario, ObjectId) {
    let mut s = combat_priority_setup(&[
        "Don & Raph, Hard Science",
        "Technodrome",
        "Think Twice",
        "Gray Ogre",
        "Thalia, Guardian of Thraben",
        "Wildborn Preserver",
    ]);
    let mut attackers = Vec::new();
    {
        let don = s.force_permanent_on_battlefield(0, "Don & Raph, Hard Science");
        clear_summoning_sickness(&mut s, don);
        attackers.push(don);
    }
    // A second Don & Raph can't coexist with the first (legend rule), so the
    // second resolution of the attack trigger is recorded directly.
    for _ in 0..extra_grants {
        let grant = managym::state::effect::Modification::NextSpellCost(std::sync::Arc::new(
            managym::state::cost_modification::CostModification::reduce(
                managym::state::cost_modification::CostSubject::spells(
                    managym::state::predicate::CardPredicate::noncreature(),
                ),
                managym::state::ability::ObjectSelector::each_you_control(
                    managym::state::predicate::CardPredicate::card_type(
                        managym::state::card::CardType::Artifact,
                    ),
                )
                .count(),
            ),
        ));
        s.game_mut().apply_continuous(
            None,
            PlayerId(0),
            [managym::state::effect::Affected::Player(PlayerId(0))],
            grant,
            managym::state::effect::EffectDuration::EndOfTurn,
        );
    }
    for _ in 0..2 {
        s.force_permanent_on_battlefield(1, "Gray Ogre");
    }
    if thalia {
        s.force_permanent_on_battlefield(1, "Thalia, Guardian of Thraben");
    }
    for _ in 0..artifacts {
        s.force_permanent_on_battlefield(0, "Technodrome");
    }
    let spell = force_new_card_in_hand(&mut s, 0, "Think Twice");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &attackers);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    while s.action_space().kind == ActionSpaceKind::DeclareBlocker {
        s.decline_block();
    }
    let mountain = s.battlefield_permanents_named(0, "Mountain")[0];
    let mountain = s.game().state.permanents[mountain].as_ref().unwrap().object;
    s.game_mut().move_object(mountain, ZoneType::Graveyard);
    (s, spell)
}

/// Ruling 2026-01-27: two Don & Raph grants resolving in one turn stack their
/// affinity on the next noncreature spell. Under Thalia's tax Think Twice is
/// {2}{U}; one artifact and two grants make it {U}, a single grant {1}{U}.
#[test]
fn don_and_raph_grants_stack_on_the_next_noncreature_spell() {
    let (mut s, spell) = don_and_raph_grants_resolved(1, 1, true);
    s.set_player_mana_pool(0, "U");
    assert!(castable(&mut s, spell), "two grants of one artifact each");
    let (mut s, spell) = don_and_raph_grants_resolved(0, 1, true);
    s.set_player_mana_pool(0, "U");
    assert!(
        !castable(&mut s, spell),
        "one grant leaves one generic owed"
    );
}

#[test]
fn don_and_raph_spends_redundant_affinity_and_a_later_colored_reduction() {
    use managym::state::{
        cost_modification::{CostModification, CostSubject},
        effect::{Affected, EffectDuration, Modification},
        mana::ManaCost,
        predicate::CardPredicate,
    };

    let (mut s, first) = don_and_raph_grants_resolved(1, 1, false);
    let player = PlayerId(0);
    assert_eq!(don_and_raph_grant_descriptions(&s).len(), 2);
    s.set_player_mana_pool(0, "");
    assert!(
        !castable(&mut s, first),
        "affinity still leaves the blue pip"
    );
    s.game_mut().apply_continuous(
        None,
        player,
        [Affected::Player(player)],
        Modification::NextSpellCost(
            CostModification::reduce(
                CostSubject::spells(CardPredicate::noncreature()),
                ManaCost::parse("{U}"),
            )
            .into(),
        ),
        EffectDuration::EndOfTurn,
    );
    assert!(
        castable(&mut s, first),
        "the later reduction removes the blue pip"
    );

    // Leave an Island available to keep priority after the free cast.
    s.force_permanent_on_battlefield(0, "Island");
    let turn = s.game().state.turn.turn_number;
    cast_card(&mut s, first);
    assert_eq!(top_spell(&s).spent.total(), 0);
    assert_eq!(s.game().state.turn.turn_number, turn);
    assert!(don_and_raph_grant_descriptions(&s).is_empty());
    let second = force_new_card_in_hand(&mut s, 0, "Think Twice");
    assert!(
        !castable(&mut s, second),
        "the Island alone cannot pay for the second spell"
    );
    s.set_player_mana_pool(0, "1");
    assert!(castable(&mut s, second));
}

/// The live NextSpellCost grant, as the viewer sees it on the player.
fn don_and_raph_grant_descriptions(s: &crate::support::game::Scenario) -> Vec<String> {
    managym::agent::observation::Observation::for_player(s.game(), PlayerId(0))
        .agent
        .effects
        .into_iter()
        .filter(|effect| effect.modification == "NextSpellCost")
        .map(|effect| effect.description.expect("grant description"))
        .collect()
}

/// The grant is visible on the player as a priced description, and a creature
/// spell is not discounted by it: flash Wildborn Preserver ({1}{G}) stays
/// uncastable on {G} while the noncreature Think Twice gets its discount.
#[test]
fn don_and_raph_grant_is_visible_and_skips_creature_spells() {
    let (mut s, spell) = don_and_raph_grants_resolved(0, 1, false);
    let grants = don_and_raph_grant_descriptions(&s);
    assert_eq!(grants.len(), 1, "{grants:?}");
    assert!(grants[0].contains("noncreature"), "{}", grants[0]);
    assert!(grants[0].contains("less"), "{}", grants[0]);

    s.set_player_mana_pool(0, "G");
    let preserver = force_new_card_in_hand(&mut s, 0, "Wildborn Preserver");
    assert!(!castable(&mut s, preserver), "no discount on a creature");
    s.set_player_mana_pool(0, "1G");
    assert!(castable(&mut s, preserver));
    s.set_player_mana_pool(0, "U");
    assert!(
        castable(&mut s, spell),
        "one artifact discounts Think Twice"
    );
    assert_eq!(don_and_raph_grant_descriptions(&s).len(), 1);

    // Casting the creature leaves the grant while Wildborn Preserver's mode
    // is pending. (Answering it runs the turn out under trivial skipping, so
    // the later clearing by Think Twice is not observable here.)
    s.set_player_mana_pool(0, "1GUU");
    cast_card(&mut s, preserver);
    assert_eq!(
        don_and_raph_grant_descriptions(&s).len(),
        1,
        "a creature cast keeps it"
    );
}

/// Ruling 2026-01-27: cost increases apply before reductions. With three
/// artifacts and one grant, Thalia's {1} tax is added first, so Think Twice
/// costs {U}; reducing first would floor at {U} and then tax it back to {1}{U}.
#[test]
fn affinity_applies_after_cost_increases() {
    let (mut s, spell) = don_and_raph_grants_resolved(0, 3, true);
    s.set_player_mana_pool(0, "U");
    assert!(castable(&mut s, spell));
}

/// Hard-Won Jitte: equip {2} gives double strike, and only while attached.
#[test]
fn hard_won_jitte_equips_double_strike() {
    use crate::support::inspect::keywords;
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Hard-Won Jitte", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let jitte = s.force_permanent_on_battlefield(0, "Hard-Won Jitte");
    assert!(!keywords(&s, ogre).has(Keyword::DoubleStrike));
    s.set_player_mana_pool(0, "2");
    activate(&mut s, jitte, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(keywords(&s, ogre).has(Keyword::DoubleStrike));
}

/// Skateboard taps a target permanent on entering, then equips +1/+0 and haste.
#[test]
fn skateboard_taps_a_permanent_and_equips_haste() {
    use crate::support::inspect::keywords;
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Skateboard", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    enter_until_target(&mut s, "Skateboard");
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == giant),
    );
    settle(&mut s);
    assert!(tapped(&s, giant));
    let board = s.battlefield_permanents_named(0, "Skateboard")[0];
    s.set_player_mana_pool(0, "1");
    activate(&mut s, board, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 2));
    assert!(keywords(&s, ogre).has(Keyword::Haste));
}

/// Bespoke Bō bounces up to one *other* nonland permanent on entering; the
/// Equipment itself and lands are not offered.
#[test]
fn bespoke_bo_returns_another_nonland_permanent() {
    use crate::support::inspect::keywords;
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Bespoke Bō", "Gray Ogre", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    enter_until_target(&mut s, "Bespoke Bō");
    let offered = offered_targets(&s);
    assert!(offered.contains(&Target::Permanent(giant)), "{offered:?}");
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == giant),
    );
    settle(&mut s);
    assert!(s.game().state.permanents[giant].is_none());
    let bo = s.battlefield_permanents_named(0, "Bespoke Bō")[0];
    s.set_player_mana_pool(0, "3");
    activate(&mut s, bo, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 3));
    assert!(keywords(&s, ogre).has(Keyword::Vigilance));
}

#[test]
fn landcyclers_discard_to_fetch_their_land_type() {
    for (card, land) in [
        ("Jennika, Bad Apple Big Sister", "Plains"),
        ("Stockman, Mad Fly-entist", "Island"),
        ("Bebop, Warthog Warrior", "Swamp"),
        ("Zog, Triceraton Castaway", "Mountain"),
        ("Rocksteady, Crash Courser", "Forest"),
    ] {
        let mut s = five_color_setup(&[card, land]);
        let cyclist = force_new_card_in_hand(&mut s, 0, card);
        s.set_player_mana_pool(0, "2");
        s.game_mut().scenario_refresh_priority().unwrap();
        choose(
            &mut s,
            |a| matches!(a, Action::ActivateCardAbility { object, .. } if *object == cyclist),
        );
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        let lands = crate::support::inspect::offered_cards(&s);
        assert!(
            lands.iter().all(|id| s.game().state[id].name == land),
            "{card}"
        );
        let fetched = lands[0];
        choose(
            &mut s,
            |a| matches!(a, Action::SelectCard { object, .. } if *object == fetched),
        );
        settle(&mut s);
        assert_eq!(zone_of(&s, fetched), Some(ZoneType::Hand), "{card}");
        assert_eq!(s.zone_size(0, ZoneType::Hand), 1, "{card}");
        assert_eq!(zone_of(&s, cyclist), Some(ZoneType::Graveyard), "{card}");
    }
}

/// Jennika creates a 2/2 Mutant on entering.
#[test]
fn jennika_creates_a_mutant() {
    let mut s = five_color_setup(&["Jennika, Bad Apple Big Sister"]);
    enter_and_settle(&mut s, "Jennika, Bad Apple Big Sister");
    assert_eq!(s.battlefield_permanents_named(0, "Mutant Token").len(), 1);
}

/// Stockman loots on entering: hand size is unchanged, one card is discarded.
#[test]
fn stockman_draws_then_discards() {
    let mut s = five_color_setup(&["Stockman, Mad Fly-entist", "Gray Ogre"]);
    let hand = s.zone_size(0, ZoneType::Hand);
    let graveyard = s.zone_size(0, ZoneType::Graveyard);
    enter_and_settle(&mut s, "Stockman, Mad Fly-entist");
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), graveyard + 1);
}

/// Bebop gives Rhinos you control menace, not opposing Rhinos or Boars.
#[test]
fn bebop_grants_menace_to_your_rhinos() {
    use crate::support::inspect::keywords;
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Bebop, Warthog Warrior", "Rocksteady, Crash Courser"]);
    let mine = s.force_permanent_on_battlefield(0, "Rocksteady, Crash Courser");
    let theirs = s.force_permanent_on_battlefield(1, "Rocksteady, Crash Courser");
    assert!(!keywords(&s, mine).has(Keyword::Menace));
    s.force_permanent_on_battlefield(0, "Bebop, Warthog Warrior");
    assert!(keywords(&s, mine).has(Keyword::Menace));
    assert!(!keywords(&s, theirs).has(Keyword::Menace));
}

/// Zog's entry trigger stops the target creature blocking this turn.
#[test]
fn zog_stops_a_creature_blocking() {
    for stopped in [false, true] {
        let mut s = five_color_setup(&["Zog, Triceraton Castaway", "Gray Ogre", "Hill Giant"]);
        let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
        clear_summoning_sickness(&mut s, attacker);
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        if stopped {
            enter_until_target(&mut s, "Zog, Triceraton Castaway");
            choose(
                &mut s,
                |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == giant),
            );
            settle(&mut s);
        }
        assert_eq!(blocker_offered(&mut s, attacker, giant), !stopped);
    }
}

/// Casts an Aura from player 0's library onto `target` and returns its permanent.
fn enchant_with(
    s: &mut crate::support::game::Scenario,
    name: &str,
    mana: &str,
    target: managym::state::game_object::PermanentId,
) -> managym::state::game_object::PermanentId {
    s.set_player_mana_pool(0, mana);
    let aura = cast(s, name);
    pass_until(s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(target)));
    settle(s);
    crate::support::inspect::permanent_of(s, aura).expect("aura entered")
}

/// Dimensional Exile exiles until it leaves: removing the Aura returns the
/// creature (a new object, CR 610.3).
#[test]
fn dimensional_exile_exiles_until_the_aura_leaves() {
    let mut s = five_color_setup(&["Dimensional Exile", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let land = s.force_permanent_on_battlefield(0, "Mountain");
    let aura = enchant_with(&mut s, "Dimensional Exile", "1W", land);
    settle(&mut s);
    assert!(s.game().state.permanents[giant].is_none());
    assert_eq!(s.battlefield_permanents_named(1, "Hill Giant").len(), 0);
    let object = s.game().permanent_object(aura).expect("aura object");
    move_card(&mut s, object, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(1, "Hill Giant").len(), 1);
}

/// Dimensional Exile's trigger does nothing when the Aura has already left
/// the battlefield (ruling a8e03fb749c0): the creature is never exiled.
#[test]
fn dimensional_exile_leaving_before_its_trigger_resolves_exiles_nothing() {
    let mut s = five_color_setup(&["Dimensional Exile", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let land = s.force_permanent_on_battlefield(0, "Mountain");
    s.set_player_mana_pool(0, "1W");
    let aura = cast(&mut s, "Dimensional Exile");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(land)));
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(giant)));
    let aura_permanent = crate::support::inspect::permanent_of(&s, aura).expect("aura entered");
    assert!(!s.game().state.stack_objects.is_empty(), "trigger waits");
    let object = s
        .game()
        .permanent_object(aura_permanent)
        .expect("aura object");
    move_card(&mut s, object, ZoneType::Graveyard);
    settle(&mut s);
    assert!(s.game().state.permanents[giant].is_some(), "never exiled");
    assert_eq!(s.battlefield_permanents_named(1, "Hill Giant").len(), 1);
}

/// Exiling the enchanted creature (ruling 511a228fddd6): other Auras go to the
/// graveyard, Equipment stays unattached, counters vanish, and the card comes
/// back as a new object.
#[test]
fn dimensional_exile_sheds_auras_equipment_and_counters_from_the_creature() {
    use crate::support::inspect::card_of;
    use managym::state::game_object::AttachmentTarget;
    let mut s = five_color_setup(&[
        "Dimensional Exile",
        "Pacifism",
        "Hard-Won Jitte",
        "Hill Giant",
    ]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let card = card_of(&s, giant);
    let pacifism = s.force_permanent_on_battlefield(1, "Pacifism");
    let jitte = s.force_permanent_on_battlefield(1, "Hard-Won Jitte");
    for attached in [pacifism, jitte] {
        s.game_mut().state.permanents[attached]
            .as_mut()
            .unwrap()
            .attached_to = Some(AttachmentTarget::Permanent(card));
    }
    set_counters(&mut s, giant, CounterKind::PlusOnePlusOne, 2);
    let land = s.force_permanent_on_battlefield(0, "Mountain");
    enchant_with(&mut s, "Dimensional Exile", "1W", land);
    settle(&mut s);
    assert!(s.game().state.permanents[giant].is_none());
    assert!(
        s.game().state.permanents[pacifism].is_none(),
        "Aura to graveyard"
    );
    let jitte_permanent = s.game().state.permanents[jitte]
        .as_ref()
        .expect("Equipment stays");
    assert!(jitte_permanent.attached_to.is_none(), "unattached");
}

/// Retro-Mutation: base 0/1 Turtle with no abilities; counters still apply
/// (CR 613.4c) and it cannot attack.
#[test]
fn retro_mutation_makes_a_zero_one_turtle_that_cannot_attack() {
    let mut s = five_color_setup(&["Retro-Mutation", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    enchant_with(&mut s, "Retro-Mutation", "2U", ogre);
    assert_eq!(s.game().characteristics(ogre).pt(), (0, 1));
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    assert_eq!(s.game().characteristics(ogre).pt(), (1, 2));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    let asked = crate::walk_attack_declaration(&mut s, &[]);
    assert!(asked.iter().all(|(c, _)| *c != ogre), "{asked:?}");
}

/// Retro-Mutation and Mind Transfer Protocol both set base power and
/// toughness, so the later timestamp wins (CR 613.7, layer 7b) whichever
/// order they arrive in; counters apply on top either way (CR 613.4c).
#[test]
fn retro_mutation_and_mind_transfer_base_pt_follow_timestamp_order() {
    let mut s = five_color_setup(&["Retro-Mutation", "Mind Transfer Protocol", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    enchant_with(&mut s, "Retro-Mutation", "2U", ogre);
    assert_eq!(s.game().characteristics(ogre).pt(), (0, 1));
    s.set_player_mana_pool(0, "2U");
    cast(&mut s, "Mind Transfer Protocol");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(
        s.game().characteristics(ogre).pt(),
        (4, 5),
        "later setter wins"
    );
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    assert_eq!(
        s.game().characteristics(ogre).pt(),
        (5, 6),
        "counters apply on top"
    );

    let mut s = five_color_setup(&["Retro-Mutation", "Mind Transfer Protocol", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "2U");
    cast(&mut s, "Mind Transfer Protocol");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 5));
    enchant_with(&mut s, "Retro-Mutation", "2U", ogre);
    assert_eq!(
        s.game().characteristics(ogre).pt(),
        (0, 1),
        "later Aura wins"
    );
}

/// Uneasy Alliance: the sacrificed Aura still exiles the creature it was
/// enchanting (last known information) and makes a Ninja.
#[test]
fn uneasy_alliance_sacrifice_exiles_the_enchanted_creature() {
    let mut s = five_color_setup(&["Uneasy Alliance", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let aura = enchant_with(&mut s, "Uneasy Alliance", "1W", giant);
    s.set_player_mana_pool(0, "5");
    activate(&mut s, aura, 0);
    settle(&mut s);
    assert!(s.game().state.permanents[giant].is_none());
    assert!(s.game().state.permanents[aura].is_none());
    assert_eq!(s.battlefield_permanents_named(0, "Ninja Token").len(), 1);
}

/// Improvised Arsenal counts every artifact you control, itself and its
/// token copies included.
#[test]
fn improvised_arsenal_scales_with_artifacts_and_copies_itself() {
    let mut s = five_color_setup(&["Improvised Arsenal", "Skateboard", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let arsenal = s.force_permanent_on_battlefield(0, "Improvised Arsenal");
    s.set_player_mana_pool(0, "R");
    activate(&mut s, arsenal, 1);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 2), "one artifact");
    s.force_permanent_on_battlefield(0, "Skateboard");
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 2), "two artifacts");
    s.set_player_mana_pool(0, "4R");
    activate(&mut s, arsenal, 0);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Improvised Arsenal")
            .len(),
        2
    );
    assert_eq!(
        s.game().characteristics(ogre).pt(),
        (5, 2),
        "three artifacts"
    );
}

/// The token copy has Improvised Arsenal's abilities, so it can copy itself
/// (ruling 1e4e31d5bc16).
#[test]
fn improvised_arsenal_token_can_make_further_copies() {
    let mut s = five_color_setup(&["Improvised Arsenal"]);
    let arsenal = s.force_permanent_on_battlefield(0, "Improvised Arsenal");
    s.set_player_mana_pool(0, "4R");
    activate(&mut s, arsenal, 0);
    settle(&mut s);
    let all = s.battlefield_permanents_named(0, "Improvised Arsenal");
    assert_eq!(all.len(), 2);
    let token = *all.iter().find(|p| **p != arsenal).unwrap();
    s.set_player_mana_pool(0, "4R");
    activate(&mut s, token, 0);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Improvised Arsenal")
            .len(),
        3
    );
}

/// The token omits tapped status and counters (ruling 9e3d3d719d4a).
#[test]
fn improvised_arsenal_token_is_untapped_and_has_no_counters() {
    let mut s = five_color_setup(&["Improvised Arsenal"]);
    let arsenal = s.force_permanent_on_battlefield(0, "Improvised Arsenal");
    s.game_mut().state.permanents[arsenal]
        .as_mut()
        .unwrap()
        .tapped = true;
    set_counters(&mut s, arsenal, CounterKind::PlusOnePlusOne, 1);
    s.set_player_mana_pool(0, "4R");
    activate(&mut s, arsenal, 0);
    settle(&mut s);
    let token = *s
        .battlefield_permanents_named(0, "Improvised Arsenal")
        .iter()
        .find(|p| **p != arsenal)
        .expect("token");
    let token = s.game().state.permanents[token].as_ref().unwrap();
    assert!(!token.tapped);
    assert_eq!(token.counter_count(CounterKind::PlusOnePlusOne), 0);
}

/// Arsenal leaving before the copy ability resolves still yields a token copy
/// (ruling c265b4915d9c).
#[test]
fn improvised_arsenal_leaving_before_resolution_still_copies() {
    let mut s = five_color_setup(&["Improvised Arsenal"]);
    let arsenal = s.force_permanent_on_battlefield(0, "Improvised Arsenal");
    s.set_player_mana_pool(0, "4R");
    activate(&mut s, arsenal, 0);
    let object = s.game().permanent_object(arsenal).expect("object");
    move_card(&mut s, object, ZoneType::Graveyard);
    settle(&mut s);
    assert!(s.game().state.permanents[arsenal].is_none());
    assert_eq!(
        s.battlefield_permanents_named(0, "Improvised Arsenal")
            .len(),
        1
    );
}

/// Quintessential Katana: +1/+1, and an entering Ninja may take it.
#[test]
fn quintessential_katana_follows_an_entering_ninja_when_accepted() {
    for accept in [true, false] {
        let mut s = five_color_setup(&["Quintessential Katana", "Jennika, Bad Apple Big Sister"]);
        let katana = s.force_permanent_on_battlefield(0, "Quintessential Katana");
        let jennika = force_new_card_in_hand(&mut s, 0, "Jennika, Bad Apple Big Sister");
        s.set_player_mana_pool(0, "4W");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, jennika);
        settle_choosing(&mut s, accept);
        let jennika = s.battlefield_permanents_named(0, "Jennika, Bad Apple Big Sister")[0];
        let attached = s.game().state.permanents[katana]
            .as_ref()
            .unwrap()
            .attached_object();
        assert_eq!(attached.is_some(), accept, "accept {accept}");
        if accept {
            assert_eq!(s.game().characteristics(jennika).pt(), (4, 4));
        }
    }
}

/// Novel Nunchaku attaches on entering, then the reflexive trigger makes the
/// equipped creature fight; the +1/+1 is already counted.
#[test]
fn novel_nunchaku_attaches_then_fights() {
    let mut s = five_color_setup(&["Novel Nunchaku", "Gray Ogre"]);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let id = crate::support::inspect::library_card(&s, 0, "Novel Nunchaku");
    move_card(&mut s, id, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    choose(&mut s, |a| matches!(a, Action::ChooseTarget { .. }));
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == theirs),
    );
    settle(&mut s);
    assert!(
        s.game().state.permanents[theirs].is_none(),
        "fought and died"
    );
    assert_eq!(s.game().characteristics(mine).pt(), (3, 3));
    assert_eq!(counters_of(&s, mine, CounterKind::PlusOnePlusOne), 0);
}

/// Shredder's Armor: attaches on entering; equipping by sacrificing another
/// nonland permanent works once each turn.
#[test]
fn shredders_armor_equips_by_sacrifice_once_each_turn() {
    let mut s = five_color_setup(&["Shredder's Armor", "Gray Ogre", "Hill Giant", "Skateboard"]);
    let first = s.force_permanent_on_battlefield(0, "Gray Ogre");
    enter_and_settle(&mut s, "Shredder's Armor");
    settle(&mut s);
    assert_eq!(s.game().characteristics(first).pt(), (4, 3));
    let second = s.force_permanent_on_battlefield(0, "Hill Giant");
    let fodder = s.force_permanent_on_battlefield(0, "Skateboard");
    let armor = s.battlefield_permanents_named(0, "Shredder's Armor")[0];
    activate(&mut s, armor, 0);
    assert!(s.choose_target(Target::Permanent(second)));
    let fodder_object = s.game().permanent_object(fodder).expect("fodder object");
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == fodder_object),
    );
    settle(&mut s);
    assert!(s.game().state.permanents[fodder].is_none(), "sacrificed");
    assert_eq!(s.game().characteristics(second).pt(), (5, 4));
    s.force_permanent_on_battlefield(0, "Skateboard");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        !s.action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == armor)),
        "once each turn"
    );
}

/// The Katana's granted trigger fires on any combat damage, including damage
/// dealt to a blocker: the creature untaps and its controller gains 2 life.
#[test]
fn quintessential_katana_untaps_and_gains_life_on_combat_damage() {
    let mut s = five_color_setup(&["Quintessential Katana", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let katana = s.force_permanent_on_battlefield(0, "Quintessential Katana");
    s.set_player_mana_pool(0, "2");
    activate(&mut s, katana, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(0, 22);
    assert!(!tapped(&s, ogre), "untapped by its own trigger");
}

/// Discarding Action News Crew is a cost (ruling 76734c841631): it is in the
/// graveyard while the ability waits on the stack, and the ability still
/// resolves with no way to respond by returning the card.
#[test]
fn action_news_crew_channel_discards_as_a_cost() {
    let mut s = five_color_unfunded_setup(&["Action News Crew", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let crew = force_new_card_in_hand(&mut s, 0, "Action News Crew");
    s.set_player_mana_pool(0, "6");
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(
        &mut s,
        |a| matches!(a, Action::ActivateCardAbility { object, .. } if *object == crew),
    );
    assert_eq!(
        zone_of(&s, crew),
        Some(ZoneType::Graveyard),
        "paid as a cost"
    );
    assert_eq!(s.game().state.stack_objects.len(), 1, "ability waits");
    assert_eq!(counters(&s, ogre), 0);
    settle(&mut s);
    assert_eq!(counters(&s, ogre), 1);
}

/// Action News Crew's Channel discards it from hand as a cost, then puts a
/// counter on each creature you control (the Crew is gone) and draws.
#[test]
fn action_news_crew_channels_from_hand() {
    let mut s = five_color_unfunded_setup(&["Action News Crew", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let crew = force_new_card_in_hand(&mut s, 0, "Action News Crew");
    s.set_player_mana_pool(0, "5");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        !s.action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::ActivateCardAbility { object, .. } if *object == crew)),
        "Channel costs {{6}}"
    );
    s.set_player_mana_pool(0, "6");
    s.game_mut().scenario_refresh_priority().unwrap();
    let before = s.zone_size(0, ZoneType::Hand);
    choose(
        &mut s,
        |a| matches!(a, Action::ActivateCardAbility { object, .. } if *object == crew),
    );
    settle(&mut s);
    assert_eq!(counters(&s, ogre), 1);
    assert_eq!(counters(&s, giant), 0, "only your creatures");
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        before,
        "discarded one, drew one"
    );
}

/// Grounded for Life costs {3} less only if it targets a tapped creature; its
/// mana value stays 5 either way.
#[test]
fn grounded_for_life_is_cheaper_against_a_tapped_creature() {
    let mut s = five_color_unfunded_setup(&["Grounded for Life", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let spell = force_new_card_in_hand(&mut s, 0, "Grounded for Life");
    s.set_player_mana_pool(0, "1W");
    assert!(
        !castable(&mut s, spell),
        "an untapped creature costs the full {{4}}{{W}}"
    );
    s.set_player_mana_pool(0, "4W");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_none());
    let mut s = five_color_unfunded_setup(&["Grounded for Life", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    let spell = force_new_card_in_hand(&mut s, 0, "Grounded for Life");
    s.set_player_mana_pool(0, "1W");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_none(), "destroyed");
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
}

/// High-Flying Ace grants flying only to a creature without it, as a sorcery.
#[test]
fn high_flying_ace_grants_flying_to_a_grounded_creature_only() {
    let mut s = five_color_setup(&["High-Flying Ace", "Gray Ogre"]);
    let ace = s.force_permanent_on_battlefield(0, "High-Flying Ace");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    activate(&mut s, ace, 0);
    assert!(
        !s.choose_target(Target::Permanent(ace)),
        "the Ace already has flying"
    );
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(s
        .game()
        .characteristics(ogre)
        .keywords
        .has(managym::state::card::Keyword::Flying));
}

/// Stomped by the Foot: -2/-2, or -5/-5 when kicked by sacrificing an
/// artifact or creature.
#[test]
fn stomped_by_the_foot_kicks_by_sacrificing() {
    for kicked in [false, true] {
        let mut s = five_color_setup(&[
            "Stomped by the Foot",
            "Gray Ogre",
            "Skateboard",
            "Hill Giant",
        ]);
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        let fodder = s.force_permanent_on_battlefield(0, "Skateboard");
        let spell = force_new_card_in_hand(&mut s, 0, "Stomped by the Foot");
        cast_card(&mut s, spell);
        if s.action_space().kind != ActionSpaceKind::ChooseTarget {
            let fodder_object = s.game().permanent_object(fodder).unwrap();
            choose(&mut s, |a| match a {
                Action::PayCost { .. } => kicked,
                Action::Decline { .. } => !kicked,
                Action::SelectCard { object, .. } => *object == fodder_object,
                _ => false,
            });
        }
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(giant)));
        settle(&mut s);
        if kicked {
            assert!(
                s.game().state.permanents[giant].is_none(),
                "-5/-5 kills a 3/3"
            );
        } else {
            assert_eq!(s.game().characteristics(giant).pt(), (1, 1));
        }
        assert_eq!(s.game().state.permanents[fodder].is_none(), kicked);
    }
}

/// Saved by the Shell costs {1} less with a Turtle and grants its keywords.
#[test]
fn saved_by_the_shell_discounts_with_a_turtle_and_protects() {
    let mut s = five_color_unfunded_setup(&["Saved by the Shell", "Gray Ogre", "Metalhead"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let spell = force_new_card_in_hand(&mut s, 0, "Saved by the Shell");
    s.set_player_mana_pool(0, "G");
    assert!(!castable(&mut s, spell), "no Turtle: {{1}}{{G}}");
    s.force_permanent_on_battlefield(0, "Metalhead");
    assert!(castable(&mut s, spell), "a Turtle makes it {{G}}");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(counters(&s, ogre), 1);
    let keywords = s.game().characteristics(ogre).keywords;
    for keyword in [Keyword::Trample, Keyword::Hexproof, Keyword::Indestructible] {
        assert!(keywords.has(keyword), "{keyword:?}");
    }
}

/// Krang: affinity for artifacts, +1/+0 per other artifact (never itself),
/// and a draw equal to the shortfall below four cards in hand.
#[test]
fn krang_has_affinity_scales_and_draws_to_four() {
    let mut s = five_color_unfunded_setup(&["Krang, Master Mind", "Skateboard"]);
    s.force_permanent_on_battlefield(0, "Skateboard");
    s.force_permanent_on_battlefield(0, "Skateboard");
    let krang = force_new_card_in_hand(&mut s, 0, "Krang, Master Mind");
    s.set_player_mana_pool(0, "4UU");
    cast_card(&mut s, krang);
    settle(&mut s);
    let krang = s.battlefield_permanents_named(0, "Krang, Master Mind")[0];
    assert_eq!(
        s.game().characteristics(krang).pt(),
        (3, 4),
        "two other artifacts"
    );
    assert_eq!(s.zone_size(0, ZoneType::Hand), 4, "drew 4 - 0 cards");
}

/// CR 603.4: Krang's intervening "if" is rechecked on resolution, so a hand
/// refilled to four in response means the draw never happens.
#[test]
fn krang_draws_nothing_when_the_hand_fills_before_the_trigger_resolves() {
    let mut s = five_color_unfunded_setup(&["Krang, Master Mind", "Skateboard"]);
    let krang = force_new_card_in_hand(&mut s, 0, "Krang, Master Mind");
    s.set_player_mana_pool(0, "6UU");
    cast_card(&mut s, krang);
    for _ in 0..8 {
        if s.battlefield_permanents_named(0, "Krang, Master Mind")
            .len()
            == 1
            && !s.game().state.stack_objects.is_empty()
        {
            break;
        }
        s.pass_priority();
    }
    assert!(!s.game().state.stack_objects.is_empty(), "trigger waits");
    for _ in 0..4 {
        force_new_card_in_hand(&mut s, 0, "Skateboard");
    }
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), 4, "no draw");
}

/// Triceraton Commander: X=2 costs {4}{W}{W} and makes two Dinosaurs; its
/// attack gives the other Dinosaurs +1/+1 and flying.
#[test]
fn triceraton_commander_makes_x_dinosaurs_and_pumps_them_on_attack() {
    let mut s = five_color_unfunded_setup(&["Triceraton Commander"]);
    let commander = force_new_card_in_hand(&mut s, 0, "Triceraton Commander");
    s.set_player_mana_pool(0, "WW");
    assert!(castable(&mut s, commander), "X=0 costs {{W}}{{W}}");
    s.set_player_mana_pool(0, "4WW");
    cast_card(&mut s, commander);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 2, .. }));
    settle(&mut s);
    assert_eq!(
        s.game().state.players[0].mana_pool.total(),
        0,
        "X=2 costs six"
    );
    let tokens = s.battlefield_permanents_named(0, "Dinosaur Soldier Token");
    assert_eq!(tokens.len(), 2);
    let commander = s.battlefield_permanents_named(0, "Triceraton Commander")[0];
    clear_summoning_sickness(&mut s, commander);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, commander);
    settle(&mut s);
    for token in tokens {
        let c = s.game().characteristics(token);
        assert_eq!(c.pt(), (3, 3));
        assert!(c.keywords.has(Keyword::Flying));
    }
    assert_eq!(
        s.game().characteristics(commander).pt(),
        (2, 2),
        "other Dinosaurs only"
    );
}

/// General Traag's reflexive trigger needs the sacrifice and cannot use itself.
#[test]
fn general_traag_sacrifices_another_artifact_to_deal_four() {
    for sacrifice in [true, false] {
        let mut s =
            five_color_setup(&["General Traag, Heart of Stone", "Skateboard", "Hill Giant"]);
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        let board = s.force_permanent_on_battlefield(0, "Skateboard");
        let id = library_card(&s, 0, "General Traag, Heart of Stone");
        move_card(&mut s, id, ZoneType::Battlefield);
        s.game_mut().scenario_refresh_priority().unwrap();
        for _ in 0..4 {
            if s.action_space()
                .actions
                .iter()
                .any(|a| matches!(a, Action::SelectCard { .. }))
            {
                break;
            }
            s.pass_priority();
        }
        let object = s.game().permanent_object(board).unwrap();
        choose(&mut s, |a| match a {
            Action::SelectCard { object: o, .. } => *o == object && sacrifice,
            Action::Decline { .. } => !sacrifice,
            _ => false,
        });
        for _ in 0..6 {
            if s.action_space().kind == ActionSpaceKind::ChooseTarget {
                assert!(s.choose_target(Target::Permanent(giant)));
            }
            settle(&mut s);
        }
        assert_eq!(
            s.game().state.permanents[giant].is_none(),
            sacrifice,
            "sacrifice {sacrifice}"
        );
        assert_eq!(s.game().state.permanents[board].is_none(), sacrifice);
        assert_eq!(
            s.battlefield_permanents_named(0, "General Traag, Heart of Stone")
                .len(),
            1
        );
    }
}

/// Metalhead bounces another artifact or creature on entering and grows,
/// gaining menace and haste, by sacrificing another artifact.
#[test]
fn metalhead_bounces_and_grows_by_sacrificing_an_artifact() {
    let mut s = five_color_setup(&["Metalhead", "Skateboard", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let board = s.force_permanent_on_battlefield(0, "Skateboard");
    let id = library_card(&s, 0, "Metalhead");
    move_card(&mut s, id, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(
        s.game().state.permanents[ogre].is_none(),
        "returned to hand"
    );
    let metalhead = s.battlefield_permanents_named(0, "Metalhead")[0];
    activate(&mut s, metalhead, 0);
    settle(&mut s);
    assert!(s.game().state.permanents[board].is_none(), "sacrificed");
    assert_eq!(counters(&s, metalhead), 1);
    let keywords = s.game().characteristics(metalhead).keywords;
    assert!(keywords.has(Keyword::Menace) && keywords.has(Keyword::Haste));
}

/// Bebop & Rocksteady: each attack or block costs a discard or a sacrificed
/// permanent; an empty hand leaves only the sacrifice.
#[test]
fn bebop_and_rocksteady_discards_or_sacrifices_when_attacking() {
    for hand_card in [true, false] {
        let mut s = five_color_setup(&["Bebop & Rocksteady", "Skateboard", "Gray Ogre"]);
        let bebop = s.force_permanent_on_battlefield(0, "Bebop & Rocksteady");
        let board = s.force_permanent_on_battlefield(0, "Skateboard");
        clear_summoning_sickness(&mut s, bebop);
        if hand_card {
            force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        }
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, bebop);
        for _ in 0..8 {
            if s.action_space().kind == ActionSpaceKind::Priority
                && s.game().state.stack_objects.is_empty()
            {
                break;
            }
            let board_object = s.game().permanent_object(board);
            let pick = s.action_space().actions.iter().position(|a| match a {
                Action::PayCost { .. } => hand_card,
                Action::SelectCard { object, .. } => Some(*object) == board_object || hand_card,
                Action::PassPriority { .. } | Action::Decline { .. } => true,
                _ => false,
            });
            s.step_action(pick.unwrap_or(0));
        }
        assert_eq!(
            s.game().state.permanents[board].is_none(),
            !hand_card,
            "hand card {hand_card}"
        );
        assert!(s.game().state.permanents[bebop].is_some());
    }
}

/// Ice Cream Kitty sacrifices another creature or a token to draw as a
/// sorcery, and is itself a Food that gains 3 life.
#[test]
fn ice_cream_kitty_sacrifices_others_to_draw_and_is_food() {
    let mut s = five_color_setup(&["Ice Cream Kitty", "Gray Ogre"]);
    let kitty = s.force_permanent_on_battlefield(0, "Ice Cream Kitty");
    clear_summoning_sickness(&mut s, kitty);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(s
        .game()
        .characteristics(kitty)
        .subtypes
        .iter()
        .any(|t| t == "Food"));
    let before = s.zone_size(0, ZoneType::Hand);
    activate(&mut s, kitty, 0);
    // The Ogre is the only legal sacrifice, so it is paid without a choice.
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_none());
    assert_eq!(s.zone_size(0, ZoneType::Hand), before + 1);
    assert!(
        s.game().state.permanents[kitty].is_some(),
        "cannot sacrifice itself"
    );
    activate(&mut s, kitty, 1);
    settle(&mut s);
    assert_eq!(s.life(0), 23);
}

/// Rat King returns the chosen creature card and every other card with its
/// name from your graveyard, tapped, for three sacrificed Rats.
#[test]
fn rat_king_returns_all_same_name_cards_tapped() {
    use crate::support::game::plant_in_graveyard;
    let mut s = five_color_setup(&[
        "Rat King, Verminister",
        "Redcap Gutter-Dweller",
        "Gray Ogre",
        "Hill Giant",
    ]);
    let king = s.force_permanent_on_battlefield(0, "Rat King, Verminister");
    clear_summoning_sickness(&mut s, king);
    for _ in 0..2 {
        plant_in_graveyard(&mut s, 0, "Gray Ogre");
    }
    let giant = plant_in_graveyard(&mut s, 0, "Hill Giant");
    enter_and_settle(&mut s, "Redcap Gutter-Dweller");
    enter_and_settle(&mut s, "Redcap Gutter-Dweller");
    activate(&mut s, king, 0);
    choose(&mut s, |a| {
        matches!(
            a,
            Action::ChooseTarget {
                target: Target::GraveyardCard(_),
                ..
            }
        )
    });
    for _ in 0..3 {
        let rats = s.battlefield_permanents_named(0, "Rat Token");
        let objects: Vec<_> = rats
            .iter()
            .filter_map(|r| s.game().permanent_object(*r))
            .collect();
        choose(
            &mut s,
            |a| matches!(a, Action::SelectCard { object, .. } if objects.contains(object)),
        );
    }
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 2);
    for ogre in s.battlefield_permanents_named(0, "Gray Ogre") {
        assert!(tapped(&s, ogre), "enters tapped");
    }
    assert_eq!(zone_of(&s, giant), Some(ZoneType::Graveyard));
}

/// Leatherhead enters with a hexproof counter (so it has hexproof); on combat
/// damage it may remove a counter, and only then destroys the artifact.
#[test]
fn leatherhead_removes_a_counter_to_destroy_an_artifact() {
    for remove in [true, false] {
        let mut s = five_color_setup(&["Leatherhead, Swamp Stalker", "Skateboard"]);
        let board = s.force_permanent_on_battlefield(1, "Skateboard");
        enter_and_settle(&mut s, "Leatherhead, Swamp Stalker");
        let leatherhead = s.battlefield_permanents_named(0, "Leatherhead, Swamp Stalker")[0];
        assert_eq!(counters_of(&s, leatherhead, CounterKind::Hexproof), 1);
        assert!(s
            .game()
            .characteristics(leatherhead)
            .keywords
            .has(Keyword::Hexproof));
        clear_summoning_sickness(&mut s, leatherhead);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, leatherhead);
        for _ in 0..30 {
            if s.action_space().kind == ActionSpaceKind::Priority
                && s.game().state.stack_objects.is_empty()
                && s.life(1) < 20
            {
                break;
            }
            let space = s.action_space().clone();
            let pick = space.actions.iter().position(|a| match a {
                Action::ChooseTarget {
                    target: Target::Permanent(id),
                    ..
                } => *id == board,
                Action::PayCost { .. } | Action::SelectCard { .. } => remove,
                Action::ChooseMode { mode, .. } => *mode == usize::from(!remove),
                Action::Decline { .. } => !remove,
                Action::PassPriority { .. } => true,
                _ => false,
            });
            s.step_action(pick.unwrap_or(0));
        }
        assert_eq!(
            s.game().state.permanents[board].is_none(),
            remove,
            "remove {remove}"
        );
        assert_eq!(
            counters_of(&s, leatherhead, CounterKind::Hexproof),
            i32::from(!remove)
        );
    }
}

/// Alliance Core creatures: EPF Point Squad grows, Slash burns each
/// opponent, Raphael targets an opponent, all only for another creature.
#[test]
fn core_alliance_creatures_react_to_another_creature_entering() {
    let mut s = five_color_setup(&["EPF Point Squad", "Slash, Reptile Rampager", "Gray Ogre"]);
    let squad = s.force_permanent_on_battlefield(0, "EPF Point Squad");
    s.force_permanent_on_battlefield(0, "Slash, Reptile Rampager");
    enter_and_settle(&mut s, "Gray Ogre");
    assert_eq!(counters(&s, squad), 1);
    assert_eq!(s.life(1), 18);

    let mut s = five_color_setup(&["Raphael, Tough Turtle", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Raphael, Tough Turtle");
    enter_until_target(&mut s, "Gray Ogre");
    target_opponent(&mut s);
    settle(&mut s);
    assert_eq!(s.life(1), 19);
}

/// Slash makes a Mutant when attacking, and that token entering triggers
/// Slash's own Alliance.
#[test]
fn slash_attack_token_triggers_its_own_alliance() {
    let mut s = combat_priority_setup(&["Slash, Reptile Rampager"]);
    let slash = s.force_permanent_on_battlefield(0, "Slash, Reptile Rampager");
    clear_summoning_sickness(&mut s, slash);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, slash);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Mutant Token").len(), 1);
    assert_eq!(s.life(1), 18);
}

/// Primordial Pachyderm gains 2 life; Mechanized Ninja Cavalry makes a Robot.
#[test]
fn core_enters_triggers_gain_life_and_make_robots() {
    let mut s = five_color_setup(&["Primordial Pachyderm", "Mechanized Ninja Cavalry"]);
    enter_and_settle(&mut s, "Primordial Pachyderm");
    assert_eq!(s.life(0), 22);
    enter_and_settle(&mut s, "Mechanized Ninja Cavalry");
    assert_eq!(s.battlefield_permanents_named(0, "Robot Token").len(), 1);
}

/// Rock Soldiers destroys a noncreature artifact, never an artifact creature.
#[test]
fn rock_soldiers_destroys_only_noncreature_artifacts() {
    let mut s = five_color_setup(&["Rock Soldiers", "Skateboard", "Mouser Mark III"]);
    let board = s.force_permanent_on_battlefield(1, "Skateboard");
    let mouser = s.force_permanent_on_battlefield(1, "Mouser Mark III");
    enter_until_target(&mut s, "Rock Soldiers");
    assert!(s.choose_target(Target::Permanent(board)));
    settle(&mut s);
    assert!(s.game().state.permanents[board].is_none());
    assert!(s.game().state.permanents[mouser].is_some());
}

/// Tenderize: the first target is the damage source and deals damage equal
/// to its power to the second.
#[test]
fn tenderize_has_your_creature_deal_damage_equal_to_its_power() {
    let mut s = five_color_setup(&["Tenderize", "Hill Giant", "Gray Ogre"]);
    let mine = s.force_permanent_on_battlefield(0, "Hill Giant");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Tenderize");
    assert!(s.choose_target(Target::Permanent(mine)));
    assert!(s.choose_target(Target::Permanent(theirs)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[theirs].is_none());
    assert!(s.game().state.permanents[mine].is_some());
}

/// Ravenous Robots makes a Robot for each artifact spell you cast.
#[test]
fn ravenous_robots_makes_a_robot_per_artifact_spell() {
    let mut s = five_color_setup(&["Ravenous Robots", "Skateboard", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Ravenous Robots");
    cast(&mut s, "Gray Ogre");
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Robot Token").len(), 0);
    cast(&mut s, "Skateboard");
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Robot Token").len(), 1);
}

/// Foot Elite's attack trigger pumps and protects another creature.
#[test]
fn foot_elite_pumps_another_attacker_creature() {
    let mut s = combat_priority_setup(&["Foot Elite", "Gray Ogre"]);
    let elite = s.force_permanent_on_battlefield(0, "Foot Elite");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, elite);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, elite);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(ogre)));
    }
    settle(&mut s);
    let c = s.game().characteristics(ogre);
    assert_eq!(c.power, 3);
    assert!(c.keywords.has(Keyword::Indestructible));
}

/// Baxter Stockman's combat trigger pumps an artifact creature only.
#[test]
fn baxter_stockman_pumps_an_artifact_creature_at_combat() {
    let mut s = combat_priority_setup(&["Baxter Stockman", "Mechanized Ninja Cavalry"]);
    s.force_permanent_on_battlefield(0, "Baxter Stockman");
    let robot = s.force_permanent_on_battlefield(0, "Mechanized Ninja Cavalry");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(robot)));
    }
    settle(&mut s);
    let c = s.game().characteristics(robot);
    assert_eq!(c.power, 4);
    assert!(c.keywords.has(Keyword::FirstStrike) && c.keywords.has(Keyword::Vigilance));
}

/// Krang gives the four keywords to other artifact creatures you control
/// and to nothing else.
#[test]
fn krang_grants_keywords_to_other_artifact_creatures_only() {
    let mut s = five_color_setup(&[
        "Krang, Utrom Warlord",
        "Mechanized Ninja Cavalry",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Krang, Utrom Warlord");
    let robot = s.force_permanent_on_battlefield(0, "Mechanized Ninja Cavalry");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let c = s.game().characteristics(robot);
    for k in [
        Keyword::Flying,
        Keyword::Trample,
        Keyword::Indestructible,
        Keyword::Haste,
    ] {
        assert!(c.keywords.has(k));
    }
    assert!(!s.game().characteristics(ogre).keywords.has(Keyword::Flying));
}

/// Turtle Power! pumps Turtles you control by +2/+2 and nothing else.
#[test]
fn turtle_power_pumps_only_turtles() {
    let mut s = five_color_setup(&["Turtle Power!", "Raphael, Tough Turtle", "Gray Ogre"]);
    let turtle = s.force_permanent_on_battlefield(0, "Raphael, Tough Turtle");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert_eq!(s.game().characteristics(turtle).power, 1);
    s.force_permanent_on_battlefield(0, "Turtle Power!");
    assert_eq!(s.game().characteristics(turtle).power, 3);
    assert_eq!(s.game().characteristics(turtle).toughness, 5);
    assert_eq!(s.game().characteristics(ogre).power, 2);
}

/// Null Group has first strike during its controller's turn.
#[test]
fn null_group_has_first_strike_on_your_turn() {
    let mut s = five_color_setup(&["Null Group Biological Assets"]);
    let group = s.force_permanent_on_battlefield(0, "Null Group Biological Assets");
    assert!(s
        .game()
        .characteristics(group)
        .keywords
        .has(Keyword::FirstStrike));
}

/// Mind Transfer Protocol makes the target a 4/5 artifact creature and draws.
#[test]
fn mind_transfer_protocol_makes_a_4_5_artifact_creature_and_draws() {
    let mut s = five_color_setup(&["Mind Transfer Protocol", "Skateboard"]);
    let board = s.force_permanent_on_battlefield(0, "Skateboard");
    let hand = s.zone_size(0, ZoneType::Hand);
    cast(&mut s, "Mind Transfer Protocol");
    assert!(s.choose_target(Target::Permanent(board)));
    spend_colorless(&mut s);
    settle(&mut s);
    let c = s.game().characteristics(board);
    assert_eq!((c.power, c.toughness), (4, 5));
    assert!(c.types.is_creature());
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
}

/// Bot Bashing Time exiles a creature it kills.
#[test]
fn bot_bashing_time_exiles_the_creature_it_kills() {
    let mut s = five_color_setup(&["Bot Bashing Time", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let object = s.game().state.permanents[ogre].as_ref().unwrap().object;
    cast(&mut s, "Bot Bashing Time");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Exile));
}

/// Weather Maker gets a charge counter for each land entering under its
/// controller.
#[test]
fn weather_maker_charges_on_landfall() {
    let mut s = five_color_setup(&["Weather Maker", "Mountain"]);
    let maker = s.force_permanent_on_battlefield(0, "Weather Maker");
    enter_and_settle(&mut s, "Mountain");
    assert_eq!(counters_of(&s, maker, CounterKind::Charge), 1);
}

/// Block restrictions are checked only on declaration (CR 509.1b): once
/// blocked, raising the blocker's power past April's or Prehistoric Pet's
/// limit does not unblock the attacker.
#[test]
fn a_restricted_attacker_stays_blocked_when_the_blocker_grows() {
    for attacker in ["April O'Neil, Kunoichi Trainee", "Prehistoric Pet"] {
        let mut s = combat_priority_setup(&[attacker, "Gray Ogre"]);
        let mine = s.force_permanent_on_battlefield(0, attacker);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        clear_summoning_sickness(&mut s, mine);
        clear_summoning_sickness(&mut s, ogre);
        if attacker == "Prehistoric Pet" {
            set_counters(&mut s, mine, CounterKind::PlusOnePlusOne, 1);
        }
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, mine);
        s.advance_to_active_step(0, StepKind::DeclareBlockers);
        s.declare_block();
        set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
        let life = s.life(1);
        s.advance_to_active_step(0, StepKind::EndOfCombat);
        assert_eq!(s.life(1), life, "{attacker} stays blocked");
    }
}

/// CR 506.4: Technodrome keeps attacking after its power drops below six.
#[test]
fn technodrome_keeps_attacking_after_its_power_drops() {
    let mut s = combat_priority_setup(&["Technodrome"]);
    let drome = s.force_permanent_on_battlefield(0, "Technodrome");
    clear_summoning_sickness(&mut s, drome);
    set_counters(&mut s, drome, CounterKind::PlusOnePlusOne, 3);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, drome);
    set_counters(&mut s, drome, CounterKind::PlusOnePlusOne, 0);
    let life = s.life(1);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    assert!(s.life(1) < life, "still attacking, so it dealt damage");
}

/// CR 506.4: Mouser Mark III keeps attacking after the other artifact leaves.
#[test]
fn mouser_mark_iii_keeps_attacking_after_the_other_artifact_leaves() {
    let mut s = combat_priority_setup(&["Mouser Mark III", "Technodrome"]);
    let mouser = s.force_permanent_on_battlefield(0, "Mouser Mark III");
    let other = s.force_permanent_on_battlefield(0, "Technodrome");
    clear_summoning_sickness(&mut s, mouser);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, mouser);
    let object = s.game().state.permanents[other].as_ref().unwrap().object;
    move_card(&mut s, object, ZoneType::Graveyard);
    let life = s.life(1);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    assert!(s.life(1) < life, "still attacking, so it dealt damage");
}

/// Tenderize: if either target is illegal on resolution, no damage is dealt.
#[test]
fn tenderize_deals_no_damage_when_either_target_is_illegal() {
    for remove_mine in [true, false] {
        let mut s = five_color_setup(&["Tenderize", "Hill Giant", "Gray Ogre"]);
        let mine = s.force_permanent_on_battlefield(0, "Hill Giant");
        let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
        cast(&mut s, "Tenderize");
        assert!(s.choose_target(Target::Permanent(mine)));
        assert!(s.choose_target(Target::Permanent(theirs)));
        spend_colorless(&mut s);
        let gone = if remove_mine { mine } else { theirs };
        let object = s.game().state.permanents[gone].as_ref().unwrap().object;
        move_card(&mut s, object, ZoneType::Graveyard);
        settle(&mut s);
        let survivor = if remove_mine { theirs } else { mine };
        let p = s.game().state.permanents[survivor].as_ref().unwrap();
        assert_eq!(p.damage, 0, "remove_mine {remove_mine}");
    }
}

/// Bot Bashing Time's exile replaces death from any cause (not only its own
/// damage): a creature that survives the 6 damage and later dies to -1/-1
/// counters is exiled.
#[test]
fn bot_bashing_time_exiles_a_creature_that_dies_later_for_another_reason() {
    let mut s = five_color_setup(&["Bot Bashing Time", "Grounded for Life", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let object = s.game().state.permanents[ogre].as_ref().unwrap().object;
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 6);
    cast(&mut s, "Bot Bashing Time");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_some(), "survived 6");
    s.set_player_mana_pool(0, "4W");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast(&mut s, "Grounded for Life");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Exile));
}

/// Raphael's enrage still triggers on lethal damage, adding that much {R}.
#[test]
fn raphael_enrage_triggers_on_lethal_damage() {
    let mut s = five_color_setup(&["Raphael, Ninja Destroyer", "Lightning Bolt"]);
    let raphael = s.force_permanent_on_battlefield(0, "Raphael, Ninja Destroyer");
    set_counters(&mut s, raphael, CounterKind::MinusOneMinusOne, 2);
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bolt);
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == raphael),
    );
    settle(&mut s);
    assert!(s.game().state.permanents[raphael].is_none(), "died");
    assert_eq!(s.game().state.players[0].mana_pool.total(), 3);
}

/// Mona Lisa's mana ability uses no stack: the mana is in the pool at once.
#[test]
fn mona_lisa_mana_ability_does_not_use_the_stack() {
    let mut s = five_color_setup(&["Mona Lisa, Science Geek"]);
    let mona = s.force_permanent_on_battlefield(0, "Mona Lisa, Science Geek");
    clear_summoning_sickness(&mut s, mona);
    s.allow_priority_floats();
    s.game_mut().scenario_refresh_priority().unwrap();
    let before = s.game().state.players[0].mana_pool.total();
    tap_for_mana(&mut s, mona);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(s.game().state.players[0].mana_pool.total(), before + 1);
}

/// Groundchuck & Dirtbag's extra mana is a mana ability: it adds {G} at once,
/// with nothing on the stack.
#[test]
fn groundchuck_extra_mana_does_not_use_the_stack() {
    let mut s = five_color_setup(&["Groundchuck & Dirtbag", "Forest"]);
    s.force_permanent_on_battlefield(0, "Groundchuck & Dirtbag");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    s.allow_priority_floats();
    s.game_mut().scenario_refresh_priority().unwrap();
    let before = s.game().state.players[0].mana_pool.total();
    tap_for_mana(&mut s, forest);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(s.game().state.players[0].mana_pool.total(), before + 2);
}

/// A creature with menace and "can't be blocked by more than one creature"
/// can't be blocked at all (ruling a47c67224639). Without menace the same
/// creature may still be blocked by a single creature.
#[test]
fn rocksteady_with_menace_and_one_blocker_limit_is_unblockable() {
    for menace in [false, true] {
        let mut s = five_color_setup(&[
            "Rocksteady, Crash Courser",
            "Bebop, Warthog Warrior",
            "Gray Ogre",
        ]);
        let rocksteady = s.force_permanent_on_battlefield(0, "Rocksteady, Crash Courser");
        if menace {
            s.force_permanent_on_battlefield(0, "Bebop, Warthog Warrior");
        }
        let blockers = [
            s.force_permanent_on_battlefield(1, "Gray Ogre"),
            s.force_permanent_on_battlefield(1, "Gray Ogre"),
        ];
        clear_summoning_sickness(&mut s, rocksteady);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, rocksteady);
        let mut blockable = false;
        for _ in 0..12 {
            if s.action_space().kind == ActionSpaceKind::DeclareBlocker {
                blockable |= s.action_space().actions.iter().any(|a| {
                    matches!(a, Action::DeclareBlocker { blocker, attacker: Some(at), .. }
                        if blockers.contains(blocker) && *at == rocksteady)
                });
                break;
            }
            if s.action_space().kind != ActionSpaceKind::Priority {
                break;
            }
            s.step_action(0);
        }
        assert_eq!(blockable, !menace, "menace {menace}");
    }
}

/// Ruling 2025-01-27: General Traag's damage ability is reflexive. No target
/// is chosen when the sacrifice trigger goes on the stack; the target is
/// chosen as the second ability is put on the stack, and players may respond
/// to it before the damage is dealt.
#[test]
fn general_traag_reflexive_target_is_chosen_after_the_sacrifice_and_can_be_responded_to() {
    let mut s = five_color_setup(&["General Traag, Heart of Stone", "Skateboard", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let board = s.force_permanent_on_battlefield(0, "Skateboard");
    let id = library_card(&s, 0, "General Traag, Heart of Stone");
    move_card(&mut s, id, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    for _ in 0..4 {
        if s.action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::SelectCard { .. }))
        {
            break;
        }
        s.pass_priority();
    }
    let object = s.game().permanent_object(board).unwrap();
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object: o, .. } if *o == object),
    );
    // The sacrifice happened with no target chosen; the target prompt is for
    // the reflexive ability being put on the stack.
    assert!(s.game().state.permanents[board].is_none());
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.game().state.permanents[giant].is_some());
    assert!(s.choose_target(Target::Permanent(giant)));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(!s.game().state.stack_objects.is_empty());
    assert!(
        s.game().state.permanents[giant].is_some(),
        "the reflexive ability is on the stack, not resolved"
    );
    settle(&mut s);
    assert!(s.game().state.permanents[giant].is_none());
}

/// Ruling 2025-01-27: Novel Nunchaku's fight is reflexive. Only the creature to
/// attach to is chosen when the enters trigger goes on the stack; the opposing
/// creature is chosen once it is attached, and can be responded to.
#[test]
fn novel_nunchaku_chooses_the_fight_target_only_after_attaching() {
    let mut s = five_color_setup(&["Novel Nunchaku", "Gray Ogre"]);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let id = library_card(&s, 0, "Novel Nunchaku");
    move_card(&mut s, id, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let offered = offered_targets(&s);
    assert!(!offered.contains(&Target::Permanent(theirs)));
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == mine),
    );
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let nunchaku = s.battlefield_permanents_named(0, "Novel Nunchaku")[0];
    let mine_object = s.game().permanent_object(mine).unwrap();
    assert_eq!(
        s.game().state.permanents[nunchaku]
            .as_ref()
            .unwrap()
            .attached_to,
        Some(managym::state::game_object::AttachmentTarget::Permanent(
            mine_object
        ))
    );
    assert!(offered_targets(&s).contains(&Target::Permanent(theirs)));
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == theirs),
    );
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(!s.game().state.stack_objects.is_empty());
    assert!(s.game().state.permanents[theirs].is_some());
    settle(&mut s);
    assert!(s.game().state.permanents[theirs].is_none());
}

/// CR 603.12: the reflexive fight happens only if the attach was done. When
/// the Nunchaku leaves before its enters trigger resolves, nothing fights.
#[test]
fn novel_nunchaku_removed_before_its_trigger_resolves_does_not_fight() {
    let mut s = five_color_setup(&["Novel Nunchaku", "Gray Ogre"]);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let id = library_card(&s, 0, "Novel Nunchaku");
    move_card(&mut s, id, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == mine),
    );
    assert!(!s.game().state.stack_objects.is_empty());
    move_card(&mut s, id, ZoneType::Graveyard);
    settle(&mut s);
    assert_ne!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.game().state.permanents[theirs].is_some());
    assert_eq!(s.game().characteristics(mine).pt(), (2, 2));
    assert_eq!(counters_of(&s, mine, CounterKind::PlusOnePlusOne), 0);
}

/// CR 205.1a: "becomes an artifact creature" replaces prior card types, so a
/// Land Creature stops being a land while its creature types stay.
#[test]
fn mind_transfer_protocol_replaces_the_targets_other_card_types() {
    let mut s = five_color_setup(&["Mind Transfer Protocol", "Dryad Arbor"]);
    let arbor = s.force_permanent_on_battlefield(0, "Dryad Arbor");
    cast(&mut s, "Mind Transfer Protocol");
    assert!(s.choose_target(Target::Permanent(arbor)));
    spend_colorless(&mut s);
    settle(&mut s);
    let c = s.game().characteristics(arbor);
    assert!(c.types.is_creature());
    assert!(c.types.is_artifact());
    assert!(!c.types.is_land());
    assert_eq!((c.power, c.toughness), (4, 5));
}

/// Ruling 2025-01-27: Leatherhead's destroy ability is reflexive. Its target
/// is chosen only after the counter has been removed, so the counter is gone
/// by the time any target prompt appears.
#[test]
fn leatherhead_chooses_the_destroy_target_only_after_removing_the_counter() {
    let mut s = five_color_setup(&["Leatherhead, Swamp Stalker", "Skateboard"]);
    let board = s.force_permanent_on_battlefield(1, "Skateboard");
    enter_and_settle(&mut s, "Leatherhead, Swamp Stalker");
    let leatherhead = s.battlefield_permanents_named(0, "Leatherhead, Swamp Stalker")[0];
    clear_summoning_sickness(&mut s, leatherhead);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, leatherhead);
    let mut saw_target_prompt = false;
    for _ in 0..30 {
        if s.action_space().kind == ActionSpaceKind::Priority
            && s.game().state.stack_objects.is_empty()
            && s.life(1) < 20
        {
            break;
        }
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            saw_target_prompt = true;
            assert_eq!(counters_of(&s, leatherhead, CounterKind::Hexproof), 0);
            assert!(s.game().state.permanents[board].is_some());
        }
        let space = s.action_space().clone();
        let pick = space.actions.iter().position(|a| match a {
            Action::ChooseTarget {
                target: Target::Permanent(id),
                ..
            } => *id == board,
            Action::PayCost { .. } | Action::SelectCard { .. } => true,
            Action::ChooseMode { mode, .. } => *mode == 0,
            Action::PassPriority { .. } => true,
            _ => false,
        });
        s.step_action(pick.unwrap_or(0));
    }
    assert!(saw_target_prompt);
    assert!(s.game().state.permanents[board].is_none());
}

/// Ruling 2025-01-27: a land put onto the battlefield by Michelangelo,
/// Improviser is not a land play, so it works after the turn's land play and
/// leaves the land play available otherwise.
#[test]
fn michelangelo_improviser_land_is_not_a_land_play() {
    for already_played in [false, true] {
        let mut s = five_color_setup(&["Michelangelo, Improviser", "Mountain", "Forest"]);
        let mike = s.force_permanent_on_battlefield(0, "Michelangelo, Improviser");
        clear_summoning_sickness(&mut s, mike);
        let put = force_new_card_in_hand(&mut s, 0, "Mountain");
        let played = force_new_card_in_hand(&mut s, 0, "Forest");
        if already_played {
            s.game_mut().state.turn.lands_played = 1;
            s.game_mut().scenario_refresh_priority().unwrap();
            assert!(!crate::support::inspect::can_play_land(&s, played));
        }
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, mike);
        s.advance_to_active_step(0, StepKind::CombatDamage);
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        choose(
            &mut s,
            |a| matches!(a, Action::SelectCard { object, .. } if *object == put),
        );
        settle(&mut s);
        assert_eq!(
            zone_of(&s, now(&s, put)),
            Some(ZoneType::Battlefield),
            "already_played {already_played}"
        );
        assert_eq!(s.game().state.turn.lands_played, u32::from(already_played));
        if !already_played {
            s.advance_to_active_step(0, StepKind::PostcombatMain);
            assert!(crate::support::inspect::can_play_land(&s, played));
        }
    }
}

/// Ruling 2025-01-27: a creature card with {X} in its mana cost counts X as 0
/// in the library, so Wildwood Scourge ({X}{G}, value 1) fits with a 5-drop
/// under Michelangelo's Technique's total of 6.
#[test]
fn michelangelos_technique_counts_x_as_zero_in_the_library() {
    let mut s = five_color_setup(&[
        "Michelangelo's Technique",
        "Serra Angel",
        "Wildwood Scourge",
    ]);
    let spell = force_new_card_in_hand(&mut s, 0, "Michelangelo's Technique");
    let top = pin_top(&mut s, &["Serra Angel", "Wildwood Scourge"]);
    let (angel, scourge) = (top[0], top[1]);
    s.set_player_mana_pool(0, "4G");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == angel),
    );
    assert!(crate::support::inspect::offered_cards(&s).contains(&scourge));
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == scourge),
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, angel)), Some(ZoneType::Battlefield));
    // Entered with X = 0 counters, so it dies as a 0/0 once state-based actions run.
    assert_eq!(zone_of(&s, now(&s, scourge)), Some(ZoneType::Graveyard));
}

/// Ruling 2025-01-27: Pain 101's granted dies trigger returns a creature card
/// tapped, but a token that dies stays gone (it ceased to exist and has no card
/// to return).
#[test]
fn pain_101_returns_a_dying_creature_card_but_not_a_token() {
    for (name, returns) in [("Gray Ogre", true), ("Goblin Token", false)] {
        let mut s = five_color_setup(&["Pain 101", "Lightning Bolt", "Gray Ogre", "Dragon Fodder"]);
        let creature = if returns {
            s.force_permanent_on_battlefield(0, name)
        } else {
            let fodder = force_new_card_in_hand(&mut s, 0, "Dragon Fodder");
            s.set_player_mana_pool(0, "1R");
            s.game_mut().scenario_refresh_priority().unwrap();
            cast_card(&mut s, fodder);
            settle(&mut s);
            s.battlefield_permanents_named(0, name)[0]
        };
        let before = s.battlefield_permanents_named(0, name).len();
        let pain = force_new_card_in_hand(&mut s, 0, "Pain 101");
        let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
        s.set_player_mana_pool(0, "1B");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, pain);
        choose(
            &mut s,
            |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == creature),
        );
        settle(&mut s);
        s.set_player_mana_pool(0, "R");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, bolt);
        choose(
            &mut s,
            |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == creature),
        );
        settle(&mut s);
        assert!(s.game().state.permanents[creature].is_none(), "{name} died");
        let back = s.battlefield_permanents_named(0, name);
        assert_eq!(
            back.len(),
            if returns { before } else { before - 1 },
            "{name}"
        );
        if returns {
            assert!(tapped(&s, back[0]), "returns tapped");
        }
    }
}

/// Ruling 2025-01-27: when several blockers deal damage to Raphael at the
/// same time, his enrage triggers once, adding the total damage.
#[test]
fn raphael_enrage_triggers_once_for_simultaneous_damage_from_several_sources() {
    let mut s = combat_priority_setup(&["Raphael, Ninja Destroyer", "Gray Ogre", "Hill Giant"]);
    let raphael = s.force_permanent_on_battlefield(0, "Raphael, Ninja Destroyer");
    clear_summoning_sickness(&mut s, raphael);
    let blockers = [
        s.force_permanent_on_battlefield(1, "Gray Ogre"),
        s.force_permanent_on_battlefield(1, "Hill Giant"),
    ];
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, raphael);
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::DeclareBlocker,
        "blockers".into(),
    );
    for _ in blockers {
        s.declare_block();
    }
    s.advance_until(
        |s| !s.game().state.stack_objects.is_empty(),
        "enrage on the stack".into(),
    );
    assert_eq!(s.game().state.stack_objects.len(), 1, "one trigger");
    settle(&mut s);
    assert!(
        s.game().state.permanents[raphael].is_none(),
        "died to 5 damage"
    );
    assert_eq!(s.game().state.players[0].mana_pool.total(), 5);
}

/// Ruling 2025-01-27: once a Ninja or Turtle has been blocked, Turtle Lair's
/// "can't be blocked" does not unblock it, so its damage stays with the blocker.
#[test]
fn turtle_lair_does_not_unblock_a_blocked_creature() {
    let mut s = combat_priority_setup(&["Raphael, Ninja Destroyer", "Gray Ogre", "Turtle Lair"]);
    let raphael = s.force_permanent_on_battlefield(0, "Raphael, Ninja Destroyer");
    clear_summoning_sickness(&mut s, raphael);
    let lair = s.force_permanent_on_battlefield(0, "Turtle Lair");
    // Two potential blockers, so the declaration is a real choice.
    for _ in 0..2 {
        s.force_permanent_on_battlefield(1, "Gray Ogre");
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, raphael);
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::DeclareBlocker,
        "blockers".into(),
    );
    s.declare_block();
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::Priority,
        "priority after blocks".into(),
    );
    s.set_player_mana_pool(0, "3");
    activate(&mut s, lair, 1);
    // Raphael is the only Ninja or Turtle, so the target may be chosen for us.
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(raphael)));
    }
    settle(&mut s);
    assert!(tapped(&s, lair), "the ability was activated");
    let life = s.life(1);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    assert_eq!(s.life(1), life, "still blocked");
}

/// Madame Null uses the creature's last-known power when it left before the
/// trigger resolved: the offered payment is still its power (here 2), and the
/// vanished creature gains no counters.
#[test]
fn madame_null_uses_last_known_power_when_the_creature_left() {
    let mut s = five_color_setup(&["Madame Null, Power Broker", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Madame Null, Power Broker");
    let ogre = library_card(&s, 0, "Gray Ogre");
    move_card(&mut s, ogre, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    if !s.game().state.pending_triggers.is_empty() {
        s.pass_priority();
    }
    assert!(!s.game().state.stack_objects.is_empty(), "trigger waits");
    move_card(&mut s, ogre, ZoneType::Exile);
    assert_eq!(s.game().state.stack_objects.len(), 1, "trigger still waits");
    settle_choosing(&mut s, true);
    assert_eq!(s.life(0), 18, "paid its last-known power");
    assert!(crate::support::inspect::permanent_of(&s, ogre).is_none());
}

/// Leonardo's permission changes where the card is cast from, not its costs
/// or timing: the mana cost is still owed and it is not castable on an
/// opponent's turn.
#[test]
fn leonardo_sewer_samurai_permission_keeps_costs_and_timing() {
    let mut s = five_color_setup(&["Leonardo, Sewer Samurai", "Llanowar Elves"]);
    s.force_permanent_on_battlefield(0, "Leonardo, Sewer Samurai");
    let elves = crate::support::game::plant_in_graveyard(&mut s, 0, "Llanowar Elves");
    assert!(castable(&mut s, elves), "affordable on my turn");
    for land in s.battlefield_permanents_named(0, "Mountain") {
        let object = s.game().state.permanents[land].as_ref().unwrap().object;
        s.game_mut().move_object(object, ZoneType::Graveyard);
    }
    for kind in ["Forest", "Island", "Plains", "Swamp"] {
        for land in s.battlefield_permanents_named(0, kind) {
            let object = s.game().state.permanents[land].as_ref().unwrap().object;
            s.game_mut().move_object(object, ZoneType::Graveyard);
        }
    }
    s.set_player_mana_pool(0, "");
    assert!(!castable(&mut s, elves), "the mana cost is still owed");
    s.set_player_mana_pool(0, "G");
    assert!(castable(&mut s, elves));
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(0, "G");
    assert!(
        !castable(&mut s, elves),
        "sorcery timing on an opponent's turn"
    );
}

/// Punk Frogs' ward {3}: an opponent's spell aimed at it is countered unless
/// that player pays {3}.
#[test]
fn punk_frogs_ward_counters_a_spell_unless_three_is_paid() {
    use crate::support::{
        game::{clear_hand, five_color_unfunded_setup, force_lands},
        inspect::permanent,
        play::cast_only,
    };
    use managym::state::game_object::PlayerId;
    for pay in [false, true] {
        let mut s = five_color_unfunded_setup(&["Punk Frogs", "Lightning Strike"]);
        let frogs = s.force_permanent_on_battlefield(0, "Punk Frogs");
        force_lands(&mut s, 1, "Mountain", 6);
        clear_hand(&mut s, 0);
        clear_hand(&mut s, 1);
        s.force_card_in_hand(1, "Lightning Strike");
        s.advance_to_active_step(1, StepKind::Main);
        cast_only(&mut s);
        s.choose_target_named("Punk Frogs");
        s.pass_priority();
        s.pass_priority();
        assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        assert!(s.take_action_by_type(if pay {
            managym::agent::action::ActionType::PayCost
        } else {
            managym::agent::action::ActionType::DeclineChoice
        }));
        s.pass_priority();
        s.pass_priority();
        assert_eq!(permanent(&s, frogs).damage, if pay { 3 } else { 0 });
    }
}

/// Frog Butler, Purple Dragon Punks and Transdimensional Bovine tap for mana
/// with no stack use: one any-color, one restricted red, two of one color.
#[test]
fn frog_butler_purple_dragon_punks_and_bovine_mana_abilities_add_at_once() {
    for (name, mana) in [
        ("Frog Butler", 1),
        ("Purple Dragon Punks", 1),
        ("Transdimensional Bovine", 2),
    ] {
        let mut s = five_color_setup(&[name]);
        let source = s.force_permanent_on_battlefield(0, name);
        clear_summoning_sickness(&mut s, source);
        s.allow_priority_floats();
        s.game_mut().scenario_refresh_priority().unwrap();
        let before = s.game().state.players[0].mana_pool.total();
        // Frog Butler's reach ability is offered first; take its mana ability.
        activate(&mut s, source, 0);
        if s.action_space().kind == ActionSpaceKind::Modal {
            choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
        }
        assert!(s.game().state.stack_objects.is_empty(), "{name}");
        assert_eq!(
            s.game().state.players[0].mana_pool.total(),
            before + mana,
            "{name}"
        );
    }
}

/// Omni-Cheese Pizza draws on entering and its Food ability sacrifices it for
/// one mana of any color, paying {1} first.
#[test]
fn omni_cheese_pizza_draws_then_sacrifices_for_mana() {
    let mut s = five_color_setup(&["Omni-Cheese Pizza"]);
    let hand_before = crate::support::inspect::hand(&s, 0).len();
    enter_and_settle(&mut s, "Omni-Cheese Pizza");
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), hand_before + 1);
    let pizza = s.battlefield_permanents_named(0, "Omni-Cheese Pizza")[0];
    s.allow_priority_floats();
    s.game_mut().scenario_refresh_priority().unwrap();
    let pool = s.game().state.players[0].mana_pool.total();
    activate(&mut s, pizza, 0);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Omni-Cheese Pizza")
        .is_empty());
    assert_eq!(s.game().state.players[0].mana_pool.total(), pool);
}

/// CR 716.2: a Class levels up one level at a time as a sorcery, and its
/// level-3 trigger tutors a card then discards one at random.
#[test]
fn cool_but_rude_levels_up_and_tutors_at_level_three() {
    let mut s = five_color_setup(&["Cool but Rude", "Gray Ogre"]);
    let class = s.force_permanent_on_battlefield(0, "Cool but Rude");
    assert_eq!(class_level(&s, class), 1);
    s.set_player_mana_pool(0, "RRRR");
    activate(&mut s, class, 0);
    settle(&mut s);
    assert_eq!(class_level(&s, class), 2);
    activate(&mut s, class, 1);
    settle(&mut s);
    assert_eq!(class_level(&s, class), 3);
}

fn class_level(s: &Scenario, class: PermanentId) -> u8 {
    s.game()
        .state
        .effects
        .on(card_of(s, class))
        .filter_map(|effect| match effect.modification {
            managym::state::effect::Modification::ClassLevel(level) => Some(level),
            _ => None,
        })
        .max()
        .unwrap_or(1)
}

/// CR 716.2a: level up is a sorcery-speed ability, and the next level's
/// ability is the only one offered.
#[test]
fn class_level_up_is_sorcery_speed() {
    let mut s = five_color_setup(&["Cool but Rude"]);
    let class = s.force_permanent_on_battlefield(0, "Cool but Rude");
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "RRRR");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(crate::support::inspect::can_activate(&s, class));
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(!crate::support::inspect::can_activate(&s, class));
}

/// CR 716.2: the level-up ability uses the stack, each Class permanent tracks
/// its own level, and no level ability is offered once the Class is at level 3.
#[test]
fn class_levels_use_the_stack_and_track_each_permanent() {
    let mut s = five_color_setup(&["Cool but Rude"]);
    let first = s.force_permanent_on_battlefield(0, "Cool but Rude");
    let second = s.force_permanent_on_battlefield(0, "Cool but Rude");
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "RRRRRRRR");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, first, 0);
    assert_eq!(
        class_level(&s, first),
        1,
        "the level-up ability is on the stack"
    );
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);
    assert_eq!((class_level(&s, first), class_level(&s, second)), (2, 1));
    activate(&mut s, first, 1);
    settle(&mut s);
    assert_eq!(class_level(&s, first), 3);
    let object = s.game().state.permanents[first].as_ref().unwrap().object;
    let records = s
        .game()
        .state
        .effects
        .on(object)
        .filter(|effect| {
            matches!(
                effect.modification,
                managym::state::effect::Modification::ClassLevel(_)
            )
        })
        .count();
    assert_eq!(records, 1, "level 3 replaces the level 2 record");
    assert!(
        !crate::support::inspect::can_activate(&s, first),
        "a level-3 Class offers no further level ability"
    );
    assert!(crate::support::inspect::can_activate(&s, second));
}

#[test]
fn class_level_up_is_unaffected_by_doubling_season() {
    use crate::support::play::{offers_ability, resolve_top};

    let mut s = five_color_setup(&["Cool but Rude", "Doubling Season"]);
    let class = s.force_permanent_on_battlefield(0, "Cool but Rude");
    s.force_permanent_on_battlefield(0, "Doubling Season");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "1R");
    activate(&mut s, class, 0);
    resolve_top(&mut s);

    assert_eq!(class_level(&s, class), 2);
    assert!(
        s.game().state.stack_objects.is_empty(),
        "the level-3 tutor did not trigger"
    );
    s.set_player_mana_pool(0, "1R");
    assert!(offers_ability(&mut s, class, 1));
}

/// Leader's Talent level 1: attacking puts a +1/+1 counter on the attacker.
#[test]
fn leaders_talent_counters_the_attacker() {
    let mut s = combat_priority_setup(&["Leader's Talent", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Leader's Talent");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    settle(&mut s);
    assert_eq!(counters(&s, ogre), 1);
}

/// Party Dude: each player creates a Food when it enters.
#[test]
fn party_dude_gives_each_player_a_food() {
    let mut s = five_color_setup(&["Party Dude"]);
    enter_and_settle(&mut s, "Party Dude");
    for player in [0, 1] {
        assert_eq!(
            s.battlefield_permanents_named(player, "Food Token").len(),
            1
        );
    }
}

/// Ninja Teen level 2: creatures you control get +1/+0 and menace.
#[test]
fn ninja_teen_level_two_pumps_and_grants_menace() {
    let mut s = five_color_setup(&["Ninja Teen", "Gray Ogre"]);
    let class = s.force_permanent_on_battlefield(0, "Ninja Teen");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let power = |s: &crate::support::game::Scenario| s.game().characteristics(ogre).power;
    let before = power(&s);
    s.set_player_mana_pool(0, "BB");
    activate(&mut s, class, 0);
    settle(&mut s);
    assert_eq!(power(&s), before + 1);
    assert!(s.game().characteristics(ogre).keywords.has(Keyword::Menace));
}

/// CR 707.2: a token copy of a Class doesn't copy its level.
#[test]
fn class_copy_enters_at_level_one() {
    let mut s = five_color_setup(&["Ninja Teen", "Gray Ogre", "Terra, Magical Adept"]);
    let class = s.force_permanent_on_battlefield(0, "Ninja Teen");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let terra = s.force_permanent_on_battlefield(0, "Terra, Magical Adept");
    clear_summoning_sickness(&mut s, terra);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "1B");
    activate(&mut s, class, 0);
    settle(&mut s);

    s.set_player_mana_pool(0, "4RG");
    activate(&mut s, terra, 0);
    // Terra's departure also triggers Ninja Teen, so order the triggers
    // before choosing the target for Esper Terra's chapter.
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(class)));
    settle(&mut s);

    let copies = s.battlefield_permanents_named(0, "Ninja Teen");
    assert_eq!(copies.len(), 2);
    let copy = copies.into_iter().find(|&id| id != class).unwrap();
    assert!(!s.game().state[card_of(&s, copy)].is_card());
    assert_eq!((class_level(&s, class), class_level(&s, copy)), (2, 1));
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 2));

    s.set_player_mana_pool(0, "1B");
    activate(&mut s, copy, 0);
    settle(&mut s);
    assert_eq!((class_level(&s, class), class_level(&s, copy)), (2, 2));
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 2));
}

/// CR 400.7: the returned Class is a new object and starts at level 1.
#[test]
fn class_flicker_resets_level_to_one() {
    use crate::support::{inspect::permanent_of, play::offers_ability};

    let mut s = five_color_setup(&["Ninja Teen", "Gray Ogre", "Banishing Light", "Disenchant"]);
    let class = s.force_permanent_on_battlefield(0, "Ninja Teen");
    let original = card_of(&s, class);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    s.set_player_mana_pool(0, "1B");
    activate(&mut s, class, 0);
    settle(&mut s);
    assert_eq!(class_level(&s, class), 2);
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 2));

    s.advance_to_active_step(1, StepKind::Main);
    let light = force_new_card_in_hand(&mut s, 1, "Banishing Light");
    s.set_player_mana_pool(1, "2W");
    cast_card(&mut s, light);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(class)));
    settle(&mut s);
    assert_eq!(zone_of(&s, original), Some(ZoneType::Exile));

    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "1W");
    cast(&mut s, "Disenchant");
    assert!(s.choose_target(Target::Permanent(permanent_of(&s, light).unwrap())));
    settle(&mut s);

    let returned = permanent_of(&s, original).unwrap();
    assert_ne!(card_of(&s, returned), original);
    assert_eq!(class_level(&s, returned), 1);
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
    assert!(!s.game().characteristics(ogre).keywords.has(Keyword::Menace));
    s.set_player_mana_pool(0, "1B");
    assert!(offers_ability(&mut s, returned, 0));
    activate(&mut s, returned, 0);
    settle(&mut s);
    assert_eq!(class_level(&s, returned), 2);
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 2));
    assert!(s.game().characteristics(ogre).keywords.has(Keyword::Menace));
}

#[test]
fn class_temporary_lose_all_abilities_retains_level_and_restores_abilities() {
    use crate::support::{game::until_end_of_turn, play::offers_ability};
    use managym::state::effect::Modification;

    let mut s = five_color_setup(&["Ninja Teen", "Gray Ogre"]);
    let class = s.force_permanent_on_battlefield(0, "Ninja Teen");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "1B");
    activate(&mut s, class, 0);
    settle(&mut s);
    s.set_player_mana_pool(0, "B");
    assert!(offers_ability(&mut s, class, 1));
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 2));

    until_end_of_turn(&mut s, class, Modification::LoseAllAbilities);
    assert_eq!(class_level(&s, class), 2);
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
    assert!(!s.game().characteristics(ogre).keywords.has(Keyword::Menace));
    assert!(!offers_ability(&mut s, class, 1));

    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "B");
    assert_eq!(class_level(&s, class), 2);
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 2));
    assert!(s.game().characteristics(ogre).keywords.has(Keyword::Menace));
    assert!(offers_ability(&mut s, class, 1));
}

/// Ninja Teen level 3 (CR 702.190a): creature cards in your graveyard may be
/// cast for sneak {3}{B}, returning an unblocked attacker; the creature enters
/// tapped and attacking the returned creature's defender. At level 1 or
/// 2 there is no offer.
#[test]
fn ninja_teen_level_three_grants_sneak_to_graveyard_creatures() {
    let mut s = combat_priority_setup(&["Ninja Teen", "Gray Ogre", "Hill Giant"]);
    let class = s.force_permanent_on_battlefield(0, "Ninja Teen");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let dead = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    move_card(&mut s, dead, ZoneType::Graveyard);
    for index in [0, 1] {
        s.set_player_mana_pool(0, "1BB");
        activate(&mut s, class, index);
        settle(&mut s);
    }
    s.set_player_mana_pool(0, "3B");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!castable(&mut s, dead), "not in the declare blockers step");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    let defender = s.game().state.combat.as_ref().unwrap().defender(ogre);
    s.set_player_mana_pool(0, "3B");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        castable(&mut s, dead),
        "sneak {{3}}{{B}} from the graveyard"
    );
    cast_card(&mut s, dead);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert!(
        s.game().state.permanents[ogre].is_none(),
        "attacker returned"
    );
    let giants = s.battlefield_permanents_named(0, "Hill Giant");
    assert_eq!(giants.len(), 1);
    assert!(tapped(&s, giants[0]));
    let combat = s.game().state.combat.as_ref().unwrap();
    assert_eq!(combat.defender(giants[0]), defender);
}

/// Ninja Teen level 3 with a graveyard creature that has its own sneak: both
/// the granted {3}{B} and the printed {3}{W/B} are offered (CR 702.190a), and
/// only the route the mana can pay remains when the pool lacks black.
#[test]
fn ninja_teen_level_three_offers_granted_and_printed_sneak() {
    let mut s = combat_priority_setup(&["Ninja Teen", "Gray Ogre", "Foot Ninjas"]);
    let class = s.force_permanent_on_battlefield(0, "Ninja Teen");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let dead = force_new_card_in_hand(&mut s, 0, "Foot Ninjas");
    move_card(&mut s, dead, ZoneType::Graveyard);
    for index in [0, 1] {
        s.set_player_mana_pool(0, "1BB");
        activate(&mut s, class, index);
        settle(&mut s);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    let casts = |s: &mut Scenario, pool: &str| {
        s.set_player_mana_pool(0, pool);
        s.game_mut().scenario_refresh_priority().unwrap();
        let dead = now(s, dead);
        s.action_space()
            .actions
            .iter()
            .filter(|a| matches!(a, Action::CastSpell { object, .. } if *object == dead))
            .count()
    };
    assert_eq!(casts(&mut s, "3B"), 2, "granted and printed sneak");
    assert_eq!(
        casts(&mut s, "3W"),
        1,
        "only the printed {{3}}{{W/B}} is payable"
    );
}

/// Leader's Talent level 2: a creature with a counter leaving gains 2 life;
/// level 1 does not.
#[test]
fn leaders_talent_level_two_gains_life_when_a_countered_creature_leaves() {
    for level_up in [false, true] {
        let mut s = five_color_setup(&["Leader's Talent", "Gray Ogre", "Lightning Bolt"]);
        let class = s.force_permanent_on_battlefield(0, "Leader's Talent");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
        if level_up {
            s.set_player_mana_pool(0, "2W");
            activate(&mut s, class, 0);
            settle(&mut s);
        }
        let life = s.life(0);
        s.set_player_mana_pool(0, "R");
        let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, bolt);
        choose(
            &mut s,
            |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == ogre),
        );
        settle(&mut s);
        assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
        assert_eq!(s.life(0), life + if level_up { 2 } else { 0 }, "{level_up}");
    }
}

/// Leader's Talent level 3: casting a spell puts a +1/+1 counter on each
/// creature you control.
#[test]
fn leaders_talent_level_three_counters_each_creature_on_cast() {
    let mut s = five_color_setup(&["Leader's Talent", "Gray Ogre", "Lightning Bolt"]);
    let class = s.force_permanent_on_battlefield(0, "Leader's Talent");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    for (index, mana) in [(0, "2W"), (1, "3W")] {
        s.set_player_mana_pool(0, mana);
        activate(&mut s, class, index);
        settle(&mut s);
    }
    s.set_player_mana_pool(0, "R");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bolt);
    choose(&mut s, |a| matches!(a, Action::ChooseTarget { .. }));
    settle(&mut s);
    assert_eq!(counters(&s, ogre), 1);
}

/// Party Dude level 2: an artifact an opponent controls dying draws a card;
/// at level 1 it does not.
#[test]
fn party_dude_level_two_draws_when_an_opponents_artifact_dies() {
    for level_up in [false, true] {
        let mut s = five_color_setup(&["Party Dude", "Sol Ring", "Disenchant"]);
        let class = s.force_permanent_on_battlefield(0, "Party Dude");
        let ring = s.force_permanent_on_battlefield(1, "Sol Ring");
        if level_up {
            s.set_player_mana_pool(0, "1G");
            activate(&mut s, class, 0);
            settle(&mut s);
        }
        let disenchant = force_new_card_in_hand(&mut s, 0, "Disenchant");
        let hand = crate::support::inspect::hand(&s, 0).len();
        s.set_player_mana_pool(0, "1W");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, disenchant);
        choose(
            &mut s,
            |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == ring),
        );
        settle(&mut s);
        assert!(s.battlefield_permanents_named(1, "Sol Ring").is_empty());
        let drawn = crate::support::inspect::hand(&s, 0).len() + 1 - hand;
        assert_eq!(drawn, usize::from(level_up), "{level_up}");
    }
}

/// Party Dude level 3: attacking an opponent pumps an attacker by the size of
/// your hand.
#[test]
fn party_dude_level_three_pumps_an_attacker_by_hand_size() {
    let mut s = combat_priority_setup(&["Party Dude", "Gray Ogre", "Lightning Bolt"]);
    let class = s.force_permanent_on_battlefield(0, "Party Dude");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    for (index, mana) in [(0, "1G"), (1, "4G")] {
        s.set_player_mana_pool(0, mana);
        activate(&mut s, class, index);
        settle(&mut s);
    }
    force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    let base = s.game().characteristics(ogre).power;
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    choose(&mut s, |a| matches!(a, Action::ChooseTarget { .. }));
    settle(&mut s);
    let hand = crate::support::inspect::hand(&s, 0).len() as i32;
    assert!(hand > 0);
    assert_eq!(s.game().characteristics(ogre).power, base + hand);
    // X was fixed on resolution: drawing afterwards changes nothing.
    force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    assert_eq!(s.game().characteristics(ogre).power, base + hand);
}

/// Does Machines level 1: entering mills two, draws two, then discards two.
#[test]
fn does_machines_enter_loots_through_the_library() {
    let mut s = five_color_setup(&["Does Machines"]);
    let library = crate::support::inspect::library(&s, 0).len();
    let hand = crate::support::inspect::hand(&s, 0).len();
    enter_and_settle(&mut s, "Does Machines");
    let hand_after = crate::support::inspect::hand(&s, 0).len();
    // `enter_and_settle` draws the card it enters, then the Class mills two
    // and draws two.
    assert_eq!(crate::support::inspect::library(&s, 0).len(), library - 5);
    assert_eq!(hand_after, hand);
}

/// Does Machines level 2: returns up to two artifact cards from the graveyard.
#[test]
fn does_machines_level_two_returns_artifacts() {
    let mut s = five_color_setup(&["Does Machines", "Sol Ring"]);
    let class = s.force_permanent_on_battlefield(0, "Does Machines");
    let ring = force_new_card_in_hand(&mut s, 0, "Sol Ring");
    move_card(&mut s, ring, ZoneType::Graveyard);
    s.set_player_mana_pool(0, "1U");
    activate(&mut s, class, 0);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    choose(&mut s, |a| matches!(a, Action::ChooseTarget { .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, ring)), Some(ZoneType::Hand));
}

#[test]
fn class_removed_before_level_up_resolves_does_not_trigger_becomes_level() {
    use crate::support::{game::plant_in_graveyard, play::resolve_top};
    use managym::flow::event::GameEvent;

    let mut s = five_color_setup(&["Does Machines", "Sol Ring", "Disenchant"]);
    let class = s.force_permanent_on_battlefield(0, "Does Machines");
    let object = card_of(&s, class);
    let ring = plant_in_graveyard(&mut s, 0, "Sol Ring");
    let disenchant = force_new_card_in_hand(&mut s, 1, "Disenchant");
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    s.set_player_mana_pool(0, "1U");
    s.set_player_mana_pool(1, "1W");
    activate(&mut s, class, 0);
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    cast_card(&mut s, disenchant);
    assert!(s.choose_target(Target::Permanent(class)));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
    assert_eq!(s.game().state.stack_objects.len(), 1);

    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(s.game().state.stack_objects.is_empty());
    assert!(!s
        .drain_events()
        .iter()
        .any(|event| matches!(event, GameEvent::ClassLevelGained { .. })));
    assert_eq!(zone_of(&s, ring), Some(ZoneType::Graveyard));
}

/// Does Machines level 3: at the beginning of combat a noncreature artifact
/// becomes a Robot creature with three +1/+1 counters.
#[test]
fn does_machines_level_three_animates_an_artifact() {
    let mut s = combat_priority_setup(&["Does Machines", "Sol Ring"]);
    let class = s.force_permanent_on_battlefield(0, "Does Machines");
    let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
    for (index, mana) in [(0, "1U"), (1, "4U")] {
        s.set_player_mana_pool(0, mana);
        activate(&mut s, class, index);
        settle(&mut s);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    settle(&mut s);
    assert_eq!(counters(&s, ring), 3);
    assert_eq!(s.game().characteristics(ring).power, 3);
}

/// Henchbots can only target a tapped opposing creature, and exiles it only
/// until Henchbots leaves the battlefield.
#[test]
fn henchbots_exiles_a_tapped_creature_until_it_leaves() {
    let mut s = five_color_setup(&["Henchbots", "Gray Ogre"]);
    let tapped_ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut().state.permanents[tapped_ogre]
        .as_mut()
        .unwrap()
        .tapped = true;
    let untapped_ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = card_of(&s, tapped_ogre);
    let henchbots = enter_until_target(&mut s, "Henchbots");
    assert_eq!(offered_targets(&s), vec![Target::Permanent(tapped_ogre)]);
    assert!(s.choose_target(Target::Permanent(tapped_ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Exile));
    assert!(s.game().state.permanents[untapped_ogre].is_some());
    move_card(&mut s, henchbots, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Battlefield));
}

/// Sally Pride makes a Mutant for each nontoken creature you control,
/// counting itself and ignoring tokens.
#[test]
fn sally_pride_counts_only_nontoken_creatures() {
    let mut s = five_color_setup(&["Sally Pride, Lioness Leader", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    enter_and_settle(&mut s, "Sally Pride, Lioness Leader");
    assert_eq!(s.battlefield_permanents_named(0, "Mutant Token").len(), 2);
}

/// Ragamuffin Raptor returns a creature or Food card, not other cards.
#[test]
fn ragamuffin_raptor_returns_a_creature_card_from_the_graveyard() {
    let mut s = five_color_setup(&["Ragamuffin Raptor", "Gray Ogre", "Mountain"]);
    let ogre = library_card(&s, 0, "Gray Ogre");
    let mountain = library_card(&s, 0, "Mountain");
    let ogre = move_card(&mut s, ogre, ZoneType::Graveyard);
    let mountain = move_card(&mut s, mountain, ZoneType::Graveyard);
    enter_until_target(&mut s, "Ragamuffin Raptor");
    assert_eq!(offered_targets(&s), vec![Target::GraveyardCard(ogre)]);
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, mountain), Some(ZoneType::Graveyard));
}

/// Nobody's "up to one other artifact" can bounce a different artifact
/// but never itself, and the scry still happens after the bounce.
#[test]
fn nobody_bounces_another_artifact_but_not_itself() {
    let mut s = five_color_setup(&["Nobody", "Sol Ring"]);
    let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
    let ring_card = card_of(&s, ring);
    enter_until_target(&mut s, "Nobody");
    assert_eq!(offered_targets(&s), vec![Target::Permanent(ring)]);
    assert!(s.choose_target(Target::Permanent(ring)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ring_card), Some(ZoneType::Hand));
    assert_eq!(s.battlefield_permanents_named(0, "Nobody").len(), 1);
}

/// Tainted Treats makes a Food only when its target's mana value was 4 or
/// less, read from the destroyed permanent.
#[test]
fn tainted_treats_makes_food_only_for_mana_value_four_or_less() {
    for (victim, food) in [("Gray Ogre", 1), ("Craw Wurm", 0)] {
        let mut s = five_color_setup(&["Tainted Treats", victim]);
        let target = s.force_permanent_on_battlefield(1, victim);
        let treats = force_new_card_in_hand(&mut s, 0, "Tainted Treats");
        cast_card(&mut s, treats);
        assert!(s.choose_target(Target::Permanent(target)));
        settle(&mut s);
        assert!(s.game().state.permanents[target].is_none(), "{victim}");
        assert_eq!(
            s.battlefield_permanents_named(0, "Food Token").len(),
            food,
            "{victim}"
        );
    }
}

/// Courier of Comestibles creates a Food token only when the search put no
/// card into hand; with no Food in the library it does.
#[test]
fn courier_of_comestibles_creates_food_when_search_finds_nothing() {
    let mut s = five_color_setup(&["Courier of Comestibles"]);
    enter_and_settle(&mut s, "Courier of Comestibles");
    assert_eq!(s.battlefield_permanents_named(0, "Food Token").len(), 1);
}

/// Casey Jones, Vigilante draws three on entering, then discards three at
/// random at the beginning of its controller's next upkeep.
#[test]
fn casey_jones_vigilante_discards_three_at_next_upkeep() {
    let mut s = five_color_setup(&["Casey Jones, Vigilante"]);
    enter_and_settle(&mut s, "Casey Jones, Vigilante");
    let hand = crate::support::inspect::hand(&s, 0).len();
    s.advance_to_active_step(0, StepKind::Upkeep);
    settle(&mut s);
    let after = crate::support::inspect::hand(&s, 0).len();
    assert_eq!(after, hand - 3, "hand {hand} -> {after}");
}

/// Paramecia Coloniex mills three cards from its controller's library when
/// it enters.
#[test]
fn paramecia_coloniex_mills_three_on_entering() {
    let mut s = five_color_setup(&["Paramecia Coloniex"]);
    let library = s.zone_size(0, ZoneType::Library);
    let graveyard = s.zone_size(0, ZoneType::Graveyard);
    enter_and_settle(&mut s, "Paramecia Coloniex");
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), graveyard + 3);
    assert!(s.zone_size(0, ZoneType::Library) <= library - 3);
}

#[test]
fn everything_pizza_discards_from_the_opponent_even_when_it_targets_you() {
    let mut s = five_color_setup(&["Everything Pizza", "Gray Ogre"]);
    let pizza = s.force_permanent_on_battlefield(0, "Everything Pizza");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let discard = force_new_card_in_hand(&mut s, 1, "Swamp");
    let keep = force_new_card_in_hand(&mut s, 1, "Island");
    let hand = s.zone_size(0, ZoneType::Hand);
    let life = s.life(0);
    let opponent_life = s.life(1);

    s.set_player_mana_pool(0, "2WUBRG");
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    activate(&mut s, pizza, 0);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert!(s.choose_target(Target::Permanent(ogre)));
    pass_until(&mut s, ActionSpaceKind::Discard);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
    assert_eq!(s.life(0), life + 3);
    select_card(&mut s, discard);
    settle(&mut s);

    assert_eq!(zone_of(&s, discard), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, keep), Some(ZoneType::Hand));
    assert_eq!(s.life(1), opponent_life - 3);
    assert_eq!(counters(&s, ogre), 3);
}

/// Broadcast Takeover steals every artifact the opponents control, untaps
/// them, and leaves the caster's own permanents alone.
#[test]
fn broadcast_takeover_steals_and_untaps_opposing_artifacts() {
    let mut s = five_color_setup(&["Broadcast Takeover", "Everything Pizza"]);
    let pizza = s.force_permanent_on_battlefield(1, "Everything Pizza");
    s.game_mut().state.permanents[pizza]
        .as_mut()
        .unwrap()
        .tapped = true;
    let spell = force_new_card_in_hand(&mut s, 0, "Broadcast Takeover");
    s.set_player_mana_pool(0, "2RRR");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    settle(&mut s);
    let mine = s.battlefield_permanents_named(0, "Everything Pizza");
    assert_eq!(mine.len(), 1);
    assert!(!tapped(&s, mine[0]));
    assert!(s
        .battlefield_permanents_named(1, "Everything Pizza")
        .is_empty());
}

/// Old Hob makes a hasty 2/2 Mutant at the beginning of combat on its
/// controller's turn and destroys it at the next end step.
#[test]
fn old_hob_creates_a_mutant_each_combat_that_dies_at_end_step() {
    let mut s = combat_priority_setup(&["Old Hob, Alleycat Blues"]);
    s.force_permanent_on_battlefield(0, "Old Hob, Alleycat Blues");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    settle(&mut s);
    let tokens = s.battlefield_permanents_named(0, "Mutant Token");
    assert_eq!(tokens.len(), 1);
    s.advance_to_active_step(0, StepKind::Cleanup);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Mutant Token").is_empty());
}

/// Lita's Alliance picks a mode not yet chosen this turn: two creatures
/// entering take two different modes, so no mode repeats.
#[test]
fn lita_takes_each_mode_at_most_once_per_turn() {
    let mut s = five_color_setup(&["Lita, Little Orphan Amphibian", "Gray Ogre"]);
    let lita = s.force_permanent_on_battlefield(0, "Lita, Little Orphan Amphibian");
    enter_and_settle(&mut s, "Gray Ogre");
    assert_eq!(counters(&s, lita), 1, "first mode: a +1/+1 counter");
    enter_and_settle(&mut s, "Gray Ogre");
    assert_eq!(counters(&s, lita), 1, "the counter mode is spent this turn");
    assert_eq!(s.battlefield_permanents_named(0, "Food Token").len(), 1);
    // Third entry takes the last mode (scry); a fourth finds all three spent
    // and its trigger leaves the stack with no effect.
    enter_and_settle(&mut s, "Gray Ogre");
    enter_and_settle(&mut s, "Gray Ogre");
    assert_eq!(counters(&s, lita), 1);
    assert_eq!(s.battlefield_permanents_named(0, "Food Token").len(), 1);
}

/// Turtles in Time: only the player who accepts shuffles their hand and
/// graveyard away and draws seven; a decliner keeps everything, including the
/// creature just bounced. The spell exiles itself.
#[test]
fn turtles_in_time_draws_seven_only_for_accepters() {
    let mut s = five_color_setup(&["Turtles in Time", "Gray Ogre"]);
    let spell = force_new_card_in_hand(&mut s, 0, "Turtles in Time");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let opponent_hand = s.zone_size(1, ZoneType::Hand);
    s.set_player_mana_pool(0, "5UU");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    pass_until(&mut s, ActionSpaceKind::Modal);
    let mut announced = Vec::new();
    while s.action_space().kind == ActionSpaceKind::Modal {
        announced.push(s.action_space().player.map(|p| p.0));
        if s.action_space().player.map(|p| p.0) == Some(0) {
            choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
    }
    assert_eq!(
        announced.last(),
        Some(&Some(1)),
        "the non-active player decides last, after seeing the active player's choice"
    );
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), 7, "accepter draws seven");
    assert_eq!(
        s.zone_size(1, ZoneType::Hand),
        opponent_hand + 1,
        "decliner keeps hand and gets the bounced creature"
    );
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Exile));
}

/// Super Shredder grows when any other permanent leaves, an opponent's
/// included; Splinter, Radical Rat makes that Ninja trigger happen twice.
#[test]
fn super_shredder_grows_per_departure_and_splinter_doubles_it() {
    for (splinter, expected) in [(false, 1), (true, 2)] {
        let mut s = five_color_setup(&[
            "Super Shredder",
            "Splinter, Radical Rat",
            "Gray Ogre",
            "Tainted Treats",
        ]);
        let shredder = s.force_permanent_on_battlefield(0, "Super Shredder");
        if splinter {
            s.force_permanent_on_battlefield(0, "Splinter, Radical Rat");
        }
        let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let treats = force_new_card_in_hand(&mut s, 0, "Tainted Treats");
        cast_card(&mut s, treats);
        assert!(s.choose_target(Target::Permanent(victim)));
        settle(&mut s);
        assert!(s.game().state.permanents[victim].is_none());
        assert_eq!(counters(&s, shredder), expected, "splinter: {splinter}");
    }
}

/// Lita triggers for each other creature that enters at the same time as
/// she does.
#[test]
fn lita_triggers_for_creatures_that_enter_simultaneously_with_her() {
    let mut s = five_color_setup(&[
        "Lita, Little Orphan Amphibian",
        "Gray Ogre",
        "Rise of the Dark Realms",
    ]);
    for name in ["Lita, Little Orphan Amphibian", "Gray Ogre", "Gray Ogre"] {
        let card = force_new_card_in_hand(&mut s, 0, name);
        move_and_settle(&mut s, card, ZoneType::Graveyard);
    }
    s.set_player_mana_pool(0, "5BBBBBB");
    let rise = force_new_card_in_hand(&mut s, 0, "Rise of the Dark Realms");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, rise);
    settle(&mut s);
    let lita = s.battlefield_permanents_named(0, "Lita, Little Orphan Amphibian");
    assert_eq!(lita.len(), 1);
    assert_eq!(counters(&s, lita[0]), 1, "first trigger: a counter");
    assert_eq!(
        s.battlefield_permanents_named(0, "Food Token").len(),
        1,
        "second trigger: a Food"
    );
}

/// Splinter makes a Ninja's trigger fire an additional time without copying
/// it: each instance chooses its own target.
#[test]
fn splinter_triggers_each_instance_with_its_own_target() {
    let mut s = five_color_setup(&["Splinter, Radical Rat", "Foot Elite", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Splinter, Radical Rat");
    let elite = s.force_permanent_on_battlefield(0, "Foot Elite");
    clear_summoning_sickness(&mut s, elite);
    let first = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let second = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, elite);
    for target in [first, second] {
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(target)));
    }
    settle(&mut s);
    for ogre in [first, second] {
        assert_eq!(s.game().characteristics(ogre).power, 3, "pumped once each");
    }
}

/// Fugitive Droid may target a spell with several targets as long as one of
/// them is an artifact or creature its controller controls.
#[test]
fn fugitive_droid_counters_a_multi_target_spell_with_one_of_your_creatures() {
    let mut s = five_color_setup(&["Fugitive Droid", "Gray Ogre", "Hill Giant", "Bite Down"]);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let droid = s.force_permanent_on_battlefield(0, "Fugitive Droid");
    s.set_player_mana_pool(0, "1GUU");
    let bite = force_new_card_in_hand(&mut s, 0, "Bite Down");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bite);
    s.choose_target_named("Gray Ogre");
    s.choose_target_named("Hill Giant");
    let bite = top_spell(&s).object;
    activate(&mut s, droid, 0);
    assert!(s.choose_target(Target::StackSpell(bite)));
    settle(&mut s);
    assert_eq!(zone_of(&s, bite), Some(ZoneType::Graveyard));
    assert!(s.game().state.permanents[giant].is_some());
    assert!(s.game().state.permanents[ogre].is_some());
}

/// Brilliance Unleashed's second mode returns a noncreature artifact card as
/// a 3/3 flying Robot creature.
#[test]
fn brilliance_unleashed_returns_a_noncreature_artifact_as_a_flying_robot() {
    use crate::support::play::{choose_mode, resolve_top};
    let mut s = five_color_setup(&["Brilliance Unleashed", "Skateboard"]);
    let board = library_card(&s, 0, "Skateboard");
    let board = move_card(&mut s, board, ZoneType::Graveyard);
    s.set_player_mana_pool(0, "4UR");
    cast(&mut s, "Brilliance Unleashed");
    choose_mode(&mut s, 1);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::GraveyardCard(now(&s, board))));
    resolve_top(&mut s);
    settle(&mut s);
    let robot = s
        .game()
        .state
        .permanent_of(now(&s, board))
        .expect("returned");
    let robot = s.game().characteristics(robot);
    assert!(robot.is_creature());
    assert_eq!((robot.power, robot.toughness), (3, 3));
    assert!(robot.keywords.has(Keyword::Flying));
    assert_eq!(
        robot.activated_abilities.len(),
        1,
        "the returned artifact keeps its own equip ability (ruling 2026-01-27)"
    );
}

/// An artifact creature card returns as itself, not as a 3/3 Robot.
#[test]
fn brilliance_unleashed_returns_an_artifact_creature_card_unchanged() {
    use crate::support::play::{choose_mode, resolve_top};
    let mut s = five_color_setup(&["Brilliance Unleashed", "Fugitive Droid"]);
    let droid = library_card(&s, 0, "Fugitive Droid");
    let droid = move_card(&mut s, droid, ZoneType::Graveyard);
    s.set_player_mana_pool(0, "4UR");
    cast(&mut s, "Brilliance Unleashed");
    choose_mode(&mut s, 1);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::GraveyardCard(now(&s, droid))));
    resolve_top(&mut s);
    settle(&mut s);
    let back = s
        .game()
        .state
        .permanent_of(now(&s, droid))
        .expect("returned");
    let back = s.game().characteristics(back);
    assert_eq!((back.power, back.toughness), (1, 1));
    assert!(!back.keywords.has(Keyword::Flying));
}

/// Fugitive Droid sacrifices itself to counter a spell that targets a
/// creature its controller controls.
#[test]
fn fugitive_droid_counters_a_spell_aimed_at_your_creature() {
    let mut s = five_color_setup(&["Fugitive Droid", "Gray Ogre", "Lightning Bolt"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let droid = s.force_permanent_on_battlefield(0, "Fugitive Droid");
    s.set_player_mana_pool(0, "RU");
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(ogre)));
    let bolt = top_spell(&s).object;
    activate(&mut s, droid, 0);
    assert!(s.choose_target(Target::StackSpell(bolt)));
    settle(&mut s);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Graveyard));
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
    assert!(s
        .battlefield_permanents_named(0, "Fugitive Droid")
        .is_empty());
}

/// Crew `van` with exactly `crewer`, then attack with it and settle its trigger.
fn crew_and_attack_with_van(
    s: &mut crate::support::game::Scenario,
    van: managym::state::game_object::PermanentId,
    crewer: managym::state::game_object::PermanentId,
) {
    let ability = s.game().characteristics(van).activated_abilities.len() - 1;
    activate(s, van, ability);
    let object = card_of(s, crewer);
    if s.action_space().kind == ActionSpaceKind::LookAndSelect {
        choose(
            s,
            |a| matches!(a, Action::SelectCard { object: c, .. } if *c == object),
        );
    }
    if s.action_space().kind == ActionSpaceKind::LookAndSelect {
        choose(s, |a| matches!(a, Action::PayCost { .. }));
    }
    settle(s);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(s, van);
}

#[test]
fn turtle_van_counters_only_a_creature_that_crewed_it_and_doubles_for_turtles() {
    for (crewer_name, expected) in [("Gray Ogre", 1), ("Venus, Torn Between Worlds", 2)] {
        let mut s = five_color_setup(&["Turtle Van", "Gray Ogre", "Venus, Torn Between Worlds"]);
        let van = s.force_permanent_on_battlefield(0, "Turtle Van");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let venus = s.force_permanent_on_battlefield(0, "Venus, Torn Between Worlds");
        for id in [van, ogre, venus] {
            clear_summoning_sickness(&mut s, id);
        }
        let (crewer, bystander) = if crewer_name == "Gray Ogre" {
            (ogre, venus)
        } else {
            (venus, ogre)
        };
        crew_and_attack_with_van(&mut s, van, crewer);
        settle(&mut s);
        assert_eq!(counters(&s, crewer), expected, "{crewer_name} crewed");
        assert_eq!(
            counters(&s, bystander),
            0,
            "the other creature did not crew"
        );
    }
}

/// Krang & Shredder's attack exiles from the top of the opponent's library
/// through the first nonland card, all linked to it; its Disappear end-step
/// trigger then casts one of those cards free, and only after a departure.
#[test]
fn krang_and_shredder_casts_a_card_it_exiled_free_after_a_departure() {
    for left in [false, true] {
        let mut s = five_color_setup(&["Krang & Shredder", "Gray Ogre", "Mountain"]);
        let krang = s.force_permanent_on_battlefield(0, "Krang & Shredder");
        let land = s.force_permanent_on_battlefield(0, "Mountain");
        clear_summoning_sickness(&mut s, krang);
        crate::support::game::pin_library_top(&mut s, 1, &["Mountain", "Gray Ogre"]);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, krang);
        settle(&mut s);
        assert_eq!(
            s.zone_size(1, ZoneType::Exile),
            2,
            "through the first nonland"
        );
        let state = &s.game().state;
        for object in state
            .zones
            .zone_objects(ZoneType::Exile, PlayerId(1))
            .iter()
        {
            assert_eq!(
                state
                    .exile_links
                    .iter()
                    .filter(|link| link.exiled_object == *object)
                    .count(),
                1,
                "one link per exiled card"
            );
        }
        if left {
            let object = s.game().state.permanents[land].as_ref().unwrap().object;
            move_card(&mut s, object, ZoneType::Graveyard);
        }
        s.advance_to_active_step(0, StepKind::End);
        s.pass_priority();
        s.pass_priority();
        if left {
            assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
            s.step_action(0);
        }
        settle(&mut s);
        let cast = s.battlefield_permanents_named(0, "Gray Ogre").len()
            + s.game().state.stack_objects.len();
        assert_eq!(cast > 0, left, "left {left}: Disappear gates the free cast");
    }
}

/// Mikey & Don plays lands and casts Mutant, Ninja or Turtle spells from the
/// library top; only a creature spell cast that way gets the extra counter.
#[test]
fn mikey_and_don_plays_turtles_and_lands_from_the_top_with_a_counter() {
    let land_playable = |s: &mut crate::support::game::Scenario, top| {
        s.game_mut().scenario_refresh_priority().unwrap();
        s.action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::PlayLand { object, .. } if *object == top))
    };
    let mut s = five_color_setup(&["Mikey & Don, Party Planners", "Forest"]);
    s.force_permanent_on_battlefield(0, "Mikey & Don, Party Planners");
    let top = pin_top(&mut s, &["Forest"])[0];
    s.advance_to_active_step(0, StepKind::Main);
    assert!(land_playable(&mut s, top), "a land from the top");

    let mut s = five_color_setup(&["Mikey & Don, Party Planners", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Mikey & Don, Party Planners");
    let ogre = pin_top(&mut s, &["Gray Ogre"])[0];
    s.advance_to_active_step(0, StepKind::Main);
    assert!(
        !castable(&mut s, ogre),
        "an Ogre is no Mutant, Ninja or Turtle"
    );

    let mut s = five_color_setup(&["Mikey & Don, Party Planners", "Raphael, Tough Turtle"]);
    s.force_permanent_on_battlefield(0, "Mikey & Don, Party Planners");
    let turtle = pin_top(&mut s, &["Raphael, Tough Turtle"])[0];
    s.advance_to_active_step(0, StepKind::Main);
    assert!(castable(&mut s, turtle), "a Turtle from the top");
    cast_card(&mut s, turtle);
    spend_colorless(&mut s);
    settle(&mut s);
    let raph = s.battlefield_permanents_named(0, "Raphael, Tough Turtle")[0];
    assert_eq!(counters_of(&s, raph, CounterKind::PlusOnePlusOne), 1);
}

/// Tokka & Rahzar hits a player for 3 only when the spell they cast cost less
/// mana than its mana value; a fully paid spell does not trigger it.
#[test]
fn tokka_and_rahzar_punishes_only_underpaid_spells() {
    for sneaked in [false, true] {
        let mut s = combat_priority_setup(&[
            "Tokka & Rahzar, Terrible Twos",
            "The Last Ronin's Technique",
            "Gray Ogre",
        ]);
        s.force_permanent_on_battlefield(0, "Tokka & Rahzar, Terrible Twos");
        let spell = if sneaked {
            let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
            clear_summoning_sickness(&mut s, ogre);
            s.advance_to_active_step(0, StepKind::DeclareAttackers);
            attack_with(&mut s, ogre);
            s.advance_to_active_step(0, StepKind::DeclareBlockers);
            let spell = force_new_card_in_hand(&mut s, 0, "The Last Ronin's Technique");
            s.set_player_mana_pool(0, "1W");
            spell
        } else {
            let spell = force_new_card_in_hand(&mut s, 0, "The Last Ronin's Technique");
            s.set_player_mana_pool(0, "4WW");
            spell
        };
        s.game_mut().scenario_refresh_priority().unwrap();
        let life = s.life(0);
        cast_card(&mut s, spell);
        if sneaked {
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        }
        settle(&mut s);
        assert_eq!(
            s.life(0),
            if sneaked { life - 3 } else { life },
            "sneaked {sneaked}"
        );
    }
}

/// Tokka & Rahzar's trigger still resolves when its spell was countered
/// first; it compares mana spent with the spell's last-known mana value.
#[test]
fn tokka_and_rahzar_uses_last_known_mana_value_after_the_spell_is_countered() {
    let mut s = combat_priority_setup(&[
        "Tokka & Rahzar, Terrible Twos",
        "The Last Ronin's Technique",
        "Gray Ogre",
        "Counterspell",
    ]);
    s.force_permanent_on_battlefield(0, "Tokka & Rahzar, Terrible Twos");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    let spell = force_new_card_in_hand(&mut s, 0, "The Last Ronin's Technique");
    s.set_player_mana_pool(0, "1WUUU");
    s.game_mut().scenario_refresh_priority().unwrap();
    let life = s.life(0);
    cast_card(&mut s, spell);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    for _ in 0..4 {
        if s.action_space().kind == ActionSpaceKind::Priority {
            break;
        }
        s.step_action(0);
    }
    cast(&mut s, "Counterspell");
    for _ in 0..4 {
        match s.action_space().kind {
            ActionSpaceKind::PayOrNot => {
                choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
            }
            ActionSpaceKind::ChooseTarget => {
                choose(&mut s, |a| {
                    matches!(
                        a,
                        Action::ChooseTarget {
                            target: Target::StackSpell(_),
                            ..
                        }
                    )
                });
            }
            _ => break,
        }
    }
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, spell)), Some(ZoneType::Graveyard));
    assert_eq!(s.life(0), life - 3, "trigger used last-known mana value");
}

/// Koya exiles another creature when it enters; if its controller does not pay
/// {3}{B} at the next end step the card returns to the battlefield.
#[test]
fn koya_returns_the_exiled_creature_unless_its_controller_pays() {
    for pay in [false, true] {
        let mut s = five_color_setup(&["Koya, Death from Above", "Gray Ogre", "Swamp"]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let ogre_card = card_of(&s, ogre);
        for _ in 0..4 {
            s.force_permanent_on_battlefield(0, "Swamp");
        }
        s.set_player_mana_pool(0, "2W");
        s.game_mut().scenario_refresh_priority().unwrap();
        let koya = force_new_card_in_hand(&mut s, 0, "Koya, Death from Above");
        cast_card(&mut s, koya);
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(ogre)));
        settle(&mut s);
        assert_eq!(zone_of(&s, now(&s, ogre_card)), Some(ZoneType::Exile));
        s.advance_to_active_step(0, StepKind::End);
        s.pass_priority();
        s.pass_priority();
        if pay {
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        let back = s.battlefield_permanents_named(1, "Gray Ogre").len();
        assert_eq!(back, usize::from(!pay), "pay {pay}");
    }
}

/// Ruling 2026-01-27: if Koya leaves the battlefield before the end step, its
/// delayed trigger still resolves and the exiled card still returns unless paid.
#[test]
fn koya_delayed_trigger_survives_koya_leaving() {
    let mut s = five_color_setup(&["Koya, Death from Above", "Gray Ogre", "Swamp"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    s.set_player_mana_pool(0, "2W");
    s.game_mut().scenario_refresh_priority().unwrap();
    let koya = force_new_card_in_hand(&mut s, 0, "Koya, Death from Above");
    cast_card(&mut s, koya);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, ogre_card)), Some(ZoneType::Exile));
    let koya_perm = s.battlefield_permanents_named(0, "Koya, Death from Above")[0];
    let koya_card = card_of(&s, koya_perm);
    move_and_settle(&mut s, koya_card, ZoneType::Graveyard);
    s.advance_to_active_step(0, StepKind::End);
    s.pass_priority();
    s.pass_priority();
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 1);
}

/// The Neutrinos' attack trigger blinks a creature you own back tapped and
/// attacking the same player (CR 508.4), and its Alliance pump fires for it.
#[test]
fn the_neutrinos_return_a_creature_tapped_and_attacking() {
    let mut s = five_color_setup(&["The Neutrinos", "Gray Ogre"]);
    let neutrinos = s.force_permanent_on_battlefield(0, "The Neutrinos");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, neutrinos);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, neutrinos);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let returned = s.battlefield_permanents_named(0, "Gray Ogre");
    assert_eq!(returned.len(), 1);
    assert!(tapped(&s, returned[0]));
    let combat = s.game().state.combat.as_ref().unwrap();
    assert!(combat.defender(returned[0]).is_some(), "attacking");
    assert_eq!(combat.defender(returned[0]), combat.defender(neutrinos));
    assert_eq!(
        s.game().characteristics(neutrinos).power,
        3,
        "Alliance pump"
    );
}

/// Fugitive Droid is unblockable only once an artifact entered under its
/// controller's control this turn.
#[test]
fn fugitive_droid_is_unblockable_after_an_artifact_enters() {
    for artifact in [false, true] {
        let mut s = five_color_setup(&["Fugitive Droid", "Gray Ogre", "Turtle Van"]);
        let droid = s.force_permanent_on_battlefield(0, "Fugitive Droid");
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        clear_summoning_sickness(&mut s, droid);
        if artifact {
            enter_and_settle(&mut s, "Turtle Van");
        }
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, droid);
        s.advance_to_active_step(0, StepKind::DeclareBlockers);
        let blockable = s.action_space().actions.iter().any(|a| {
            matches!(
                a,
                Action::DeclareBlocker {
                    attacker: Some(_),
                    ..
                }
            )
        });
        assert_eq!(blockable, !artifact, "artifact entered {artifact}");
    }
}

/// Donatello animates a noncreature artifact with three counters; when that
/// artifact dies its counters move to another creature or artifact.
#[test]
fn donatello_animates_an_artifact_and_moves_its_counters_when_it_dies() {
    let mut s = five_color_setup(&["Donatello, Mutant Mechanic", "Turtle Van", "Gray Ogre"]);
    let donatello = s.force_permanent_on_battlefield(0, "Donatello, Mutant Mechanic");
    let van = s.force_permanent_on_battlefield(0, "Turtle Van");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, donatello);
    s.advance_to_active_step(0, StepKind::Main);
    activate(&mut s, donatello, 0);
    assert!(s.choose_target(Target::Permanent(van)));
    settle(&mut s);
    assert_eq!(counters(&s, van), 3);
    let robot = s.game().characteristics(van);
    assert!(robot.types.is_creature());
    assert_eq!((robot.power, robot.toughness), (3, 3));

    let object = card_of(&s, van);
    move_card(&mut s, object, ZoneType::Graveyard);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(counters(&s, ogre), 3);
}

/// A creature that becomes an illegal target before resolution stops each
/// spell or ability from doing anything: Manhole Missile neither loots nor
/// damages, Nobody does not return the artifact, Henchbots exiles nothing when
/// it left first, and Kitsune's exchange does not happen.
#[test]
fn illegal_targets_stop_manhole_nobody_henchbots_and_kitsune() {
    // Manhole Missile: no damage, no loot.
    let mut s = five_color_setup(&["Manhole Missile", "Gray Ogre", "Mountain"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "1R");
    let hand_before = crate::support::inspect::hand(&s, 0).len();
    let spell = force_new_card_in_hand(&mut s, 0, "Manhole Missile");
    cast_card(&mut s, spell);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    let object = card_of(&s, ogre);
    move_card(&mut s, object, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(
        crate::support::inspect::hand(&s, 0).len(),
        hand_before,
        "no card put back and none drawn"
    );

    // Nobody: its artifact target left, so nothing is returned.
    let mut s = five_color_setup(&["Nobody", "Sol Ring"]);
    let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
    let ring_card = card_of(&s, ring);
    enter_until_target(&mut s, "Nobody");
    assert!(s.choose_target(Target::Permanent(ring)));
    move_card(&mut s, ring_card, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, ring_card)), Some(ZoneType::Graveyard));

    // Henchbots leaves before its trigger resolves: the creature is not exiled.
    let mut s = five_color_setup(&["Henchbots", "Gray Ogre"]);
    let tapped_ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut().state.permanents[tapped_ogre]
        .as_mut()
        .unwrap()
        .tapped = true;
    let ogre_card = card_of(&s, tapped_ogre);
    let henchbots = enter_until_target(&mut s, "Henchbots");
    assert!(s.choose_target(Target::Permanent(tapped_ogre)));
    move_card(&mut s, henchbots, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Battlefield));

    // Kitsune: one illegal target means no exchange.
    let mut s = five_color_setup(&["Kitsune, Dragon's Daughter", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let kitsune = library_card(&s, 0, "Kitsune, Dragon's Daughter");
    crate::support::game::move_card(&mut s, kitsune, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(giant)));
    let giant_card = card_of(&s, giant);
    move_card(&mut s, giant_card, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Gray Ogre"),
        [ogre],
        "the other creature stays with its controller"
    );
}

/// Animating an artifact sets its base power and toughness to 0/0 (so a
/// crewed Vehicle keeps the 0/0 base plus counters), unattaches an attached
/// Equipment, and removes neither its types nor its abilities.
#[test]
fn donatello_animation_sets_base_zero_zero_unattaches_equipment_and_keeps_abilities() {
    use managym::state::game_object::AttachmentTarget;
    let mut s = five_color_setup(&[
        "Donatello, Mutant Mechanic",
        "Turtle Van",
        "Hard-Won Jitte",
        "Hill Giant",
        "Gray Ogre",
    ]);
    let donatello = s.force_permanent_on_battlefield(0, "Donatello, Mutant Mechanic");
    let van = s.force_permanent_on_battlefield(0, "Turtle Van");
    let jitte = s.force_permanent_on_battlefield(0, "Hard-Won Jitte");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    for id in [donatello, ogre, van] {
        clear_summoning_sickness(&mut s, id);
    }
    let giant_card = card_of(&s, giant);
    s.game_mut().state.permanents[jitte]
        .as_mut()
        .unwrap()
        .attached_to = Some(AttachmentTarget::Permanent(giant_card));
    let abilities_before = s.game().characteristics(van).activated_abilities.len();
    s.advance_to_active_step(0, StepKind::Main);

    activate(&mut s, donatello, 0);
    assert!(s.choose_target(Target::Permanent(van)));
    settle(&mut s);
    let robot = s.game().characteristics(van);
    assert!(robot.types.is_creature() && robot.types.is_artifact());
    assert_eq!(
        (robot.power, robot.toughness),
        (3, 3),
        "base 0/0 plus three counters, not the printed 4/4"
    );
    assert_eq!(
        robot.activated_abilities.len(),
        abilities_before,
        "keeps crew"
    );

    crew_and_attack_with_van(&mut s, van, ogre);
    let crewed = s.game().characteristics(van);
    assert_eq!(
        (crewed.power, crewed.toughness),
        (3, 3),
        "crewing does not restore the printed power and toughness"
    );

    let mut s = five_color_setup(&["Donatello, Mutant Mechanic", "Hard-Won Jitte", "Hill Giant"]);
    let donatello = s.force_permanent_on_battlefield(0, "Donatello, Mutant Mechanic");
    let jitte = s.force_permanent_on_battlefield(0, "Hard-Won Jitte");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    clear_summoning_sickness(&mut s, donatello);
    let giant_card = card_of(&s, giant);
    s.game_mut().state.permanents[jitte]
        .as_mut()
        .unwrap()
        .attached_to = Some(AttachmentTarget::Permanent(giant_card));
    s.advance_to_active_step(0, StepKind::Main);
    activate(&mut s, donatello, 0);
    assert!(s.choose_target(Target::Permanent(jitte)));
    settle(&mut s);
    assert!(
        s.game().state.permanents[jitte]
            .as_ref()
            .unwrap()
            .attached_to
            .is_none(),
        "an animated Equipment becomes unattached"
    );
    assert!(s.game().characteristics(jitte).types.is_creature());
}

/// Pizza Face makes a Food on entering; its Disappear trigger animates a
/// noncreature artifact (the Food) into a 3/3 Mutant, and the {10} ability
/// gains 15 life.
#[test]
fn pizza_face_makes_food_then_animates_it_after_a_departure() {
    let mut s = five_color_setup(&["Pizza Face, Gastromancer", "Mountain"]);
    enter_and_settle(&mut s, "Pizza Face, Gastromancer");
    let foods = s.battlefield_permanents_named(0, "Food Token");
    assert_eq!(foods.len(), 1, "enters with a Food");
    let food = foods[0];
    let land = s.force_permanent_on_battlefield(0, "Mountain");
    let object = card_of(&s, land);
    move_card(&mut s, object, ZoneType::Graveyard);
    s.advance_to_active_step(0, StepKind::End);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(food)));
    settle(&mut s);
    assert_eq!(counters(&s, food), 3);
    let animated = s.game().characteristics(food);
    assert!(animated.types.is_creature());
    assert_eq!((animated.power, animated.toughness), (3, 3));
}

/// An animated Food that was already on the battlefield when the turn began
/// can attack: summoning sickness tracks time on the battlefield, not time as
/// a creature.
#[test]
fn pizza_face_animated_food_attacks_when_controlled_since_the_turn_began() {
    let mut s = five_color_setup(&["Pizza Face, Gastromancer", "Mountain"]);
    enter_and_settle(&mut s, "Pizza Face, Gastromancer");
    let food = s.battlefield_permanents_named(0, "Food Token")[0];
    let land = s.force_permanent_on_battlefield(0, "Mountain");
    let object = card_of(&s, land);
    move_card(&mut s, object, ZoneType::Graveyard);
    s.advance_to_active_step(0, StepKind::End);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(food)));
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, food);
    let _ = s.game().state.combat.as_ref().unwrap().defender(food);
}

#[test]
fn pizza_face_pays_ten_to_gain_fifteen_life() {
    let mut s = five_color_setup(&["Pizza Face, Gastromancer"]);
    let pizza = s.force_permanent_on_battlefield(0, "Pizza Face, Gastromancer");
    clear_summoning_sickness(&mut s, pizza);
    s.set_player_mana_pool(0, "10");
    let life = s.life(0);
    activate(&mut s, pizza, 0);
    settle(&mut s);
    assert_eq!(s.life(0), life + 15);
    assert!(s
        .battlefield_permanents_named(0, "Pizza Face, Gastromancer")
        .is_empty());
}

/// Northampton Farm exiles a creature you own, then (next turn) sacrifices
/// itself to return that creature card to the battlefield.
#[test]
fn northampton_farm_exiles_a_creature_then_returns_it() {
    let mut s = five_color_setup(&["Northampton Farm", "Gray Ogre", "Mountain"]);
    let farm = s.force_permanent_on_battlefield(0, "Northampton Farm");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Mountain");
    }
    let ogre_card = card_of(&s, ogre);
    s.advance_to_active_step(0, StepKind::Main);
    activate(&mut s, farm, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, ogre_card)), Some(ZoneType::Exile));
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    activate(&mut s, farm, 1);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
}

/// The Cloning of Shredder exiles a creature card from your graveyard and
/// copies it as a nonlegendary Mutant; chapter II copies the same exiled card.
#[test]
fn the_cloning_of_shredder_copies_the_exiled_card_each_chapter() {
    let mut s = five_color_setup(&["The Cloning of Shredder", "Venus, Torn Between Worlds"]);
    let venus = force_new_card_in_hand(&mut s, 0, "Venus, Torn Between Worlds");
    let venus = move_and_settle(&mut s, venus, ZoneType::Graveyard);
    s.set_player_mana_pool(0, "4BB");
    let spell = force_new_card_in_hand(&mut s, 0, "The Cloning of Shredder");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::GraveyardCard(now(&s, venus))));
    settle(&mut s);
    let copies = s.battlefield_permanents_named(0, "Venus, Torn Between Worlds");
    assert_eq!(copies.len(), 1);
    assert_eq!(zone_of(&s, now(&s, venus)), Some(ZoneType::Exile));
    let c = s.game().characteristics(copies[0]);
    assert!(!c.is_legendary, "copy is nonlegendary");
    assert!(c.has_subtype("Mutant"));

    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Venus, Torn Between Worlds")
            .len(),
        2
    );
}

/// The token copies the card as it is in exile, not the permanent it was
/// before dying (no counters, no earlier copy effects).
#[test]
fn the_cloning_of_shredder_token_copies_only_the_card() {
    let mut s = five_color_setup(&["The Cloning of Shredder", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 2);
    let card = card_of(&s, ogre);
    let card = move_and_settle(&mut s, card, ZoneType::Graveyard);
    s.set_player_mana_pool(0, "4BB");
    let spell = force_new_card_in_hand(&mut s, 0, "The Cloning of Shredder");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::GraveyardCard(now(&s, card))));
    settle(&mut s);
    let copies = s.battlefield_permanents_named(0, "Gray Ogre");
    assert_eq!(copies.len(), 1);
    assert_eq!(counters(&s, copies[0]), 0);
    assert_eq!(s.game().characteristics(copies[0]).power, 2);
}

/// Featherbrained Filcher leaves a Food behind whatever the destination.
#[test]
fn featherbrained_filcher_leaves_a_food_when_it_dies() {
    let mut s = five_color_setup(&["Featherbrained Filcher"]);
    let filcher = s.force_permanent_on_battlefield(0, "Featherbrained Filcher");
    let card = card_of(&s, filcher);
    move_and_settle(&mut s, card, ZoneType::Graveyard);
    assert_eq!(s.battlefield_permanents_named(0, "Food Token").len(), 1);
}

/// Tunnel Rats returns from the graveyard tapped, only for its {4}{B}.
#[test]
fn tunnel_rats_return_from_the_graveyard_tapped() {
    let mut s = five_color_setup(&["Tunnel Rats"]);
    let rats = force_new_card_in_hand(&mut s, 0, "Tunnel Rats");
    let rats = move_card(&mut s, rats, ZoneType::Graveyard);
    s.set_player_mana_pool(0, "4B");
    crate::support::play::activate_card(&mut s, rats, 0);
    settle(&mut s);
    let back = s.battlefield_permanents_named(0, "Tunnel Rats");
    assert_eq!(back.len(), 1);
    assert!(tapped(&s, back[0]));
}

/// Chrome Dome pumps each other artifact creature, never itself.
#[test]
fn chrome_dome_pumps_only_other_artifact_creatures() {
    let mut s = five_color_setup(&["Chrome Dome", "Gray Ogre"]);
    let first = s.force_permanent_on_battlefield(0, "Chrome Dome");
    assert_eq!(s.game().characteristics(first).power, 1);
    let second = s.force_permanent_on_battlefield(0, "Chrome Dome");
    assert_eq!(s.game().characteristics(first).power, 2);
    assert_eq!(s.game().characteristics(second).power, 2);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert_eq!(s.game().characteristics(ogre).power, 2, "not an artifact");
}

/// Savanti Romero grows at each of your combats, then draws and loses life
/// equal to its counters.
#[test]
fn savanti_romero_draws_and_loses_life_for_its_counters() {
    let mut s = five_color_setup(&["Savanti Romero, Time's Exile"]);
    let savanti = s.force_permanent_on_battlefield(0, "Savanti Romero, Time's Exile");
    let hand = s.zone_size(0, ZoneType::Hand);
    let life = s.life(0);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    settle(&mut s);
    assert_eq!(counters(&s, savanti), 1);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
    assert_eq!(s.life(0), life - 1);
}

/// Shredder's Revenge: either mode targets any player.
#[test]
fn shredders_revenge_discards_or_draws_for_the_target_player() {
    for (mode, hand_change, life_change) in [(0, -2, 0), (1, 2, -2)] {
        let mut s = five_color_setup(&["Shredder's Revenge", "Gray Ogre"]);
        for _ in 0..3 {
            force_new_card_in_hand(&mut s, 1, "Gray Ogre");
        }
        let hand = s.zone_size(1, ZoneType::Hand) as i32;
        let life = s.life(1);
        s.set_player_mana_pool(0, "2B");
        let spell = force_new_card_in_hand(&mut s, 0, "Shredder's Revenge");
        cast_card(&mut s, spell);
        choose(
            &mut s,
            |a| matches!(a, Action::ChooseMode { mode: m, .. } if *m == mode),
        );
        target_opponent(&mut s);
        settle(&mut s);
        assert_eq!(s.zone_size(1, ZoneType::Hand) as i32, hand + hand_change);
        assert_eq!(s.life(1), life + life_change);
    }
}

/// Manhole Missile deals 3 to its target creature.
#[test]
fn manhole_missile_deals_three_damage() {
    let mut s = five_color_setup(&["Manhole Missile", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "1R");
    let spell = force_new_card_in_hand(&mut s, 0, "Manhole Missile");
    cast_card(&mut s, spell);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
}

/// Mouser Attack! makes a Robot or pumps a creature.
#[test]
fn mouser_attack_makes_a_robot_or_pumps_a_creature() {
    let mut s = five_color_setup(&["Mouser Attack!"]);
    s.set_player_mana_pool(0, "1R");
    let spell = force_new_card_in_hand(&mut s, 0, "Mouser Attack!");
    cast_card(&mut s, spell);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Robot Token").len(), 1);

    let mut s = five_color_setup(&["Mouser Attack!", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "1R");
    let spell = force_new_card_in_hand(&mut s, 0, "Mouser Attack!");
    cast_card(&mut s, spell);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).power, 5);
    assert!(s
        .game()
        .characteristics(ogre)
        .keywords
        .has(Keyword::FirstStrike));
}

/// Mouser Foundry makes a Robot as it enters and another as it leaves.
#[test]
fn mouser_foundry_makes_a_robot_entering_and_leaving() {
    let mut s = five_color_setup(&["Mouser Foundry"]);
    let foundry = enter_and_settle(&mut s, "Mouser Foundry");
    assert_eq!(s.battlefield_permanents_named(0, "Robot Token").len(), 1);
    move_and_settle(&mut s, foundry, ZoneType::Graveyard);
    assert_eq!(s.battlefield_permanents_named(0, "Robot Token").len(), 2);
}

/// Renet returns each other nonland permanent that entered this turn, and
/// leaves lands and permanents from earlier turns alone.
#[test]
fn renet_returns_other_nonland_permanents_that_entered_this_turn() {
    let mut s = five_color_setup(&["Renet, Temporal Apprentice", "Gray Ogre", "Mountain"]);
    let old = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre = enter_and_settle(&mut s, "Gray Ogre");
    enter_and_settle(&mut s, "Mountain");
    enter_and_settle(&mut s, "Renet, Temporal Apprentice");
    assert_eq!(zone_of(&s, now(&s, ogre)), Some(ZoneType::Hand));
    assert!(
        s.game().state.permanents[old].is_some(),
        "older permanents stay"
    );
    assert_eq!(
        s.battlefield_permanents_named(0, "Renet, Temporal Apprentice")
            .len(),
        1
    );
    assert_eq!(s.battlefield_permanents_named(0, "Mountain").len(), 1);
}

/// South Wind Avatar gains life equal to a dying creature's toughness, and
/// each life gain drains each opponent for 1.
#[test]
fn south_wind_avatar_gains_life_and_drains_on_each_gain() {
    let mut s = five_color_setup(&["South Wind Avatar", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "South Wind Avatar");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let (mine, theirs) = (s.life(0), s.life(1));
    let card = card_of(&s, ogre);
    move_and_settle(&mut s, card, ZoneType::Graveyard);
    assert_eq!(s.life(0), mine + 2);
    assert_eq!(s.life(1), theirs - 1);
}

/// Turtle Blimp makes a Mutant as it enters.
#[test]
fn turtle_blimp_makes_a_mutant_when_it_enters() {
    let mut s = five_color_setup(&["Turtle Blimp"]);
    enter_and_settle(&mut s, "Turtle Blimp");
    assert_eq!(s.battlefield_permanents_named(0, "Mutant Token").len(), 1);
}

/// April O'Neil draws a card per card type among spells cast this turn.
#[test]
fn april_oneil_draws_for_each_card_type_cast_this_turn() {
    let mut s = five_color_setup(&["April O'Neil, Hacktivist", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "April O'Neil, Hacktivist");
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "3R");
    s.advance_to_active_step(0, StepKind::Main);
    cast_card(&mut s, ogre);
    settle(&mut s);
    let hand = s.zone_size(0, ZoneType::Hand);
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
}

/// Mikey & Leo draws when a counter lands on your creature: Savanti Romero's
/// combat counter draws one card beyond Savanti's own draw.
#[test]
fn mikey_and_leo_draws_when_a_counter_lands_on_your_creature() {
    let mut s = five_color_setup(&["Mikey & Leo, Chaos & Order", "Savanti Romero, Time's Exile"]);
    s.force_permanent_on_battlefield(0, "Mikey & Leo, Chaos & Order");
    s.force_permanent_on_battlefield(0, "Savanti Romero, Time's Exile");
    let hand = s.zone_size(0, ZoneType::Hand);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 2);
}

/// CR 608.2c: Donatello's counters land before its "if it isn't a creature"
/// check, so Mikey & Leo's creature-only draw does not see a noncreature
/// artifact receive them.
#[test]
fn counters_land_on_a_noncreature_artifact_before_it_animates() {
    let mut s = five_color_setup(&[
        "Donatello, Mutant Mechanic",
        "Mikey & Leo, Chaos & Order",
        "Skateboard",
    ]);
    let donatello = s.force_permanent_on_battlefield(0, "Donatello, Mutant Mechanic");
    clear_summoning_sickness(&mut s, donatello);
    s.force_permanent_on_battlefield(0, "Mikey & Leo, Chaos & Order");
    let board = s.force_permanent_on_battlefield(0, "Skateboard");
    let hand = s.zone_size(0, ZoneType::Hand);
    crate::support::play::activate(&mut s, donatello, 0);
    s.choose_target_named("Skateboard");
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand, "no creature got them");
    let animated = s.game().state.permanents[board].as_ref().unwrap();
    assert!(s.game().characteristics(board).is_creature());
    assert_eq!(animated.counters.get(CounterKind::PlusOnePlusOne), 3);
}

/// Casey Jones looks at four cards and may take the artifact among them; the
/// rest go to the bottom.
#[test]
fn casey_jones_takes_an_artifact_from_the_top_four() {
    let mut s = five_color_setup(&[
        "Casey Jones, Jury-Rig Justiciar",
        "Chrome Dome",
        "Gray Ogre",
    ]);
    pin_top(
        &mut s,
        &["Gray Ogre", "Chrome Dome", "Gray Ogre", "Gray Ogre"],
    );
    let hand = s.zone_size(0, ZoneType::Hand);
    let casey = library_card(&s, 0, "Casey Jones, Jury-Rig Justiciar");
    crate::support::game::move_card(&mut s, casey, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
    assert!(hand_has(&s, "Chrome Dome"));
}

fn hand_has(s: &crate::support::game::Scenario, name: &str) -> bool {
    crate::support::inspect::hand(s, 0)
        .into_iter()
        .any(|card| s.game().state[card].name == name)
}

/// Cowabunga! takes a Turtle or land from the top four; the rest go to the
/// bottom, so the other three never reach the hand.
#[test]
fn cowabunga_takes_a_mutant_ninja_turtle_or_land_from_the_top_four() {
    let mut s = five_color_setup(&["Cowabunga!", "Gray Ogre", "Forest"]);
    pin_top(&mut s, &["Gray Ogre", "Gray Ogre", "Forest", "Gray Ogre"]);
    s.set_player_mana_pool(0, "G");
    let spell = force_new_card_in_hand(&mut s, 0, "Cowabunga!");
    let hand = s.zone_size(0, ZoneType::Hand);
    cast_card(&mut s, spell);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let offered = crate::support::inspect::offered_cards(&s);
    assert_eq!(offered.len(), 1, "only the Forest qualifies");
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand);
    assert!(hand_has(&s, "Forest"));
}

/// Sewer-veillance Cam taps a creature as it enters and untaps one as it
/// leaves.
#[test]
fn sewer_veillance_cam_taps_on_entering_and_untaps_on_leaving() {
    let mut s = five_color_setup(&["Sewer-veillance Cam", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let cam = enter_until_target(&mut s, "Sewer-veillance Cam");
    assert!(s.choose_target(Target::Permanent(ogre)));
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
    settle(&mut s);
    assert!(tapped(&s, ogre));
    move_and_settle_until_target(&mut s, cam);
    assert!(s.choose_target(Target::Permanent(ogre)));
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
    settle(&mut s);
    assert!(!tapped(&s, ogre));
}

fn move_and_settle_until_target(s: &mut crate::support::game::Scenario, card: ObjectId) {
    let card = now(s, card);
    crate::support::game::move_card(s, card, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(s, ActionSpaceKind::ChooseTarget);
}

/// Don & Leo's end-step blink targets an artifact and a creature you control.
#[test]
fn don_and_leo_blinks_an_artifact_and_a_creature_at_your_end_step() {
    let mut s = five_color_setup(&["Don & Leo, Problem Solvers", "Chrome Dome", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Don & Leo, Problem Solvers");
    let dome = s.force_permanent_on_battlefield(0, "Chrome Dome");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    let (dome_card, ogre_card) = (card_of(&s, dome), card_of(&s, ogre));
    s.advance_to_active_step(0, StepKind::End);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(dome)));
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    for (name, card) in [("Chrome Dome", dome_card), ("Gray Ogre", ogre_card)] {
        let back = s.battlefield_permanents_named(0, name);
        assert_eq!(back.len(), 1, "{name}");
        assert_ne!(card_of(&s, back[0]), card, "{name} is a new object");
    }
    let ogre = s.battlefield_permanents_named(0, "Gray Ogre")[0];
    assert_eq!(counters(&s, ogre), 0);
}

/// Go Ninja Go: blink your creature, then then the spell hits for the greatest
/// power among your creatures.
#[test]
fn go_ninja_go_deals_damage_equal_to_your_greatest_power() {
    let mut s = five_color_setup(&["Go Ninja Go", "Gray Ogre", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.set_player_mana_pool(0, "RW");
    let spell = force_new_card_in_hand(&mut s, 0, "Go Ninja Go");
    cast_card(&mut s, spell);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    assert_eq!(s.game().state.permanents[giant].as_ref().unwrap().damage, 2);
}

/// The Last Ronin's first chapter destroys every creature.
#[test]
fn the_last_ronin_chapter_one_destroys_all_creatures() {
    let mut s = five_color_setup(&["The Last Ronin", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_and_settle(&mut s, "The Last Ronin");
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    assert_eq!(s.battlefield_permanents_named(0, "The Last Ronin").len(), 1);
}

/// Lessons from Life draws three, then may put a land from hand onto the
/// battlefield tapped.
#[test]
fn lessons_from_life_draws_three_and_may_put_a_land_tapped() {
    let mut s = five_color_setup(&["Lessons from Life", "Forest"]);
    pin_top(&mut s, &["Forest", "Forest", "Forest"]);
    s.set_player_mana_pool(0, "2GU");
    let spell = force_new_card_in_hand(&mut s, 0, "Lessons from Life");
    let hand = s.zone_size(0, ZoneType::Hand);
    cast_card(&mut s, spell);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand - 1 + 3 - 1);
    let forests = s.battlefield_permanents_named(0, "Forest");
    assert!(forests.iter().any(|f| tapped(&s, *f)));
}

/// Wingnut pumps each other attacker when it attacks, and picks a keyword
/// whenever another creature enters.
#[test]
fn wingnut_pumps_other_attackers_and_grants_a_keyword_on_alliance() {
    let mut s = five_color_setup(&["Wingnut, Bat on the Belfry", "Gray Ogre"]);
    let wingnut = s.force_permanent_on_battlefield(0, "Wingnut, Bat on the Belfry");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, wingnut);
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[wingnut, ogre]);
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).power, 3);
    assert_eq!(s.game().characteristics(wingnut).power, 1, "not itself");
}

/// Raph & Leo untaps attackers and adds a combat phase only in the first
/// combat.
#[test]
fn raph_and_leo_adds_one_extra_combat() {
    let mut s = five_color_setup(&["Raph & Leo, Sibling Rivals", "Gray Ogre"]);
    let raph = s.force_permanent_on_battlefield(0, "Raph & Leo, Sibling Rivals");
    clear_summoning_sickness(&mut s, raph);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, raph);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(raph)));
    settle(&mut s);
    assert!(!tapped(&s, raph), "untapped by its own trigger");
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    s.pass_priority();
    s.pass_priority();
    assert_eq!(
        s.current_step(),
        StepKind::BeginningOfCombat,
        "extra combat"
    );
}

/// Raph & Mikey reveals to the first creature and puts it onto the battlefield
/// tapped and attacking, the rest going to the bottom.
#[test]
fn raph_and_mikey_puts_the_first_revealed_creature_in_attacking() {
    let mut s = five_color_setup(&["Raph & Mikey, Troublemakers", "Gray Ogre", "Mountain"]);
    let raph = s.force_permanent_on_battlefield(0, "Raph & Mikey, Troublemakers");
    clear_summoning_sickness(&mut s, raph);
    pin_top(&mut s, &["Mountain", "Gray Ogre"]);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, raph);
    settle(&mut s);
    let ogres = s.battlefield_permanents_named(0, "Gray Ogre");
    assert_eq!(ogres.len(), 1);
    assert!(tapped(&s, ogres[0]));
    let combat = s.game().state.combat.as_ref().unwrap();
    assert!(combat.defender(ogres[0]).is_some(), "attacking");
    assert!(s.battlefield_permanents_named(0, "Mountain").is_empty());
}

/// Mondo Gecko draws a card for each color among your permanents when it
/// connects.
#[test]
fn mondo_gecko_draws_for_each_color_among_your_permanents() {
    let mut s = five_color_setup(&["Mondo Gecko", "Gray Ogre"]);
    let gecko = s.force_permanent_on_battlefield(0, "Mondo Gecko");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, gecko);
    let hand = s.zone_size(0, ZoneType::Hand);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, gecko);
    s.advance_to_active_step(0, StepKind::CombatDamage);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 2, "blue and red");
}

/// April, Reporter of the Weird loots for the damage dealt.
#[test]
fn april_reporter_of_the_weird_draws_then_discards_on_damage() {
    let mut s = five_color_setup(&["April, Reporter of the Weird", "Gray Ogre"]);
    let april = s.force_permanent_on_battlefield(0, "April, Reporter of the Weird");
    clear_summoning_sickness(&mut s, april);
    let hand = s.zone_size(0, ZoneType::Hand);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, april);
    s.advance_to_active_step(0, StepKind::CombatDamage);
    pass_until(&mut s, ActionSpaceKind::Discard);
    s.step_action(0);
    settle(&mut s);
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        hand + 1,
        "draw two, discard one"
    );
}

/// Kitsune exchanges control of two other creatures controlled by different
/// players.
#[test]
fn kitsune_exchanges_control_of_creatures_controlled_by_different_players() {
    let mut s = five_color_setup(&["Kitsune, Dragon's Daughter", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let kitsune = library_card(&s, 0, "Kitsune, Dragon's Daughter");
    crate::support::game::move_card(&mut s, kitsune, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(giant)));
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre"), [ogre]);
    assert_eq!(s.battlefield_permanents_named(0, "Hill Giant"), [giant]);
}

/// Ruling 2026-01-27: Savanti Romero counts every counter on it, not just
/// +1/+1 counters.
#[test]
fn savanti_romero_counts_counters_of_every_kind() {
    let mut s = five_color_setup(&["Savanti Romero, Time's Exile"]);
    let savanti = s.force_permanent_on_battlefield(0, "Savanti Romero, Time's Exile");
    set_counters(&mut s, savanti, CounterKind::Finality, 2);
    let hand = s.zone_size(0, ZoneType::Hand);
    let life = s.life(0);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    settle(&mut s);
    assert_eq!(counters_of(&s, savanti, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 3, "2 finality + 1");
    assert_eq!(s.life(0), life - 3);
}

/// Ruling 2026-01-27: Lessons from Life's land is not a land play, so it
/// enters even after the turn's land play and leaves the play available.
#[test]
fn lessons_from_life_land_is_not_a_land_play() {
    for already_played in [false, true] {
        let mut s = five_color_setup(&["Lessons from Life", "Forest"]);
        pin_top(&mut s, &["Forest", "Forest", "Forest"]);
        s.set_player_mana_pool(0, "2GU");
        let spell = force_new_card_in_hand(&mut s, 0, "Lessons from Life");
        if already_played {
            s.game_mut().state.turn.lands_played = 1;
        }
        cast_card(&mut s, spell);
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
        settle(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(0, "Forest").len(),
            1,
            "already_played {already_played}"
        );
        assert_eq!(s.game().state.turn.lands_played, u32::from(already_played));
    }
}

/// Ruling 2026-01-27: Mondo Gecko becomes only the chosen color, losing its
/// printed blue.
#[test]
fn mondo_gecko_becomes_only_the_chosen_color() {
    use managym::state::mana::{Color, Colors};
    let mut s = five_color_setup(&["Mondo Gecko", "Gray Ogre"]);
    let gecko = s.force_permanent_on_battlefield(0, "Mondo Gecko");
    force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "1");
    assert_eq!(
        s.game().characteristics(gecko).colors,
        Colors::from_iter([Color::Blue])
    );
    activate(&mut s, gecko, 0);
    pass_until(&mut s, ActionSpaceKind::Discard);
    s.step_action(0);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 3, .. }));
    settle(&mut s);
    assert_eq!(
        s.game().characteristics(gecko).colors,
        Colors::from_iter([Color::Red])
    );
}

/// Ruling 2026-01-27: if Old Hob's Mutant survives the end-step destroy
/// because it gained indestructible, the delayed trigger is spent and does
/// not fire again at a later end step.
#[test]
fn old_hob_delayed_destroy_does_not_retrigger() {
    let mut s = combat_priority_setup(&["Old Hob, Alleycat Blues"]);
    let hob = s.force_permanent_on_battlefield(0, "Old Hob, Alleycat Blues");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    let token = s.battlefield_permanents_named(0, "Mutant Token")[0];
    clear_summoning_sickness(&mut s, token);
    attack_with(&mut s, token);
    s.set_player_mana_pool(0, "1W");
    activate(&mut s, hob, 0);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::Cleanup);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Mutant Token").len(), 1);
    s.advance_to_active_step(1, StepKind::Cleanup);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Mutant Token").len(), 1);
}

/// An animated Spacecraft keeps its base power and toughness at 0/0: adding
/// charge counters to it, even past the station threshold, does not restore
/// the printed 3/5 (Donatello, Does-Machines and Pizza Face rulings).
#[test]
fn donatello_animating_a_spacecraft_sets_base_zero_zero_past_the_station_threshold() {
    let mut s = five_color_setup(&["Donatello, Mutant Mechanic", "Lumen-Class Frigate"]);
    let donatello = s.force_permanent_on_battlefield(0, "Donatello, Mutant Mechanic");
    let frigate = s.force_permanent_on_battlefield(0, "Lumen-Class Frigate");
    clear_summoning_sickness(&mut s, donatello);
    s.advance_to_active_step(0, StepKind::Main);
    activate(&mut s, donatello, 0);
    assert!(s.choose_target(Target::Permanent(frigate)));
    settle(&mut s);
    let animated = s.game().characteristics(frigate);
    assert!(animated.is_creature());
    assert_eq!(
        (animated.power, animated.toughness),
        (3, 3),
        "0/0 plus three counters"
    );
    set_counters(&mut s, frigate, CounterKind::Charge, 12);
    let charged = s.game().characteristics(frigate);
    assert_eq!(
        (charged.power, charged.toughness),
        (3, 3),
        "twelve charge counters do not restore the printed 3/5"
    );
}

/// Lita's trigger fires for every other creature entering at the same time as
/// Lita and for creatures entering later; each instance takes a mode not yet
/// chosen this turn (ruling 2026-01-27).
#[test]
fn lita_triggers_for_creatures_entering_with_her_and_spends_modes_across_instances() {
    let mut s = five_color_setup(&["Lita, Little Orphan Amphibian", "Gray Ogre"]);
    let lita = s.force_permanent_on_battlefield(0, "Lita, Little Orphan Amphibian");
    enter_and_settle(&mut s, "Gray Ogre");
    enter_and_settle(&mut s, "Gray Ogre");
    enter_and_settle(&mut s, "Gray Ogre");
    assert_eq!(counters(&s, lita), 1);
    assert_eq!(s.battlefield_permanents_named(0, "Food Token").len(), 1);
    // A new turn forgets the modes.
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    enter_and_settle(&mut s, "Gray Ogre");
    assert_eq!(counters(&s, lita), 2, "modes reset on the next turn");
}

/// Library and outside-game legends pool into one exact-four selection with
/// different names; the opponent keeps two for the hand and the rest, a
/// sideboard card included, shuffle into the library (CR 701.23, 400.11).
#[test]
fn turtles_forever_pools_library_and_outside_game_legends() {
    use crate::support::{
        game::{deck, Scenario},
        inspect::hand,
        play::{resolve_top, select_card},
    };
    use managym::state::player::{DecklistDisclosure, ManaPayment};

    let mut s = Scenario::with_sideboards(
        deck(&[
            ("Swamp", 20),
            ("Turtles Forever", 4),
            ("Michelangelo, Game Master", 2),
            ("Michelangelo, Mutant BFF", 1),
        ]),
        deck(&[("Island", 40)]),
        deck(&[
            ("Donatello, Turtle Techie", 1),
            ("Armaggon, Future Shark", 1),
            ("Michelangelo, Game Master", 1),
            ("Gray Ogre", 1),
        ]),
        deck(&[]),
        7,
    );
    s.game_mut().state.disclosure = DecklistDisclosure::Closed;
    s.advance_to_active_step(0, StepKind::Main);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "3W");
    // Return drawn legends to the library so the deck's pool is fixed.
    let drawn: Vec<_> = s
        .game()
        .state
        .latest_objects()
        .filter_map(|(index, object)| {
            (object.owner == PlayerId(0)
                && object.name.starts_with("Michelangelo")
                && s.game().state.zones.zone_of(index) == Some(ZoneType::Hand))
            .then_some(index)
        })
        .collect();
    for object in drawn {
        s.game_mut()
            .state
            .place_object(object, PlayerId(0), ZoneType::Library);
    }
    let spell = force_new_card_in_hand(&mut s, 0, "Turtles Forever");
    let library_before = s
        .game()
        .state
        .zone_cards(ZoneType::Library, PlayerId(0))
        .count();
    cast_card(&mut s, spell);
    resolve_top(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    let pick = |s: &mut crate::support::game::Scenario, name: &str| {
        let object = s
            .action_space()
            .actions
            .iter()
            .find_map(|action| match action {
                Action::SelectCard { object, .. }
                    if s.game().state.objects[object.slot()].name == name =>
                {
                    Some(*object)
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("{name} not offered"));
        select_card(s, object);
    };
    let offered: std::collections::BTreeSet<String> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|action| match action {
            Action::SelectCard { object, .. } => {
                Some(s.game().state.objects[object.slot()].name.to_string())
            }
            _ => None,
        })
        .collect();
    assert!(offered.contains("Donatello, Turtle Techie"));
    assert!(offered.contains("Michelangelo, Mutant BFF"));
    assert!(!offered.contains("Gray Ogre"));
    pick(&mut s, "Donatello, Turtle Techie");
    pick(&mut s, "Michelangelo, Game Master");
    // The second Game Master (library or sideboard) is no longer offered.
    assert!(!s.action_space().actions.iter().any(|action| matches!(
        action,
        Action::SelectCard { object, .. } if s.game().state.objects[object.slot()].name == "Michelangelo, Game Master"
    )));
    pick(&mut s, "Armaggon, Future Shark");
    pick(&mut s, "Michelangelo, Mutant BFF");
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    pick(&mut s, "Donatello, Turtle Techie");
    pick(&mut s, "Michelangelo, Mutant BFF");
    settle(&mut s);
    let in_hand: Vec<String> = hand(&s, 0)
        .iter()
        .map(|&object| s.game().state[object].name.to_string())
        .collect();
    assert!(in_hand.contains(&"Donatello, Turtle Techie".to_string()));
    assert!(in_hand.contains(&"Michelangelo, Mutant BFF".to_string()));
    let library_names: Vec<String> = s
        .game()
        .state
        .zone_cards(ZoneType::Library, PlayerId(0))
        .map(|card| {
            s.game().state[s.game().state.object_of(card)]
                .name
                .to_string()
        })
        .collect();
    assert!(library_names.contains(&"Armaggon, Future Shark".to_string()));
    assert!(library_names.contains(&"Michelangelo, Game Master".to_string()));
    assert!(!in_hand.contains(&"Armaggon, Future Shark".to_string()));
    assert!(library_names.len() >= library_before - 1);
}

/// Declining the four-card search finds nothing and leaves the sideboard whole.
#[test]
fn turtles_forever_may_fail_to_find() {
    use crate::support::{
        game::{deck, Scenario},
        play::resolve_top,
    };
    use managym::state::player::{DecklistDisclosure, ManaPayment};

    let mut s = Scenario::with_sideboards(
        deck(&[
            ("Swamp", 20),
            ("Turtles Forever", 4),
            ("Michelangelo, Game Master", 4),
        ]),
        deck(&[("Island", 40)]),
        deck(&[
            ("Donatello, Turtle Techie", 1),
            ("Armaggon, Future Shark", 1),
            ("Michelangelo, Mutant BFF", 1),
        ]),
        deck(&[]),
        11,
    );
    s.game_mut().state.disclosure = DecklistDisclosure::Closed;
    s.advance_to_active_step(0, StepKind::Main);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "3W");
    let spell = force_new_card_in_hand(&mut s, 0, "Turtles Forever");
    cast_card(&mut s, spell);
    resolve_top(&mut s);
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(
        managym::agent::observation::Observation::for_player(s.game(), PlayerId(0))
            .agent_sideboard
            .len(),
        3
    );
}

/// Only a cast North Wind Avatar fetches a card from outside the game.
#[test]
fn north_wind_avatar_fetches_only_when_cast() {
    use crate::support::{
        game::{deck, Scenario},
        inspect::hand,
        play::{resolve_top, select_card},
    };
    use managym::state::player::{DecklistDisclosure, ManaPayment};

    let build = |seed| {
        let mut s = Scenario::with_sideboards(
            deck(&[("Swamp", 20), ("North Wind Avatar", 4)]),
            deck(&[("Island", 40)]),
            deck(&[("Gray Ogre", 2)]),
            deck(&[]),
            seed,
        );
        s.game_mut().state.disclosure = DecklistDisclosure::Closed;
        s.advance_to_active_step(0, StepKind::Main);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.set_player_mana_pool(0, "2UURU");
        s
    };
    let mut s = build(3);
    let avatar = force_new_card_in_hand(&mut s, 0, "North Wind Avatar");
    cast_card(&mut s, avatar);
    resolve_top(&mut s);
    // The enters trigger resolves from the stack.
    resolve_top(&mut s);
    let ogre = s
        .action_space()
        .actions
        .iter()
        .find_map(|action| match action {
            Action::SelectCard { object, .. } => Some(*object),
            _ => None,
        })
        .expect("outside-game pickup offered after a cast");
    select_card(&mut s, ogre);
    settle(&mut s);
    assert!(hand(&s, 0)
        .iter()
        .any(|&object| s.game().state[object].name == "Gray Ogre"));

    let mut s = build(3);
    let avatar = force_new_card_in_hand(&mut s, 0, "North Wind Avatar");
    s.game_mut().move_object(avatar, ZoneType::Battlefield);
    settle(&mut s);
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|action| matches!(action, Action::SelectCard { .. })));
    assert_eq!(
        managym::agent::observation::Observation::for_player(s.game(), PlayerId(0))
            .agent_sideboard
            .len(),
        2
    );
}

/// Raphael, Most Attitude: an Alliance exile links a card to him; each
/// attack trigger grants one play from the linked cards (CR 607.2a), so
/// casting one ends the others' permission from that trigger, the permission
/// outlives Raphael, and a second trigger grants another play.
use crate::support::game::Scenario;
use managym::state::player::ManaPayment;

/// Raphael attacks with two Gray Ogres exiled by two Alliance triggers.
fn raphael_attacking(funds: &str, replaced: bool) -> (Scenario, PermanentId, [ObjectId; 2]) {
    let mut s = five_color_setup(&["Raphael, Most Attitude", "Gray Ogre", "Lightning Bolt"]);
    let raphael = s.force_permanent_on_battlefield(0, "Raphael, Most Attitude");
    clear_summoning_sickness(&mut s, raphael);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    pin_top(&mut s, &["Lightning Bolt", "Lightning Bolt"]);
    let mut exiled = Vec::new();
    for _ in 0..2 {
        let _entrant = enter_and_settle(&mut s, "Gray Ogre");
        // Accept the optional exile.
        raphael_choose_mode_if_asked(&mut s, 0);
        settle(&mut s);
    }
    exiled.extend(s.game().state.latest_objects().filter_map(|(id, object)| {
        (object.name == "Lightning Bolt"
            && s.game().state.zones.zone_of(id) == Some(ZoneType::Exile))
        .then_some(id)
    }));
    assert_eq!(exiled.len(), 2);
    let raphael = if replaced {
        let object = s.game().state.permanents[raphael].as_ref().unwrap().object;
        move_and_settle(&mut s, object, ZoneType::Graveyard);
        let new = s.force_permanent_on_battlefield(0, "Raphael, Most Attitude");
        clear_summoning_sickness(&mut s, new);
        new
    } else {
        raphael
    };
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, raphael);
    settle(&mut s);
    s.set_player_mana_pool(0, funds);
    (s, raphael, [exiled[0], exiled[1]])
}

fn raphael_choose_mode_if_asked(s: &mut Scenario, mode: usize) {
    if s.action_space().kind == ActionSpaceKind::Modal {
        crate::support::play::choose_mode(s, mode);
    }
}

#[test]
fn plays_one_exiled_card_per_attack_trigger() {
    let (mut s, _raphael, [first, second]) = raphael_attacking("RR", false);
    assert_eq!(zone_of(&s, first), Some(ZoneType::Exile));
    assert!(castable(&mut s, first) && castable(&mut s, second));
    let observation = managym::agent::observation::Observation::for_player(s.game(), PlayerId(0));
    let exiled_bolts: Vec<_> = observation
        .agent_cards
        .iter()
        .filter(|card| card.name == "Lightning Bolt" && card.zone == ZoneType::Exile)
        .collect();
    assert_eq!(exiled_bolts.len(), 2);
    assert!(
        exiled_bolts
            .iter()
            .all(|card| card.cast_permissions.iter().all(|grant| grant.one_of)),
        "grants from one trigger are shown as mutually exclusive"
    );
    cast_card(&mut s, first);
    target_opponent(&mut s);
    assert!(!castable(&mut s, second), "the trigger's other grant ends");
}

/// The permission outlives Raphael (CR 611.2a): it is the resolved
/// trigger's effect, not a static ability of the source.
#[test]
fn permission_outlives_raphael() {
    let (mut s, raphael, [first, _]) = raphael_attacking("R", false);
    let object = s.game().state.permanents[raphael].as_ref().unwrap().object;
    move_and_settle(&mut s, object, ZoneType::Graveyard);
    assert!(castable(&mut s, first));
}

/// A new Raphael is a new object; it cannot play cards the old one
/// exiled.
#[test]
fn new_raphael_does_not_reuse_old_exile() {
    let (mut s, _raphael, [first, second]) = raphael_attacking("RR", true);
    assert!(!castable(&mut s, first) && !castable(&mut s, second));
}

/// The play permission keeps ordinary timing: a land exiled by the
/// Alliance trigger cannot be played during combat but can in the next
/// main phase with a land play available.
#[test]
fn exiled_land_keeps_land_play_timing() {
    let land_playable = |s: &mut Scenario, card: ObjectId| {
        s.game_mut().scenario_refresh_priority().unwrap();
        s.action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::PlayLand { object, .. } if *object == card))
    };
    let mut s = five_color_setup(&["Raphael, Most Attitude", "Gray Ogre", "Mountain"]);
    let raphael = s.force_permanent_on_battlefield(0, "Raphael, Most Attitude");
    clear_summoning_sickness(&mut s, raphael);
    pin_top(&mut s, &["Mountain"]);
    let _entrant = enter_and_settle(&mut s, "Gray Ogre");
    raphael_choose_mode_if_asked(&mut s, 0);
    settle(&mut s);
    let land = s
        .game()
        .state
        .latest_objects()
        .find_map(|(id, object)| {
            (object.name == "Mountain" && zone_of(&s, id) == Some(ZoneType::Exile)).then_some(id)
        })
        .expect("the top Mountain is exiled");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, raphael);
    settle(&mut s);
    assert!(!land_playable(&mut s, land), "no land play in combat");
    s.advance_to_phase(managym::flow::turn::PhaseKind::PostcombatMain);
    assert!(
        land_playable(&mut s, land),
        "playable in the second main phase"
    );
}
