//! Tests for cards filed in `src/tmt.rs`, in card order.

use crate::support::{
    game::{
        clear_summoning_sickness, combat_priority_setup, five_color_setup, force_new_card_in_hand,
        move_card, set_counters,
    },
    inspect::{counters, tapped},
    play::{
        activate, attack_with, cast_card, castable, choose, enter_and_settle, enter_until_target,
        settle,
    },
};
use managym::{
    agent::action::Action,
    flow::turn::StepKind,
    state::{permanent::CounterKind, target::Target, zone::ZoneType},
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
    s.set_player_mana_pool(0, "R");
    assert!(
        castable(&mut s, spell),
        "Sneak {{R}} with an unblocked attacker"
    );
    cast_card(&mut s, spell);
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

/// The gain-lands enter tapped and gain 1 life.
#[test]
fn gain_lands_enter_tapped_and_gain_one_life() {
    let mut s = five_color_setup(&["Dimension X"]);
    let before = s.life(0);
    enter_and_settle(&mut s, "Dimension X");
    assert_eq!(s.life(0), before + 1);
    assert!(tapped(
        &s,
        s.battlefield_permanents_named(0, "Dimension X")[0]
    ));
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
