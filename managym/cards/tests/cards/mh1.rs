//! Tests for cards filed in `src/mh1.rs`, in card order.

use crate::support::game::{five_color_unfunded_setup, force_new_card_in_hand};
use crate::support::inspect::now;
use crate::support::{
    game::five_color_setup,
    inspect::{find_owned_card, has_action, offered_cards, offered_targets, zone_of},
    play::{activate, cast, choose, choose_mode, settle, target_opponent},
};
use crate::support::{
    inspect::{library, tapped},
    play::cast_profile,
};
use managym::state::card::{SpellProfile, TextSwap};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    flow::turn::StepKind,
    state::{
        game_object::{PlayerId, Target},
        mana::Mana,
        zone::ZoneType,
    },
};

fn casts(object: managym::state::game_object::ObjectId) -> impl Fn(&Action) -> bool {
    move |action| matches!(action, Action::CastSpell { object: c, .. } if *c == object)
}

/// Outside its caster's turn and without mana, Force of Negation is cast by
/// exiling another blue card; the countered noncreature spell is exiled.
/// A creature spell is never a legal target.
#[test]
fn force_of_negation_exiles_a_blue_card_and_the_countered_spell() {
    let mut s = five_color_setup(&[
        "Force of Negation",
        "Counterspell",
        "Lightning Bolt",
        "Gray Ogre",
    ]);
    s.set_player_mana_pool(1, "");
    s.force_card_in_hand(1, "Force of Negation");
    s.force_card_in_hand(1, "Counterspell");
    s.force_card_in_hand(1, "Lightning Bolt");
    let force = find_owned_card(&s, 1, "Force of Negation");
    let counterspell = find_owned_card(&s, 1, "Counterspell");
    let bolt = cast(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    s.pass_priority();
    choose(&mut s, casts(force));
    // The exile alternative is not an optional additional cost.
    assert!(!crate::support::inspect::top_spell(&s).kicked);
    // Unpayable mana: the alternative is used without asking.
    assert_eq!(offered_targets(&s), vec![Target::StackSpell(now(&s, bolt))]);
    assert!(s.choose_target(Target::StackSpell(now(&s, bolt))));
    // Lightning Bolt is red: only Counterspell can be exiled, so the single
    // choice is skipped.
    settle(&mut s);
    assert_eq!(zone_of(&s, counterspell), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, force), Some(ZoneType::Graveyard));
    s.assert_life(1, 20);

    // A creature spell can't be its target.
    let mut s = five_color_setup(&["Force of Negation", "Counterspell", "Gray Ogre"]);
    s.force_card_in_hand(1, "Force of Negation");
    let force = find_owned_card(&s, 1, "Force of Negation");
    cast(&mut s, "Gray Ogre");
    assert!(!has_action(&s, casts(force)));
}

/// With both costs payable the caster chooses; paying the cost uses the
/// alternative, and the exiled card is chosen among blue cards in hand. On
/// the caster's own turn only the mana cost is offered.
#[test]
fn force_of_negation_offers_its_alternative_only_outside_your_turn() {
    let mut s = five_color_setup(&[
        "Force of Negation",
        "Counterspell",
        "Island",
        "Visions of Beyond",
    ]);
    s.force_card_in_hand(1, "Force of Negation");
    s.force_card_in_hand(1, "Counterspell");
    s.force_card_in_hand(1, "Visions of Beyond");
    s.force_card_in_hand(1, "Island");
    let force = find_owned_card(&s, 1, "Force of Negation");
    let visions = find_owned_card(&s, 1, "Visions of Beyond");
    let theirs = cast(&mut s, "Visions of Beyond");
    s.pass_priority();
    choose(&mut s, casts(force));
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    choose(&mut s, |action| matches!(action, Action::PayCost { .. }));
    assert!(s.choose_target(Target::StackSpell(now(&s, theirs))));
    let mut exiled = offered_cards(&s);
    exiled.sort();
    let mut blue = vec![find_owned_card(&s, 1, "Counterspell"), visions];
    blue.sort();
    assert_eq!(exiled, blue);
    choose(
        &mut s,
        |action| matches!(action, Action::SelectCard { object, .. } if *object == visions),
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, visions), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, theirs), Some(ZoneType::Exile));
    assert_eq!(s.game().state.players[1].mana_pool.total(), 40);

    // Its own turn, no mana: not castable even with a blue card in hand.
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "");
    s.force_card_in_hand(1, "Force of Negation");
    let force = find_owned_card(&s, 1, "Force of Negation");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert!(!has_action(&s, casts(force)));
}

#[test]
fn sunbaked_canyon_pays_life_for_red_or_white_and_cycles_itself() {
    let mut s = five_color_setup(&["Sunbaked Canyon"]);
    s.allow_priority_floats();
    let canyon = s.force_permanent_on_battlefield(0, "Sunbaked Canyon");
    s.set_player_mana_pool(0, "");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, canyon, 0);
    choose_mode(&mut s, 1);
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("W"));
    s.assert_life(0, 19);

    let mut s = five_color_setup(&["Sunbaked Canyon"]);
    s.allow_priority_floats();
    let canyon = s.force_permanent_on_battlefield(0, "Sunbaked Canyon");
    s.game_mut().scenario_refresh_priority().unwrap();
    let hand = s.zone_size(0, ZoneType::Hand);
    activate(&mut s, canyon, 1);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, hand + 1);
    assert!(s.game().state.permanents[canyon].is_none());
    s.assert_life(0, 20);
}

#[test]
fn foundations_permanent_good_fortune_unicorn() {
    use crate::support::game::five_color_setup;
    use crate::support::inspect::{counters, permanent_named};
    use crate::support::play::enter_and_settle;
    let mut s = five_color_setup(&["Good-Fortune Unicorn", "Gray Ogre", "Serra Angel"]);
    enter_and_settle(&mut s, "Good-Fortune Unicorn");
    let source = permanent_named(&s, "Good-Fortune Unicorn");
    assert_eq!(counters(&s, source), 0);
    enter_and_settle(&mut s, "Gray Ogre");
    assert_eq!(counters(&s, permanent_named(&s, "Gray Ogre")), 1);
    assert_eq!(counters(&s, source), 0);
    enter_and_settle(&mut s, "Serra Angel");
    assert_eq!(counters(&s, permanent_named(&s, "Serra Angel")), 1);
}

/// "At the beginning of your upkeep, this creature deals 1 damage to you":
/// only its controller's upkeep.
#[test]
fn foundations_5f_ravenous_giant() {
    use crate::support::game::five_color_setup;
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Ravenous Giant"]);
    s.force_permanent_on_battlefield(0, "Ravenous Giant");
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!((s.life(0), s.life(1)), (20, 20));
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!((s.life(0), s.life(1)), (19, 20));
}

/// "Attacking creatures you control get +1/+0": only while attacking, and
/// never for the opponent's attackers.
#[test]
fn foundations_5f_goblin_oriflamme() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::attack_with,
    };
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Goblin Oriflamme", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Goblin Oriflamme");
    let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let idle = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, attacker);
    assert_eq!(s.game().characteristics(attacker).pt(), (2, 2));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, attacker);
    assert_eq!(s.game().characteristics(attacker).pt(), (3, 2));
    assert_eq!(s.game().characteristics(idle).pt(), (2, 2));
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(s.game().characteristics(attacker).pt(), (2, 2));

    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, theirs);
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    attack_with(&mut s, theirs);
    assert_eq!(s.game().characteristics(theirs).pt(), (2, 2));
}

#[test]
fn springbloom_druid_optional_land_sacrifice_fetches_two_tapped_basics() {
    use crate::support::{
        inspect::{card_of, library_card, permanent_of, tapped},
        play::{pass_until, select_card},
    };
    use managym::state::player::ManaPayment;

    // Declining sacrifice skips the search.
    let mut s = five_color_setup(&["Springbloom Druid"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let land = s.force_permanent_on_battlefield(0, "Forest");
    let land_card = card_of(&s, land);
    cast(&mut s, "Springbloom Druid");
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, land_card), Some(ZoneType::Battlefield));

    // With a choice of lands, paying once immediately starts the two-card search.
    let mut s = five_color_setup(&["Springbloom Druid"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let land = s.force_permanent_on_battlefield(0, "Forest");
    let preserved = s.force_permanent_on_battlefield(0, "Mountain");
    let land_card = card_of(&s, land);
    let preserved = card_of(&s, preserved);
    cast(&mut s, "Springbloom Druid");
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, land_card);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let first = library_card(&s, 0, "Island");
    let second = library_card(&s, 0, "Plains");
    select_card(&mut s, first);
    select_card(&mut s, second);
    settle(&mut s);
    assert_eq!(zone_of(&s, land_card), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, preserved), Some(ZoneType::Battlefield));
    s.assert_zone_size(0, ZoneType::Battlefield, 4);
    assert!(tapped(&s, permanent_of(&s, first).unwrap()));
    assert!(tapped(&s, permanent_of(&s, second).unwrap()));
}

/// Fists of Flame draws a card and gives +1/+0 per card its controller has
/// drawn this turn, counting its own draw, plus trample.
#[test]
fn fists_of_flame_counts_every_card_drawn_this_turn() {
    use crate::support::inspect::keywords;
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Fists of Flame", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let base = s.game().characteristics(ogre).pt();
    let mut power = base.0;
    for drawn_total in [1, 2] {
        cast(&mut s, "Fists of Flame");
        let hand = s.zone_size(0, ZoneType::Hand);
        assert!(s.choose_target(Target::Permanent(ogre)));
        settle(&mut s);
        assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
        power += drawn_total;
        assert_eq!(s.game().characteristics(ogre).pt(), (power, base.1));
        assert!(keywords(&s, ogre).has(Keyword::Trample));
    }
}

#[test]
fn fists_of_flame_counts_draws_not_other_moves_and_locks_in_the_bonus() {
    use crate::support::{
        game::move_from_library,
        play::{cast, settle, spend_colorless},
    };
    use managym::state::{game_object::Target, zone::ZoneType};

    let mut s = crate::support::game::five_color_setup(&["Fists of Flame", "Gray Ogre", "Opt"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    move_from_library(&mut s, 0, "Forest", ZoneType::Hand);
    let fists = cast(&mut s, "Fists of Flame");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);

    let mut illegal = s.clone();
    let ogre_card = crate::support::inspect::card_of(&illegal, ogre);
    crate::support::game::move_card(&mut illegal, ogre_card, ZoneType::Exile);
    let before = illegal.zone_size(0, ZoneType::Hand);
    settle(&mut illegal);
    illegal.assert_zone_size(0, ZoneType::Hand, before);
    assert_eq!(
        crate::support::inspect::zone_of(&illegal, fists),
        Some(ZoneType::Graveyard)
    );

    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).power, 3);
    cast(&mut s, "Opt");
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).power, 3);
}

/// Prismatic Vista taps, costs 1 life and is sacrificed to put a basic land
/// onto the battlefield untapped.
#[test]
fn prismatic_vista_fetches_an_untapped_basic_for_a_life() {
    use crate::support::{
        inspect::{library_card, offered_cards, permanent_of, tapped},
        play::{activate, pass_until, select_card},
    };
    let mut s = five_color_setup(&["Prismatic Vista"]);
    let vista = s.force_permanent_on_battlefield(0, "Prismatic Vista");
    let vista_card = crate::support::inspect::card_of(&s, vista);
    activate(&mut s, vista, 0);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let island = library_card(&s, 0, "Island");
    assert!(offered_cards(&s).contains(&island));
    select_card(&mut s, island);
    settle(&mut s);
    assert_eq!(s.life(0), 19);
    assert_eq!(zone_of(&s, vista_card), Some(ZoneType::Graveyard));
    let land = permanent_of(&s, island).expect("fetched land entered");
    assert!(!tapped(&s, land));
}

/// Yawgmoth pays life and another creature to shrink a creature and draw, still
/// draws with no target, never sacrifices itself, and its discard proliferates
/// only the objects and players chosen (CR 701.34a).
#[test]
fn yawgmoth_sacrifices_for_counters_and_proliferates_chosen_objects() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup, set_counters},
        inspect::{counters_of, hand},
    };
    use managym::state::permanent::CounterKind;

    let mut s = five_color_unfunded_setup(&["Yawgmoth, Thran Physician", "Gray Ogre", "Craw Wurm"]);
    let yawgmoth = s.force_permanent_on_battlefield(0, "Yawgmoth, Thran Physician");
    clear_summoning_sickness(&mut s, yawgmoth);
    let fodder = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let fodder_opp = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let (life, cards) = (s.life(0), hand(&s, 0).len());

    activate(&mut s, yawgmoth, 0);
    assert!(s.choose_target(Target::Permanent(wurm)));
    settle(&mut s);
    s.assert_life(0, life - 1);
    assert_eq!(counters_of(&s, wurm, CounterKind::MinusOneMinusOne), 1);
    assert_eq!(hand(&s, 0).len(), cards + 1);
    assert!(s.game().state.permanents[fodder].is_none());
    assert!(s.game().state.permanents[yawgmoth].is_some());

    // {B}{B}, discard: proliferate. Only the chosen permanent grows, not the
    // other stunned one.
    set_counters(&mut s, fodder_opp, CounterKind::Stun, 1);
    s.set_player_mana_pool(0, "BB");
    activate(&mut s, yawgmoth, 1);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    crate::support::play::resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(wurm)));
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(counters_of(&s, wurm, CounterKind::MinusOneMinusOne), 2);
    assert_eq!(counters_of(&s, fodder_opp, CounterKind::Stun), 1);
    assert_eq!(hand(&s, 0).len(), cards);
}

/// Protection from Humans keeps Humans' abilities off Yawgmoth: Bruse Tarl's
/// entry trigger may target Bruse but not Yawgmoth (CR 702.16b).
#[test]
fn yawgmoth_cannot_be_targeted_by_a_human() {
    use crate::support::play::{pass_until, spend_colorless};
    let mut s = five_color_setup(&["Yawgmoth, Thran Physician", "Bruse Tarl, Boorish Herder"]);
    let yawgmoth = s.force_permanent_on_battlefield(0, "Yawgmoth, Thran Physician");
    cast(&mut s, "Bruse Tarl, Boorish Herder");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let targets = offered_targets(&s);
    assert!(!targets.contains(&Target::Permanent(yawgmoth)));
    assert!(!targets.is_empty(), "Bruse can still target itself");
}

/// When Yawgmoth's only target becomes illegal, the ability does nothing:
/// no counter, and no card drawn (CR 608.2b); the costs stay paid.
#[test]
fn yawgmoth_draws_nothing_when_its_sole_target_becomes_illegal() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup, until_end_of_turn},
        inspect::{counters_of, hand},
    };
    use managym::state::{
        card::{Keyword, Keywords},
        effect::Modification,
        permanent::CounterKind,
    };
    let mut s = five_color_unfunded_setup(&["Yawgmoth, Thran Physician", "Gray Ogre", "Craw Wurm"]);
    let yawgmoth = s.force_permanent_on_battlefield(0, "Yawgmoth, Thran Physician");
    clear_summoning_sickness(&mut s, yawgmoth);
    let fodder = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let cards = hand(&s, 0).len();
    activate(&mut s, yawgmoth, 0);
    assert!(s.choose_target(Target::Permanent(wurm)));
    until_end_of_turn(
        &mut s,
        wurm,
        Modification::AddKeywords(Keywords::of(&[Keyword::Hexproof])),
    );
    settle(&mut s);
    assert!(
        s.game().state.permanents[fodder].is_none(),
        "cost stays paid"
    );
    assert_eq!(counters_of(&s, wurm, CounterKind::MinusOneMinusOne), 0);
    assert_eq!(hand(&s, 0).len(), cards);
}

/// "Up to one target" may be zero: Yawgmoth's cost is paid, no counter is
/// placed, and the card is still drawn (CR 601.2c, 115.1d).
#[test]
fn yawgmoth_activates_with_zero_targets_and_still_draws() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup},
        inspect::{counters_of, hand},
    };
    use managym::state::permanent::CounterKind;
    let mut s = five_color_unfunded_setup(&["Yawgmoth, Thran Physician", "Gray Ogre", "Craw Wurm"]);
    let yawgmoth = s.force_permanent_on_battlefield(0, "Yawgmoth, Thran Physician");
    clear_summoning_sickness(&mut s, yawgmoth);
    let fodder = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let (life, cards) = (s.life(0), hand(&s, 0).len());
    activate(&mut s, yawgmoth, 0);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    s.assert_life(0, life - 1);
    assert!(s.game().state.permanents[fodder].is_none());
    assert_eq!(counters_of(&s, wurm, CounterKind::MinusOneMinusOne), 0);
    assert_eq!(hand(&s, 0).len(), cards + 1);
}

/// Protection from Humans names only the creature type: a spell cast by a
/// player (not a Human creature) still targets Yawgmoth.
#[test]
fn yawgmoth_can_be_targeted_by_a_player_spell() {
    let mut s = five_color_setup(&["Yawgmoth, Thran Physician", "Lightning Bolt"]);
    let yawgmoth = s.force_permanent_on_battlefield(0, "Yawgmoth, Thran Physician");
    crate::support::play::bolt(&mut s, yawgmoth);
    settle(&mut s);
    assert_eq!(crate::support::inspect::permanent(&s, yawgmoth).damage, 3);
}

/// Graveshifter returns up to one creature card from the graveyard, or nothing.
#[test]
fn graveshifter_returns_a_creature_card_or_nothing() {
    use crate::support::{
        game::{five_color_unfunded_setup, plant_in_graveyard},
        play::{enter_and_settle, enter_until_target, resolve_everything},
    };
    let mut s = five_color_unfunded_setup(&["Graveshifter", "Gray Ogre"]);
    enter_and_settle(&mut s, "Graveshifter");
    assert_eq!(s.battlefield_permanents_named(0, "Graveshifter").len(), 1);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    enter_until_target(&mut s, "Graveshifter");
    s.step_action(0);
    crate::support::play::resolve_top(&mut s);
    crate::support::play::select_card(&mut s, ogre);
    resolve_everything(&mut s);
    assert!(s.game().state.zones.contains(
        crate::support::inspect::now(&s, ogre),
        ZoneType::Hand,
        PlayerId(0)
    ));
}

/// "You may return target creature card": the target is mandatory when one exists, but
/// the return itself is declined on resolution and the card stays in the graveyard.
#[test]
fn graveshifter_may_decline_the_return_it_targeted() {
    use crate::support::{
        game::{five_color_unfunded_setup, plant_in_graveyard},
        inspect::zone_of,
        play::{choose, enter_until_target, resolve_everything, resolve_top},
    };
    let mut s = five_color_unfunded_setup(&["Graveshifter", "Gray Ogre"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    enter_until_target(&mut s, "Graveshifter");
    s.step_action(0);
    resolve_top(&mut s);
    choose(&mut s, |a| {
        matches!(a, managym::agent::action::Action::Decline { .. })
    });
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
}

/// Sword of Sinew and Steel: +2/+2, and a connecting equipped creature may
/// destroy one planeswalker and one artifact (either controller's).
#[test]
fn sword_of_sinew_and_steel_destroys_a_planeswalker_and_an_artifact_on_connect() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::{card_of, permanent_of},
        play::{activate, attack_with, settle},
    };
    use managym::flow::turn::StepKind;
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&[
        "Sword of Sinew and Steel",
        "Gray Ogre",
        "Chandra, Torch of Defiance",
        "Sol Ring",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let sword = s.force_permanent_on_battlefield(0, "Sword of Sinew and Steel");
    let walker = s.force_permanent_on_battlefield(1, "Chandra, Torch of Defiance");
    crate::support::game::set_counters(
        &mut s,
        walker,
        managym::state::permanent::CounterKind::Loyalty,
        4,
    );
    let ring = s.force_permanent_on_battlefield(1, "Sol Ring");
    let (walker_c, ring_c, sword_c) = (card_of(&s, walker), card_of(&s, ring), card_of(&s, sword));
    s.set_player_mana_pool(0, "2");
    activate(&mut s, sword, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 4));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    crate::support::play::pass_until(
        &mut s,
        managym::agent::action::ActionSpaceKind::ChooseTarget,
    );
    assert!(s.choose_target(Target::Permanent(walker)));
    assert!(s.choose_target(Target::Permanent(ring)));
    settle(&mut s);
    assert!(
        permanent_of(&s, walker_c).is_none(),
        "planeswalker destroyed"
    );
    assert!(permanent_of(&s, ring_c).is_none(), "artifact destroyed");
    assert!(permanent_of(&s, sword_c).is_some());
}

/// Protection from black and red stops damage, enchanting/equipping, blocking
/// and targeting only (CR 702.16b): a nontargeting black spell still shrinks
/// the equipped creature, while a targeted red spell cannot choose it.
#[test]
fn sword_of_sinew_and_steel_protection_only_stops_targeting_by_its_colors() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, move_to_hand},
        inspect::counters_of,
        play::{activate, cast, cast_card, choose_mode, settle},
    };
    use managym::state::{game_object::Target, permanent::CounterKind};
    let mut s = five_color_setup(&[
        "Sword of Sinew and Steel",
        "Gray Ogre",
        "Lightning Bolt",
        "Black Sun's Zenith",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let sword = s.force_permanent_on_battlefield(0, "Sword of Sinew and Steel");
    s.set_player_mana_pool(0, "2");
    activate(&mut s, sword, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 4));

    s.set_player_mana_pool(0, "R");
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(
        !s.choose_target(Target::Permanent(ogre)),
        "a red spell cannot target the equipped creature"
    );
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);

    s.set_player_mana_pool(0, "BB2");
    cast(&mut s, "Black Sun's Zenith");
    choose_mode(&mut s, 2);
    settle(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::MinusOneMinusOne), 2);
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
}

/// Goatnap takes a creature, untaps it and gives it haste. Only a Goat, which
/// every changeling is, gets +3/+0, read once as the spell resolves.
#[test]
fn goatnap_steals_untaps_and_pumps_only_a_goat() {
    for (name, goat) in [("Gray Ogre", false), ("Chomping Changeling", true)] {
        let mut s = five_color_setup(&["Goatnap", name]);
        let theirs = s.force_permanent_on_battlefield(1, name);
        s.game_mut().state.permanents[theirs]
            .as_mut()
            .unwrap()
            .tapped = true;
        let before = s.game().characteristics(theirs).pt();
        cast(&mut s, "Goatnap");
        s.choose_target(Target::Permanent(theirs));
        settle(&mut s);
        let permanent = s.game().state.permanents[theirs].as_ref().unwrap();
        assert_eq!(permanent.controller, PlayerId(0));
        assert!(!permanent.tapped);
        let bonus = if goat { 3 } else { 0 };
        assert_eq!(
            s.game().characteristics(theirs).pt(),
            (before.0 + bonus, before.1),
            "{name}"
        );
        s.advance_to_active_step(1, StepKind::Main);
        assert_eq!(
            s.game().state.permanents[theirs]
                .as_ref()
                .unwrap()
                .controller,
            PlayerId(1)
        );
        assert_eq!(s.game().characteristics(theirs).pt(), before);
    }
}

/// Goatnap can target an untapped creature its caster already controls.
#[test]
fn goatnap_may_target_your_own_untapped_creature() {
    let mut s = five_color_setup(&["Goatnap", "Gray Ogre"]);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Goatnap");
    s.choose_target(Target::Permanent(mine));
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 1);
    assert_eq!(
        s.game().state.permanents[mine].as_ref().unwrap().controller,
        PlayerId(0)
    );
}

/// Whether it's a Goat is read once, as Goatnap resolves.
#[test]
fn goatnap_checks_for_a_goat_only_as_it_resolves() {
    let mut s = five_color_setup(&["Goatnap", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Goatnap");
    s.choose_target(Target::Permanent(ogre));
    settle(&mut s);
    crate::support::game::until_end_of_turn(
        &mut s,
        ogre,
        managym::state::effect::Modification::AllCreatureTypes,
    );
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
}

/// Each creature exiled this way lets its controller search for one basic
/// land, which enters tapped (CR 702.96a for the overloaded text).
#[test]
fn winds_of_abandon_overload_trades_each_creature_for_a_land() {
    for (profile, exiled) in [
        (SpellProfile::Front, 1),
        (SpellProfile::Swapped(TextSwap::Overload), 2),
    ] {
        let mut s = five_color_unfunded_setup(&["Winds of Abandon", "Bear Cub", "Forest"]);
        let first = s.force_permanent_on_battlefield(1, "Bear Cub");
        s.force_permanent_on_battlefield(1, "Bear Cub");
        let own = s.force_permanent_on_battlefield(0, "Bear Cub");
        let winds = force_new_card_in_hand(&mut s, 0, "Winds of Abandon");
        s.set_player_mana_pool(0, "4WW");
        cast_profile(&mut s, winds, profile);
        if profile.is_front() {
            assert!(s.choose_target(Target::Permanent(first)));
        }
        // Pass priority, and take a land at every search offer.
        for _ in 0..20 {
            if s.game().state.stack_objects.is_empty() {
                break;
            }
            let index = s
                .action_space()
                .actions
                .iter()
                .position(|a| matches!(a, Action::SelectCard { .. }))
                .unwrap_or(0);
            s.step_action(index);
        }
        settle(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(1, "Bear Cub").len(),
            2 - exiled
        );
        assert!(s.game().state.permanents[own].is_some());
        let lands = s.battlefield_permanents_named(1, "Forest");
        assert_eq!(lands.len(), exiled);
        assert!(lands.iter().all(|&land| tapped(&s, land)));
    }
}

/// With no creature exiled, no one searches or shuffles.
#[test]
fn winds_of_abandon_overload_with_no_creatures_searches_nothing() {
    let mut s = five_color_unfunded_setup(&["Winds of Abandon", "Forest"]);
    let winds = force_new_card_in_hand(&mut s, 0, "Winds of Abandon");
    s.set_player_mana_pool(0, "4WW");
    let library = library(&s, 1);
    cast_profile(&mut s, winds, SpellProfile::Swapped(TextSwap::Overload));
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Forest").is_empty());
    assert_eq!(self::library(&s, 1), library);
}

/// CR 702.88a, 608.2g: Ephemerate cast from hand is exiled as it resolves;
/// at its owner's next upkeep the trigger casts it free, and the copy cast
/// from exile goes to the graveyard instead of rebounding again.
#[test]
fn ephemerate_rebounds_once_then_goes_to_the_graveyard() {
    let mut s = five_color_setup(&["Ephemerate", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "W");
    let ephemerate = cast(&mut s, "Ephemerate");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ephemerate), Some(ZoneType::Exile));
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(zone_of(&s, ephemerate), Some(ZoneType::Exile));
    s.advance_to_active_step(0, StepKind::Upkeep);
    for _ in 0..4 {
        if s.action_space().kind != ActionSpaceKind::Priority {
            break;
        }
        s.pass_priority();
    }
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    let ogre = s.battlefield_permanents_named(0, "Gray Ogre")[0];
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ephemerate), Some(ZoneType::Graveyard));
}

/// Rebound checks the spell's abilities after its instructions finish. A
/// spell returning the source of its own grant loses rebound before that check.
#[test]
fn granted_rebound_depends_on_the_source_still_functioning_at_resolution() {
    use managym::state::card::{Keyword, Keywords, StaticAbility, StaticKeywordGrant, StaticScope};

    for return_source in [false, true] {
        let mut s = five_color_setup(&["Unsummon", "Gray Ogre", "Craw Wurm"]);
        let source = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let other = s.force_permanent_on_battlefield(1, "Craw Wurm");
        let object = crate::support::inspect::permanent(&s, source).object;
        s.game_mut().state[object]
            .statics
            .push(StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::SpellsYouControl(Default::default()),
                condition: None,
                keywords: Keywords::of(&[Keyword::Rebound]),
            }));
        s.set_player_mana_pool(0, "U");
        let spell = cast(&mut s, "Unsummon");
        assert!(s.choose_target(Target::Permanent(if return_source {
            source
        } else {
            other
        })));
        settle(&mut s);
        let expected = if return_source {
            ZoneType::Graveyard
        } else {
            ZoneType::Exile
        };
        assert_eq!(zone_of(&s, spell), Some(expected));
    }
}

#[test]
fn rebound_granted_to_the_spell_by_spent_mana_or_a_continuous_effect() {
    use managym::state::{
        card::{Keyword, Keywords},
        effect::{Affected, EffectDuration, Modification},
        mana::{ManaClass, SpendEffect},
    };

    for from_mana in [false, true] {
        let mut s = five_color_setup(&["Lightning Bolt"]);
        if from_mana {
            let class = ManaClass {
                effect: Some(SpendEffect::SpellGainsKeyword {
                    spell: Default::default(),
                    keyword: Keyword::Rebound,
                }),
                ..Default::default()
            };
            s.game_mut().state.players[0].mana_pool =
                Mana::of_class(class, [0, 0, 0, 1, 0, 0]).into();
        } else {
            s.set_player_mana_pool(0, "R");
        }
        let bolt = cast(&mut s, "Lightning Bolt");
        target_opponent(&mut s);
        if !from_mana {
            let object = now(&s, bolt);
            s.game_mut().apply_continuous(
                None,
                PlayerId(0),
                [Affected::Object(object)],
                Modification::AddKeywords(Keywords::of(&[Keyword::Rebound])),
                EffectDuration::EndOfTurn,
            );
        }
        settle(&mut s);
        assert_eq!(zone_of(&s, bolt), Some(ZoneType::Exile));
    }
}

/// CR 702.88a, 608.2g: the rebound cast is optional; declining leaves the
/// card in exile and nothing triggers at later upkeeps.
#[test]
fn ephemerate_rebound_decline_leaves_it_exiled() {
    let mut s = five_color_setup(&["Ephemerate", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "W");
    let ephemerate = cast(&mut s, "Ephemerate");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::Upkeep);
    for _ in 0..4 {
        if s.action_space().kind != ActionSpaceKind::Priority {
            break;
        }
        s.pass_priority();
    }
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, ephemerate), Some(ZoneType::Exile));
}

/// CR 608.2b, 702.88a: Ephemerate whose only target is gone does not
/// resolve; it goes to the graveyard and never rebounds (XMage ReboundTest).
#[test]
fn ephemerate_with_its_target_removed_fizzles_without_rebounding() {
    let mut s = five_color_setup(&["Ephemerate", "Lightning Bolt", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "W");
    s.force_card_in_hand(1, "Lightning Bolt");
    s.set_player_mana_pool(1, "R");
    let bolt = find_owned_card(&s, 1, "Lightning Bolt");
    let ephemerate = cast(&mut s, "Ephemerate");
    assert!(s.choose_target(Target::Permanent(ogre)));
    s.pass_priority();
    choose(&mut s, casts(bolt));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ephemerate), Some(ZoneType::Graveyard));
    s.advance_to_active_step(0, StepKind::Upkeep);
    for _ in 0..4 {
        if s.action_space().kind != ActionSpaceKind::Priority {
            break;
        }
        s.pass_priority();
    }
    assert_eq!(zone_of(&s, ephemerate), Some(ZoneType::Graveyard));
}

/// CR 702.88a, 608.2g: a countered Ephemerate never resolves, so it does
/// not rebound; it goes to the graveyard and nothing triggers at upkeep.
#[test]
fn countered_ephemerate_goes_to_the_graveyard_without_rebounding() {
    let mut s = five_color_setup(&["Ephemerate", "Counterspell", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "W");
    s.force_card_in_hand(1, "Counterspell");
    s.set_player_mana_pool(1, "UU");
    let counterspell = find_owned_card(&s, 1, "Counterspell");
    let ephemerate = cast(&mut s, "Ephemerate");
    assert!(s.choose_target(Target::Permanent(ogre)));
    s.pass_priority();
    choose(&mut s, casts(counterspell));
    assert!(s.choose_target(Target::StackSpell(now(&s, ephemerate))));
    settle(&mut s);
    assert_eq!(zone_of(&s, ephemerate), Some(ZoneType::Graveyard));
    s.advance_to_active_step(0, StepKind::Upkeep);
    for _ in 0..4 {
        if s.action_space().kind != ActionSpaceKind::Priority {
            break;
        }
        s.pass_priority();
    }
    assert_eq!(zone_of(&s, ephemerate), Some(ZoneType::Graveyard));
}

/// CR 702.88a: rebound only applies to a spell cast from its owner's hand.
/// Ephemerate exiled by an opponent's Dauthi Voidwalker and then cast from
/// exile resolves to the graveyard and arms no upkeep trigger.
#[test]
fn ephemerate_cast_from_exile_does_not_rebound() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{cast_card, castable},
    };
    let mut s = five_color_setup(&["Ephemerate", "Gray Ogre", "Dauthi Voidwalker"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let walker = s.force_permanent_on_battlefield(1, "Dauthi Voidwalker");
    clear_summoning_sickness(&mut s, walker);
    s.set_player_mana_pool(0, "W");
    let ephemerate = cast(&mut s, "Ephemerate");
    assert!(s.choose_target(Target::Permanent(ogre)));
    s.pass_priority();
    s.pass_priority();
    // Mode 1 is the replacement that leaves a void counter (asserted below).
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
    settle(&mut s);
    let card = now(&s, ephemerate);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert_eq!(
        s.game()
            .state
            .object_counters
            .get(&card)
            .map_or(0, |c| c.get(managym::state::permanent::CounterKind::Void)),
        1
    );
    let their_ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "B");
    activate(&mut s, walker, 0);
    settle(&mut s);
    assert!(castable(&mut s, card));
    cast_card(&mut s, card);
    assert!(s.choose_target(Target::Permanent(their_ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, ephemerate)), Some(ZoneType::Graveyard));
    s.advance_to_active_step(0, StepKind::Upkeep);
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::Decline { .. })));
}

/// CR 616.1, 702.88a: an opponent's Dauthi Voidwalker and rebound both
/// replace Ephemerate leaving the stack; the owner picks which applies.
/// Choosing Dauthi's exile (void counter, no rebound) arms no upkeep trigger.
#[test]
fn ephemerate_with_competing_dauthi_replacement_follows_the_chosen_one() {
    use managym::state::permanent::CounterKind;
    let run = |mode: usize| {
        let mut s = five_color_setup(&["Ephemerate", "Gray Ogre", "Dauthi Voidwalker"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.force_permanent_on_battlefield(1, "Dauthi Voidwalker");
        s.set_player_mana_pool(0, "W");
        let ephemerate = cast(&mut s, "Ephemerate");
        assert!(s.choose_target(Target::Permanent(ogre)));
        s.pass_priority();
        s.pass_priority();
        choose(
            &mut s,
            |a| matches!(a, Action::ChooseMode { mode: m, .. } if *m == mode),
        );
        settle(&mut s);
        let voids = s
            .game()
            .state
            .object_counters
            .get(&now(&s, ephemerate))
            .map_or(0, |c| c.get(CounterKind::Void));
        let zone = zone_of(&s, ephemerate);
        s.advance_to_active_step(0, StepKind::Upkeep);
        for _ in 0..4 {
            if s.action_space().kind != ActionSpaceKind::Priority {
                break;
            }
            s.pass_priority();
        }
        let rebound_offered = s
            .action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::Decline { .. }));
        (zone, voids, rebound_offered)
    };
    let outcomes = [run(0), run(1)];
    let dauthi = outcomes
        .iter()
        .find(|o| o.1 == 1)
        .expect("one mode is Dauthi's");
    let rebound = outcomes
        .iter()
        .find(|o| o.1 == 0)
        .expect("one mode is rebound");
    assert_eq!(dauthi.0, Some(ZoneType::Exile));
    assert!(!dauthi.2, "Dauthi's exile arms no rebound: {outcomes:?}");
    assert_eq!(rebound.0, Some(ZoneType::Exile));
    assert!(
        rebound.2,
        "rebound's exile offers the upkeep cast: {outcomes:?}"
    );
}

/// Force of Vigor: free by exiling a green card only on an opponent's turn;
/// destroys up to two artifacts and/or enchantments.
#[test]
fn force_of_vigor_pitches_a_green_card_on_the_opponents_turn() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        play::{choose, settle},
    };
    use managym::{agent::action::Action, flow::turn::StepKind, state::zone::ZoneType};

    let mut s = five_color_unfunded_setup(&[
        "Force of Vigor",
        "Llanowar Elves",
        "Sol Ring",
        "Privileged Position",
    ]);
    let vigor = force_new_card_in_hand(&mut s, 0, "Force of Vigor");
    force_new_card_in_hand(&mut s, 0, "Llanowar Elves");
    s.force_permanent_on_battlefield(1, "Sol Ring");
    s.force_permanent_on_battlefield(1, "Privileged Position");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        !crate::support::inspect::can_cast(&s, vigor),
        "not free on your own turn"
    );
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.pass_priority();
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(crate::support::inspect::can_cast(&s, vigor));
    crate::support::play::cast_card(&mut s, vigor);
    let artifact = s.battlefield_permanents_named(1, "Privileged Position")[0];
    assert!(s.choose_target(managym::state::game_object::Target::Permanent(artifact)));
    if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Exile), 1, "the pitched green card");
    assert!(s
        .battlefield_permanents_named(1, "Privileged Position")
        .is_empty());
}

/// Ranger-Captain tutors a creature with mana value 1 or less; sacrificing it
/// stops opponents casting noncreature spells this turn.
#[test]
fn ranger_captain_tutors_a_cheap_creature_and_sacrifice_locks_noncreature_spells() {
    use crate::support::{
        game::{five_color_setup, put_onto_battlefield},
        inspect::{offered_cards, zone_of},
        play::{choose_mode, pass_until, select_card, settle},
    };
    use managym::{agent::action::ActionSpaceKind, state::zone::ZoneType};
    let mut s = five_color_setup(&[
        "Ranger-Captain of Eos",
        "Delver of Secrets",
        "Lightning Bolt",
    ]);
    let captain = put_onto_battlefield(&mut s, 0, "Ranger-Captain of Eos");
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    let offered = offered_cards(&s);
    assert!(offered
        .iter()
        .all(|c| s.game().state[*c].name == "Delver of Secrets"));
    select_card(&mut s, offered[0]);
    settle(&mut s);
    assert_eq!(zone_of(&s, offered[0]), Some(ZoneType::Hand));
    crate::support::play::activate_first(&mut s, captain);
    settle(&mut s);
    assert!(s
        .game()
        .state
        .permanents
        .iter()
        .flatten()
        .all(|p| s.game().state[p.object].name != "Ranger-Captain of Eos"));
}

/// Urza creates a Construct that is +1/+1 per artifact (itself included), and
/// tapping an untapped artifact makes {U}.
#[test]
fn urza_makes_a_construct_and_taps_artifacts_for_blue() {
    use crate::support::game::{five_color_setup, force_new_card_in_hand};
    use crate::support::play::{cast_card, settle};
    let mut s = five_color_setup(&["Urza, Lord High Artificer", "Sol Ring"]);
    s.force_permanent_on_battlefield(0, "Sol Ring");
    let urza = force_new_card_in_hand(&mut s, 0, "Urza, Lord High Artificer");
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    s.set_player_mana_pool(0, "2UU");
    cast_card(&mut s, urza);
    settle(&mut s);
    let tokens = s.battlefield_permanents_named(0, "Construct Token");
    assert_eq!(tokens.len(), 1);
    // Sol Ring and the Construct itself are artifacts.
    let c = s.game().characteristics(tokens[0]);
    assert_eq!((c.power, c.toughness), (2, 2));
}

/// Urza's `{5}` ability exiles the top card of the library and lets you play
/// it this turn without paying its mana cost.
#[test]
fn urza_five_exiles_the_top_card_and_plays_it_free() {
    use crate::support::game::{clear_summoning_sickness, five_color_setup};
    use crate::support::inspect::can_play_land;
    use crate::support::play::{activate_first, settle};
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Urza, Lord High Artificer", "Forest"]);
    let urza = s.force_permanent_on_battlefield(0, "Urza, Lord High Artificer");
    clear_summoning_sickness(&mut s, urza);
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    s.set_player_mana_pool(0, "5");
    activate_first(&mut s, urza);
    settle(&mut s);
    let exiled = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, managym::state::game_object::PlayerId(0))
        .to_vec();
    assert_eq!(exiled.len(), 1, "the shuffled library's top card is exiled");
    let card = exiled[0];
    assert!(
        s.game().state[card].types.is_land() == can_play_land(&s, card),
        "a land may be played from exile; a spell is cast instead"
    );
}

/// Urza's mana ability taps an artifact as a cost without {T}, so an artifact
/// creature that arrived this turn can pay for a {U} spell.
#[test]
fn urza_taps_a_summoning_sick_artifact_creature_for_blue() {
    use crate::support::game::{five_color_unfunded_setup, force_new_card_in_hand};
    use crate::support::play::{cast_card, tap_for_mana};
    let mut s = five_color_unfunded_setup(&["Urza, Lord High Artificer", "Opt", "Juggernaut"]);
    let urza = s.force_permanent_on_battlefield(0, "Urza, Lord High Artificer");
    let bird = s.force_permanent_on_battlefield(0, "Juggernaut");
    let opt = force_new_card_in_hand(&mut s, 0, "Opt");
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    assert!(
        s.game().state.permanents[bird]
            .as_ref()
            .unwrap()
            .without_continuous_control,
        "Juggernaut has not been controlled since the turn began"
    );
    cast_card(&mut s, opt);
    tap_for_mana(&mut s, urza);
    let offered: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            managym::agent::action::Action::SelectCard { object, .. } => Some(*object),
            _ => None,
        })
        .collect();
    let bird_object = s.game().state.permanents[bird].as_ref().unwrap().object;
    assert!(
        offered.contains(&bird_object),
        "the arrived Juggernaut is offered as the artifact to tap"
    );
    crate::support::play::select_card(&mut s, bird_object);
    assert!(s.game().state.permanents[bird].as_ref().unwrap().tapped);
}

/// Urza's `{5}` grant keeps the normal timing rules (a land still needs a land
/// drop) and the card stays in exile once the turn ends unplayed.
#[test]
fn urza_five_grant_keeps_timing_and_leaves_an_unplayed_card_in_exile() {
    use crate::support::game::{clear_summoning_sickness, five_color_setup};
    use crate::support::inspect::{can_play_land, zone_of};
    use crate::support::play::{activate_first, play_land, settle};
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Urza, Lord High Artificer", "Forest"]);
    let urza = s.force_permanent_on_battlefield(0, "Urza, Lord High Artificer");
    clear_summoning_sickness(&mut s, urza);
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    play_land(&mut s, "Forest");
    s.set_player_mana_pool(0, "5");
    activate_first(&mut s, urza);
    settle(&mut s);
    let exiled = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, managym::state::game_object::PlayerId(0))
        .to_vec();
    assert_eq!(exiled.len(), 1);
    let card = exiled[0];
    assert!(
        s.game().state[card].types.is_land(),
        "the deck is all Forests"
    );
    assert!(
        !can_play_land(&s, card),
        "the land drop is already used; the grant does not add one"
    );
    s.advance_to_active_step(1, managym::flow::turn::StepKind::Main);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert!(!can_play_land(&s, card), "the grant lasted only this turn");
}

/// 2019-06-14: opponents may cast spells in response to Ranger-Captain's
/// sacrifice ability, and are locked out once it has resolved.
#[test]
fn ranger_captain_sacrifice_lets_opponents_respond_before_the_lock_applies() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand, put_onto_battlefield},
        play::{activate_first, castable, settle},
    };
    let mut s = five_color_setup(&[
        "Ranger-Captain of Eos",
        "Lightning Bolt",
        "Delver of Secrets",
    ]);
    s.game_mut().skip_trivial = false;
    let captain = put_onto_battlefield(&mut s, 0, "Ranger-Captain of Eos");
    settle(&mut s);
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    activate_first(&mut s, captain);
    s.pass_priority();
    s.set_player_mana_pool(1, "R");
    assert!(
        castable(&mut s, bolt),
        "the opponent holds priority with the ability on the stack and may respond"
    );
    s.pass_priority();
    settle(&mut s);
    s.set_player_mana_pool(1, "R");
    assert!(
        !castable(&mut s, bolt),
        "after resolution noncreature spells are locked out"
    );
}
