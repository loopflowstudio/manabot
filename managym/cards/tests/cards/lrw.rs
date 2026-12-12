#[test]
fn token_producer_imperious_perfect() {
    use crate::support::{
        game::five_color_setup,
        play::{activate, enter_and_settle, settle},
    };
    let mut s = five_color_setup(&["Imperious Perfect"]);
    enter_and_settle(&mut s, "Imperious Perfect");
    let source = crate::support::inspect::permanent_named(&s, "Imperious Perfect");
    crate::support::game::clear_summoning_sickness(&mut s, source);
    activate(&mut s, source, 0);
    settle(&mut s);
    crate::assert_creature_tokens(
        &s,
        "Elf Warrior",
        1,
        (2, 2),
        &[managym::state::mana::Color::Green],
        &[],
    );
}

#[test]
fn imperious_perfect_leaving_makes_marked_damage_lethal() {
    crate::support::cards::lord_departure_makes_marked_damage_lethal(
        "Imperious Perfect",
        "Dwynen's Elite",
    );
}

#[test]
fn cr_701_20c_silvergill_can_reveal_an_already_revealed_card() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        play::{cast, choose, command, settle, spend_colorless},
    };
    use managym::{
        agent::{action::Action, observation::Observation},
        flow::event::GameEvent,
        state::{game_object::PlayerId, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Telepathy", "Silvergill Adept", "Brineborn Cutthroat"]);
    s.force_permanent_on_battlefield(1, "Telepathy");
    let merfolk = force_new_card_in_hand(&mut s, 0, "Brineborn Cutthroat");
    let island = force_new_card_in_hand(&mut s, 0, "Island");
    force_new_card_in_hand(&mut s, 1, "Plains");
    let view = Observation::for_player(s.game(), PlayerId(1));
    assert_eq!(
        view.opponent_cards
            .iter()
            .filter(|c| c.zone == ZoneType::Hand)
            .count(),
        2
    );
    assert!(Observation::for_player(s.game(), PlayerId(0))
        .opponent_cards
        .iter()
        .all(|c| c.zone != ZoneType::Hand));
    let definition = s.game().state[merfolk].definition_id;
    let mut world = s.game().clone();
    world.determinize(PlayerId(1), 507).unwrap();
    assert_eq!(world.state[merfolk].definition_id, definition);

    let spell = cast(&mut s, "Silvergill Adept");
    let event_cursor = s.game().state.events.len();
    let mut mana = s.clone();
    choose(&mut mana, |a| {
        matches!(a, Action::ChooseMode { mode: 1, .. })
    });
    spend_colorless(&mut mana);
    settle(&mut mana);
    assert!(mana
        .game()
        .state
        .events
        .iter()
        .skip(event_cursor)
        .all(|event| !matches!(event, GameEvent::CardRevealed { .. })));

    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
    assert!(s.action_space().actions.iter().all(
        |a| !matches!(a, Action::SelectCard { object, .. } if *object == island || *object == spell)
    ));
    let (mut replay, _) = command(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == merfolk),
    );
    for branch in [&mut s, &mut replay] {
        assert!(branch.game().state.events.iter().skip(event_cursor).any(|event|
            matches!(event, GameEvent::CardRevealed { owner: PlayerId(0), definition: id } if *id == definition)));
        spend_colorless(branch);
        settle(branch);
        assert!(branch
            .game()
            .state
            .zones
            .contains(merfolk, ZoneType::Hand, PlayerId(0)));
        assert_eq!(
            branch.game().state.zones.size(ZoneType::Hand, PlayerId(0)),
            3
        );
    }
}

#[test]
fn silvergill_adept_adds_the_mana_branch_before_cost_reductions() {
    use crate::support::{
        game::{five_color_setup, move_to_hand},
        inspect::now,
        play::{cast_card, settle, spend_colorless},
    };
    use managym::{
        agent::action::Action,
        state::{game_object::PlayerId, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Silvergill Adept", "Heartless Summoning"]);
    s.force_permanent_on_battlefield(0, "Heartless Summoning");
    let spell = move_to_hand(&mut s, "Silvergill Adept");
    s.set_player_mana_pool(0, "1U");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::CastSpell { object, .. } if *object == spell)));
    s.set_player_mana_pool(0, "2U");
    cast_card(&mut s, spell);
    assert!(s
        .action_space()
        .actions
        .iter()
        .all(|a| !matches!(a, Action::SelectCard { .. })));
    spend_colorless(&mut s);
    settle(&mut s);
    let zones = &s.game().state.zones;
    assert!(zones.contains(now(&s, spell), ZoneType::Graveyard, PlayerId(0)));
    assert_eq!(zones.size(ZoneType::Hand, PlayerId(0)), 1);
}

use crate::support::{
    game::{five_color_setup, Scenario},
    inspect::{card_of, zone_of},
    play::{cast, choose_mode, settle, spend_colorless},
};
use managym::state::{game_object::Target, zone::ZoneType};
/// Cast Austere Command choosing two bullets (indices from zero).
fn cast_austere_choosing(s: &mut Scenario, first: usize, second: usize) {
    cast(s, "Austere Command");
    choose_mode(s, first);
    choose_mode(s, second);
    spend_colorless(s);
    settle(s);
}

/// The chosen bullets are followed in printed order (CR 700.2, 608.2c):
/// destroying enchantments first exiles Necrodominance through its own
/// replacement, so the creatures the third bullet destroys afterward go
/// to the graveyard. Shivan Dragon (mana value 6) survives.
#[test]
fn austere_command_destroys_in_printed_order() {
    let mut s = five_color_setup(&[
        "Austere Command",
        "Necrodominance",
        "Gray Ogre",
        "Shivan Dragon",
    ]);
    let necro = s.force_permanent_on_battlefield(0, "Necrodominance");
    let necro = card_of(&s, necro);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let mine = card_of(&s, mine);
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let theirs = card_of(&s, theirs);
    s.force_permanent_on_battlefield(0, "Shivan Dragon");

    cast_austere_choosing(&mut s, 1, 2);
    assert_eq!(zone_of(&s, necro), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, mine), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, theirs), Some(ZoneType::Graveyard));
    assert_eq!(s.battlefield_permanents_named(0, "Shivan Dragon").len(), 1);
    let graveyard = s.game().state.zones.zone_objects(
        ZoneType::Graveyard,
        managym::state::game_object::PlayerId(0),
    );
    assert!(graveyard
        .iter()
        .any(|&object| s.game().state[object].name == "Austere Command"));
}

#[test]
fn austere_command_dies_triggers_see_earlier_and_same_mode_deaths_but_not_later_ones() {
    for (first, second, expected) in [(0, 2, 2), (2, 3, 1)] {
        let mut s = five_color_setup(&[
            "Austere Command",
            "Sephiroth, Fabled SOLDIER",
            "Juggernaut",
            "Gray Ogre",
        ]);
        let seph = s.force_permanent_on_battlefield(0, "Sephiroth, Fabled SOLDIER");
        let juggernaut = s.force_permanent_on_battlefield(0, "Juggernaut");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let cards = [seph, juggernaut, ogre].map(|id| card_of(&s, id));
        cast_austere_choosing(&mut s, first, second);
        for card in cards {
            assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
        }
        s.assert_life(0, 20 + expected);
        s.assert_life(1, 20 - expected);
    }
}

/// Banishing Light's exile ends as it leaves (CR 610.3c), so the
/// Shivan Dragon it held returns while Austere Command is still
/// resolving and the later "mana value 4 or greater" bullet destroys
/// it. Bullets that aren't chosen do nothing: Gray Ogre survives.
#[test]
fn austere_command_creature_freed_by_an_earlier_bullet_meets_a_later_one() {
    let mut s = five_color_setup(&[
        "Austere Command",
        "Banishing Light",
        "Shivan Dragon",
        "Gray Ogre",
    ]);
    let dragon = s.force_permanent_on_battlefield(1, "Shivan Dragon");
    let dragon = card_of(&s, dragon);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Banishing Light");
    spend_colorless(&mut s);
    s.pass_priority();
    s.pass_priority();
    let target = s.battlefield_permanents_named(1, "Shivan Dragon")[0];
    assert!(s.choose_target(Target::Permanent(target)));
    settle(&mut s);
    assert_eq!(zone_of(&s, dragon), Some(ZoneType::Exile));

    cast_austere_choosing(&mut s, 1, 3);
    assert!(s
        .battlefield_permanents_named(0, "Banishing Light")
        .is_empty());
    assert!(s
        .battlefield_permanents_named(1, "Shivan Dragon")
        .is_empty());
    assert_eq!(zone_of(&s, dragon), Some(ZoneType::Graveyard));
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 1);
}

/// Nameless Inversion (CR 205.1a, 613.1d): +3/-3 and no creature types, though
/// the target stays a Changeling card with its keyword.
#[test]
fn nameless_inversion_strips_creature_types_but_keeps_changeling() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        play::{cast_card, resolve_everything, spend_colorless},
    };
    use managym::state::{game_object::Target, player::ManaPayment};

    let mut s = five_color_unfunded_setup(&["Nameless Inversion", "Chitinous Graspling"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let graspling = s.force_permanent_on_battlefield(1, "Chitinous Graspling");
    assert!(s.game().characteristics(graspling).has_subtype("Elf"));
    let spell = force_new_card_in_hand(&mut s, 0, "Nameless Inversion");
    s.set_player_mana_pool(0, "BB");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(graspling)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    let c = s.game().characteristics(graspling);
    assert_eq!((c.power, c.toughness), (6, 1));
    assert!(!c.has_subtype("Elf"), "all creature types are lost");
    assert!(
        c.has_all_creature_types() || c.keywords.has(managym::state::card::Keyword::Changeling)
    );
}

/// Crib Swap exiles the creature and its controller receives the changeling token.
#[test]
fn crib_swap_exiles_and_gives_the_controller_a_changeling_token() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        play::{cast_card, resolve_everything, spend_colorless},
    };
    use managym::state::{game_object::Target, player::ManaPayment};

    let mut s = five_color_unfunded_setup(&["Crib Swap", "Hill Giant"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let spell = force_new_card_in_hand(&mut s, 0, "Crib Swap");
    s.set_player_mana_pool(0, "WWW");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(giant)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[giant].is_none());
    assert!(s
        .battlefield_permanents_named(0, "Shapeshifter Token")
        .is_empty());
    let tokens = s.battlefield_permanents_named(1, "Shapeshifter Token");
    assert_eq!(tokens.len(), 1);
    assert!(s.game().characteristics(tokens[0]).has_subtype("Elf"));
}

/// A creature type granted after Nameless Inversion resolves still applies (CR 613.7
/// timestamp): Minsc's {X} ability makes the stripped Dragon a Giant with base X/X.
#[test]
fn nameless_inversion_does_not_strip_a_type_granted_later_this_turn() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        play::{activate, cast_card, choose_mode, pay_rest, resolve_everything, spend_colorless},
    };
    use managym::state::{game_object::Target, player::ManaPayment};

    let mut s = five_color_unfunded_setup(&[
        "Nameless Inversion",
        "Minsc, Beloved Ranger",
        "Shivan Dragon",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let minsc = s.force_permanent_on_battlefield(0, "Minsc, Beloved Ranger");
    let dragon = s.force_permanent_on_battlefield(0, "Shivan Dragon");
    assert!(s.game().characteristics(dragon).has_subtype("Dragon"));
    let spell = force_new_card_in_hand(&mut s, 0, "Nameless Inversion");
    s.set_player_mana_pool(0, "BB");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(dragon)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert!(!s.game().characteristics(dragon).has_subtype("Dragon"));

    s.set_player_mana_pool(0, "4");
    activate(&mut s, minsc, 0);
    choose_mode(&mut s, 4);
    assert!(s.choose_target(Target::Permanent(dragon)));
    pay_rest(&mut s);
    resolve_everything(&mut s);
    let c = s.game().characteristics(dragon);
    assert!(c.has_subtype("Giant"), "the later grant survives the strip");
    assert!(!c.has_subtype("Dragon"));
    assert_eq!((c.power, c.toughness), (7, 1), "base 4/4 plus +3/-3");
}

/// Crib Swap does nothing when its target is gone: no Shapeshifter is created.
#[test]
fn crib_swap_does_nothing_against_an_illegal_target() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand, move_card},
        inspect::card_of,
        play::{cast_card, resolve_everything, spend_colorless},
    };
    use managym::state::{game_object::Target, player::ManaPayment, zone::ZoneType};

    let mut s = five_color_unfunded_setup(&["Crib Swap", "Hill Giant"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let giant_card = card_of(&s, giant);
    let spell = force_new_card_in_hand(&mut s, 0, "Crib Swap");
    s.set_player_mana_pool(0, "WWW");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(giant)));
    spend_colorless(&mut s);
    move_card(&mut s, giant_card, ZoneType::Hand);
    resolve_everything(&mut s);
    assert!(s
        .battlefield_permanents_named(1, "Shapeshifter Token")
        .is_empty());
    assert!(s
        .battlefield_permanents_named(0, "Shapeshifter Token")
        .is_empty());
}

/// Springleaf Drum taps itself and an untapped creature, even a
/// summoning-sick one, for one mana.
#[test]
fn springleaf_drum_taps_a_summoning_sick_creature_for_mana() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup},
        inspect::{card_of, tapped},
        play::{activate, choose, select_card},
    };
    use managym::agent::action::{Action, ActionSpaceKind};
    let mut s = five_color_unfunded_setup(&["Springleaf Drum", "Gray Ogre"]);
    let drum = s.force_permanent_on_battlefield(0, "Springleaf Drum");
    clear_summoning_sickness(&mut s, drum);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().mana_floats[0] = managym::state::player::ManaFloats::All;
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    activate(&mut s, drum, 0);
    let ogre_card = card_of(&s, ogre);
    select_card(&mut s, ogre_card);
    if s.action_space().kind == ActionSpaceKind::Modal {
        choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
    }
    assert!(tapped(&s, ogre));
    assert!(tapped(&s, drum));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 1);
}

/// Dolmen Gate prevents combat damage dealt to its controller's attacking
/// creatures but not the damage those creatures deal.
#[test]
fn dolmen_gate_protects_attacking_creatures_from_combat_damage() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::{card_of, zone_of},
        play::attack_with,
    };
    use managym::{flow::turn::StepKind, state::zone::ZoneType};

    let mut s = five_color_setup(&["Dolmen Gate", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Dolmen Gate");
    let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, attacker);
    let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let (attacker_card, blocker_card) = (card_of(&s, attacker), card_of(&s, blocker));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, attacker);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    assert_eq!(zone_of(&s, blocker_card), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, attacker_card), Some(ZoneType::Battlefield));
}

/// Heat Shimmer's token copy has haste and is exiled at the beginning of the
/// next end step.
#[test]
fn heat_shimmer_copy_has_haste_and_is_exiled_at_end_step() {
    use crate::support::{
        game::five_color_setup,
        inspect::keywords,
        play::{cast, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{card::Keyword, game_object::Target},
    };

    let mut s = five_color_setup(&["Heat Shimmer", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Heat Shimmer");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let copies = s.battlefield_permanents_named(0, "Gray Ogre");
    assert_eq!(copies.len(), 1);
    assert!(keywords(&s, copies[0]).has(Keyword::Haste));
    s.advance_to_step(StepKind::End);
    s.advance_to_step(StepKind::Cleanup);
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
}

/// Thousand-Year Elixir lets summoning-sick creatures use `{T}` abilities and
/// untaps target creatures.
#[test]
fn thousand_year_elixir_lets_summoning_sick_creatures_tap_for_abilities() {
    use crate::support::{
        game::five_color_setup,
        inspect::{can_activate, tapped},
    };

    let mut with = five_color_setup(&["Thousand-Year Elixir", "Krenko, Mob Boss"]);
    with.force_permanent_on_battlefield(0, "Thousand-Year Elixir");
    let elves = with.force_permanent_on_battlefield(0, "Krenko, Mob Boss");
    with.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_activate(&with, elves));
    assert!(!tapped(&with, elves));

    let mut without = five_color_setup(&["Krenko, Mob Boss"]);
    let elves = without.force_permanent_on_battlefield(0, "Krenko, Mob Boss");
    without.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&without, elves));
}

/// Ruling 2007-10-01: Thousand-Year Elixir grants no haste, so a
/// summoning-sick creature still cannot attack, and its own `{1}, {T}` untaps
/// a target creature.
#[test]
fn thousand_year_elixir_grants_no_haste_and_untaps_a_creature() {
    use crate::support::{
        game::five_color_setup,
        inspect::{keywords, tapped},
        play::{activate, settle},
    };
    use managym::{
        agent::action::Action,
        flow::turn::StepKind,
        state::{card::Keyword, game_object::Target},
    };
    let mut s = five_color_setup(&["Thousand-Year Elixir", "Gray Ogre"]);
    let elixir = s.force_permanent_on_battlefield(0, "Thousand-Year Elixir");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!keywords(&s, ogre).has(Keyword::Haste));

    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    s.set_player_mana_pool(0, "1");
    activate(&mut s, elixir, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(!tapped(&s, ogre), "the Elixir untapped the Ogre");
    assert!(tapped(&s, elixir), "the Elixir's cost tapped it");

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert!(
        !s.action_space().actions.iter().any(|action| matches!(
            action,
            Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == ogre
        )),
        "a summoning-sick creature cannot attack"
    );
}

/// Move Champion creature `name` onto the battlefield and stop at its
/// "exile another" choice (CR 702.72a).
fn enter_champion(s: &mut crate::support::game::Scenario, name: &str) {
    use crate::support::{game::move_card, inspect::library_card, play::pass_until};
    use managym::agent::action::ActionSpaceKind;
    use managym::state::zone::ZoneType;
    let id = library_card(s, 0, name);
    move_card(s, id, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(s, ActionSpaceKind::LookAndSelect);
}

/// CR 702.72a, 702.72c: championing a Faerie links it, then triggers
/// Mistbind Clique to tap the target player's lands; leaving returns it.
#[test]
fn mistbind_clique_champions_a_faerie_and_taps_lands() {
    use crate::support::{
        game::five_color_setup,
        inspect::tapped,
        play::{choose, settle},
    };
    use managym::{agent::action::Action, state::game_object::Target};
    let mut s = five_color_setup(&["Mistbind Clique", "Faerie Macabre", "Forest"]);
    let sprite = s.force_permanent_on_battlefield(0, "Faerie Macabre");
    let land = s.force_permanent_on_battlefield(1, "Forest");
    enter_champion(&mut s, "Mistbind Clique");
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    for _ in 0..4 {
        if s.choose_target(Target::Player(managym::state::game_object::PlayerId(1))) {
            break;
        }
        s.pass_priority();
    }
    settle(&mut s);
    assert!(s.game().state.permanents[sprite].is_none(), "Faerie exiled");
    assert!(tapped(&s, land));
    assert_eq!(
        s.battlefield_permanents_named(0, "Mistbind Clique").len(),
        1
    );
}

/// CR 702.72a: declining the exile sacrifices the Champion creature without
/// triggering its tap ability.
#[test]
fn mistbind_clique_without_a_faerie_is_sacrificed() {
    use crate::support::{game::five_color_setup, inspect::tapped, play::enter_and_settle};
    let mut s = five_color_setup(&["Mistbind Clique", "Forest"]);
    let land = s.force_permanent_on_battlefield(1, "Forest");
    enter_and_settle(&mut s, "Mistbind Clique");
    assert!(s
        .battlefield_permanents_named(0, "Mistbind Clique")
        .is_empty());
    assert!(!tapped(&s, land));
}

/// CR 702.72a, 607.2a: when the Champion creature leaves, the exiled card
/// returns under its owner's control; Bitterblossom is a legal Faerie to
/// champion though it is not a creature.
#[test]
fn mistbind_clique_leaving_returns_the_championed_permanent() {
    use crate::support::{
        game::five_color_setup,
        play::{choose, settle},
    };
    use managym::{
        agent::action::Action,
        state::{
            game_object::{PlayerId, Target},
            zone::ZoneType,
        },
    };
    let mut s = five_color_setup(&["Mistbind Clique", "Bitterblossom"]);
    s.force_permanent_on_battlefield(0, "Bitterblossom");
    enter_champion(&mut s, "Mistbind Clique");
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    for _ in 0..4 {
        if s.choose_target(Target::Player(PlayerId(1))) {
            break;
        }
        s.pass_priority();
    }
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Bitterblossom")
        .is_empty());
    let clique = s.battlefield_permanents_named(0, "Mistbind Clique")[0];
    let object = s.game().permanent_object(clique).unwrap();
    crate::support::play::move_and_settle(&mut s, object, ZoneType::Graveyard);
    assert_eq!(s.battlefield_permanents_named(0, "Bitterblossom").len(), 1);
}

/// CR 702.72a: Wanderwine Prophets champions a Merfolk, and its combat-damage
/// trigger may sacrifice a Merfolk for an extra turn.
#[test]
fn wanderwine_prophets_sacrifices_a_merfolk_for_an_extra_turn() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{attack_with, choose, pass_until, settle},
    };
    use managym::agent::action::{Action, ActionSpaceKind};
    let mut s = five_color_setup(&["Wanderwine Prophets", "Tatyova, Benthic Druid"]);
    let merfolk = s.force_permanent_on_battlefield(0, "Tatyova, Benthic Druid");
    enter_champion(&mut s, "Wanderwine Prophets");
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    settle(&mut s);
    assert!(s.game().state.permanents[merfolk].is_none());
    let prophets = s.battlefield_permanents_named(0, "Wanderwine Prophets")[0];
    let other = s.force_permanent_on_battlefield(0, "Tatyova, Benthic Druid");
    clear_summoning_sickness(&mut s, prophets);
    s.advance_to_active_step(0, managym::flow::turn::StepKind::DeclareAttackers);
    attack_with(&mut s, prophets);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let fodder = s.game().permanent_object(other).unwrap();
    crate::support::play::select_card(&mut s, fodder);
    settle(&mut s);
    assert!(s.game().state.permanents[other].is_none());
    assert!(s.game().state.permanents[prophets].is_some());
    let turn = s.game().state.turn.turn_number;
    s.advance_until(
        |s| {
            s.game().state.turn.turn_number > turn
                && s.current_step() == managym::flow::turn::StepKind::Main
        },
        "no next turn".into(),
    );
    assert_eq!(s.active_player(), 0, "the extra turn is the controller's");
}

/// CR 113.6, 702.72a: if Mistbind Clique leaves before its champion ability
/// resolves, a Faerie it still exiles is not championed with it, so no lands
/// are tapped, and the exiled card stays exiled.
#[test]
fn mistbind_clique_gone_before_champion_resolves_taps_nothing() {
    use crate::support::{
        game::{five_color_setup, move_card},
        inspect::{library_card, tapped},
        play::{choose, pass_until, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::zone::ZoneType,
    };
    let mut s = five_color_setup(&["Mistbind Clique", "Faerie Macabre", "Forest"]);
    let faerie = s.force_permanent_on_battlefield(0, "Faerie Macabre");
    let land = s.force_permanent_on_battlefield(1, "Forest");
    let clique = library_card(&s, 0, "Mistbind Clique");
    let clique = move_card(&mut s, clique, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    move_card(&mut s, clique, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    settle(&mut s);
    assert!(s.game().state.permanents[faerie].is_none());
    assert!(!tapped(&s, land));
}

/// Wanderwine Prophets attacks with a second Merfolk on board and stops at
/// the optional sacrifice choice.
fn wanderwine_at_sacrifice_choice() -> (
    crate::support::game::Scenario,
    managym::state::game_object::PermanentId,
    managym::state::game_object::PermanentId,
) {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{attack_with, pass_until, select_card, settle},
    };
    use managym::agent::action::ActionSpaceKind;
    let mut s = five_color_setup(&["Wanderwine Prophets", "Mindspring Merfolk"]);
    let championed = s.force_permanent_on_battlefield(0, "Mindspring Merfolk");
    let other = s.force_permanent_on_battlefield(0, "Mindspring Merfolk");
    let exiled = s.game().permanent_object(championed).unwrap();
    enter_champion(&mut s, "Wanderwine Prophets");
    select_card(&mut s, exiled);
    settle(&mut s);
    assert!(s.game().state.permanents[championed].is_none());
    assert!(s.game().state.permanents[other].is_some());
    let prophets = s.battlefield_permanents_named(0, "Wanderwine Prophets")[0];
    clear_summoning_sickness(&mut s, prophets);
    s.advance_to_active_step(0, managym::flow::turn::StepKind::DeclareAttackers);
    attack_with(&mut s, prophets);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    (s, prophets, other)
}

fn next_turn_owner(s: &mut crate::support::game::Scenario) -> usize {
    let turn = s.game().state.turn.turn_number;
    s.advance_until(
        |s| {
            s.game().state.turn.turn_number > turn
                && s.current_step() == managym::flow::turn::StepKind::Main
        },
        "no next turn".into(),
    );
    s.active_player()
}

/// "You may sacrifice a Merfolk": declining sacrifices nothing and takes no
/// extra turn.
#[test]
fn wanderwine_prophets_declining_the_sacrifice_takes_no_extra_turn() {
    use crate::support::play::{choose, settle};
    use managym::agent::action::Action;
    let (mut s, prophets, other) = wanderwine_at_sacrifice_choice();
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert!(s.game().state.permanents[other].is_some());
    assert!(s.game().state.permanents[prophets].is_some());
    assert_eq!(next_turn_owner(&mut s), 1);
}

/// Wanderwine Prophets is itself a Merfolk, so it may sacrifice itself; the
/// championed Merfolk then returns and the extra turn is taken.
#[test]
fn wanderwine_prophets_may_sacrifice_itself_returning_the_championed_merfolk() {
    use crate::support::play::{select_card, settle};
    let (mut s, prophets, _other) = wanderwine_at_sacrifice_choice();
    let object = s.game().permanent_object(prophets).unwrap();
    select_card(&mut s, object);
    settle(&mut s);
    assert!(s.game().state.permanents[prophets].is_none());
    assert_eq!(
        s.battlefield_permanents_named(0, "Mindspring Merfolk")
            .len(),
        2,
        "the championed Merfolk returned beside the other"
    );
    assert_eq!(next_turn_owner(&mut s), 0);
}

/// CR 702.72a, 111.7: a Faerie token may be championed; it ceases to exist in
/// exile, so nothing returns when Mistbind Clique leaves.
#[test]
fn mistbind_clique_championing_a_token_returns_nothing() {
    use crate::support::{
        game::five_color_setup,
        play::{move_and_settle, resolve_top, select_card, settle},
    };
    use managym::{flow::turn::StepKind, state::zone::ZoneType};
    let mut s = five_color_setup(&["Mistbind Clique", "Bitterblossom"]);
    s.force_permanent_on_battlefield(0, "Bitterblossom");
    s.advance_to_active_step(0, StepKind::Upkeep);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Faerie Rogue Token")
            .len(),
        1
    );
    enter_champion(&mut s, "Mistbind Clique");
    let before = s.battlefield_permanents_named(0, "Faerie Rogue Token");
    assert_eq!(before.len(), 1);
    let token = s.game().permanent_object(before[0]).unwrap();
    select_card(&mut s, token);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Faerie Rogue Token")
        .is_empty());
    let clique = s.battlefield_permanents_named(0, "Mistbind Clique")[0];
    let object = s.game().permanent_object(clique).unwrap();
    move_and_settle(&mut s, object, ZoneType::Graveyard);
    assert!(s
        .battlefield_permanents_named(0, "Faerie Rogue Token")
        .is_empty());
}

/// CR 702.72a: a stolen Faerie championed by Mistbind Clique returns to its owner's battlefield.
#[test]
fn mistbind_clique_returns_a_stolen_faerie_to_its_owner() {
    use crate::support::{
        game::five_color_setup,
        play::{move_and_settle, select_card, settle},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Mistbind Clique", "Bitterblossom", "Unsummon"]);
    let steal = crate::support::game::force_new_card_in_hand(&mut s, 0, "Unsummon");
    let blossom = s.force_permanent_on_battlefield(1, "Bitterblossom");
    {
        use crate::support::play::{cast_card, resolve_everything};
        use managym::state::{
            ability::{Actor, Effect, ObjectClause, ObjectSelector, PlayerSelector, Whose},
            effect::EffectDuration,
            predicate::CardPredicate,
            zone::ZoneSet,
        };
        s.game_mut().state[steal].spell_effects = vec![Effect::GainControl {
            player: PlayerSelector::You,
            what: ObjectSelector::each(ObjectClause {
                whose: Whose::controlled_by(Actor::Opponent),
                ..ObjectClause::new(
                    ZoneSet::of(&[ZoneType::Battlefield]),
                    CardPredicate::default(),
                )
            }),
            duration: EffectDuration::EndOfTurn,
        }]
        .into();
        s.set_player_mana_pool(0, "U");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, steal);
        resolve_everything(&mut s);
    }
    enter_champion(&mut s, "Mistbind Clique");
    let object = s.game().permanent_object(blossom).unwrap();
    select_card(&mut s, object);
    settle(&mut s);
    let clique = s.battlefield_permanents_named(0, "Mistbind Clique")[0];
    let clique_object = s.game().permanent_object(clique).unwrap();
    move_and_settle(&mut s, clique_object, ZoneType::Graveyard);
    assert_eq!(s.battlefield_permanents_named(1, "Bitterblossom").len(), 1);
    assert!(s
        .battlefield_permanents_named(0, "Bitterblossom")
        .is_empty());
}

/// CR 702.72a: declining the exile with an eligible Faerie on the battlefield
/// still sacrifices Mistbind Clique, taps no lands and leaves the Faerie.
#[test]
fn mistbind_clique_declined_with_a_faerie_available_is_sacrificed() {
    use crate::support::{
        game::five_color_setup,
        inspect::tapped,
        play::{choose, settle},
    };
    use managym::agent::action::Action;
    let mut s = five_color_setup(&["Mistbind Clique", "Faerie Macabre", "Forest"]);
    let sprite = s.force_permanent_on_battlefield(0, "Faerie Macabre");
    let land = s.force_permanent_on_battlefield(1, "Forest");
    enter_champion(&mut s, "Mistbind Clique");
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Mistbind Clique")
        .is_empty());
    assert!(s.game().state.permanents[sprite].is_some());
    assert!(!tapped(&s, land));
}

/// The pending champion ability exiles the Faerie. While Mistbind Clique has
/// lost its abilities, neither its tap trigger nor its return trigger fires.
#[test]
fn mistbind_clique_losing_abilities_during_its_champion_trigger_returns_nothing() {
    use crate::support::{
        game::{five_color_setup, until_end_of_turn},
        inspect::tapped,
        play::{choose, move_and_settle, settle},
    };
    use managym::{
        agent::action::Action,
        state::{effect::Modification, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Mistbind Clique", "Bitterblossom", "Forest"]);
    s.force_permanent_on_battlefield(0, "Bitterblossom");
    let land = s.force_permanent_on_battlefield(1, "Forest");
    enter_champion(&mut s, "Mistbind Clique");
    let clique = s.battlefield_permanents_named(0, "Mistbind Clique")[0];
    until_end_of_turn(&mut s, clique, Modification::LoseAllAbilities);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    settle(&mut s);
    assert!(!tapped(&s, land));
    let object = s.game().permanent_object(clique).unwrap();
    move_and_settle(&mut s, object, ZoneType::Graveyard);
    assert!(s
        .battlefield_permanents_named(0, "Bitterblossom")
        .is_empty());
}

#[test]
fn cryptic_command_taps_opposing_creatures_and_draws_without_targets() {
    use crate::support::{
        game::five_color_setup,
        inspect::tapped,
        play::{cast, choose_mode, settle},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Cryptic Command", "Badgermole Cub"]);
    let bear = s.force_permanent_on_battlefield(1, "Badgermole Cub");
    cast(&mut s, "Cryptic Command");
    choose_mode(&mut s, 2);
    choose_mode(&mut s, 3);
    settle(&mut s);
    assert!(tapped(&s, bear), "opposing creature is tapped");
    s.assert_zone_size(0, ZoneType::Hand, 1);
}

/// Ruling 2017-11-17: both modes are chosen as Cryptic Command is cast, and
/// the chosen modes decide which targets it needs (bounce asks for one,
/// tap-and-draw asks for none).
#[test]
fn cryptic_command_chooses_both_modes_on_cast_and_targets_follow_the_modes() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, choose_mode, settle},
    };
    use managym::{agent::action::ActionSpaceKind, state::zone::ZoneType};
    let mut s = five_color_setup(&["Cryptic Command", "Badgermole Cub"]);
    let bear = s.force_permanent_on_battlefield(1, "Badgermole Cub");
    cast(&mut s, "Cryptic Command");
    choose_mode(&mut s, 1);
    choose_mode(&mut s, 3);
    assert_eq!(
        s.action_space().kind,
        ActionSpaceKind::ChooseTarget,
        "the bounce mode needs a target as the spell is cast"
    );
    assert!(s.choose_target(Target::Permanent(bear)));
    settle(&mut s);
    s.assert_zone_size(1, ZoneType::Hand, 1);
    s.assert_zone_size(0, ZoneType::Hand, 1);
}
