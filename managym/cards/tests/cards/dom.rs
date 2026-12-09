//! Tests for cards filed in `src/dom.rs`, in card order.

use crate::support::{
    game::{
        clear_summoning_sickness, five_color_setup, move_from_library, move_to_hand,
        response_priority_setup, Scenario,
    },
    inspect::{can_cast, keywords, offered_targets, permanent_of, pt_modifications, zone_of},
    play::{attack_with, cast_card, choose, pass_until, settle},
};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    flow::{cast_permission::PlayRoute, turn::StepKind},
    state::{
        card::{CardType, Keyword},
        game_object::{ObjectId, PermanentId, PlayerId, Target},
        zone::ZoneType,
    },
};

const MULDROTHA: &str = "Muldrotha, the Gravetide";

fn muldrotha_setup(cards: &[&str]) -> Scenario {
    let mut names = vec![MULDROTHA];
    names.extend_from_slice(cards);
    let mut s = response_priority_setup(&names);
    s.force_permanent_on_battlefield(0, MULDROTHA);
    s
}

fn play_graveyard_land(s: &mut Scenario, land: ObjectId) -> PermanentId {
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(
        s,
        |a| matches!(a, Action::PlayLand { object, .. } if *object == land),
    );
    permanent_of(s, land).unwrap()
}

fn choose_cast_type(s: &mut Scenario, card: ObjectId, kind: CardType) {
    choose(s, |a| {
        matches!(a,
            Action::CastSpell { object, route: Some(PlayRoute::Static { kind: Some(chosen), .. }), .. }
            if *object == card && *chosen == kind
        )
    });
    settle(s);
}

#[test]
fn muldrotha_land_allowance_stays_spent_with_an_extra_land_play() {
    use crate::support::play::activate;

    for name in ["Mountain", "Dryad Arbor", "Soulstone Sanctuary"] {
        let mut s = muldrotha_setup(&[name, "Loot, Exuberant Explorer", "Runeclaw Bear"]);
        s.force_permanent_on_battlefield(0, "Loot, Exuberant Explorer");
        let first = move_from_library(&mut s, 0, name, ZoneType::Graveyard);
        let other = move_from_library(&mut s, 0, "Swamp", ZoneType::Graveyard);
        let in_hand = move_to_hand(&mut s, "Island");
        let bear = move_from_library(&mut s, 0, "Runeclaw Bear", ZoneType::Graveyard);
        let land = play_graveyard_land(&mut s, first);

        if name == "Soulstone Sanctuary" {
            activate(&mut s, land, 0);
            settle(&mut s);
        }
        let chars = s.game().characteristics(land);
        assert!(chars.types.is_land());
        assert_eq!(chars.is_creature(), name != "Mountain");
        let plays = |land| {
            s.action_space()
                .actions
                .iter()
                .any(|a| matches!(a, Action::PlayLand { object, .. } if *object == land))
        };
        assert!(!plays(other), "{name}");
        assert!(plays(in_hand), "{name}");
        cast_card(&mut s, bear);
        settle(&mut s);
        assert!(permanent_of(&s, bear).is_some());
        assert_eq!(zone_of(&s, other), Some(ZoneType::Graveyard));
    }
}

#[test]
fn muldrotha_cannot_use_the_creature_allowance_for_dryad_arbor() {
    let mut s = muldrotha_setup(&["Dryad Arbor", "Loot, Exuberant Explorer", "Runeclaw Bear"]);
    s.force_permanent_on_battlefield(0, "Loot, Exuberant Explorer");
    let swamp = move_from_library(&mut s, 0, "Swamp", ZoneType::Graveyard);
    let arbor = move_from_library(&mut s, 0, "Dryad Arbor", ZoneType::Graveyard);
    let bear = move_from_library(&mut s, 0, "Runeclaw Bear", ZoneType::Graveyard);
    play_graveyard_land(&mut s, swamp);
    assert!(can_cast(&s, bear));
    assert!(!can_cast(&s, arbor));
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::PlayLand { object, .. } if *object == arbor)));
    assert_eq!(zone_of(&s, arbor), Some(ZoneType::Graveyard));
}

#[test]
fn muldrotha_charges_a_multitype_spell_to_the_announced_type() {
    for kind in [CardType::Artifact, CardType::Creature] {
        let mut s = muldrotha_setup(&[
            "Scarecrow Guide",
            "Solemn Simulacrum",
            "Sol Ring",
            "Runeclaw Bear",
        ]);
        let dual = move_from_library(&mut s, 0, "Scarecrow Guide", ZoneType::Graveyard);
        let artifact = move_from_library(&mut s, 0, "Sol Ring", ZoneType::Graveyard);
        let creature = move_from_library(&mut s, 0, "Runeclaw Bear", ZoneType::Graveyard);
        s.game_mut().scenario_refresh_priority().unwrap();

        // Announce the type when casting, before playing either single-type card.
        choose_cast_type(&mut s, dual, kind);
        let (spent, available) = match kind {
            CardType::Artifact => (artifact, creature),
            _ => (creature, artifact),
        };
        assert!(!can_cast(&s, spent));
        assert!(can_cast(&s, available));
        let mut both = s.clone();
        let second = move_from_library(&mut both, 0, "Solemn Simulacrum", ZoneType::Graveyard);
        cast_card(&mut both, second);
        settle(&mut both);
        assert!(permanent_of(&both, second).is_some());
        assert!(!can_cast(&both, spent));
        assert!(!can_cast(&both, available));
        cast_card(&mut s, available);
        settle(&mut s);
        assert!(!can_cast(&s, spent));
        assert!(permanent_of(&s, dual).is_some());
        assert!(permanent_of(&s, available).is_some());
        assert_eq!(zone_of(&s, spent), Some(ZoneType::Graveyard));
    }
}

#[test]
fn a_second_muldrotha_has_its_own_allowance() {
    let mut s = muldrotha_setup(&[
        "Sakashima of a Thousand Faces",
        "Runeclaw Bear",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Sakashima of a Thousand Faces");
    let first = move_from_library(&mut s, 0, "Runeclaw Bear", ZoneType::Graveyard);
    let other = move_from_library(&mut s, 0, "Gray Ogre", ZoneType::Graveyard);
    cast_card(&mut s, first);
    settle(&mut s);
    assert!(!can_cast(&s, other));
    let second = move_to_hand(&mut s, MULDROTHA);
    cast_card(&mut s, second);
    settle(&mut s);
    assert!(can_cast(&s, other));
    cast_card(&mut s, other);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, MULDROTHA).len(), 2);
    assert!(permanent_of(&s, first).is_some());
    assert!(permanent_of(&s, other).is_some());
}

#[test]
fn muldrotha_cannot_recast_a_creature_that_died_using_the_only_type() {
    use crate::support::play::bolt;

    let mut s = muldrotha_setup(&["Runeclaw Bear", "Lightning Bolt"]);
    let bear = move_from_library(&mut s, 0, "Runeclaw Bear", ZoneType::Graveyard);
    cast_card(&mut s, bear);
    settle(&mut s);
    let target = permanent_of(&s, bear).unwrap();
    bolt(&mut s, target);
    assert_eq!(zone_of(&s, bear), Some(ZoneType::Graveyard));
    assert!(s
        .battlefield_permanents_named(0, "Runeclaw Bear")
        .is_empty());
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 2);
    assert!(!can_cast(&s, bear));
}

#[test]
fn muldrotha_can_recast_the_same_card_using_its_other_type() {
    use crate::support::{inspect::now, play::bolt};

    let mut s = muldrotha_setup(&["Scarecrow Guide", "Sol Ring", "Lightning Bolt"]);
    let dual = move_from_library(&mut s, 0, "Scarecrow Guide", ZoneType::Graveyard);
    let artifact = move_from_library(&mut s, 0, "Sol Ring", ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    choose_cast_type(&mut s, dual, CardType::Creature);
    let target = permanent_of(&s, dual).unwrap();
    bolt(&mut s, target);
    assert_eq!(zone_of(&s, dual), Some(ZoneType::Graveyard));
    let returned = now(&s, dual);
    assert_ne!(returned, dual);
    assert!(can_cast(&s, returned));
    cast_card(&mut s, returned);
    settle(&mut s);
    assert!(permanent_of(&s, dual).is_some());
    assert!(!can_cast(&s, artifact));
    assert_eq!(zone_of(&s, artifact), Some(ZoneType::Graveyard));
}

#[test]
fn crewing_a_muldrotha_vehicle_keeps_the_artifact_allowance_spent() {
    use crate::support::{
        inspect::{card_of, tapped},
        play::{activate, select_card},
    };

    let mut s = muldrotha_setup(&["Phoenix Fleet Airship", "Sol Ring", "Runeclaw Bear"]);
    let pilot = s.force_permanent_on_battlefield(0, "Runeclaw Bear");
    let vehicle = move_from_library(&mut s, 0, "Phoenix Fleet Airship", ZoneType::Graveyard);
    let artifact = move_from_library(&mut s, 0, "Sol Ring", ZoneType::Graveyard);
    cast_card(&mut s, vehicle);
    settle(&mut s);
    assert!(!can_cast(&s, artifact));
    let airship = permanent_of(&s, vehicle).unwrap();
    assert!(!s.game().characteristics(airship).is_creature());

    activate(&mut s, airship, 0);
    let pilot_card = card_of(&s, pilot);
    select_card(&mut s, pilot_card);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert!(s.game().characteristics(airship).is_creature());
    assert!(tapped(&s, pilot));
    assert!(!can_cast(&s, artifact));
    assert_eq!(zone_of(&s, artifact), Some(ZoneType::Graveyard));
}

#[test]
fn muldrotha_grants_no_casts_on_the_opponents_turn_even_with_flash() {
    let mut s = muldrotha_setup(&["Ambush Wolf", "Lightning Bolt"]);
    let wolf = move_from_library(&mut s, 0, "Ambush Wolf", ZoneType::Graveyard);
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    for step in [StepKind::Main, StepKind::End] {
        s.advance_to_active_step(1, step);
        s.set_player_mana_pool(0, "2GR");
        s.pass_priority();
        assert_eq!(s.action_space().player, Some(PlayerId(0)));
        assert!(can_cast(&s, bolt));
        assert!(!can_cast(&s, wolf));
    }
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "2G");
    cast_card(&mut s, wolf);
    settle(&mut s);
    assert!(permanent_of(&s, wolf).is_some());
}

#[test]
fn muldrotha_keeps_land_limits_and_permanent_spell_timing() {
    use crate::support::{inspect::can_play_land, play::play_land};

    let mut s = muldrotha_setup(&["Chandra, Flameshaper"]);
    let chandra = move_from_library(&mut s, 0, "Chandra, Flameshaper", ZoneType::Graveyard);
    let swamp = move_from_library(&mut s, 0, "Swamp", ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_play_land(&s, swamp));
    assert!(can_cast(&s, chandra));
    play_land(&mut s, "Forest");
    assert!(!can_play_land(&s, swamp));
    s.advance_to_active_step(0, StepKind::End);
    s.set_player_mana_pool(0, "5RR");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, chandra));
}

#[test]
fn muldrotha_allows_an_alternative_cost_and_can_be_sacrificed_to_the_spell() {
    use crate::support::{
        inspect::{card_of, top_spell},
        play::select_card,
    };
    use managym::state::{ability::Condition, card::AdditionalCost, mana::ManaCost};

    let mut s = muldrotha_setup(&["Arbiter of Woe", "Gray Ogre"]);
    let muldrotha = s.battlefield_permanents_named(0, MULDROTHA)[0];
    let source = card_of(&s, muldrotha);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let arbiter = move_from_library(&mut s, 0, "Arbiter of Woe", ZoneType::Graveyard);
    s.set_player_mana_pool(0, "B");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, arbiter));
    // Fixture alternative cost on a catalog creature with a printed sacrifice.
    s.game_mut().state[arbiter]
        .additional_costs
        .push(AdditionalCost::AlternativeMana {
            cost: ManaCost::parse("{B}"),
            condition: Condition::YourTurn,
        });
    cast_card(&mut s, arbiter);
    select_card(&mut s, source);
    assert_eq!(zone_of(&s, source), Some(ZoneType::Graveyard));
    let spell = top_spell(&s);
    assert_eq!(spell.cast_from, ZoneType::Graveyard);
    assert_eq!(spell.spent.total(), 1);
    settle(&mut s);
    assert!(permanent_of(&s, arbiter).is_some());
}

#[test]
fn muldrotha_can_cast_a_new_graveyard_arrival_before_the_opponent_gets_priority() {
    use crate::support::play::bolt;

    let mut s = muldrotha_setup(&["Gray Ogre", "Lightning Bolt", "Scavenging Ooze"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = crate::support::inspect::card_of(&s, ogre);
    s.force_permanent_on_battlefield(1, "Scavenging Ooze");
    bolt(&mut s, ogre);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    cast_card(&mut s, card);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Stack));
}

#[test]
fn run_amok_pumps_only_an_attacking_creature() {
    let mut s = five_color_setup(&["Run Amok", "Gray Ogre"]);
    let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let idle = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, attacker);
    let run_amok = move_to_hand(&mut s, "Run Amok");
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, attacker);
    s.advance_to_step(StepKind::DeclareAttackers);
    while s.action_space().kind != ActionSpaceKind::Priority {
        s.advance_default_action();
    }
    s.set_player_mana_pool(0, "1R");
    cast_card(&mut s, run_amok);
    let targets = offered_targets(&s);
    assert!(targets.contains(&Target::Permanent(attacker)));
    assert!(!targets.contains(&Target::Permanent(idle)));
    assert!(s.choose_target(Target::Permanent(attacker)));
    settle(&mut s);
    assert_eq!(pt_modifications(&s, attacker), (3, 3));
    assert!(keywords(&s, attacker).has(Keyword::Trample));
    s.advance_to_step(StepKind::EndOfCombat);
    s.assert_life(1, 15);
}

#[test]
fn foundations_permanent_tatyova_benthic_druid() {
    use crate::support::game::five_color_setup;
    use crate::support::play::enter_and_settle;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Tatyova, Benthic Druid"]);
    s.force_permanent_on_battlefield(0, "Tatyova, Benthic Druid");
    let hand = s.zone_size(0, ZoneType::Hand);
    enter_and_settle(&mut s, "Forest");
    s.assert_life(0, 21);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
}

#[test]
fn foundations_grant_lyra_dawnbringer() {
    use crate::support::game::{five_color_setup, move_card};
    use crate::support::inspect::{card_of, keywords};
    use managym::state::card::Keyword;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Lyra Dawnbringer", "Serra Angel", "Gray Ogre"]);
    let ally = s.force_permanent_on_battlefield(0, "Serra Angel");
    let enemy = s.force_permanent_on_battlefield(1, "Serra Angel");
    let other = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let base = s.game().characteristics(ally).pt();
    let source = s.force_permanent_on_battlefield(0, "Lyra Dawnbringer");
    assert_eq!(
        s.game().characteristics(ally).pt(),
        (base.0 + 1, base.1 + 1)
    );
    assert_eq!(s.game().characteristics(source).power, 5);
    assert_eq!(s.game().characteristics(other).pt(), (2, 2));
    assert!(keywords(&s, ally).has(Keyword::Lifelink));
    assert!(!keywords(&s, enemy).has(Keyword::Lifelink));
    assert!(!keywords(&s, other).has(Keyword::Lifelink));
    assert_eq!(s.game().characteristics(enemy).pt(), base);
    let card = card_of(&s, source);
    move_card(&mut s, card, ZoneType::Graveyard);
    assert_eq!(s.game().characteristics(ally).pt(), base);
    assert!(!keywords(&s, ally).has(Keyword::Lifelink));
}

#[test]
fn lyra_leaving_makes_marked_damage_lethal() {
    use crate::support::{
        inspect::{card_of, permanent},
        play::{bolt, cast},
    };
    let mut s = five_color_setup(&[
        "Lyra Dawnbringer",
        "Dazzling Angel",
        "Lightning Bolt",
        "Unsummon",
    ]);
    let lyra = s.force_permanent_on_battlefield(0, "Lyra Dawnbringer");
    let angel = s.force_permanent_on_battlefield(0, "Dazzling Angel");
    let card = card_of(&s, angel);
    s.set_player_mana_pool(0, "R");
    bolt(&mut s, angel);
    assert_eq!(permanent(&s, angel).damage, 3);
    s.set_player_mana_pool(0, "U");
    cast(&mut s, "Unsummon");
    assert!(s.choose_target(Target::Permanent(lyra)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

#[test]
fn foundations_5d_ghitu_lavarunner() {
    use crate::support::game::{five_color_setup, move_card, move_from_library};
    use crate::support::inspect::keywords;
    use managym::state::card::Keyword;
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Ghitu Lavarunner", "Lightning Bolt", "Day of Judgment"]);
    let id = s.force_permanent_on_battlefield(0, "Ghitu Lavarunner");
    move_from_library(&mut s, 0, "Lightning Bolt", ZoneType::Graveyard);
    move_from_library(&mut s, 1, "Day of Judgment", ZoneType::Graveyard);
    assert!(!keywords(&s, id).has(Keyword::Haste));
    let second = move_from_library(&mut s, 0, "Day of Judgment", ZoneType::Graveyard);
    assert!(keywords(&s, id).has(Keyword::Haste));
    assert_eq!(s.game().characteristics(id).pt(), (2, 2));
    move_card(&mut s, second, ZoneType::Exile);
    assert_eq!(s.game().characteristics(id).pt(), (1, 2));
    assert!(!keywords(&s, id).has(Keyword::Haste));
}

#[test]
fn ghitu_lavarunner_needs_haste_when_declared_but_not_afterward() {
    use crate::support::game::{combat_priority_setup, move_card};
    let mut s = combat_priority_setup(&[
        "Ghitu Lavarunner",
        "Lightning Bolt",
        "Day of Judgment",
        "Gray Ogre",
    ]);
    let runner = s.force_permanent_on_battlefield(0, "Ghitu Lavarunner");
    let other = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, other);
    move_from_library(&mut s, 0, "Lightning Bolt", ZoneType::Graveyard);
    let second = move_from_library(&mut s, 0, "Day of Judgment", ZoneType::Graveyard);
    let mut too_early = s.clone();
    move_card(&mut too_early, second, ZoneType::Exile);
    too_early.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert!(!too_early.action_space().actions.iter().any(|a| matches!(a,
        Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == runner
    )));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, runner);
    move_card(&mut s, second, ZoneType::Exile);
    assert!(!keywords(&s, runner).has(Keyword::Haste));
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 19);
}

#[test]
fn foundations_5e_adamant_will() {
    use crate::support::play::{cast, settle};
    use managym::state::card::Keywords;
    let mut s = five_color_setup(&["Adamant Will", "Day of Judgment", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let other = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Adamant Will");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 4));
    assert_eq!(keywords(&s, ogre), Keywords::of(&[Keyword::Indestructible]));
    s.assert_life(0, 20);
    s.assert_zone_size(0, managym::state::zone::ZoneType::Hand, 0);

    cast(&mut s, "Day of Judgment");
    settle(&mut s);
    assert!(s.game().state.permanents[other].is_none());
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
    assert_eq!(keywords(&s, ogre), Keywords::default());
}

#[test]
fn grow_from_the_ashes_fetches_one_or_two_untapped_basics_when_kicked() {
    use crate::support::{
        inspect::{library_card, permanent_of, tapped},
        play::{cast, choose, select_card},
    };
    use managym::{agent::action::Action, state::player::ManaPayment};

    for kicked in [false, true] {
        let mut s = five_color_setup(&["Grow from the Ashes"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        cast(&mut s, "Grow from the Ashes");
        if kicked {
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        let first = library_card(&s, 0, "Forest");
        select_card(&mut s, first);
        let second = if kicked {
            let island = library_card(&s, 0, "Island");
            select_card(&mut s, island);
            Some(island)
        } else {
            None
        };
        settle(&mut s);
        assert!(!tapped(&s, permanent_of(&s, first).unwrap()));
        if let Some(island) = second {
            assert!(!tapped(&s, permanent_of(&s, island).unwrap()));
        }
    }
}

#[test]
fn knights_restrict_opposing_sources_and_count_either_battlefield() {
    use crate::support::{game::five_color_setup, inspect::offered_targets, play::cast};
    use managym::state::game_object::Target;
    for (spell, protected, other) in [
        ("Stab", "Knight of Grace", "Knight of Malice"),
        ("Luminous Rebuke", "Knight of Malice", "Knight of Grace"),
    ] {
        let mut s = five_color_setup(&[spell, protected, other]);
        let theirs = s.force_permanent_on_battlefield(1, protected);
        assert_eq!(s.game().characteristics(theirs).pt(), (2, 2));
        let mine = s.force_permanent_on_battlefield(0, protected);
        let opposite = other;
        let other = s.force_permanent_on_battlefield(0, opposite);
        s.force_permanent_on_battlefield(1, opposite);
        assert_eq!(s.game().characteristics(theirs).pt(), (3, 2));
        assert_eq!(s.game().characteristics(other).pt(), (3, 2));
        cast(&mut s, spell);
        let targets = offered_targets(&s);
        assert!(!targets.contains(&Target::Permanent(theirs)));
        assert!(targets.contains(&Target::Permanent(mine)));
        assert!(targets.contains(&Target::Permanent(other)));
        let view = managym::agent::observation::Observation::for_player(
            s.game(),
            managym::state::game_object::PlayerId(0),
        );
        let quality = if spell == "Stab" { "black" } else { "white" };
        assert_eq!(view.opponent_permanents[0].hexproof_from, [quality]);
        let mut stripped = five_color_setup(&[spell, protected]);
        let knight = stripped.force_permanent_on_battlefield(1, protected);
        crate::support::game::until_end_of_turn(
            &mut stripped,
            knight,
            managym::state::effect::Modification::LoseKeywords(managym::state::card::Keywords::of(
                &[Keyword::Hexproof],
            )),
        );
        cast(&mut stripped, spell);
        assert!(offered_targets(&stripped).contains(&Target::Permanent(knight)));
    }
}

#[test]
fn knight_checks_activated_source_colors_on_the_battlefield_and_after_sacrifice() {
    use crate::support::{
        game::{five_color_setup, until_end_of_turn},
        inspect::{offered_targets, permanent},
        play::{activate, settle},
    };
    use managym::state::{
        card::{SourceQuality, StaticAbility},
        effect::Modification,
        game_object::Target,
        mana::Color,
    };
    let mut s = five_color_setup(&["Fanatical Firebrand", "Knight of Grace", "Gray Ogre"]);
    let firebrand = s.force_permanent_on_battlefield(0, "Fanatical Firebrand");
    let knight = s.force_permanent_on_battlefield(1, "Knight of Grace");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    until_end_of_turn(
        &mut s,
        firebrand,
        Modification::SetColors([Color::Black].into()),
    );
    activate(&mut s, firebrand, 0);
    assert!(!offered_targets(&s).contains(&Target::Permanent(knight)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.game().state.permanents[firebrand].is_none());
    let mut unprotected = s.clone();
    settle(&mut unprotected);
    assert_eq!(permanent(&unprotected, ogre).damage, 1);
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::GrantStatic(Box::new(StaticAbility::HexproofFrom(SourceQuality::Color(
            Color::Black,
        )))),
    );
    settle(&mut s);
    assert_eq!(permanent(&s, ogre).damage, 0);
}

#[test]
fn knights_check_the_announced_omen_face_and_live_spell_on_resolution() {
    use crate::support::{
        game::{five_color_setup, move_to_hand},
        inspect::{now, offered_targets, permanent},
        play::{cast, cast_profile, settle},
    };
    use managym::state::{card::SpellProfile, game_object::Target, mana::Color};
    let mut s = five_color_setup(&[
        "Twinmaw Stormbrood",
        "Knight of Malice",
        "Knight of Grace",
        "Lightning Bolt",
    ]);
    let malice = s.force_permanent_on_battlefield(1, "Knight of Malice");
    let grace = s.force_permanent_on_battlefield(1, "Knight of Grace");
    let mut omen = s.clone();
    let dragon = move_to_hand(&mut omen, "Twinmaw Stormbrood");
    cast_profile(&mut omen, dragon, SpellProfile::Omen);
    assert!(
        offered_targets(&omen).contains(&Target::Permanent(malice)),
        "Charring Bite is red although the Dragon is white"
    );
    let bolt = cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(grace)));
    let stack_object = now(&s, bolt);
    s.game_mut().state[stack_object].color_override = Some([Color::Black].into());
    settle(&mut s);
    assert_eq!(permanent(&s, grace).damage, 0);
}

#[test]
fn tempest_djinn_counts_only_its_controllers_basic_islands() {
    use crate::support::game::until_end_of_turn;
    use managym::state::effect::Modification;
    let mut s = five_color_setup(&["Tempest Djinn", "Soulstone Sanctuary"]);
    let djinn = s.force_permanent_on_battlefield(0, "Tempest Djinn");
    let nonbasic = s.force_permanent_on_battlefield(0, "Soulstone Sanctuary");
    until_end_of_turn(
        &mut s,
        nonbasic,
        Modification::AddSubtypes(vec!["Island".into()]),
    );
    s.force_permanent_on_battlefield(1, "Island");
    assert_eq!(s.game().characteristics(djinn).pt(), (0, 4));
    s.force_permanent_on_battlefield(0, "Island");
    assert_eq!(s.game().characteristics(djinn).pt(), (1, 4));
    for zone in [
        ZoneType::Hand,
        ZoneType::Graveyard,
        ZoneType::Exile,
        ZoneType::Library,
    ] {
        let card = crate::support::inspect::card_of(&s, djinn);
        let mut branch = s.clone();
        let object = crate::support::game::move_card(&mut branch, card, zone);
        assert_eq!(branch.game().object_pt(object), (0, 4));
    }
}

#[test]
fn tetsuko_does_not_undo_a_committed_block_when_stats_shrink() {
    use crate::support::{
        game::{combat_priority_setup, until_end_of_turn},
        inspect::{card_of, permanent},
    };
    use managym::state::effect::Modification;

    let mut s =
        combat_priority_setup(&["Tetsuko Umezawa, Fugitive", "Hill Giant", "Wall of Stone"]);
    s.force_permanent_on_battlefield(0, "Tetsuko Umezawa, Fugitive");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let wall = s.force_permanent_on_battlefield(1, "Wall of Stone");
    let giant_card = card_of(&s, giant);
    clear_summoning_sickness(&mut s, giant);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, giant);
    s.advance_to_step(StepKind::DeclareBlockers);
    s.declare_block();

    for (power, toughness) in [(1, 3), (3, 1), (3, 0)] {
        let mut branch = s.clone();
        until_end_of_turn(
            &mut branch,
            giant,
            Modification::SetBasePt {
                power: Some(power),
                toughness: Some(toughness),
            },
        );
        assert!(branch.game().cant_be_blocked(giant));
        branch.advance_to_step(StepKind::EndOfCombat);
        branch.assert_life(1, 20);
        assert_eq!(
            permanent(&branch, wall).damage,
            if toughness == 0 { 0 } else { power }
        );
        assert_eq!(
            zone_of(&branch, giant_card),
            Some(if toughness == 0 {
                ZoneType::Graveyard
            } else {
                ZoneType::Battlefield
            })
        );
    }
}

#[test]
fn yargle_glutton_of_urborg_is_a_legendary_nine_three_printed_in_fra() {
    use crate::support::game::five_color_setup;

    let mut s = five_color_setup(&["Yargle, Glutton of Urborg"]);
    let yargle = s.force_permanent_on_battlefield(0, "Yargle, Glutton of Urborg");
    let stats = s.game().characteristics(yargle);
    assert_eq!((stats.power, stats.toughness), (9, 3));
    assert!(stats.is_legendary);
    assert!(managym_cards::cards_printed_in("fra")
        .unwrap()
        .contains("dom.yargle_glutton_of_urborg"));
}

#[test]
fn muldrothas_spent_permission_survives_vizier_leaving() {
    use crate::support::{
        game::{five_color_setup, move_card, plant_in_graveyard},
        inspect::card_of,
        play::{cast_card, castable, settle},
    };

    let mut s = five_color_setup(&[
        "Vizier of the Menagerie",
        "Muldrotha, the Gravetide",
        "Gray Ogre",
        "Bear Cub",
    ]);
    let vizier = s.force_permanent_on_battlefield(0, "Vizier of the Menagerie");
    let vizier = card_of(&s, vizier);
    s.force_permanent_on_battlefield(0, "Muldrotha, the Gravetide");
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let bear = plant_in_graveyard(&mut s, 0, "Bear Cub");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, ogre);
    settle(&mut s);
    assert!(!castable(&mut s, bear));
    move_card(&mut s, vizier, ZoneType::Graveyard);
    assert!(!castable(&mut s, bear));
}

#[test]
fn lyra_dawnbringer_does_not_duplicate_lifelink() {
    use crate::support::{game::until_end_of_turn, inspect::keywords};
    use managym::state::{card::Keywords, effect::Modification};
    let mut s = five_color_setup(&["Lyra Dawnbringer", "Serra Angel"]);
    let attacker = s.force_permanent_on_battlefield(0, "Serra Angel");
    s.force_permanent_on_battlefield(0, "Lyra Dawnbringer");
    assert!(keywords(&s, attacker).has(Keyword::Lifelink));
    until_end_of_turn(
        &mut s,
        attacker,
        Modification::AddKeywords(Keywords::of(&[Keyword::Lifelink])),
    );
    crate::support::cards::assert_one_lifelink_gain(&mut s, attacker, 5);
}

/// Danitha Capashen reduces Aura and Equipment spells by {1} generic and
/// nothing else.
#[test]
fn danitha_capashen_discounts_only_aura_and_equipment_spells() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand},
        inspect::can_cast,
    };
    for (spell, pool, cheaper) in [
        ("Pacifism", "W", true),
        ("Swiftfoot Boots", "1", true),
        ("Gray Ogre", "1R", false),
    ] {
        let mut s = five_color_unfunded_setup(&["Danitha Capashen, Paragon", spell]);
        s.force_permanent_on_battlefield(0, "Danitha Capashen, Paragon");
        let card = move_to_hand(&mut s, spell);
        s.set_player_mana_pool(0, pool);
        s.game_mut().scenario_refresh_priority().unwrap();
        assert_eq!(can_cast(&s, card), cheaper, "{spell}");
    }
}

/// Danitha discounts only its controller's spells: an opponent's Danitha
/// leaves Pacifism at {1}{W}, and equip activation is never a spell.
#[test]
fn danitha_capashen_ignores_opponent_discount_and_equip_activation() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand},
        inspect::{can_activate, can_cast},
    };
    let mut s = five_color_unfunded_setup(&["Danitha Capashen, Paragon", "Pacifism"]);
    s.force_permanent_on_battlefield(1, "Danitha Capashen, Paragon");
    let card = move_to_hand(&mut s, "Pacifism");
    s.set_player_mana_pool(0, "W");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        !can_cast(&s, card),
        "an opponent's Danitha gives no discount"
    );

    let mut s = five_color_unfunded_setup(&["Danitha Capashen, Paragon", "Swiftfoot Boots"]);
    s.force_permanent_on_battlefield(0, "Danitha Capashen, Paragon");
    let boots = s.force_permanent_on_battlefield(0, "Swiftfoot Boots");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, boots), "equip {{1}} is not discounted");
    s.set_player_mana_pool(0, "1");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        can_activate(&s, boots),
        "equip is payable at its printed cost"
    );
}

/// Traxos enters tapped, ignores its controller's untap step, and untaps on
/// each historic spell (artifact, legendary or Saga) its controller casts.
#[test]
fn traxos_scourge_of_kroog_untaps_only_for_historic_spells() {
    use crate::support::{
        inspect::tapped,
        play::{cast, settle},
    };
    let mut s = five_color_setup(&["Traxos, Scourge of Kroog", "Gray Ogre", "Swiftfoot Boots"]);
    cast(&mut s, "Traxos, Scourge of Kroog");
    settle(&mut s);
    let traxos = s.battlefield_permanents_named(0, "Traxos, Scourge of Kroog")[0];
    assert!(tapped(&s, traxos), "enters tapped");
    cast(&mut s, "Gray Ogre");
    settle(&mut s);
    assert!(tapped(&s, traxos), "a nonhistoric spell leaves it tapped");
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(tapped(&s, traxos), "it skips its controller's untap step");
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    cast(&mut s, "Swiftfoot Boots");
    settle(&mut s);
    assert!(!tapped(&s, traxos), "a historic spell untaps it");
}

/// Traxos's untap resolves while the historic spell is still on the stack,
/// and a spell that is legendary and an artifact untaps it once.
#[test]
fn traxos_untap_resolves_before_a_legendary_artifact_spell() {
    use crate::support::{
        inspect::{tapped, zone_of},
        play::{cast, resolve_top, settle, spend_colorless},
    };
    let mut s = five_color_setup(&["Traxos, Scourge of Kroog"]);
    cast(&mut s, "Traxos, Scourge of Kroog");
    settle(&mut s);
    let traxos = s.battlefield_permanents_named(0, "Traxos, Scourge of Kroog")[0];
    assert!(tapped(&s, traxos));
    let spell = cast(&mut s, "Traxos, Scourge of Kroog");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(!tapped(&s, traxos), "the trigger resolved");
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Stack));
}

/// A Saga spell is historic (CR 700.6) even though it is neither an artifact
/// nor legendary, so casting one untaps Traxos.
#[test]
fn traxos_untaps_when_a_saga_is_cast() {
    use crate::support::{
        inspect::tapped,
        play::{cast, settle},
    };
    let mut s = five_color_setup(&["Traxos, Scourge of Kroog", "Leaves from the Vine"]);
    cast(&mut s, "Traxos, Scourge of Kroog");
    settle(&mut s);
    let traxos = s.battlefield_permanents_named(0, "Traxos, Scourge of Kroog")[0];
    assert!(tapped(&s, traxos));
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    cast(&mut s, "Leaves from the Vine");
    settle(&mut s);
    assert!(!tapped(&s, traxos), "a Saga spell untaps Traxos");
}

/// A historic permanent that enters without being cast does not untap Traxos.
#[test]
fn traxos_ignores_a_historic_permanent_that_was_not_cast() {
    use crate::support::{
        inspect::tapped,
        play::{cast, settle},
    };
    let mut s = five_color_setup(&["Traxos, Scourge of Kroog", "Swiftfoot Boots"]);
    cast(&mut s, "Traxos, Scourge of Kroog");
    settle(&mut s);
    let traxos = s.battlefield_permanents_named(0, "Traxos, Scourge of Kroog")[0];
    s.force_permanent_on_battlefield(0, "Swiftfoot Boots");
    settle(&mut s);
    assert!(tapped(&s, traxos));
}

/// Playing a legendary land is not casting a historic spell (CR 305.1), so it
/// does not untap Traxos.
#[test]
fn traxos_ignores_a_legendary_land_that_was_played() {
    use crate::support::{
        inspect::tapped,
        play::{cast, play_and_settle, settle},
    };
    let mut s = five_color_setup(&["Traxos, Scourge of Kroog", "Eye of Ugin"]);
    cast(&mut s, "Traxos, Scourge of Kroog");
    settle(&mut s);
    let traxos = s.battlefield_permanents_named(0, "Traxos, Scourge of Kroog")[0];
    assert!(tapped(&s, traxos));
    play_and_settle(&mut s, "Eye of Ugin");
    assert_eq!(s.battlefield_permanents_named(0, "Eye of Ugin").len(), 1);
    assert!(tapped(&s, traxos), "a played legendary land is not a spell");
}
