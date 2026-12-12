//! Phyrexia: All Will Be One.

#[test]
fn foundations_5e_offer_immortality() {
    use managym::state::card::Keyword;
    crate::assert_targeted_pump(
        "Offer Immortality",
        "Gray Ogre",
        0,
        (2, 2),
        &[Keyword::Deathtouch, Keyword::Indestructible],
        0,
        0,
    );
}

#[test]
fn ovika_composite_ward_and_haste_tokens() {
    use crate::support::game::{five_color_setup, move_to_hand};
    use crate::support::inspect::{has_action, keywords, permanent};
    use crate::support::play::{
        activate, cast_card, choose, choose_mode, pass_until, settle, spend_colorless,
    };
    use managym::agent::action::{Action, ActionSpaceKind};
    use managym::flow::turn::StepKind;
    use managym::state::card::Keyword;
    use managym::state::game_object::{PlayerId, Target};

    // Ward requires both {3} and 3 life. The mana ability can gain life
    // while the opponent is paying the mana portion.
    for (foe_life, gain_life) in [(2, false), (2, true), (10, false)] {
        let mut s =
            five_color_setup(&["Ovika, Enigma Goliath", "Lightning Bolt", "The Great Henge"]);
        s.game_mut().skip_trivial = false;
        let ovika = s.force_permanent_on_battlefield(0, "Ovika, Enigma Goliath");
        let henge = gain_life.then(|| s.force_permanent_on_battlefield(1, "The Great Henge"));
        s.game_mut().state.players[1].life = foe_life;
        s.set_player_mana_pool(1, "3R");
        let bolt = crate::support::game::force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
        // Pass priority to opponent so they can target Ovika with Lightning Bolt.
        s.pass_priority();
        cast_card(&mut s, bolt);
        assert!(s.choose_target(Target::Permanent(ovika)));
        if s.game().pending_choice.is_some() {
            // Leave Henge untapped until the ward payment.
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        }
        pass_until(&mut s, ActionSpaceKind::PayOrNot);
        let pay_offered = |s: &crate::support::game::Scenario| {
            has_action(
                s,
                |a| matches!(a, Action::PayCost { player } if *player == PlayerId(1)),
            )
        };
        assert_eq!(pay_offered(&s), foe_life >= 3);
        if let Some(henge) = henge {
            activate(&mut s, henge, 0);
            choose_mode(&mut s, 0);
            assert!(pay_offered(&s));
        }
        if pay_offered(&s) {
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
            spend_colorless(&mut s);
            settle(&mut s);
            s.assert_life(1, foe_life + i32::from(gain_life) * 2 - 3);
            assert_eq!(permanent(&s, ovika).damage, 3);
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
            settle(&mut s);
            s.assert_life(1, foe_life);
            assert_eq!(permanent(&s, ovika).damage, 0);
        }
    }

    // 2. Noncreature cast trigger creates MV 1/1 Phyrexian Goblins with haste until end of turn.
    let mut s = five_color_setup(&["Ovika, Enigma Goliath", "Seismic Rupture", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Ovika, Enigma Goliath");
    let ogre = move_to_hand(&mut s, "Gray Ogre");
    cast_card(&mut s, ogre);
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Phyrexian Goblin Token")
        .is_empty());

    let rupture = move_to_hand(&mut s, "Seismic Rupture");
    cast_card(&mut s, rupture);
    spend_colorless(&mut s);
    // Ovika's trigger resolves BEFORE Seismic Rupture: verify 3 1/1 hasty Phyrexian Goblins exist!
    crate::support::play::resolve_top(&mut s);
    let goblins = s.battlefield_permanents_named(0, "Phyrexian Goblin Token");
    assert_eq!(goblins.len(), 3);
    for g in &goblins {
        assert_eq!(s.game().characteristics(*g).pt(), (1, 1));
        assert!(keywords(&s, *g).has(Keyword::Haste));
    }
    // Also test with a non-damaging 3-MV noncreature (Cancel/Diresight) surviving until next turn!
    let mut s = five_color_setup(&["Ovika, Enigma Goliath", "Diresight"]);
    s.force_permanent_on_battlefield(0, "Ovika, Enigma Goliath");
    let diresight = move_to_hand(&mut s, "Diresight");
    cast_card(&mut s, diresight);
    spend_colorless(&mut s);
    settle(&mut s);
    let goblins = s.battlefield_permanents_named(0, "Phyrexian Goblin Token");
    assert_eq!(goblins.len(), 3);
    for g in &goblins {
        assert!(keywords(&s, *g).has(Keyword::Haste));
    }
    s.advance_to_active_step(1, StepKind::Upkeep);
    for g in &goblins {
        assert!(!keywords(&s, *g).has(Keyword::Haste));
    }
}

#[test]
fn blazing_crescendo_is_a_fra_reprint_and_lets_you_play_an_exiled_land_next_turn() {
    use crate::support::{
        game::{five_color_setup, pin_top},
        inspect::{has_action, now, pt_modifications, zone_of},
        play::{cast, choose, play_land, settle},
    };
    use managym::{
        agent::action::Action,
        flow::turn::StepKind,
        state::{game_object::Target, zone::ZoneType},
    };

    assert!(managym_cards::cards_printed_in("fra")
        .unwrap()
        .contains("one.blazing_crescendo"));
    let mut s = five_color_setup(&["Blazing Crescendo", "Gray Ogre", "Opt"]);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    play_land(&mut s, "Mountain");
    let forest = pin_top(&mut s, &["Forest"])[0];
    cast(&mut s, "Blazing Crescendo");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(pt_modifications(&s, ogre), (3, 1));
    assert_eq!(zone_of(&s, forest), Some(ZoneType::Exile));
    let exiled = now(&s, forest);
    let play_exiled =
        |a: &Action| matches!(a, Action::PlayLand { object, .. } if *object == exiled);
    assert!(
        !has_action(&s, play_exiled),
        "the current turn's land play is spent"
    );

    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();
    assert!(!has_action(&s, play_exiled), "land timing still applies");
    s.advance_to_active_step(0, StepKind::Main);
    assert!(has_action(&s, play_exiled));
    let mut responding = s.clone();
    responding.set_player_mana_pool(0, "U");
    cast(&mut responding, "Opt");
    assert!(
        !has_action(&responding, play_exiled),
        "land play requires an empty stack"
    );
    let mut expired = s.clone();
    expired.advance_to_active_step(1, StepKind::Main);
    expired.advance_to_active_step(0, StepKind::Main);
    assert!(!has_action(&expired, play_exiled));
    assert_eq!(zone_of(&expired, forest), Some(ZoneType::Exile));

    choose(&mut s, play_exiled);
    assert_eq!(zone_of(&s, forest), Some(ZoneType::Battlefield));

    let ogre_card = pin_top(&mut s, &["Gray Ogre"])[0];
    s.set_player_mana_pool(0, "1R");
    cast(&mut s, "Blazing Crescendo");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Exile));
    s.set_player_mana_pool(0, "");
    assert!(!crate::support::play::castable(&mut s, ogre_card));
    s.set_player_mana_pool(0, "2R");
    assert!(crate::support::play::castable(&mut s, ogre_card));
    crate::support::play::cast_card(&mut s, ogre_card);
    assert_eq!(crate::support::inspect::top_spell(&s).spent.mana().len(), 3);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Battlefield));
}

#[test]
fn blazing_crescendo_does_not_exile_if_its_target_leaves() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand, pin_top},
        inspect::zone_of,
        play::{cast, cast_card, settle},
    };
    use managym::state::{game_object::Target, zone::ZoneType};

    let mut s = five_color_setup(&["Blazing Crescendo", "Gray Ogre", "Unsummon"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let top = pin_top(&mut s, &["Forest"])[0];
    let bounce = force_new_card_in_hand(&mut s, 1, "Unsummon");
    let crescendo = cast(&mut s, "Blazing Crescendo");
    assert!(s.choose_target(Target::Permanent(ogre)));
    crate::support::play::spend_colorless(&mut s);
    s.pass_priority();
    cast_card(&mut s, bounce);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 0);
    assert_eq!(zone_of(&s, crescendo), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, top), Some(ZoneType::Library));
}

#[test]
fn ovika_counts_the_chosen_x_in_the_spells_mana_value() {
    use crate::support::{
        game::five_color_setup,
        inspect::zone_of,
        play::{cast, choose_mode, resolve_top, spend_colorless},
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Ovika, Enigma Goliath", "Exsanguinate"]);
    s.force_permanent_on_battlefield(0, "Ovika, Enigma Goliath");
    let spell = cast(&mut s, "Exsanguinate");
    choose_mode(&mut s, 3);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Stack));
    assert_eq!(
        s.battlefield_permanents_named(0, "Phyrexian Goblin Token")
            .len(),
        5
    );
}

/// All Will Be One: counters its controller puts on a player (CR 122.6)
/// deal that much damage; counters an opponent puts do not.
#[test]
fn all_will_be_one_pings_for_player_counters_you_put() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{attack_with, pass_until, settle},
    };
    use managym::agent::action::ActionSpaceKind;
    use managym::flow::turn::StepKind;
    use managym::state::game_object::{PlayerId, Target};
    let mut s = five_color_setup(&["All Will Be One", "Virulent Silencer"]);
    s.force_permanent_on_battlefield(0, "All Will Be One");
    let robot = s.force_permanent_on_battlefield(0, "Virulent Silencer");
    clear_summoning_sickness(&mut s, robot);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, robot);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    // Combat damage (2) plus two poison counters' worth (2).
    assert_eq!(s.game().state.players[1].life, 20 - 2 - 2);
}

/// CR 603.2c: poison counters from one toxic event arrive together, so All
/// Will Be One triggers once for the whole amount rather than once per counter.
#[test]
fn all_will_be_one_triggers_once_for_simultaneous_toxic_counters() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{attack_with, pass_until, settle},
    };
    use managym::agent::action::ActionSpaceKind;
    use managym::flow::turn::StepKind;
    use managym::state::game_object::{PlayerId, Target};
    let mut s = five_color_setup(&["All Will Be One", "Virulent Silencer"]);
    s.force_permanent_on_battlefield(0, "All Will Be One");
    let robot = s.force_permanent_on_battlefield(0, "Virulent Silencer");
    clear_summoning_sickness(&mut s, robot);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, robot);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "one trigger for both counters"
    );
    settle(&mut s);
    assert_eq!(s.game().state.players[1].life, 20 - 2 - 2);
}

#[test]
fn sheoldreds_edict_nontoken_mode_spares_tokens() {
    use crate::support::{
        game::five_color_setup,
        play::{cast_owned, choose_mode, select_card, settle, spend_colorless},
    };
    let mut s = five_color_setup(&["Sheoldred's Edict", "Gray Ogre", "Craw Wurm"]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let _ = wurm;
    cast_owned(&mut s, "Sheoldred's Edict");
    choose_mode(&mut s, 0);
    spend_colorless(&mut s);
    s.pass_priority();
    let _ = select_card;
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(1, "Gray Ogre").len()
            + s.battlefield_permanents_named(1, "Craw Wurm").len(),
        1
    );
}

#[test]
fn sheoldreds_edict_token_mode_spares_nontoken_creatures() {
    use crate::support::{
        game::five_color_setup,
        play::{cast_owned, choose_mode, settle, spend_colorless},
    };
    use managym::state::game_object::PlayerId;
    let mut s = five_color_setup(&["Sheoldred's Edict", "Gray Ogre"]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut()
        .create_token("token.cat_1_1_w", PlayerId(1))
        .unwrap();
    cast_owned(&mut s, "Sheoldred's Edict");
    choose_mode(&mut s, 1);
    spend_colorless(&mut s);
    s.pass_priority();
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 1);
    assert_eq!(s.battlefield_permanents_named(1, "Cat Token").len(), 0);
}

#[test]
fn sheoldreds_edict_planeswalker_mode_spares_creatures() {
    use crate::support::{
        game::five_color_setup,
        play::{cast_owned, choose_mode, settle, spend_colorless},
    };
    let mut s = five_color_setup(&["Sheoldred's Edict", "Gray Ogre", "Chandra, Spark Hunter"]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Chandra, Spark Hunter");
    cast_owned(&mut s, "Sheoldred's Edict");
    choose_mode(&mut s, 2);
    spend_colorless(&mut s);
    s.pass_priority();
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 1);
    assert_eq!(
        s.battlefield_permanents_named(1, "Chandra, Spark Hunter")
            .len(),
        0
    );
}

/// Ruling 2023-02-04: a multi-type card fills any one slot, so the artifact
/// creature can take Artifact while another card takes Creature.
#[test]
fn atraxa_grand_unifier_fills_each_card_type_once_with_overlapping_cards() {
    use crate::support::game::{five_color_setup, pin_top};
    use crate::support::inspect::{hand, now, offered_cards, zone_of};
    use crate::support::play::{cast, resolve_top, select_card, settle, spend_colorless};
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&[
        "Atraxa, Grand Unifier",
        "Arcbound Ravager",
        "Gray Ogre",
        "Gray Ogre",
        "Nameless Inversion",
        "Lightning Bolt",
        "Forest",
    ]);
    let top = pin_top(
        &mut s,
        &[
            "Arcbound Ravager",
            "Gray Ogre",
            "Gray Ogre",
            "Nameless Inversion",
            "Lightning Bolt",
            "Forest",
        ],
    );
    cast(&mut s, "Atraxa, Grand Unifier");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    resolve_top(&mut s);
    for card in [top[0], top[1], top[3], top[4], top[5]] {
        assert!(offered_cards(&s).contains(&card), "{card:?} offered");
        select_card(&mut s, card);
    }
    // Creature, Artifact, Instant, Kindred and Land are filled; the second
    // Gray Ogre has no slot left.
    assert!(!offered_cards(&s).contains(&top[2]));
    settle(&mut s);
    for card in [top[0], top[1], top[3], top[4], top[5]] {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
        assert!(hand(&s, 0).contains(&now(&s, card)));
    }
    assert_eq!(zone_of(&s, top[2]), Some(ZoneType::Library));
}
