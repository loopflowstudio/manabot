//! Beorn's real combat trigger composes with Kellan's independently resolved upgrades.
use managym::state::ability::DamageKind;
use managym::state::card::TextSwap;
use managym::state::card::{DamageRecipient, DamageSource, DamageTransform, ReplacementEffect};
use managym::state::permission::PlayCost;

use managym::state::permission::{PlayDuration, PlayTerms};

use crate::support::{
    game::five_color_setup,
    inspect::{offered_targets, permanent_named},
    play::{activate, enter_and_settle, pass_until, settle},
};
use managym::state::card::SpellProfile;
use managym::{
    agent::{
        action::ActionSpaceKind, observation::Observation,
        observation_encoder::ObservationEncoderConfig, observation_rows::InputRows,
    },
    flow::turn::StepKind,
    state::{
        card::Keyword,
        game_object::{PlayerId, Target},
        permanent::CounterKind,
    },
};

#[test]
fn beorn_adds_bear_and_keeps_trample_after_kellan_replaces_types() {
    for upgrade_first in [false, true] {
        let mut s = five_color_setup(&["Beorn the Fierce", "Kellan, Planar Trailblazer"]);
        enter_and_settle(&mut s, "Beorn the Fierce");
        enter_and_settle(&mut s, "Kellan, Planar Trailblazer");
        let k = permanent_named(&s, "Kellan, Planar Trailblazer");
        activate(&mut s, k, 0);
        settle(&mut s);
        if upgrade_first {
            activate(&mut s, k, 1);
            settle(&mut s);
        }
        s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(k)));
        settle(&mut s);
        if !upgrade_first {
            s.set_player_mana_pool(0, "2R");
            activate(&mut s, k, 1);
            settle(&mut s);
        }
        let view = s.game().characteristics(k);
        assert_eq!(view.has_subtype("Bear"), upgrade_first);
        assert_eq!(view.pt(), if upgrade_first { (5, 4) } else { (3, 2) });
        assert!(view.keywords.has(Keyword::Trample) && view.keywords.has(Keyword::DoubleStrike));
        assert_eq!(view.triggered_abilities.len(), 1);
        assert_eq!(
            s.game().state.permanents[k]
                .as_ref()
                .unwrap()
                .counter_count(CounterKind::Trample),
            1
        );
        // Clone an actual priority boundary, preserving input and pending offers.
        let fork = s.game().clone();
        let obs = Observation::for_player(s.game(), PlayerId(0));
        let config = ObservationEncoderConfig::default();
        assert_eq!(
            InputRows::read(&obs, &config).unwrap(),
            InputRows::read(&Observation::for_player(&fork, PlayerId(0)), &config).unwrap()
        );
    }
}

#[test]
fn beorn_draws_with_three_bears_and_renews_a_keyword_counter_after_loss() {
    use managym::state::{
        effect::{EffectDuration, Modification},
        zone::ZoneType,
    };
    let mut s = five_color_setup(&["Beorn the Fierce", "Platypus-Bear", "Gray Ogre"]);
    enter_and_settle(&mut s, "Beorn the Fierce");
    let bear = s.force_permanent_on_battlefield(0, "Platypus-Bear");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let hand = s.game().state.zones.size(ZoneType::Hand, PlayerId(0));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(
        s.game().state.zones.size(ZoneType::Hand, PlayerId(0)),
        hand + 2
    );
    assert_eq!(s.game().characteristics(bear).pt(), (4, 5));
    let first = s.game().state.permanents[ogre]
        .as_ref()
        .unwrap()
        .keyword_counter_timestamps[&CounterKind::Trample];
    let affected = s.game().affected_permanent(ogre).unwrap();
    s.game_mut().apply_continuous(
        None,
        PlayerId(0),
        [affected],
        Modification::LoseAllAbilities,
        EffectDuration::Indefinite,
    );
    assert!(!s
        .game()
        .characteristics(ogre)
        .keywords
        .has(Keyword::Trample));
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let p = s.game().state.permanents[ogre].as_ref().unwrap();
    assert_eq!(p.counter_count(CounterKind::Trample), 2);
    assert!(p.keyword_counter_timestamps[&CounterKind::Trample] > first);
    assert!(s
        .game()
        .characteristics(ogre)
        .keywords
        .has(Keyword::Trample));
}

#[test]
fn beorn_keeps_the_target_a_bear_after_beorn_leaves_and_cleanup() {
    use crate::support::play::move_and_settle;
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Beorn the Fierce", "Gray Ogre"]);
    let beorn = s.force_permanent_on_battlefield(0, "Beorn the Fierce");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(!s.game().characteristics(ogre).has_subtype("Bear"));
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 4));

    let source = s.game().permanent_object(beorn).unwrap();
    move_and_settle(&mut s, source, ZoneType::Graveyard);
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
    assert!(s.game().characteristics(ogre).has_subtype("Bear"));
    s.advance_to_active_step(1, StepKind::Main);
    let view = s.game().characteristics(ogre);
    assert!(view.has_subtype("Bear") && view.has_subtype("Ogre"));
}

fn assert_cast_price(s: &crate::support::game::Scenario, spent: &str, mana_value: u8) {
    use crate::support::inspect::top_spell;
    use managym::state::mana::Mana;

    let spell = top_spell(s);
    assert_eq!(spell.spent.amounts(), Mana::parse(spent).mana);
    assert_eq!(
        s.game().state[spell.object].mana_value_with_x(spell.x),
        mana_value
    );
}

fn grant_alternative_cast(
    s: &mut crate::support::game::Scenario,
    object: managym::state::game_object::ObjectId,
    cost: &str,
) {
    use managym::{flow::cast_permission::PlayGrant, state::mana::ManaCost};

    s.game_mut().state.cast_permissions.grant(PlayGrant::new(
        object,
        PlayerId(0),
        PlayDuration::WhileInZone,
        PlayTerms {
            cost: PlayCost::Mana(ManaCost::parse(cost)),
            ..Default::default()
        },
    ));
}

#[test]
fn bilbo_reduces_the_taxed_alternative_cost_only_outside_the_hand() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_from_library},
        play::{cast_card, castable},
    };
    use managym::state::{player::ManaPayment, zone::ZoneType};

    let mut s = five_color_unfunded_setup(&[
        "Bilbo, Thief in the Night",
        "Thalia, Guardian of Thraben",
        "Lightning Bolt",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "Bilbo, Thief in the Night");
    s.force_permanent_on_battlefield(1, "Thalia, Guardian of Thraben");
    let hand = move_from_library(&mut s, 0, "Lightning Bolt", ZoneType::Hand);
    let exile = move_from_library(&mut s, 0, "Lightning Bolt", ZoneType::Exile);
    grant_alternative_cast(&mut s, exile, "{U}");

    s.set_player_mana_pool(0, "R");
    assert!(
        !castable(&mut s, hand),
        "the hand cast still owes Thalia's tax"
    );
    assert!(
        !castable(&mut s, exile),
        "the exile cast still owes blue mana"
    );
    s.set_player_mana_pool(0, "U");
    cast_card(&mut s, exile);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert_cast_price(&s, "U", 1);
    settle(&mut s);

    s.set_player_mana_pool(0, "1R");
    cast_card(&mut s, hand);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert_cast_price(&s, "1R", 1);
}

#[test]
fn bilbo_graveyard_adventure_replacement_owns_the_exile_permission() {
    use crate::support::{
        game::{force_lands, move_card, move_from_library},
        inspect::{can_cast, card_of, now, offer_labels, zone_of},
        play::{attack_with, cast_profile, choose, fork_choosing, fork_stepping},
    };
    use managym::{agent::action::Action, state::zone::ZoneType};
    let mut s = five_color_setup(&[
        "Bilbo, Thief in the Night",
        "Smaug, the Great Calamity",
        "Gray Ogre",
        "Counterspell",
        "Lightning Bolt",
    ]);
    let bilbo = s
        .game_mut()
        .scenario_force_battlefield(PlayerId(0), "Bilbo, Thief in the Night", true)
        .unwrap();
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let target = card_of(&s, ogre);
    let smaug = move_from_library(&mut s, 0, "Smaug, the Great Calamity", ZoneType::Graveyard);
    let counter = move_from_library(&mut s, 1, "Counterspell", ZoneType::Hand);
    let bolt = move_from_library(&mut s, 1, "Lightning Bolt", ZoneType::Hand);
    force_lands(&mut s, 1, "Mountain", 1);
    // Exactly four mana pays for the reduced Spew Flame.
    force_lands(&mut s, 0, "Mountain", 4);
    force_lands(&mut s, 1, "Island", 2);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, bilbo);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    choose(
        &mut s,
        |a| matches!(a, Action::CastSpell {profile: SpellProfile::Adventure, object,..} if *object==smaug),
    );
    assert!(s.choose_target(Target::Permanent(ogre)));
    s.pass_priority();
    assert_eq!(crate::support::inspect::top_spell(&s).spent.mana().len(), 4);
    let mut lost_target = fork_choosing(
        &s,
        |a| matches!(a, Action::CastSpell {object,..} if *object == bolt),
    );
    assert!(lost_target.choose_target(Target::Permanent(ogre)));
    settle(&mut lost_target);
    assert_eq!(zone_of(&lost_target, target), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&lost_target, smaug), Some(ZoneType::Exile));
    let mut countered = fork_choosing(
        &s,
        |a| matches!(a,Action::CastSpell {object,..} if *object == counter),
    );
    let spell = now(&countered, smaug);
    assert!(countered.choose_target(Target::StackSpell(spell)));
    settle(&mut countered);
    assert_eq!(zone_of(&countered, smaug), Some(ZoneType::Exile));
    assert_eq!(zone_of(&countered, target), Some(ZoneType::Battlefield));

    for branch in [&mut lost_target, &mut countered] {
        branch.advance_to_active_step(0, StepKind::PostcombatMain);
        branch.set_player_mana_pool(0, "5RR");
        branch.game_mut().scenario_refresh_priority().unwrap();
        assert!(!can_cast(branch, smaug));
    }

    s.pass_priority();
    pass_until(&mut s, ActionSpaceKind::Modal);
    assert_eq!(
        offer_labels(&s),
        [
            "Spew Flame: Exile on Adventure",
            "Spew Flame: Exile instead"
        ]
    );
    for (index, label) in offer_labels(&s).iter().enumerate() {
        let grants = label.contains("on Adventure");
        let mut branch = fork_stepping(&s, index);
        settle(&mut branch);
        assert_eq!(zone_of(&branch, target), Some(ZoneType::Graveyard));
        assert_eq!(zone_of(&branch, smaug), Some(ZoneType::Exile));
        branch.advance_to_active_step(0, StepKind::PostcombatMain);
        branch.set_player_mana_pool(0, "5RR");
        branch.game_mut().scenario_refresh_priority().unwrap();
        assert_eq!(can_cast(&branch, smaug), grants);
        if grants {
            let mut permanent_cast = branch.clone();
            cast_profile(&mut permanent_cast, smaug, SpellProfile::Front);
            settle(&mut permanent_cast);
            assert_eq!(zone_of(&permanent_cast, smaug), Some(ZoneType::Battlefield));
        }
        move_card(&mut branch, smaug, ZoneType::Graveyard);
        move_card(&mut branch, smaug, ZoneType::Exile);
        branch.game_mut().scenario_refresh_priority().unwrap();
        assert!(!can_cast(&branch, smaug));
    }
}

/// A paid resolution offer previews its payment whichever profile it casts:
/// the front-face Bolt (a card selection) and the Adventure Spew Flame.
#[test]
fn bilbo_previews_front_face_and_adventure_graveyard_casts_alike() {
    use crate::support::{
        game::{force_lands, move_from_library},
        play::attack_with,
    };
    use managym::{agent::action::Action, state::zone::ZoneType};
    let mut s = five_color_setup(&[
        "Bilbo, Thief in the Night",
        "Smaug, the Great Calamity",
        "Lightning Bolt",
    ]);
    let bilbo = s
        .game_mut()
        .scenario_force_battlefield(PlayerId(0), "Bilbo, Thief in the Night", true)
        .unwrap();
    let smaug = move_from_library(&mut s, 0, "Smaug, the Great Calamity", ZoneType::Graveyard);
    let bolt = move_from_library(&mut s, 0, "Lightning Bolt", ZoneType::Graveyard);
    force_lands(&mut s, 0, "Mountain", 4);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, bilbo);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let frame = s.game().semantic_decision_frame().unwrap();
    let preview = |offered: &dyn Fn(&Action) -> bool| {
        let index = s.action_space().actions.iter().position(offered).unwrap();
        let preview = s
            .game()
            .payment_preview(PlayerId(0), frame.revision, &frame.fingerprint, index)
            .unwrap();
        serde_json::to_value(&preview).unwrap()
    };
    let front = preview(&|a| matches!(a, Action::SelectCard { object, .. } if *object == bolt));
    let adventure = preview(
        &|a| matches!(a, Action::CastSpell { object, profile: SpellProfile::Adventure, .. } if *object == smaug),
    );
    assert_eq!(front["state"], adventure["state"], "{front} {adventure}");
    assert_eq!(front["cost"], "{R}", "{front}");
    assert!(adventure["cost"].is_string(), "{adventure}");
    assert_eq!(front["sources"].as_array().unwrap().len(), 1, "{front}");
}

#[test]
fn spew_flame_cost_reductions_read_the_sorcery_profile() {
    use crate::support::{game::move_from_library, inspect::can_cast};
    use managym::state::zone::ZoneType;
    let name = "Smaug, the Great Calamity";
    for (reducer, eligible) in [("Mocking Sprite", true), ("Dragonlord's Servant", false)] {
        let mut game = five_color_setup(&[name, reducer]);
        game.force_permanent_on_battlefield(0, reducer);
        let smaug = move_from_library(&mut game, 0, name, ZoneType::Hand);
        game.set_player_mana_pool(0, "3R");
        game.game_mut().scenario_refresh_priority().unwrap();
        assert_eq!(can_cast(&game, smaug), eligible, "{reducer}");
    }
}

#[test]
fn overlapping_grants_price_each_smaug_profile() {
    use crate::support::game::{five_color_unfunded_setup, move_from_library};
    use managym::{
        flow::cast_permission::PlayGrant,
        state::{mana::ManaCost, zone::ZoneType},
    };

    let name = "Smaug, the Great Calamity";
    let mut s = five_color_unfunded_setup(&[name, "Gray Ogre"]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = move_from_library(&mut s, 0, name, ZoneType::Exile);
    for cost in [None, Some(ManaCost::default())] {
        s.game_mut().state.cast_permissions.grant(PlayGrant::new(
            card,
            PlayerId(0),
            PlayDuration::WhileInZone,
            PlayTerms {
                cost: cost.map_or(PlayCost::Normal, PlayCost::Mana),
                ..PlayTerms::default()
            },
        ));
    }
    s.set_player_mana_pool(0, "5RR");
    s.game_mut().scenario_refresh_priority().unwrap();
    let obs = Observation::for_player(s.game(), PlayerId(0));
    let mut prices: Vec<_> = obs
        .action_space
        .actions
        .iter()
        .filter_map(|offer| Some((offer.spell_profile, offer.route_mana_value?)))
        .collect();
    prices.sort_unstable();
    assert_eq!(prices, [(0, 0), (0, 7), (1, 0), (1, 5)]);
}

/// Mid-announcement projections name the selected Adventure, not its card,
/// and keep the private announcement from the opponent.
#[test]
fn spew_flame_announcement_names_the_adventure() {
    use crate::support::{game::move_from_library, play::choose};
    use managym::{agent::action::Action, state::zone::ZoneType};
    let mut s = five_color_setup(&["Smaug, the Great Calamity", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let smaug = move_from_library(&mut s, 0, "Smaug, the Great Calamity", ZoneType::Hand);
    s.set_player_mana_pool(0, "4R");
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(
        &mut s,
        |a| matches!(a, Action::CastSpell { object, profile: SpellProfile::Adventure, .. } if *object == smaug),
    );
    let context = s.game().decision_context(PlayerId(0)).unwrap();
    assert_eq!(context.stage, "targets");
    assert_eq!(context.announcing.as_deref(), Some("spell"));
    assert_eq!(context.source.0.unwrap().label, "Spew Flame");
    let frames = s.game().continuation_frames(PlayerId(0));
    let announcement = frames.iter().find(|frame| frame.kind == 4).unwrap();
    assert_eq!(announcement.spell_profile, 1);
    assert!(s
        .game()
        .decision_context(PlayerId(1))
        .unwrap()
        .source
        .0
        .is_none());
    assert!(s
        .game()
        .continuation_frames(PlayerId(1))
        .iter()
        .all(|frame| frame.spell_profile == 0));
    assert!(s.choose_target(Target::Permanent(ogre)));
    let obs = Observation::for_player(s.game(), PlayerId(0));
    assert_eq!(
        obs.stack_objects[0].spell.as_ref().unwrap().name,
        "Spew Flame"
    );
}

#[test]
fn concerted_care_protects_a_controlled_target_then_bofur_has_lifelink() {
    use crate::support::{
        game::move_from_library,
        inspect::{keywords, permanent_of},
        play::cast_profile,
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Bofur, Reliable Guardian", "Gray Ogre"]);
    let ally = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let bofur = move_from_library(&mut s, 0, "Bofur, Reliable Guardian", ZoneType::Hand);
    cast_profile(&mut s, bofur, SpellProfile::Adventure);
    assert!(!s.choose_target(Target::Permanent(enemy)));
    assert!(s.choose_target(Target::Permanent(ally)));
    settle(&mut s);
    for keyword in [Keyword::Hexproof, Keyword::Indestructible] {
        assert!(keywords(&s, ally).has(keyword));
    }
    cast_profile(&mut s, bofur, SpellProfile::Front);
    settle(&mut s);
    assert!(keywords(&s, permanent_of(&s, bofur).unwrap()).has(Keyword::Lifelink));
}

#[test]
fn gaze_in_wonder_accepts_one_or_two_distinct_creatures() {
    use crate::support::{
        game::move_from_library,
        inspect::{keywords, permanent_of, tapped},
        play::{cast_profile, choose},
    };
    use managym::{agent::action::Action, state::zone::ZoneType};
    let mut s = five_color_setup(&["Velvetwing Butterflies", "Gray Ogre"]);
    let ogres = [0, 1].map(|seat| s.force_permanent_on_battlefield(seat, "Gray Ogre"));
    let card = move_from_library(&mut s, 0, "Velvetwing Butterflies", ZoneType::Hand);
    cast_profile(&mut s, card, SpellProfile::Adventure);
    assert!(s.choose_target(Target::Permanent(ogres[0])));
    for both in [false, true] {
        let mut branch = s.clone();
        assert!(!branch.choose_target(Target::Permanent(ogres[0])));
        if both {
            assert!(branch.choose_target(Target::Permanent(ogres[1])));
        } else {
            choose(&mut branch, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut branch);
        assert!(tapped(&branch, ogres[0]));
        assert_eq!(tapped(&branch, ogres[1]), both);
        cast_profile(&mut branch, card, SpellProfile::Front);
        settle(&mut branch);
        assert!(keywords(&branch, permanent_of(&branch, card).unwrap()).has(Keyword::Flying));
    }
}

#[test]
fn take_a_glance_scries_two_before_bilbo_draws_on_entry() {
    use crate::support::{
        game::move_from_library,
        inspect::hand,
        play::{cast_profile, resolve_top},
    };
    use managym::{agent::action::Action, state::zone::ZoneType};
    let mut s = five_color_setup(&["Bilbo Baggins, Burglar"]);
    let card = move_from_library(&mut s, 0, "Bilbo Baggins, Burglar", ZoneType::Hand);
    cast_profile(&mut s, card, SpellProfile::Adventure);
    resolve_top(&mut s);
    let seen: std::collections::HashSet<_> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::ScryCard { object, .. } => Some(*object),
            _ => None,
        })
        .collect();
    assert_eq!(seen.len(), 2);
    settle(&mut s);
    cast_profile(&mut s, card, SpellProfile::Front);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 1);
}

#[test]
fn gone_fishing_returns_both_controlled_objects_as_new_appearances() {
    use crate::support::{
        game::move_from_library,
        inspect::{card_of, permanent_of},
        play::cast_profile,
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Lake-town Mariners", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let land = s.force_permanent_on_battlefield(0, "Island");
    let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let token = s
        .game_mut()
        .create_token("token.knight_3_3_w", PlayerId(0))
        .unwrap();
    let token_card = card_of(&s, token);
    let old = [ogre, land].map(|p| card_of(&s, p));
    let card = move_from_library(&mut s, 0, "Lake-town Mariners", ZoneType::Hand);
    cast_profile(&mut s, card, SpellProfile::Adventure);
    assert!(!s.choose_target(Target::Permanent(enemy)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(!s.choose_target(Target::Permanent(ogre)));

    let mut flicker_token = s.clone();
    assert!(flicker_token.choose_target(Target::Permanent(token)));
    settle(&mut flicker_token);
    assert!(permanent_of(&flicker_token, token_card).is_none());
    assert!(flicker_token
        .battlefield_permanents_named(0, "Knight Token")
        .is_empty());

    assert!(s.choose_target(Target::Permanent(land)));
    settle(&mut s);
    for id in old {
        assert_ne!(card_of(&s, permanent_of(&s, id).unwrap()), id);
    }
    cast_profile(&mut s, card, SpellProfile::Front);
    settle(&mut s);
    let id = permanent_of(&s, card).unwrap();
    let c = &s.game().state[card_of(&s, id)];
    assert!(c.keywords.has(Keyword::Vigilance));
    assert_eq!(c.ward().unwrap().mana().unwrap().mana_value, 2);
}

#[test]
fn meager_meal_separates_the_optional_creature_and_required_player() {
    use crate::support::{
        game::move_from_library,
        inspect::{counters, keywords, permanent_of},
        play::{cast_profile, choose},
    };
    use managym::{agent::action::Action, state::zone::ZoneType};
    let mut root = five_color_setup(&["Gollum, Silent Slinker", "Gray Ogre"]);
    let ogre = root.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = move_from_library(&mut root, 0, "Gollum, Silent Slinker", ZoneType::Hand);
    cast_profile(&mut root, card, SpellProfile::Adventure);
    for with_counter in [false, true] {
        let mut s = root.clone();
        if with_counter {
            assert!(s.choose_target(Target::Permanent(ogre)));
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        settle(&mut s);
        assert_eq!(counters(&s, ogre), i32::from(with_counter));
        assert_eq!(s.life(1), 22);
        cast_profile(&mut s, card, SpellProfile::Front);
        settle(&mut s);
        assert!(keywords(&s, permanent_of(&s, card).unwrap()).has(Keyword::Menace));
    }
}

#[test]
fn easy_pickings_hits_opposing_creatures_and_gloin_adds_first_main_mana() {
    use crate::support::{
        game::move_from_library,
        inspect::{card_of, zone_of},
        play::cast_profile,
    };
    use managym::{
        flow::turn::StepKind,
        state::{mana::Mana, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Glóin the Mighty", "Savannah Lions"]);
    let own = s.force_permanent_on_battlefield(0, "Savannah Lions");
    let theirs = s.force_permanent_on_battlefield(1, "Savannah Lions");
    let own = card_of(&s, own);
    let theirs = card_of(&s, theirs);
    let card = move_from_library(&mut s, 0, "Glóin the Mighty", ZoneType::Hand);
    cast_profile(&mut s, card, SpellProfile::Adventure);
    settle(&mut s);
    assert_eq!(zone_of(&s, own), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, theirs), Some(ZoneType::Graveyard));
    cast_profile(&mut s, card, SpellProfile::Front);
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().state.players[1].mana_pool.total(), 0);
    s.advance_to_active_step(0, StepKind::Main);
    settle(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("RR"));
}

#[test]
fn arkenstone_searches_for_a_legend_then_pumps_and_draws() {
    use crate::support::{
        game::move_from_library,
        inspect::{hand, offered_cards},
        play::{cast_profile, resolve_top, select_card},
    };
    use managym::{flow::turn::StepKind, state::zone::ZoneType};
    let mut s = five_color_setup(&["The Arkenstone", "Bilbo Baggins, Burglar", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = move_from_library(&mut s, 0, "The Arkenstone", ZoneType::Hand);
    cast_profile(&mut s, card, SpellProfile::Adventure);
    resolve_top(&mut s);
    let choices = offered_cards(&s);
    assert!(!choices.is_empty());
    assert!(choices
        .iter()
        .all(|&id| s.game().state[id].name == "Bilbo Baggins, Burglar"));
    select_card(&mut s, choices[0]);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 1);
    cast_profile(&mut s, card, SpellProfile::Front);
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 3));
    assert_eq!(s.game().characteristics(enemy).pt(), (2, 2));
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 2);
}

#[test]
fn till_and_tend_stacks_land_plays_for_its_caster_until_cleanup() {
    use crate::support::{
        game::move_from_library,
        inspect::{keywords, permanent_of},
        play::{cast_profile, choose},
    };
    use managym::{agent::action::Action, state::zone::ZoneType};
    let mut s = five_color_setup(&["Beorn, Reluctant Host"]);
    let lands: Vec<_> = (0..4)
        .map(|_| move_from_library(&mut s, 0, "Forest", ZoneType::Hand))
        .collect();
    let first = move_from_library(&mut s, 0, "Beorn, Reluctant Host", ZoneType::Hand);
    let second = move_from_library(&mut s, 0, "Beorn, Reluctant Host", ZoneType::Hand);
    for card in [first, second] {
        cast_profile(&mut s, card, SpellProfile::Adventure);
        settle(&mut s);
    }
    for land in &lands[..3] {
        choose(
            &mut s,
            |a| matches!(a,Action::PlayLand{object,..} if object==land),
        );
    }
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::PlayLand { .. })));
    cast_profile(&mut s, first, SpellProfile::Front);
    settle(&mut s);
    assert!(keywords(&s, permanent_of(&s, first).unwrap()).has(Keyword::Trample));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(
        s.game()
            .player_effects(PlayerId(0))
            .filter(|effect| effect.modification
                == managym::state::effect::Modification::AdditionalLandPlay)
            .count(),
        0
    );
}

#[test]
fn speak_secrets_must_take_a_milled_spell_and_the_bird_tracks_threshold() {
    use crate::support::{
        game::{move_card, move_from_library, pin_top},
        inspect::{hand, now, offered_cards, permanent_of},
        play::{cast_profile, resolve_top, select_card},
    };
    use managym::{agent::action::Action, state::zone::ZoneType};
    let mut s = five_color_setup(&[
        "Most Decrepit Old Bird",
        "Think Twice",
        "Counterspell",
        "Gray Ogre",
    ]);
    let bird = move_from_library(&mut s, 0, "Most Decrepit Old Bird", ZoneType::Hand);
    let mill = pin_top(
        &mut s,
        &["Island", "Think Twice", "Counterspell", "Gray Ogre"],
    );
    s.set_player_mana_pool(0, "1UU");
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    cast_profile(&mut s, bird, SpellProfile::Adventure);
    resolve_top(&mut s);
    let choices = offered_cards(&s);
    assert_eq!(choices.len(), 2);
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::Decline { .. })));
    for index in [1, 2] {
        let mut branch = s.clone();
        let chosen = now(&branch, mill[index]);
        assert!(choices.contains(&chosen));
        select_card(&mut branch, chosen);
        settle(&mut branch);
        assert_eq!(hand(&branch, 0), [now(&branch, chosen)]);
    }
    select_card(&mut s, choices[0]);
    settle(&mut s);
    s.set_player_mana_pool(0, "U");
    cast_profile(&mut s, bird, SpellProfile::Front);
    settle(&mut s);
    let permanent = permanent_of(&s, bird).unwrap();
    assert_eq!(s.game().characteristics(permanent).pt(), (1, 1));
    for _ in 0..3 {
        move_from_library(&mut s, 0, "Forest", ZoneType::Graveyard);
    }
    assert_eq!(s.game().characteristics(permanent).pt(), (1, 1));
    let seventh = move_from_library(&mut s, 0, "Forest", ZoneType::Graveyard);
    assert_eq!(s.game().characteristics(permanent).pt(), (2, 2));
    move_card(&mut s, seventh, ZoneType::Exile);
    assert_eq!(s.game().characteristics(permanent).pt(), (1, 1));
}

#[test]
fn silvan_rally_takes_up_to_two_milled_lands_and_thranduil_buffs_the_elf() {
    use crate::support::{
        game::{move_from_library, pin_top},
        inspect::{hand, offered_cards, permanent_of},
        play::{cast_profile, choose, play_land, resolve_top, select_card},
    };
    use managym::{agent::action::Action, state::zone::ZoneType};
    let mut s = five_color_setup(&["Thranduil, Sindarin Liege", "Gray Ogre"]);
    let ruler = move_from_library(&mut s, 0, "Thranduil, Sindarin Liege", ZoneType::Hand);
    pin_top(&mut s, &["Gray Ogre", "Mountain", "Forest", "Island"]);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    cast_profile(&mut s, ruler, SpellProfile::Adventure);
    resolve_top(&mut s);
    let choices = offered_cards(&s);
    assert_eq!(choices.len(), 3);
    for count in 0..=2 {
        let mut branch = s.clone();
        for id in choices.iter().take(count) {
            select_card(&mut branch, *id);
        }
        if count < 2 {
            choose(&mut branch, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut branch);
        assert_eq!(hand(&branch, 0).len(), count);
        cast_profile(&mut branch, ruler, SpellProfile::Front);
        settle(&mut branch);
        play_land(&mut branch, "Forest");
        settle(&mut branch);
        let elf = branch.battlefield_permanents_named(0, "Elf Token")[0];
        assert_eq!(branch.game().characteristics(elf).pt(), (2, 2));
        assert_eq!(
            branch
                .game()
                .characteristics(permanent_of(&branch, ruler).unwrap())
                .pt(),
            (2, 3)
        );
    }
}

#[test]
fn allure_sacrifices_before_drawing_and_my_precious_charges_both_equip_costs() {
    use crate::support::{
        game::move_from_library,
        inspect::{card_of, hand, keywords, permanent_of, zone_of},
        play::{cast_profile, select_card},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["My Precious", "Gray Ogre"]);
    let equipment = move_from_library(&mut s, 0, "My Precious", ZoneType::Hand);
    let first = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let second = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let sacrifice = card_of(&s, first);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    cast_profile(&mut s, equipment, SpellProfile::Adventure);
    select_card(&mut s, sacrifice);
    assert_eq!(zone_of(&s, sacrifice), Some(ZoneType::Graveyard));
    assert!(hand(&s, 0).is_empty());
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 2);
    cast_profile(&mut s, equipment, SpellProfile::Front);
    settle(&mut s);
    let id = permanent_of(&s, equipment).unwrap();
    s.set_player_mana_pool(0, "2");
    activate(&mut s, id, 0);
    assert!(s.choose_target(Target::Permanent(second)));
    assert_eq!(s.life(0), 18);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    settle(&mut s);
    assert!(keywords(&s, second).has(Keyword::Hexproof));
    assert!(Observation::for_player(s.game(), PlayerId(0))
        .agent_permanents
        .iter()
        .any(|p| p.cant_be_blocked_this_turn));
}

#[test]
fn glamdring_reduces_a_taxed_bolt_before_the_opponent_can_remove_its_bearer() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_from_library},
        inspect::zone_of,
        play::{cast_card, castable, tap_for_mana},
    };
    use managym::{
        agent::action::Action,
        state::{player::ManaPayment, zone::ZoneType},
    };

    let mut s = five_color_unfunded_setup(&[
        "Glamdring, Foe-hammer",
        "Gray Ogre",
        "Thalia, Guardian of Thraben",
        "Lightning Bolt",
        "Unsummon",
    ]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    s.game_mut().skip_trivial = false;
    let glamdring = s.force_permanent_on_battlefield(0, "Glamdring, Foe-hammer");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre_card = crate::support::inspect::card_of(&s, ogre);
    s.set_player_mana_pool(0, "2");
    activate(&mut s, glamdring, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);

    s.force_permanent_on_battlefield(1, "Thalia, Guardian of Thraben");
    let bolt = move_from_library(&mut s, 0, "Lightning Bolt", ZoneType::Hand);
    let unsummon = move_from_library(&mut s, 1, "Unsummon", ZoneType::Hand);
    s.set_player_mana_pool(1, "1U");
    s.set_player_mana_pool(0, "2");
    assert!(!castable(&mut s, bolt));

    s.set_player_mana_pool(0, "");
    let mountain = s.force_permanent_on_battlefield(0, "Mountain");
    s.game_mut()
        .create_token("token.treasure", PlayerId(0))
        .unwrap();
    s.game_mut().mana_payment[0] = ManaPayment::Manual;
    cast_card(&mut s, bolt);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert!(s.action_space().actions.iter().all(|action| !matches!(
        action,
        Action::PassPriority { .. } | Action::CastSpell { .. }
    )));
    tap_for_mana(&mut s, mountain);
    assert_cast_price(&s, "R", 1);

    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    cast_card(&mut s, unsummon);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Hand));
    s.assert_life(1, 17);
}

/// Glamdring takes {X} off instant and sorcery spells, X the equipped
/// creature's power: Spew Flame costs {2}{R} with a 2/2 equipped and its
/// printed {4}{R} once that creature is gone. Gleam of Death mills six and
/// returns every instant and sorcery among them without a choice, then
/// goes on an Adventure.
#[test]
fn glamdring_discounts_by_equipped_power_and_gleam_returns_every_milled_spell() {
    use crate::support::{
        game::{move_card, move_from_library, pin_top},
        inspect::{hand, now, zone_of},
        play::{activate, cast_profile, castable},
    };
    use managym::state::{player::ManaPayment, zone::ZoneType};
    let mut s = five_color_setup(&[
        "Glamdring, Foe-hammer",
        "Smaug, the Great Calamity",
        "Gray Ogre",
        "Think Twice",
        "Counterspell",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let glamdring = s
        .game_mut()
        .scenario_force_battlefield(PlayerId(0), "Glamdring, Foe-hammer", true)
        .unwrap();
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let smaug = move_from_library(&mut s, 0, "Smaug, the Great Calamity", ZoneType::Hand);
    let spew_flame_castable = |s: &mut crate::support::game::Scenario| {
        s.game_mut().scenario_refresh_priority().unwrap();
        let object = now(s, smaug);
        s.action_space().actions.iter().any(|a| {
            matches!(a, managym::agent::action::Action::CastSpell { object: o, profile: SpellProfile::Adventure, .. } if *o == object)
        })
    };
    s.set_player_mana_pool(0, "2R");
    assert!(!spew_flame_castable(&mut s), "unequipped: {{4}}{{R}}");

    s.set_player_mana_pool(0, "2");
    activate(&mut s, glamdring, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    s.set_player_mana_pool(0, "2R");
    assert!(spew_flame_castable(&mut s), "a 2/2 equipped: {{2}}{{R}}");
    let mut unequipped = s.clone();
    let creature = unequipped.game().state.permanents[ogre]
        .as_ref()
        .unwrap()
        .object;
    move_card(&mut unequipped, creature, ZoneType::Graveyard);
    assert!(!spew_flame_castable(&mut unequipped), "nothing equipped");
    cast_profile(&mut s, smaug, SpellProfile::Adventure);
    assert!(s.choose_target(Target::Permanent(enemy)));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    settle(&mut s);

    // Gleam of Death: two of the six milled cards are instants or sorceries.
    let mut gleam = five_color_setup(&["Glamdring, Foe-hammer", "Think Twice", "Counterspell"]);
    gleam.game_mut().mana_payment[0] = ManaPayment::Auto;
    let card = move_from_library(&mut gleam, 0, "Glamdring, Foe-hammer", ZoneType::Hand);
    let milled = pin_top(
        &mut gleam,
        &[
            "Island",
            "Think Twice",
            "Forest",
            "Counterspell",
            "Swamp",
            "Plains",
        ],
    );
    gleam.set_player_mana_pool(0, "3U");
    assert!(castable(&mut gleam, card));
    cast_profile(&mut gleam, card, SpellProfile::Adventure);
    settle(&mut gleam);
    let mut returned: Vec<_> = hand(&gleam, 0)
        .into_iter()
        .map(|id| gleam.game().state[id].name.clone())
        .collect();
    returned.sort();
    assert_eq!(returned, ["Counterspell", "Think Twice"]);
    for land in [milled[0], milled[2], milled[4], milled[5]] {
        assert_eq!(zone_of(&gleam, land), Some(ZoneType::Graveyard));
    }
    assert_eq!(
        zone_of(&gleam, card),
        Some(ZoneType::Exile),
        "on an Adventure"
    );
}

/// Whether `viewer`'s observation shows the card behind `object`, and with
/// which face-down and foretold marks.
fn shown_to(
    s: &crate::support::game::Scenario,
    viewer: usize,
    object: managym::state::game_object::ObjectId,
) -> Option<(bool, bool)> {
    let id = s.game().state[object].id.0 as i32;
    let observation = Observation::for_player(s.game(), PlayerId(viewer));
    observation
        .agent_cards
        .iter()
        .chain(&observation.opponent_cards)
        .find(|card| card.id == id)
        .map(|card| {
            (
                card.face_down,
                card.cast_permissions.iter().any(|grant| grant.foretold),
            )
        })
}

fn face_down_in_exile(game: &managym::Game, object: managym::state::game_object::ObjectId) -> bool {
    game.state
        .cast_permissions
        .face_down
        .iter()
        .any(|record| record.object == object)
}

/// Flameshape exiles the top two cards face down. Without a Wizard nobody,
/// its caster included, may look at or play them: they stay unseen, and
/// determinization resamples them. Gandalf shows them to his controller
/// alone and lets them be played; they hide again when the last Wizard
/// leaves and return with the next. Each noncreature spell grows Gandalf
/// and pings the opponent.
#[test]
fn flameshape_cards_are_hidden_and_locked_without_a_wizard() {
    use crate::support::{
        game::{move_card, move_from_library, pin_top},
        inspect::{can_cast, has_action, now, permanent_named, top_spell, zone_of},
        play::{cast_card, cast_profile, choose},
    };
    use managym::{
        agent::action::Action,
        possible_worlds::HiddenHandConstraints,
        state::{player::ManaPayment, zone::ZoneType},
    };
    let mut s = five_color_setup(&[
        "Gandalf, Goblins' Bane",
        "Lightning Strike",
        "High Fae Trickster",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let gandalf = move_from_library(&mut s, 0, "Gandalf, Goblins' Bane", ZoneType::Hand);
    let top = pin_top(&mut s, &["Lightning Strike", "Mountain"]);
    cast_profile(&mut s, gandalf, SpellProfile::Adventure);
    settle(&mut s);
    let (strike, mountain) = (now(&s, top[0]), now(&s, top[1]));
    assert_eq!(zone_of(&s, strike), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, mountain), Some(ZoneType::Exile));
    let playable = |s: &mut crate::support::game::Scenario| {
        s.game_mut().scenario_refresh_priority().unwrap();
        let (strike, mountain) = (now(s, strike), now(s, mountain));
        (
            can_cast(s, strike),
            has_action(
                s,
                |a| matches!(a, Action::PlayLand { object, .. } if *object == mountain),
            ),
        )
    };

    // No Wizard: hidden from both players, unseen in both views, locked.
    for viewer in [0, 1] {
        assert_eq!(shown_to(&s, viewer, strike), None);
        assert_eq!(shown_to(&s, viewer, mountain), None);
    }
    let library = s.game().state.zones.size(ZoneType::Library, PlayerId(0)) as u32;
    let owner = Observation::for_player(s.game(), PlayerId(0));
    let unseen: u32 = owner.agent.unseen_counts.as_ref().unwrap().values().sum();
    assert_eq!(unseen, library + 2);
    let constraints = HiddenHandConstraints::for_viewer(s.game(), PlayerId(1));
    assert_eq!((constraints.foretold, constraints.face_down_exile), (0, 2));
    assert_eq!(playable(&mut s), (false, false));

    // Determinizing for the caster resamples the hidden slots.
    let mut resampled = false;
    for seed in 0..32 {
        let mut game = s.game().clone();
        game.determinize(PlayerId(0), seed).unwrap();
        let exile = game
            .state
            .zones
            .zone_objects(ZoneType::Exile, PlayerId(0))
            .to_vec();
        assert_eq!(exile.len(), 3);
        let granted: Vec<_> = game
            .state
            .cast_permissions
            .grants
            .iter()
            .filter(|grant| face_down_in_exile(&game, grant.object))
            .map(|grant| grant.object)
            .collect();
        assert_eq!(granted.len(), 2);
        assert_ne!(granted[0], granted[1]);
        assert!(granted.iter().all(|object| exile.contains(object)));
        resampled |= !granted.contains(&strike) || !granted.contains(&mountain);
    }
    assert!(resampled);

    // Gandalf, a Wizard, shows them to his controller and lets them be played.
    cast_card(&mut s, gandalf);
    settle(&mut s);
    assert_eq!(shown_to(&s, 0, strike), Some((true, false)));
    assert_eq!(shown_to(&s, 0, mountain), Some((true, false)));
    assert_eq!(shown_to(&s, 1, strike), None);
    assert_eq!(playable(&mut s), (true, true));
    cast_card(&mut s, strike);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    let wizard = permanent_named(&s, "Gandalf, Goblins' Bane");
    let object = s.game().state.permanents[wizard].as_ref().unwrap().object;
    let mut response = s.clone();
    assert_eq!(top_spell(&response).cast_from, Some(ZoneType::Exile));
    move_card(&mut response, object, ZoneType::Graveyard);
    assert_eq!(
        zone_of(&response, now(&response, strike)),
        Some(ZoneType::Stack)
    );
    assert_eq!(playable(&mut response).1, false);
    settle(&mut response);
    response.assert_life(1, 16);
    assert_eq!(
        zone_of(&response, now(&response, strike)),
        Some(ZoneType::Graveyard)
    );

    settle(&mut s);
    s.assert_life(1, 16);
    assert_eq!(s.game().characteristics(wizard).power, 3);

    // Gandalf leaves while another Wizard remains: still shown and playable.
    let mut other = s.clone();
    other.force_permanent_on_battlefield(0, "High Fae Trickster");
    move_card(&mut other, object, ZoneType::Graveyard);
    assert_eq!(shown_to(&other, 0, mountain), Some((true, false)));
    assert_eq!(shown_to(&other, 1, mountain), None);
    assert!(playable(&mut other).1);

    // The last Wizard leaves: hidden and locked; the next restores both.
    move_card(&mut s, object, ZoneType::Graveyard);
    assert_eq!(shown_to(&s, 0, mountain), None);
    assert_eq!(playable(&mut s).1, false);
    s.force_permanent_on_battlefield(0, "High Fae Trickster");
    assert_eq!(shown_to(&s, 0, mountain), Some((true, false)));
    assert!(playable(&mut s).1);
    choose(
        &mut s,
        |a| matches!(a, Action::PlayLand { object, .. } if *object == mountain),
    );
    assert_eq!(zone_of(&s, now(&s, mountain)), Some(ZoneType::Battlefield));
}

/// A foretold card and Flameshape's face-down cards share their owner's
/// exile. Determinizing for either player and materializing the opponent's
/// possible worlds refill both kinds of slot at once: every card stays in
/// one zone, the foretold slot holds a foretell card, and each grant names
/// its own exiled card.
#[test]
fn flameshape_and_foretold_slots_stay_disjoint_when_resampled() {
    use crate::support::{
        game::{move_from_library, pin_top},
        inspect::now,
        play::{cast_profile, choose},
    };
    use managym::{
        agent::action::Action,
        flow::game::Game,
        possible_worlds::PossibleWorldSpace,
        state::{player::ManaPayment, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Gandalf, Goblins' Bane", "Sozin's Comet"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let comet = move_from_library(&mut s, 0, "Sozin's Comet", ZoneType::Hand);
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(
        &mut s,
        |a| matches!(a, Action::Foretell { object, .. } if *object == comet),
    );
    let gandalf = move_from_library(&mut s, 0, "Gandalf, Goblins' Bane", ZoneType::Hand);
    let top = pin_top(&mut s, &["Sozin's Comet", "Island"]);
    cast_profile(&mut s, gandalf, SpellProfile::Adventure);
    settle(&mut s);
    let original = [now(&s, comet), now(&s, top[0]), now(&s, top[1])];

    let check = |game: &Game| {
        let zones = [
            ZoneType::Library,
            ZoneType::Hand,
            ZoneType::Battlefield,
            ZoneType::Graveyard,
            ZoneType::Stack,
            ZoneType::Exile,
            ZoneType::Command,
        ];
        let mut seen = std::collections::BTreeMap::new();
        for player in [PlayerId(0), PlayerId(1)] {
            for zone in zones {
                for &object in game.state.zones.zone_objects(zone, player).iter() {
                    assert_eq!(game.state.zones.zone_of(object), Some(zone));
                    *seen.entry(object.slot()).or_insert(0) += 1;
                }
            }
        }
        assert!(seen.values().all(|count| *count == 1), "one zone per card");
        let exile = game
            .state
            .zones
            .zone_objects(ZoneType::Exile, PlayerId(0))
            .to_vec();
        assert_eq!(exile.len(), 4);
        let grants = &game.state.cast_permissions.grants;
        let hidden: Vec<_> = grants
            .iter()
            .filter(|grant| face_down_in_exile(&game, grant.object))
            .collect();
        assert_eq!(hidden.len(), 3);
        let mut objects: Vec<_> = hidden.iter().map(|grant| grant.object).collect();
        objects.sort_unstable();
        objects.dedup();
        assert_eq!(objects.len(), 3, "each hidden grant names its own card");
        for grant in hidden {
            assert!(exile.contains(&grant.object));
            if grant.keyword == Some(managym::state::permission::PlayKeyword::Foretold) {
                assert!(game.state[grant.object].foretell().is_some());
            }
        }
        exile
    };
    check(s.game());

    let mut moved = [false, false];
    for seed in 0..48 {
        for viewer in [0, 1] {
            let mut game = s.game().clone();
            game.determinize(PlayerId(viewer), seed).unwrap();
            let exile = check(&game);
            moved[viewer] |= original.iter().any(|object| !exile.contains(object));
        }
    }
    assert_eq!(moved, [true, true]);

    let space = PossibleWorldSpace::for_viewer(s.game(), PlayerId(1));
    assert_eq!(space.projection().face_down_exile, 2);
    for world in space.worlds().iter().take(8) {
        for seed in 0..4 {
            check(&space.materialize(s.game(), world, seed).unwrap());
        }
    }
}

/// A visible Flameshape card's permission reaches its controller's policy
/// input as a program naming its face-down and conditional terms, its JSON
/// round trip and the semantic text; the opponent sees neither the card nor
/// the program.
#[test]
fn flameshape_permission_terms_reach_the_policy_input() {
    use crate::support::{
        game::{move_from_library, pin_top},
        inspect::now,
        play::{cast_card, cast_profile},
    };
    use managym::{
        agent::{observation_encoder::PLAY_GRANT, observation_layout::fact},
        cards::tokens::name_value,
        state::{player::ManaPayment, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Gandalf, Goblins' Bane", "Lightning Strike"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let gandalf = move_from_library(&mut s, 0, "Gandalf, Goblins' Bane", ZoneType::Hand);
    let top = pin_top(&mut s, &["Lightning Strike", "Mountain"]);
    cast_profile(&mut s, gandalf, SpellProfile::Adventure);
    settle(&mut s);
    cast_card(&mut s, gandalf);
    settle(&mut s);
    let strike = now(&s, top[0]);
    let id = s.game().state[strike].id.0 as i32;

    let grant_details = |viewer: usize| {
        let observation = Observation::for_player(s.game(), PlayerId(viewer));
        let input = InputRows::read(&observation, &ObservationEncoderConfig::default()).unwrap();
        input
            .rows("facts")
            .into_iter()
            .filter(|row| {
                let id = ((row[fact::ID_HIGH] as u32) << 16) | row[fact::ID_LOW] as u32;
                id == name_value(PLAY_GRANT) as u32
            })
            .map(|row| {
                (
                    row[fact::OBJECT],
                    ((row[fact::DETAIL_HIGH] as u32) << 16) | row[fact::DETAIL_LOW] as u32,
                )
            })
            .collect::<Vec<_>>()
    };
    let owner = Observation::for_player(s.game(), PlayerId(0));
    let card = owner.agent_cards.iter().find(|card| card.id == id).unwrap();
    let permission = &card.cast_permissions[0];
    assert!(card.face_down && permission.face_down && !permission.foretold);
    assert!(permission.play_lands, "Flameshape says \"you may play\"");
    let condition = permission.condition.clone().expect("conditional grant");
    assert!(condition.contains("Wizard"), "{condition}");
    let restored: Observation = serde_json::from_str(&owner.to_json()).unwrap();
    assert_eq!(restored.to_json(), owner.to_json());

    // Only the Flameshape cards carry face-down programs here.
    let face_down = name_value("face_down") as u32;
    let details: Vec<u32> = grant_details(0)
        .into_iter()
        .map(|(_, detail)| detail)
        .collect();
    for name in ["face_down", "condition", "play_lands", condition.as_str()] {
        assert!(
            details.contains(&(name_value(name) as u32)),
            "{name} in the grant program"
        );
    }
    assert!(grant_details(1)
        .iter()
        .all(|(_, detail)| *detail != face_down));
}

/// Flameshape offers both faces of a modal card at their normal price and
/// timing. Even from exile, a land play requires a land drop.
#[test]
fn flameshape_plays_a_land_and_a_modal_land_face() {
    use crate::support::{
        game::{move_from_library, pin_top},
        inspect::{can_cast, has_action, now},
        play::{cast_card, cast_profile, play_land, target_opponent},
    };
    use managym::{
        agent::action::Action,
        state::{player::ManaPayment, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Gandalf, Goblins' Bane", "Tidal Errand", "Lightning Bolt"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let gandalf = move_from_library(&mut s, 0, "Gandalf, Goblins' Bane", ZoneType::Hand);
    let top = pin_top(&mut s, &["Tidal Errand", "Mountain"]);
    cast_profile(&mut s, gandalf, SpellProfile::Adventure);
    settle(&mut s);
    cast_card(&mut s, gandalf);
    settle(&mut s);
    let (errand, mountain) = (now(&s, top[0]), now(&s, top[1]));
    let can_play_land = |s: &crate::support::game::Scenario| {
        has_action(
            s,
            |a| matches!(a, Action::PlayLand { object, .. } if *object == mountain),
        )
    };
    s.set_player_mana_pool(0, "1");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        !can_cast(&s, errand),
        "Flameshape does not pay the blue pip"
    );
    assert!(can_play_land(&s));

    s.set_player_mana_pool(0, "1UR");
    s.game_mut().scenario_refresh_priority().unwrap();
    let mut plays: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|action| match *action {
            Action::PlayLand {
                object, profile, ..
            } if [errand, mountain].contains(&object) => Some(("play", object, profile)),
            Action::CastSpell {
                object, profile, ..
            } if [errand, mountain].contains(&object) => Some(("cast", object, profile)),
            _ => None,
        })
        .collect();
    plays.sort_by_key(|(verb, object, _)| (*verb, *object));
    let mut expected = vec![
        ("cast", errand, SpellProfile::Front),
        ("play", errand, SpellProfile::BackFace),
        ("play", mountain, SpellProfile::Front),
    ];
    expected.sort_by_key(|(verb, object, _)| (*verb, *object));
    assert_eq!(plays, expected);

    let mut cast = s.clone();
    cast.set_player_mana_pool(0, "1U");
    cast_profile(&mut cast, errand, SpellProfile::Front);
    assert_cast_price(&cast, "1U", 2);

    let mut drop_used = s.clone();
    play_land(&mut drop_used, "Forest");
    assert!(!can_play_land(&drop_used));
    assert!(can_cast(&drop_used, errand));

    let mut combat = s.clone();
    combat.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(!can_play_land(&combat));

    let bolt = move_from_library(&mut s, 0, "Lightning Bolt", ZoneType::Hand);
    cast_card(&mut s, bolt);
    target_opponent(&mut s);
    assert_eq!(s.action_space().actions[0].player(), PlayerId(0));
    assert!(!can_cast(&s, errand));
    assert!(!can_play_land(&s));
}

/// A grant's price names the card's spell face: Kelp Hollow's front is a
/// land, so Flameshape shows Kelp Warden's {2}{U} and an airbend grant its
/// own {2}, never "no cost".
#[test]
fn a_grant_on_a_land_front_prices_its_spell_back() {
    use crate::support::{
        game::{move_from_library, pin_top},
        inspect::now,
        play::{cast_card, cast_profile},
    };
    use managym::{
        agent::observation::Observation,
        flow::cast_permission::PlayGrant,
        state::{mana::ManaCost, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Gandalf, Goblins' Bane", "Kelp Hollow"]);
    let gandalf = move_from_library(&mut s, 0, "Gandalf, Goblins' Bane", ZoneType::Hand);
    let top = pin_top(&mut s, &["Kelp Hollow"]);
    cast_profile(&mut s, gandalf, SpellProfile::Adventure);
    settle(&mut s);
    cast_card(&mut s, gandalf);
    settle(&mut s);
    let shaped = now(&s, top[0]);
    let airbent = move_from_library(&mut s, 0, "Kelp Hollow", ZoneType::Exile);
    s.game_mut().state.cast_permissions.grant(PlayGrant::new(
        airbent,
        PlayerId(0),
        PlayDuration::WhileInZone,
        PlayTerms {
            cost: PlayCost::Mana(ManaCost::parse("{2}")),
            ..PlayTerms::default()
        },
    ));
    let observation = Observation::for_player(s.game(), PlayerId(0));
    let cost_of = |object: managym::state::game_object::ObjectId| {
        let id = s.game().state[object].id.0 as i32;
        let card = observation
            .agent_cards
            .iter()
            .find(|card| card.id == id)
            .unwrap();
        let [grant] = card.cast_permissions.as_slice() else {
            panic!("one grant on {object:?}");
        };
        grant.cost.clone()
    };
    assert_eq!(cost_of(shaped), Some(ManaCost::parse("{2}{U}")));
    assert_eq!(cost_of(airbent), Some(ManaCost::parse("{2}")));
}

/// The sixth Mountain sacrifices Last Light. Searching the library offers
/// its Dragons, still lets a declined search take the hand's Dragon, and
/// shuffles either way; the hand-only search keeps the library unsearched
/// and in order. Mountaincycling fetches a Mountain.
#[test]
fn last_light_of_durins_day_searches_hand_and_library_and_shuffles_only_a_searched_library() {
    use crate::support::{
        game::{force_new_card_in_hand, move_card, set_counters},
        inspect::{hand, library, library_card, offered_cards, zone_of},
        play::{activate_card, choose, choose_mode, move_and_settle, select_card},
    };
    use managym::{agent::action::Action, flow::event::GameEvent, state::zone::ZoneType};

    let mut s = five_color_setup(&["Last Light of Durin's Day", "Shivan Dragon", "Gray Ogre"]);
    let light = s.force_permanent_on_battlefield(0, "Last Light of Durin's Day");
    set_counters(&mut s, light, CounterKind::Quest, 4);
    s.force_card_in_hand(0, "Shivan Dragon");
    let in_hand = hand(&s, 0)[0];
    s.force_card_in_hand(0, "Gray Ogre");
    let mountain = library_card(&s, 0, "Mountain");
    move_and_settle(&mut s, mountain, ZoneType::Battlefield);
    assert_eq!(
        crate::support::inspect::counters_of(&s, light, CounterKind::Quest),
        5
    );
    assert!(s.game().state.permanents[light].is_some(), "five: kept");

    let mountain = library_card(&s, 0, "Mountain");
    move_card(&mut s, mountain, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::Modal);
    assert!(
        s.game().state.permanents[light].is_none(),
        "sacrificed at six"
    );
    s.drain_events();
    let order = library(&s, 0);
    let searched = |s: &crate::support::game::Scenario| {
        s.game()
            .state
            .events
            .iter()
            .any(|event| matches!(event, GameEvent::LibrarySearched { .. }))
    };

    // Hand only: no library search, no shuffle.
    let mut hand_only = s.clone();
    choose_mode(&mut hand_only, 1);
    assert_eq!(offered_cards(&hand_only), vec![in_hand]);
    select_card(&mut hand_only, in_hand);
    settle(&mut hand_only);
    assert_eq!(zone_of(&hand_only, in_hand), Some(ZoneType::Battlefield));
    assert_eq!(library(&hand_only, 0), order);
    assert!(!searched(&hand_only));

    // Library and hand: the library's Dragons come first.
    choose_mode(&mut s, 0);
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), 3);
    assert!(!offered.contains(&in_hand));
    let mut from_library = s.clone();
    let dragon = offered[0];
    select_card(&mut from_library, dragon);
    settle(&mut from_library);
    assert_eq!(zone_of(&from_library, dragon), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&from_library, in_hand), Some(ZoneType::Hand));
    assert!(searched(&from_library));

    // Declining the library still offers the hand's Dragon; the searched
    // library is shuffled.
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert_eq!(offered_cards(&s), vec![in_hand]);
    select_card(&mut s, in_hand);
    settle(&mut s);
    assert_eq!(zone_of(&s, in_hand), Some(ZoneType::Battlefield));
    assert_eq!(library(&s, 0).len(), order.len());
    assert_ne!(library(&s, 0), order, "a searched library is shuffled");
    assert!(searched(&s));

    // Mountaincycling {2}.
    let cycler = force_new_card_in_hand(&mut s, 0, "Last Light of Durin's Day");
    s.set_player_mana_pool(0, "2");
    activate_card(&mut s, cycler, 0);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert!(offered_cards(&s)
        .iter()
        .all(|card| s.game().state[*card].name == "Mountain"));
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, cycler), Some(ZoneType::Graveyard));
    assert!(hand(&s, 0)
        .iter()
        .any(|card| s.game().state[*card].name == "Mountain"));
}

/// Kill a Getaway Barrel that entered from player 0's library and stop with
/// its trigger waiting to go on the stack.
fn barrel_dies(
    s: &mut crate::support::game::Scenario,
    barrel: managym::state::game_object::ObjectId,
) {
    use crate::support::game::move_card;
    use managym::state::zone::ZoneType;

    move_card(s, barrel, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
}

#[test]
fn getaway_barrel_puts_a_random_revealed_creature_onto_the_battlefield_and_bottoms_the_rest() {
    use crate::support::{
        game::pin_top,
        inspect::{library, zone_of},
    };
    use managym::{flow::event::GameEvent, state::zone::ZoneType};

    let mut s = five_color_setup(&["Getaway Barrel", "Llanowar Elves", "Boughside Wanderers"]);
    let barrel = enter_and_settle(&mut s, "Getaway Barrel");
    let top = pin_top(
        &mut s,
        &[
            "Plains",
            "Llanowar Elves",
            "Island",
            "Swamp",
            "Boughside Wanderers",
            "Mountain",
            "Forest",
            "Getaway Barrel",
            "Plains",
            "Island",
            "Swamp",
            "Mountain",
            "Forest",
        ],
    );
    let creatures = [top[1], top[4]];
    barrel_dies(&mut s, barrel);
    s.drain_events();

    // Two forks of one state draw the same creature and the same order.
    let mut fork = s.clone();
    for s in [&mut s, &mut fork] {
        s.pass_priority();
        settle(s);
    }
    for s in [&s, &fork] {
        let revealed = s
            .game()
            .state
            .events
            .iter()
            .filter(|event| matches!(event, GameEvent::CardRevealed { .. }))
            .count();
        assert_eq!(revealed, 13, "all thirteen are revealed");
        let entered: Vec<_> = creatures
            .iter()
            .filter(|card| zone_of(s, **card) == Some(ZoneType::Battlefield))
            .collect();
        assert_eq!(entered.len(), 1, "exactly one random creature enters");
        let bottom: std::collections::BTreeSet<_> = library(s, 0)[..12].iter().copied().collect();
        let rest: std::collections::BTreeSet<_> = top
            .iter()
            .filter(|card| zone_of(s, **card) == Some(ZoneType::Library))
            .map(|card| crate::support::inspect::now(s, *card))
            .collect();
        assert_eq!(rest.len(), 12);
        assert_eq!(bottom, rest, "the other twelve go to the bottom");
    }
    assert_eq!(library(&s, 0), library(&fork, 0));

    // No creature among them: nothing enters and all thirteen go to the bottom.
    let mut s = five_color_setup(&["Getaway Barrel"]);
    let barrel = enter_and_settle(&mut s, "Getaway Barrel");
    let lands = [
        "Plains", "Island", "Swamp", "Mountain", "Forest", "Plains", "Island", "Swamp", "Mountain",
        "Forest", "Plains", "Island", "Swamp",
    ];
    let top = pin_top(&mut s, &lands);
    let battlefield = s.zone_size(0, ZoneType::Battlefield);
    barrel_dies(&mut s, barrel);
    s.pass_priority();
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Battlefield), battlefield - 1);
    let bottom: std::collections::BTreeSet<_> = library(&s, 0)[..13].iter().copied().collect();
    let lands = top
        .iter()
        .map(|land| crate::support::inspect::now(&s, *land));
    assert_eq!(bottom, lands.collect());
}

#[test]
fn through_the_forest_gate_puts_chosen_lands_onto_the_battlefield_tapped_and_shuffles() {
    use crate::support::{
        game::pin_top,
        inspect::{offered_cards, tapped, zone_of},
        play::{cast, choose, select_card, spend_colorless},
    };
    use managym::{agent::action::Action, state::zone::ZoneType};

    let mut s = five_color_setup(&[
        "Through the Forest Gate",
        "Boughside Wanderers",
        "Llanowar Elves",
        "Getaway Barrel",
        "Dáin's Company",
    ]);
    let wanderers = enter_and_settle(&mut s, "Boughside Wanderers");
    let mut names = vec!["Llanowar Elves"; 4];
    names.extend(["Getaway Barrel"; 4]);
    names.extend(["Dáin's Company"; 4]);
    names.extend(["Boughside Wanderers"; 2]);
    names.extend(["Forest", "Island", "Plains", "Swamp", "Mountain", "Forest"]);
    let top = pin_top(&mut s, &names);
    let lands: Vec<_> = top[14..].to_vec();
    cast(&mut s, "Through the Forest Gate");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let mut offered = offered_cards(&s);
    offered.sort();
    let mut expected = lands.clone();
    expected.sort();
    assert_eq!(
        offered, expected,
        "every land among the top twenty, and only lands"
    );
    let life = s.life(0);

    // Declining takes none, still shuffles, and gains 8.
    let mut decline = s.clone();
    let before = crate::support::inspect::library(&decline, 0);
    choose(&mut decline, |a| matches!(a, Action::Decline { .. }));
    settle(&mut decline);
    assert_eq!(decline.life(0), life + 8);
    assert!(lands
        .iter()
        .all(|land| zone_of(&decline, *land) == Some(ZoneType::Library)));
    assert_ne!(crate::support::inspect::library(&decline, 0), before);

    // Take every land: all enter tapped together, and Landfall sees each one.
    for land in &lands {
        select_card(&mut s, *land);
    }
    if s.action_space().kind == ActionSpaceKind::LookAndSelect {
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    settle(&mut s);
    assert_eq!(s.life(0), life + 8);
    for land in &lands {
        let permanent = crate::support::inspect::permanent_of(&s, *land).expect("on battlefield");
        assert!(tapped(&s, permanent));
    }
    let wanderers = crate::support::inspect::permanent_of(&s, wanderers).unwrap();
    assert_eq!(s.game().characteristics(wanderers).power, 4 + 2 * 6);
}

#[test]
fn boughside_wanderers_takes_a_revealed_permanent_and_bottoms_the_rest_in_a_random_order() {
    use crate::support::{
        game::{move_card, pin_top},
        inspect::{library, offered_cards, zone_of},
        play::select_card,
    };
    use managym::{agent::action::Action, flow::event::GameEvent, state::zone::ZoneType};

    let mut s = five_color_setup(&["Boughside Wanderers", "Lightning Bolt", "Llanowar Elves"]);
    let top = pin_top(
        &mut s,
        &[
            "Lightning Bolt",
            "Llanowar Elves",
            "Forest",
            "Lightning Bolt",
        ],
    );
    let wanderers = crate::support::inspect::library_card(&s, 0, "Boughside Wanderers");
    move_card(&mut s, wanderers, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    // Permanent cards only: the creature and the land.
    let mut offered = offered_cards(&s);
    offered.sort();
    let mut expected = vec![top[1], top[2]];
    expected.sort();
    assert_eq!(offered, expected);

    let mut decline = s.clone();
    crate::support::play::choose(&mut decline, |a| matches!(a, Action::Decline { .. }));
    settle(&mut decline);
    let bottom: std::collections::BTreeSet<_> = library(&decline, 0)[..4].iter().copied().collect();
    assert_eq!(bottom, top.iter().copied().collect());

    s.drain_events();
    select_card(&mut s, top[1]);
    settle(&mut s);
    assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Hand));
    assert!(s
        .drain_events()
        .iter()
        .any(|event| matches!(event, GameEvent::CardRevealed { .. })));
    let rest = [top[0], top[2], top[3]];
    let bottom: std::collections::BTreeSet<_> = library(&s, 0)[..3].iter().copied().collect();
    assert_eq!(bottom, rest.into_iter().collect());
}

#[test]
fn dains_company_has_lifelink_only_with_another_dwarf_and_finds_dwarves_or_equipment() {
    use crate::support::{
        game::pin_top,
        inspect::{keywords, offered_cards},
    };

    let mut s = five_color_setup(&[
        "Dáin's Company",
        "Glóin the Mighty",
        "Lightning Bolt",
        "Fishing Pole",
    ]);
    let top = pin_top(
        &mut s,
        &[
            "Glóin the Mighty",
            "Lightning Bolt",
            "Forest",
            "Fishing Pole",
        ],
    );
    let company = crate::support::inspect::library_card(&s, 0, "Dáin's Company");
    crate::support::game::move_card(&mut s, company, managym::state::zone::ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let mut offered = offered_cards(&s);
    offered.sort();
    let mut dwarves = vec![top[0], top[3]];
    dwarves.sort();
    assert_eq!(
        offered, dwarves,
        "a Dwarf or an Equipment, not a spell or a land"
    );
    crate::support::play::choose(&mut s, |a| {
        matches!(a, managym::agent::action::Action::Decline { .. })
    });
    settle(&mut s);

    let company = crate::support::inspect::permanent_of(&s, company).unwrap();
    assert!(!keywords(&s, company).has(Keyword::Lifelink), "alone");
    let gloin = s.force_permanent_on_battlefield(0, "Glóin the Mighty");
    assert!(
        keywords(&s, company).has(Keyword::Lifelink),
        "another Dwarf"
    );
    let gloin_object = s.game().state.permanents[gloin].as_ref().unwrap().object;
    crate::support::game::move_card(
        &mut s,
        gloin_object,
        managym::state::zone::ZoneType::Graveyard,
    );
    assert!(
        !keywords(&s, company).has(Keyword::Lifelink),
        "the Dwarf left"
    );
}

/// Part in Friendship with `lands` Forests and two Gray Ogres; `top` pinned
/// on player 0's library. Kills one Ogre and stops with the trigger waiting.
fn friendship_death(
    lands: usize,
    top: &[&str],
) -> (
    crate::support::game::Scenario,
    Vec<managym::state::game_object::ObjectId>,
    managym::state::game_object::PermanentId,
) {
    use crate::support::{
        game::{force_lands, move_card, pin_top},
        inspect::card_of,
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&[
        "Part in Friendship",
        "Gray Ogre",
        "Llanowar Elves",
        "Boughside Wanderers",
        "Fblthp, Knows the Way",
    ]);
    s.force_permanent_on_battlefield(0, "Part in Friendship");
    force_lands(&mut s, 0, "Forest", lands);
    let first = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let second = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let pinned = pin_top(&mut s, top);
    let card = card_of(&s, first);
    move_card(&mut s, card, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.drain_events();
    (s, pinned, second)
}

/// The revealed creature enters when its mana value is at most the lands
/// you control and goes to hand otherwise; the cards revealed before it go
/// to the bottom. The trigger fires once per turn, and with no creature
/// left every card is revealed and put back.
#[test]
fn part_in_friendship_puts_the_revealed_creature_by_land_count_once_each_turn() {
    use crate::support::{
        game::move_card,
        inspect::{card_of, library, zone_of},
    };
    use managym::{flow::event::GameEvent, state::zone::ZoneType};
    let revealed = |s: &mut crate::support::game::Scenario| {
        s.drain_events()
            .iter()
            .filter(|event| matches!(event, GameEvent::CardRevealed { .. }))
            .count()
    };

    // Llanowar Elves (1) fits under three lands.
    let (mut s, top, second) = friendship_death(3, &["Plains", "Island", "Llanowar Elves"]);
    s.pass_priority();
    settle(&mut s);
    assert_eq!(zone_of(&s, top[2]), Some(ZoneType::Battlefield));
    assert_eq!(revealed(&mut s), 3, "each revealed card once");
    let bottom: std::collections::BTreeSet<_> = library(&s, 0)[..2].iter().copied().collect();
    let passed = top[..2]
        .iter()
        .map(|card| crate::support::inspect::now(&s, *card));
    assert_eq!(bottom, passed.collect());

    // A second death this turn does not trigger.
    let order = library(&s, 0);
    let card = card_of(&s, second);
    move_card(&mut s, card, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(s.game().state.pending_triggers.is_empty());
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(library(&s, 0), order);

    // Boughside Wanderers (6) is above three lands: it goes to hand, revealed once.
    let (mut s, top, _) = friendship_death(3, &["Forest", "Boughside Wanderers"]);
    s.pass_priority();
    settle(&mut s);
    assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Hand));
    assert_eq!(revealed(&mut s), 2);
    let forest = crate::support::inspect::now(&s, top[0]);
    assert_eq!(library(&s, 0)[0], forest, "the Forest is on the bottom");
    assert_ne!(forest, top[0], "the revealed Forest moved (CR 701.20d)");

    // No creature: everything is revealed and stays in the library.
    let (mut s, _, _) = friendship_death(3, &[]);
    for object in library(&s, 0) {
        if s.game().state[object].types.is_creature() {
            move_card(&mut s, object, ZoneType::Exile);
        }
    }
    let cards = library(&s, 0);
    let battlefield = s.zone_size(0, ZoneType::Battlefield);
    s.pass_priority();
    settle(&mut s);
    assert_eq!(revealed(&mut s), cards.len());
    assert_eq!(s.zone_size(0, ZoneType::Battlefield), battlefield);
    let physical = |objects: &[_]| {
        let mut cards: Vec<_> = objects
            .iter()
            .map(|&object| s.game().state.card_id(object).unwrap())
            .collect();
        cards.sort();
        cards
    };
    assert_eq!(physical(&library(&s, 0)), physical(&cards));
}

#[test]
fn part_in_friendship_counts_x_as_zero_in_the_library() {
    use crate::support::inspect::zone_of;
    use managym::state::zone::ZoneType;

    for (lands, expected) in [(1, ZoneType::Hand), (2, ZoneType::Battlefield)] {
        let (mut s, top, _) = friendship_death(lands, &["Fblthp, Knows the Way"]);
        s.pass_priority();
        settle(&mut s);
        assert_eq!(
            zone_of(&s, top[0]),
            Some(expected),
            "{{X}}{{G}}{{G}} with {lands} lands"
        );
    }
}

#[test]
fn riddles_in_the_dark_splits_four_privately_for_the_opponent_to_choose() {
    use crate::support::{
        game::pin_top,
        inspect::{now, offer_labels, zone_of},
        play::{cast, choose_mode, spend_colorless},
    };
    use managym::{flow::event::GameEvent, state::zone::ZoneType};

    let mut s = five_color_setup(&["Riddles in the Dark"]);
    let names = ["Island", "Swamp", "Forest", "Mountain"];
    let top = pin_top(&mut s, &names);
    cast(&mut s, "Riddles in the Dark");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Modal);
    for up in [0, 1, 4] {
        let mut s = s.clone();
        s.drain_events();
        for i in 0..4 {
            assert_eq!(s.action_space().player, Some(PlayerId(0)));
            choose_mode(&mut s, usize::from(i >= up));
        }
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        let offers = offer_labels(&s);
        assert_eq!(offers.len(), 2);
        let visible = Observation::for_player(s.game(), PlayerId(1));
        for (i, name) in names.iter().enumerate() {
            assert_eq!(
                visible
                    .opponent_cards
                    .iter()
                    .any(|row| row.zone == ZoneType::Library && row.characteristics.name == *name),
                i < up
            );
            assert_eq!(offers.iter().any(|label| label.contains(name)), i < up);
        }

        choose_mode(&mut s, usize::from(up != 4));
        settle(&mut s);
        let visible = Observation::for_player(s.game(), PlayerId(1));
        let events = s.drain_events();
        for (i, card) in top.iter().enumerate() {
            let to = if up == 4 || i >= up {
                ZoneType::Hand
            } else {
                ZoneType::Graveyard
            };
            assert_eq!(zone_of(&s, *card), Some(to));
            if i >= up {
                let definition = s.game().state[now(&s, *card)].definition_id;
                assert!(!events.iter().any(|event| matches!(
                    event, GameEvent::CardRevealed { definition: id, .. } if *id == definition
                )));
                assert!(!visible.opponent.known_hand.contains_key(&definition.0));
            }
        }
    }
}

/// Old Thrush gains 2 whether or not it searches; a found basic is revealed
/// and ends on top after the shuffle, and not searching keeps the order.
#[test]
fn old_thrush_gains_life_and_may_put_a_revealed_basic_on_top() {
    use crate::support::{
        game::move_card,
        inspect::{library, library_card, offered_cards},
        play::{choose_mode, select_card},
    };
    use managym::{flow::event::GameEvent, state::zone::ZoneType};

    let mut s = five_color_setup(&["Old Thrush", "Gray Ogre"]);
    let life = s.life(0);
    let thrush = library_card(&s, 0, "Old Thrush");
    move_card(&mut s, thrush, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::Modal);
    assert_eq!(s.life(0), life + 2);
    let order = library(&s, 0);

    let mut decline = s.clone();
    choose_mode(&mut decline, 1);
    settle(&mut decline);
    assert_eq!(library(&decline, 0), order, "no search, no shuffle");

    choose_mode(&mut s, 0);
    let offered = offered_cards(&s);
    assert!(offered
        .iter()
        .all(|card| s.game().state[*card].types.is_land()));
    let plains = *offered
        .iter()
        .find(|card| s.game().state[**card].name == "Plains")
        .unwrap();
    s.drain_events();
    select_card(&mut s, plains);
    settle(&mut s);
    let top = *library(&s, 0).last().unwrap();
    assert_eq!(s.game().state[top].name, "Plains");
    assert!(s
        .drain_events()
        .iter()
        .any(|event| matches!(event, GameEvent::CardRevealed { .. })));
}

/// Two found basics: the player picks which enters tapped and the other goes
/// to hand. One found: it enters tapped.
#[test]
fn troop_of_ponies_puts_one_found_basic_onto_the_battlefield_tapped_and_the_other_into_hand() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::{offered_cards, permanent_of, tapped, zone_of},
        play::{activate, choose, select_card},
    };
    use managym::{agent::action::Action, state::zone::ZoneType};

    let mut s = five_color_setup(&["Troop of Ponies"]);
    let troop = s.force_permanent_on_battlefield(0, "Troop of Ponies");
    clear_summoning_sickness(&mut s, troop);
    s.set_player_mana_pool(0, "2");
    activate(&mut s, troop, 0);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert!(s.game().state.permanents[troop].is_none(), "sacrificed");
    let named = |s: &crate::support::game::Scenario, name: &str| {
        *offered_cards(s)
            .iter()
            .find(|card| s.game().state[**card].name == name)
            .unwrap()
    };
    let plains = named(&s, "Plains");
    let island = named(&s, "Island");

    let mut one = s.clone();
    select_card(&mut one, plains);
    assert!(
        offered_cards(&one).contains(&island),
        "a second basic is available"
    );
    choose(&mut one, |action| matches!(action, Action::Decline { .. }));
    settle(&mut one);
    let land = permanent_of(&one, plains).expect("on the battlefield");
    assert!(tapped(&one, land));
    assert_eq!(zone_of(&one, island), Some(ZoneType::Library));

    select_card(&mut s, plains);
    select_card(&mut s, island);
    let mut offered = offered_cards(&s);
    offered.sort();
    let mut both = vec![
        crate::support::inspect::now(&s, plains),
        crate::support::inspect::now(&s, island),
    ];
    both.sort();
    assert_eq!(offered, both);
    select_card(&mut s, island);
    settle(&mut s);
    let land = permanent_of(&s, island).expect("on the battlefield");
    assert!(tapped(&s, land));
    assert_eq!(zone_of(&s, plains), Some(ZoneType::Hand));
}

/// Chapter I exiles up to two basic Plains with the Saga and gains 2; II and
/// III each return one; IV pumps a creature you control on each attack.
#[test]
fn roads_go_ever_ever_on_exiles_plains_returns_them_and_pumps_attackers() {
    use crate::support::{
        game::{clear_summoning_sickness, set_counters},
        inspect::{offered_cards, zone_of},
        play::{attack_with, select_card},
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Roads Go Ever, Ever On", "Gray Ogre"]);
    let life = s.life(0);
    let saga = crate::support::game::put_onto_battlefield(&mut s, 0, "Roads Go Ever, Ever On");
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let offered = offered_cards(&s);
    assert!(offered
        .iter()
        .all(|card| s.game().state[*card].name == "Plains"));
    let found = [offered[0], offered[1]];
    for card in found {
        select_card(&mut s, card);
    }
    settle(&mut s);
    assert_eq!(s.life(0), life + 2);
    for card in found {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    }

    for _ in 0..2 {
        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::Main);
        settle(&mut s);
    }
    for card in found {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
    }

    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.force_permanent_on_battlefield(0, "Plains");
    set_counters(&mut s, saga, CounterKind::Lore, 3);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let plains_count = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Battlefield, PlayerId(0))
        .iter()
        .filter(|object| {
            s.game().state[**object]
                .subtypes
                .iter()
                .any(|t| t == "Plains")
        })
        .count() as i32;
    assert_eq!(plains_count, 1, "the returned Plains are in hand");
    assert_eq!(
        s.game().characteristics(ogre).pt(),
        (3, 3),
        "Gray Ogre is 2/2"
    );
}

/// The land enters tapped; beholding an Elf on the battlefield or in hand
/// untaps it, and declining leaves it tapped.
#[test]
fn elven_passage_fetches_a_tapped_basic_and_untaps_it_when_an_elf_is_beheld() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{card_of, now, offered_cards, permanent_of, tapped},
        play::{activate, choose, select_card},
    };
    use managym::{
        agent::action::Action,
        flow::event::GameEvent,
        state::{
            ability::{Effect, ObjectSelector},
            effect::Modification,
            predicate::CardPredicate,
            zone::ZoneType,
        },
    };

    for elf in ["battlefield", "hand", "revealed", "changes type", "none"] {
        let mut s = five_color_setup(&["Elven Passage", "Llanowar Elves", "Telepathy"]);
        let passage = s.force_permanent_on_battlefield(0, "Elven Passage");
        let decoy = force_new_card_in_hand(&mut s, 0, "Elven Passage");
        assert!(!s.game().state[decoy].has_subtype("Elf"));
        s.force_permanent_on_battlefield(1, "Llanowar Elves");
        let beheld = match elf {
            "battlefield" | "changes type" => {
                let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
                Some(card_of(&s, elves))
            }
            "hand" | "revealed" => Some(force_new_card_in_hand(&mut s, 0, "Llanowar Elves")),
            _ => None,
        };
        if elf == "revealed" {
            s.force_permanent_on_battlefield(1, "Telepathy");
            assert!(Observation::for_player(s.game(), PlayerId(1))
                .opponent_cards
                .iter()
                .any(|row| row.zone == ZoneType::Hand
                    && row.characteristics.name == "Llanowar Elves"));
        }
        if elf == "changes type" {
            // The printed ability has no response window after beholding.
            // Insert a type change before its untap to exercise CR 701.4b.
            let source = card_of(&s, passage);
            let Effect::SelectObjects { effects, .. } =
                &mut s.game_mut().state[source].activated_abilities[0].effects[0]
            else {
                panic!("expected the land search");
            };
            let Some(Effect::OptionalPayment { if_paid, .. }) = effects.last_mut() else {
                panic!("expected the choice to behold");
            };
            if_paid.insert(
                0,
                Effect::until_end_of_turn(
                    ObjectSelector::each_you_control(CardPredicate::subtype("Elf")),
                    Modification::SetCreatureTypes(vec!["Goblin".into()]),
                ),
            );
        }
        let life = s.life(0);
        activate(&mut s, passage, 0);
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        assert_eq!(s.life(0), life - 1);
        if elf == "hand" {
            let mut no_land = s.clone();
            let object = beheld.expect("Elf in hand");
            let definition = no_land.game().state[object].definition_id;
            choose(&mut no_land, |a| matches!(a, Action::Decline { .. }));
            choose(
                &mut no_land,
                |a| matches!(a, Action::SelectCard { object: chosen, .. } if *chosen == object),
            );
            assert!(no_land.drain_events().iter().any(|event| matches!(
                event,
                GameEvent::CardRevealed { definition: revealed, .. } if *revealed == definition
            )));
        }
        let forest = *offered_cards(&s)
            .iter()
            .find(|card| s.game().state[**card].name == "Forest")
            .unwrap();
        select_card(&mut s, forest);
        let land = permanent_of(&s, forest).expect("on the battlefield");
        assert!(tapped(&s, land), "{elf}: before beholding");
        match beheld {
            Some(object) => {
                assert_eq!(offered_cards(&s), [now(&s, object)], "{elf}");
                s.drain_events();
                select_card(&mut s, object);
                if elf == "revealed" {
                    let definition = s.game().state[object].definition_id;
                    assert!(s.drain_events().iter().any(|event| matches!(
                        event,
                        GameEvent::CardRevealed { definition: id, .. } if *id == definition
                    )));
                }
                if elf == "changes type" {
                    let changed = s.game().characteristics(permanent_of(&s, object).unwrap());
                    assert!(changed.has_subtype("Goblin") && !changed.has_subtype("Elf"));
                }
            }
            None => assert!(offered_cards(&s).is_empty(), "no Elf the player can behold"),
        }
        settle(&mut s);
        assert_eq!(tapped(&s, land), beheld.is_none(), "{elf}");
    }
}

/// The land fetches a tapped basic; Halflingcycling finds a Halfling.
#[test]
fn hobbit_hole_fetches_a_tapped_basic_and_halflingcycles_for_a_halfling() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{hand, offered_cards, permanent_of, tapped, zone_of},
        play::{activate, activate_card, select_card},
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Hobbit Hole", "Bilbo, Thief in the Night"]);
    let hole = s.force_permanent_on_battlefield(0, "Hobbit Hole");
    activate(&mut s, hole, 0);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let island = *offered_cards(&s)
        .iter()
        .find(|card| s.game().state[**card].name == "Island")
        .unwrap();
    select_card(&mut s, island);
    settle(&mut s);
    let land = permanent_of(&s, island).expect("on the battlefield");
    assert!(tapped(&s, land));

    let cycler = force_new_card_in_hand(&mut s, 0, "Hobbit Hole");
    s.set_player_mana_pool(0, "4");
    activate_card(&mut s, cycler, 1);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let offered = offered_cards(&s);
    assert!(!offered.is_empty());
    assert!(offered
        .iter()
        .all(|card| s.game().state[*card].name == "Bilbo, Thief in the Night"));
    select_card(&mut s, offered[0]);
    settle(&mut s);
    assert_eq!(zone_of(&s, cycler), Some(ZoneType::Graveyard));
    assert!(hand(&s, 0)
        .iter()
        .any(|card| s.game().state[*card].name == "Bilbo, Thief in the Night"));
}

/// Cast player 0's `name`, choosing `mode` and `target` as they are asked
/// for, and pay from the floating pool's colorless mana first.
fn cast_choosing(
    s: &mut crate::support::game::Scenario,
    name: &str,
    mode: Option<usize>,
    target: Option<Target>,
) {
    use crate::support::play::{cast, choose_mode, spend_colorless};
    cast(s, name);
    if let Some(mode) = mode {
        choose_mode(s, mode);
    }
    if let Some(target) = target {
        assert!(s.choose_target(target), "{target:?} is offered");
    }
    spend_colorless(s);
}

/// Stone by Sunlight's first mode reaches only power 4 or greater; its
/// second makes a creature an indestructible artifact, so Bilbo's Deadly
/// Slice cannot destroy it and Thorin's Last Stand can target it, failing to
/// destroy it but still gaining 2 life.
#[test]
fn stone_by_sunlight_shields_a_creature_that_thorins_last_stand_can_then_target() {
    use crate::support::play::{cast, choose_mode};

    let names = [
        "Stone by Sunlight",
        "Bilbo's Deadly Slice",
        "Thorin's Last Stand",
        "Gray Ogre",
        "Craw Wurm",
    ];
    let mut s = five_color_setup(&names);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");

    let mut destroy = s.clone();
    cast(&mut destroy, "Stone by Sunlight");
    choose_mode(&mut destroy, 0);
    assert_eq!(offered_targets(&destroy), [Target::Permanent(wurm)]);

    // With no artifact or enchantment to target, the second mode is not
    // offered (CR 601.2c).
    let mut thorin = s.clone();
    cast(&mut thorin, "Thorin's Last Stand");
    assert!(!crate::support::inspect::has_action(&thorin, |a| matches!(
        a,
        managym::agent::action::Action::ChooseMode { mode: 1, .. }
    )));

    cast_choosing(
        &mut s,
        "Stone by Sunlight",
        Some(1),
        Some(Target::Permanent(ogre)),
    );
    settle(&mut s);
    let view = s.game().characteristics(ogre);
    assert!(view.types.is_artifact() && view.types.is_creature());
    assert!(view.keywords.has(Keyword::Indestructible));

    cast_choosing(
        &mut s,
        "Bilbo's Deadly Slice",
        None,
        Some(Target::Permanent(ogre)),
    );
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_some(), "indestructible");

    let life = s.life(0);
    cast_choosing(
        &mut s,
        "Thorin's Last Stand",
        Some(1),
        Some(Target::Permanent(ogre)),
    );
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_some());
    assert_eq!(s.life(0), life + 2);

    s.advance_to_active_step(1, StepKind::Main);
    let view = s.game().characteristics(ogre);
    assert!(!view.types.is_artifact() && !view.keywords.has(Keyword::Indestructible));
    assert!(s.game().state.permanents[wurm].is_some());
}

/// Thorin's Last Stand's team mode and Dwarven Provisioner's activation
/// pump each creature you control until end of turn.
#[test]
fn thorins_last_stand_and_dwarven_provisioner_pump_the_team_until_end_of_turn() {
    let mut s = five_color_setup(&["Thorin's Last Stand", "Dwarven Provisioner", "Gray Ogre"]);
    let provisioner = s.force_permanent_on_battlefield(0, "Dwarven Provisioner");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast_choosing(&mut s, "Thorin's Last Stand", Some(0), None);
    settle(&mut s);
    s.set_player_mana_pool(0, "3W");
    activate(&mut s, provisioner, 0);
    crate::support::play::spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.game().characteristics(provisioner).pt(), (5, 4));
    assert_eq!(s.game().characteristics(ogre).pt(), (5, 4));
    assert_eq!(s.game().characteristics(theirs).pt(), (2, 2));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
}

/// Dori's Treasure is an artifact entering under your control, so Fateful
/// Discovery draws, and each draw grows Ravenhill Flock.
#[test]
fn dori_treasure_draws_through_fateful_discovery_and_grows_ravenhill_flock() {
    use crate::support::inspect::{counters_of, hand};

    let mut s = five_color_setup(&[
        "Dori, Bearer of Friends",
        "Fateful Discovery",
        "Ravenhill Flock",
    ]);
    s.force_permanent_on_battlefield(0, "Fateful Discovery");
    let flock = s.force_permanent_on_battlefield(0, "Ravenhill Flock");
    let before = hand(&s, 0).len();
    enter_and_settle(&mut s, "Dori, Bearer of Friends");
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);
    assert_eq!(hand(&s, 0).len(), before + 1);
    assert_eq!(counters_of(&s, flock, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(s.game().characteristics(flock).pt(), (2, 3));
}

/// Confusticate and Bebother's second mode draws two (two Ravenhill Flock
/// counters) then discards one; its first counters a spell unless its
/// controller pays {4}.
#[test]
fn confusticate_and_bebother_counters_unless_four_or_draws_two_then_discards() {
    use crate::support::{
        inspect::{counters_of, hand, zone_of},
        play::{cast, choose, spend_colorless},
    };
    use managym::{agent::action::Action, state::zone::ZoneType};

    let mut s = five_color_setup(&["Confusticate and Bebother", "Ravenhill Flock", "Gray Ogre"]);
    let flock = s.force_permanent_on_battlefield(0, "Ravenhill Flock");
    let mut draw = s.clone();
    let before = hand(&draw, 0).len();
    cast_choosing(&mut draw, "Confusticate and Bebother", Some(1), None);
    pass_until(&mut draw, ActionSpaceKind::Discard);
    assert_eq!(hand(&draw, 0).len(), before + 2);
    settle(&mut draw);
    assert_eq!(hand(&draw, 0).len(), before + 1);
    assert_eq!(counters_of(&draw, flock, CounterKind::PlusOnePlusOne), 2);

    cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    let ogre = crate::support::inspect::stack_spell_card(&s, "Gray Ogre");
    cast_choosing(
        &mut s,
        "Confusticate and Bebother",
        Some(0),
        Some(Target::StackSpell(ogre)),
    );
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    let mut pay = s.clone();
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
    choose(&mut pay, |a| !matches!(a, Action::Decline { .. }));
    spend_colorless(&mut pay);
    settle(&mut pay);
    assert_eq!(zone_of(&pay, ogre), Some(ZoneType::Battlefield));
}

/// Uneasy Partings costs {2}{U} on an attacking nontoken creature and
/// {3}{U} otherwise; the target's owner chooses top or bottom.
#[test]
fn uneasy_partings_costs_less_on_an_attacking_nontoken_creature() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::{card_of, library, library_top, now, zone_of},
        play::{attack_with, choose_mode},
    };
    use managym::state::{player::ManaPayment, stack_object::StackObject, zone::ZoneType};

    let mut s = five_color_setup(&["Uneasy Partings", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    for (target, cost) in [(ogre, 3), (giant, 4)] {
        let mut fork = s.clone();
        fork.set_player_mana_pool(0, "4U");
        cast_choosing(
            &mut fork,
            "Uneasy Partings",
            None,
            Some(Target::Permanent(target)),
        );
        let Some(StackObject::Spell(spell)) = fork.game().state.stack_objects.last() else {
            panic!("Uneasy Partings is on the stack")
        };
        assert_eq!(spell.spent.total(), cost);
        if target == ogre {
            let card = card_of(&fork, ogre);
            pass_until(&mut fork, ActionSpaceKind::Modal);
            assert_eq!(fork.action_space().player, Some(PlayerId(0)));
            let mut bottom = fork.clone();
            choose_mode(&mut fork, 0);
            settle(&mut fork);
            assert_eq!(zone_of(&fork, card), Some(ZoneType::Library));
            assert_eq!(library_top(&fork, 0), now(&fork, card));
            choose_mode(&mut bottom, 1);
            settle(&mut bottom);
            assert_eq!(library(&bottom, 0)[0], now(&bottom, card));
        }
    }
}

/// The landfall effect sits between older and newer base setters in layer
/// 7b. Counters and pumps from either side of it apply in layer 7c.
#[test]
fn mirkwood_meditator_layers_base_setters_and_modifiers() {
    use crate::support::{
        game::{set_counters, until_end_of_turn},
        play::{choose, play_land},
    };
    use managym::{agent::action::Action, state::effect::Modification};

    let mut s = five_color_setup(&["Mirkwood Meditator"]);
    let meditator = s.force_permanent_on_battlefield(0, "Mirkwood Meditator");
    set_counters(&mut s, meditator, CounterKind::PlusOnePlusOne, 1);
    until_end_of_turn(&mut s, meditator, Modification::pump(2, 0));
    until_end_of_turn(
        &mut s,
        meditator,
        Modification::SetBasePt {
            power: Some(1),
            toughness: Some(6),
        },
    );
    assert_eq!(s.game().characteristics(meditator).pt(), (4, 7));
    play_land(&mut s, "Island");
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    let mut decline = s.clone();
    choose(&mut decline, |a| matches!(a, Action::Decline { .. }));
    settle(&mut decline);
    assert_eq!(decline.game().characteristics(meditator).pt(), (4, 7));
    choose(&mut s, |a| !matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(s.game().characteristics(meditator).pt(), (7, 3));
    until_end_of_turn(&mut s, meditator, Modification::pump(0, 2));
    assert_eq!(s.game().characteristics(meditator).pt(), (7, 5));
    until_end_of_turn(
        &mut s,
        meditator,
        Modification::SetBasePt {
            power: None,
            toughness: Some(5),
        },
    );
    assert_eq!(s.game().characteristics(meditator).pt(), (7, 8));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(meditator).pt(), (3, 5));
}

#[test]
fn mirkwood_meditator_lowering_toughness_makes_marked_damage_lethal() {
    use crate::support::{
        inspect::{card_of, now, permanent, zone_of},
        play::{choose, play_land},
    };
    use managym::{agent::action::Action, state::zone::ZoneType};

    let mut s = five_color_setup(&["Mirkwood Meditator", "Lightning Bolt"]);
    let meditator = s.force_permanent_on_battlefield(0, "Mirkwood Meditator");
    let card = card_of(&s, meditator);
    cast_choosing(
        &mut s,
        "Lightning Bolt",
        None,
        Some(Target::Permanent(meditator)),
    );
    settle(&mut s);
    assert_eq!(s.game().characteristics(meditator).pt(), (2, 4));
    assert_eq!(permanent(&s, meditator).damage, 3);

    play_land(&mut s, "Island");
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    let mut decline = s.clone();
    choose(&mut decline, |a| matches!(a, Action::Decline { .. }));
    settle(&mut decline);
    assert_eq!(permanent(&decline, meditator).damage, 3);
    decline.advance_to_active_step(1, StepKind::Main);
    assert_eq!(permanent(&decline, meditator).damage, 0);

    choose(&mut s, |a| !matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Graveyard));
}

/// Elven Raft-Steerer's landfall taps an opposing creature or untaps one of
/// yours, each mode offering only its own side's creatures.
#[test]
fn elven_raft_steerer_landfall_taps_theirs_or_untaps_yours() {
    use crate::support::{game::move_from_library, inspect::tapped, play::choose_mode};
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Elven Raft-Steerer", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Elven Raft-Steerer");
    let ours = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut().state.permanents[ours].as_mut().unwrap().tapped = true;
    move_from_library(&mut s, 0, "Island", ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::Modal);
    let mut untap = s.clone();
    choose_mode(&mut s, 0);
    assert_eq!(offered_targets(&s), [Target::Permanent(theirs)]);
    assert!(s.choose_target(Target::Permanent(theirs)));
    settle(&mut s);
    assert!(tapped(&s, theirs));

    choose_mode(&mut untap, 1);
    assert!(!offered_targets(&untap).contains(&Target::Permanent(theirs)));
    assert!(untap.choose_target(Target::Permanent(ours)));
    settle(&mut untap);
    assert!(!tapped(&untap, ours));
}

/// Eagle of the Great Shelf counts the other creatures you control as its
/// attack trigger resolves; Elvenking's Harper and Smaug's Fury grant their
/// combat words until end of turn.
#[test]
fn eagle_harper_and_smaugs_fury_change_combat_until_end_of_turn() {
    use crate::support::{game::clear_summoning_sickness, play::attack_with};

    let mut s = five_color_setup(&[
        "Eagle of the Great Shelf",
        "Elvenking's Harper",
        "Smaug's Fury",
        "Gray Ogre",
    ]);
    let eagle = s.force_permanent_on_battlefield(0, "Eagle of the Great Shelf");
    let harper = s.force_permanent_on_battlefield(0, "Elvenking's Harper");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, eagle);

    activate(&mut s, harper, 0);
    assert!(s.choose_target(Target::Permanent(eagle)));
    crate::support::play::spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.game().cant_be_blocked(eagle));

    cast_choosing(&mut s, "Smaug's Fury", None, Some(Target::Permanent(eagle)));
    settle(&mut s);
    let keywords = s.game().characteristics(eagle).keywords;
    assert!(keywords.has(Keyword::Reach) && keywords.has(Keyword::FirstStrike));

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, eagle);
    settle(&mut s);
    assert_eq!(
        s.game().characteristics(eagle).pt(),
        (7, 7),
        "2/5 +3/+0 +2/+2"
    );

    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(eagle).pt(), (2, 5));
    assert!(!s.game().cant_be_blocked(eagle));
}

/// Crude Bent Blade makes the targeted opponent sacrifice a creature of
/// their choice and equips for +2/+1; Front Porch Sentries, slain by Bilbo's
/// Deadly Slice, shrinks an opposing creature; Stony-Voiced Goblins makes
/// the opponent discard; Reverent Howl draws and drains or pumps with
/// lifelink.
#[test]
fn black_hob_cards_sacrifice_shrink_discard_and_drain() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{card_of, hand, offered_cards, zone_of},
        play::{select_card, target_opponent},
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&[
        "Crude Bent Blade",
        "Front Porch Sentries",
        "Bilbo's Deadly Slice",
        "Stony-Voiced Goblins",
        "Reverent Howl",
        "Gray Ogre",
        "Hill Giant",
    ]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let sentries = s.force_permanent_on_battlefield(0, "Front Porch Sentries");

    crate::support::play::enter_until_target(&mut s, "Crude Bent Blade");
    target_opponent(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    let mut offered = offered_cards(&s);
    offered.sort();
    let mut both = vec![card_of(&s, ogre), card_of(&s, giant)];
    both.sort();
    assert_eq!(offered, both);
    let giant_card = card_of(&s, giant);
    select_card(&mut s, giant_card);
    settle(&mut s);
    assert!(s.game().state.permanents[giant].is_none());
    let blade = permanent_named(&s, "Crude Bent Blade");
    activate(&mut s, blade, 0);
    assert!(s.choose_target(Target::Permanent(sentries)));
    crate::support::play::spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.game().characteristics(sentries).pt(), (4, 3));

    cast_choosing(
        &mut s,
        "Bilbo's Deadly Slice",
        None,
        Some(Target::Permanent(sentries)),
    );
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert_eq!(offered_targets(&s), [Target::Permanent(ogre)]);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (1, 1));

    let discarded = force_new_card_in_hand(&mut s, 1, "Hill Giant");
    s.game_mut().scenario_refresh_priority().unwrap();
    enter_and_settle(&mut s, "Stony-Voiced Goblins");
    assert_eq!(zone_of(&s, discarded), Some(ZoneType::Graveyard));

    let (hand_before, life_before) = (hand(&s, 1).len(), s.life(1));
    let mut drain = s.clone();
    cast_choosing(
        &mut drain,
        "Reverent Howl",
        Some(0),
        Some(Target::Player(PlayerId(1))),
    );
    settle(&mut drain);
    assert_eq!(hand(&drain, 1).len(), hand_before + 2);
    assert_eq!(drain.life(1), life_before - 2);

    let goblins = permanent_named(&s, "Stony-Voiced Goblins");
    cast_choosing(
        &mut s,
        "Reverent Howl",
        Some(1),
        Some(Target::Permanent(goblins)),
    );
    settle(&mut s);
    let view = s.game().characteristics(goblins);
    assert_eq!(view.pt(), (3, 3));
    assert!(view.keywords.has(Keyword::Lifelink));
}

/// Burn, Burn, Tree and Fern: I deals 6 to an opposing creature, II destroys
/// an opposing artifact, III and IV each add {R}, and the Saga is sacrificed
/// after IV.
#[test]
fn burn_burn_tree_and_fern_burns_breaks_then_adds_red_twice() {
    use crate::support::game::{put_onto_battlefield, set_counters};

    let mut s = five_color_setup(&["Burn, Burn, Tree and Fern", "Craw Wurm", "Sol Ring"]);
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let ring = s.force_permanent_on_battlefield(1, "Sol Ring");
    let ours = s.force_permanent_on_battlefield(0, "Sol Ring");
    let saga = put_onto_battlefield(&mut s, 0, "Burn, Burn, Tree and Fern");
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert_eq!(offered_targets(&s), [Target::Permanent(wurm)]);
    assert!(s.choose_target(Target::Permanent(wurm)));
    settle(&mut s);
    assert!(
        s.game().state.permanents[wurm].is_none(),
        "6 damage to a 6/4"
    );

    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert_eq!(offered_targets(&s), [Target::Permanent(ring)]);
    assert!(s.choose_target(Target::Permanent(ring)));
    settle(&mut s);
    assert!(s.game().state.permanents[ring].is_none());
    assert!(s.game().state.permanents[ours].is_some());

    set_counters(&mut s, saga, CounterKind::Lore, 2);
    for chapter in [3, 4] {
        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::Draw);
        s.set_player_mana_pool(0, "");
        s.advance_to_active_step(0, StepKind::Main);
        pass_until(&mut s, ActionSpaceKind::Priority);
        while !s.game().state.stack_objects.is_empty() {
            s.pass_priority();
        }
        assert_eq!(
            s.game().state.players[0].mana_pool.total(),
            1,
            "chapter {chapter} adds {{R}}"
        );
    }
    settle(&mut s);
    assert!(
        s.game().state.permanents[saga].is_none(),
        "sacrificed after IV"
    );
}

/// The creatures player 1 may declare as blockers of `attacker`, walking
/// each blocker's decision and declining it.
fn blockers_of(
    s: &mut crate::support::game::Scenario,
    attacker: managym::state::game_object::PermanentId,
) -> Vec<managym::state::game_object::PermanentId> {
    use managym::agent::action::Action;
    pass_until(s, ActionSpaceKind::DeclareBlocker);
    let mut blockers = Vec::new();
    while s.action_space().kind == ActionSpaceKind::DeclareBlocker {
        let actions = &s.action_space().actions;
        blockers.extend(actions.iter().filter_map(|action| match action {
            Action::DeclareBlocker {
                blocker,
                attacker: Some(blocked),
                ..
            } if *blocked == attacker => Some(*blocker),
            _ => None,
        }));
        s.decline_block();
    }
    blockers
}

/// Orcrist pumps and grants trample; when the equipped creature deals combat
/// damage to a player its controller chooses a creature type and makes a
/// Treasure per creature of that type, each drawing through Fateful
/// Discovery and growing Ravenhill Flock.
#[test]
fn orcrist_makes_a_treasure_per_creature_of_the_chosen_type() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::{counters_of, hand},
        play::{attack_with, choose_entry_value, resolve_top, spend_colorless},
    };

    let mut s = five_color_setup(&[
        "Orcrist, Goblin-cleaver",
        "Gray Ogre",
        "Bear Cub",
        "Fateful Discovery",
        "Ravenhill Flock",
    ]);
    let orcrist = s.force_permanent_on_battlefield(0, "Orcrist, Goblin-cleaver");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Bear Cub");
    s.force_permanent_on_battlefield(0, "Fateful Discovery");
    let flock = s.force_permanent_on_battlefield(0, "Ravenhill Flock");
    activate(&mut s, orcrist, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    let view = s.game().characteristics(ogre);
    assert_eq!(view.pt(), (4, 4));
    assert!(view.keywords.has(Keyword::Trample));

    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_until(
        |s| !s.game().state.stack_objects.is_empty(),
        "Orcrist's combat damage trigger".into(),
    );
    assert_eq!(s.life(1), 16);
    let cards = hand(&s, 0).len();
    resolve_top(&mut s);
    let mut bears = s.clone();
    choose_entry_value(&mut s, "Ogre");
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 2);
    assert_eq!(hand(&s, 0).len(), cards + 2);
    assert_eq!(counters_of(&s, flock, CounterKind::PlusOnePlusOne), 2);

    choose_entry_value(&mut bears, "Bear");
    settle(&mut bears);
    assert_eq!(
        bears
            .battlefield_permanents_named(0, "Treasure Token")
            .len(),
        1
    );
}

/// Troll Negotiations' counters land before the fight, so a 2/2 becomes a
/// 4/4 that kills a 3/3 and survives; Quarrel's bite deals damage one way.
#[test]
fn troll_negotiations_fights_with_its_counters_and_quarrel_bites_one_way() {
    use crate::support::play::{cast, spend_colorless};

    let mut s = five_color_setup(&["Troll Negotiations", "Quarrel", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let mut bite = s.clone();

    cast(&mut s, "Troll Negotiations");
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(giant)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[giant].is_none());
    let ogre_now = s.game().state.permanents[ogre].as_ref().expect("survives");
    assert_eq!(ogre_now.counter_count(CounterKind::PlusOnePlusOne), 2);
    assert_eq!(ogre_now.damage, 3);

    let theirs = bite.force_permanent_on_battlefield(1, "Gray Ogre");
    let ours = bite.force_permanent_on_battlefield(0, "Hill Giant");
    cast(&mut bite, "Quarrel");
    assert!(!offered_targets(&bite).contains(&Target::Permanent(giant)));
    assert!(bite.choose_target(Target::Permanent(ours)));
    assert!(!offered_targets(&bite).contains(&Target::Permanent(ogre)));
    assert!(bite.choose_target(Target::Permanent(theirs)));
    spend_colorless(&mut bite);
    settle(&mut bite);
    assert!(bite.game().state.permanents[theirs].is_none());
    assert_eq!(
        bite.game().state.permanents[ours].as_ref().unwrap().damage,
        0
    );
}

/// Little Bear untaps another creature you control and grows it only if it
/// is a Bear.
#[test]
fn little_bear_untaps_another_creature_and_grows_only_a_bear() {
    use crate::support::{
        inspect::{counters_of, now, permanent_of, tapped},
        play::enter_until_target,
    };

    let mut s = five_color_setup(&["Little Bear", "Ordinary Bear", "Gray Ogre"]);
    let bear = s.force_permanent_on_battlefield(0, "Ordinary Bear");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    for id in [bear, ogre] {
        s.game_mut().state.permanents[id].as_mut().unwrap().tapped = true;
    }
    let little = enter_until_target(&mut s, "Little Bear");
    let little = permanent_of(&s, now(&s, little)).unwrap();
    let mut offered = offered_targets(&s);
    offered.sort_by_key(|target| format!("{target:?}"));
    let mut expected = vec![Target::Permanent(bear), Target::Permanent(ogre)];
    expected.sort_by_key(|target| format!("{target:?}"));
    assert_eq!(offered, expected, "another creature you control");
    assert!(!offered.contains(&Target::Permanent(little)));
    let mut ogre_fork = s.clone();

    assert!(s.choose_target(Target::Permanent(bear)));
    settle(&mut s);
    assert!(!tapped(&s, bear));
    assert_eq!(counters_of(&s, bear, CounterKind::PlusOnePlusOne), 1);

    assert!(ogre_fork.choose_target(Target::Permanent(ogre)));
    settle(&mut ogre_fork);
    assert!(!tapped(&ogre_fork, ogre));
    assert_eq!(
        counters_of(&ogre_fork, ogre, CounterKind::PlusOnePlusOne),
        0
    );
}

/// Old Fat Spider draws when an opponent's spell targets it, not when its
/// controller's does, and creatures with power 2 or less can't block it;
/// Duskwatch Hunter can't be blocked by tokens and its entry counter grows
/// any creature.
#[test]
fn old_fat_spider_and_duskwatch_hunter_evade_and_spider_draws_when_targeted() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::{counters_of, hand},
        play::{attack_with, enter_until_target},
    };

    let mut s = five_color_setup(&[
        "Old Fat Spider",
        "Duskwatch Hunter",
        "Smaug's Fury",
        "Gray Ogre",
        "Hill Giant",
    ]);
    let spider = s.force_permanent_on_battlefield(0, "Old Fat Spider");
    let theirs = s.force_permanent_on_battlefield(1, "Old Fat Spider");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let cat = s
        .game_mut()
        .create_token("token.cat_1_1_w", PlayerId(1))
        .unwrap();

    let (ours_before, theirs_before) = (hand(&s, 0).len(), hand(&s, 1).len());
    cast_choosing(
        &mut s,
        "Smaug's Fury",
        None,
        Some(Target::Permanent(spider)),
    );
    settle(&mut s);
    cast_choosing(
        &mut s,
        "Smaug's Fury",
        None,
        Some(Target::Permanent(theirs)),
    );
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), ours_before, "own spell");
    assert_eq!(hand(&s, 1).len(), theirs_before + 1, "opponent's spell");

    let hunter = enter_until_target(&mut s, "Duskwatch Hunter");
    assert!(offered_targets(&s).contains(&Target::Permanent(giant)));
    assert!(s.choose_target(Target::Permanent(spider)));
    settle(&mut s);
    assert_eq!(counters_of(&s, spider, CounterKind::PlusOnePlusOne), 1);
    let hunter =
        crate::support::inspect::permanent_of(&s, crate::support::inspect::now(&s, hunter))
            .unwrap();

    for (attacker, blocks, cant) in [(spider, giant, ogre), (hunter, ogre, cat)] {
        let mut combat = s.clone();
        clear_summoning_sickness(&mut combat, attacker);
        combat.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut combat, attacker);
        let blockers = blockers_of(&mut combat, attacker);
        assert!(blockers.contains(&blocks));
        assert!(!blockers.contains(&cant));
    }
}

#[test]
fn old_fat_spider_draws_once_above_a_spell_that_targets_it_twice() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{hand, permanent, top_spell, zone_of},
        play::{cast_card, resolve_top},
    };
    use managym::state::{
        ability::{TargetRequirement, TargetSpec},
        stack_object::StackObject,
        zone::ZoneType,
    };

    let mut s = five_color_setup(&["Old Fat Spider", "Lightning Bolt", "Counterspell"]);
    let spider = s.force_permanent_on_battlefield(1, "Old Fat Spider");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    // Two independent target clauses may name the same object (CR 115.3).
    let declared = managym::state::ability::Effect::declare_target(TargetRequirement::one(
        TargetSpec::creature(),
    ));
    s.game_mut().state[bolt]
        .spell_effects
        .effects_mut()
        .unwrap()
        .splice(0..0, [declared.clone(), declared]);
    let counter = force_new_card_in_hand(&mut s, 1, "Counterspell");
    let before = hand(&s, 1).len();
    cast_card(&mut s, bolt);
    let target = Target::Permanent(spider);
    assert!(s.choose_target(target));
    assert!(s.choose_target(target));

    let [StackObject::Spell(spell), StackObject::TriggeredAbility(draw)] =
        s.game().state.stack_objects.as_slice()
    else {
        panic!("expected exactly one Spider trigger above the spell");
    };
    assert_eq!(spell.answers.chosen, [target, target]);
    assert_eq!(draw.controller, PlayerId(1));
    let spell = spell.object;

    let mut countered = s.clone();
    resolve_top(&mut s);
    assert_eq!(hand(&s, 1).len(), before + 1);
    assert_eq!(top_spell(&s).object, spell);
    assert_eq!(permanent(&s, spider).damage, 0);
    resolve_top(&mut s);
    assert!(permanent(&s, spider).damage > 0);
    assert_eq!(hand(&s, 1).len(), before + 1);

    countered.pass_priority();
    cast_card(&mut countered, counter);
    assert!(countered.choose_target(Target::StackSpell(spell)));
    resolve_top(&mut countered);
    assert_eq!(zone_of(&countered, bolt), Some(ZoneType::Graveyard));
    assert_eq!(hand(&countered, 1).len(), before - 1, "draw still pending");
    assert_eq!(countered.game().state.stack_objects.len(), 1);
    resolve_top(&mut countered);
    assert_eq!(hand(&countered, 1).len(), before, "Spider still draws once");
    assert_eq!(permanent(&countered, spider).damage, 0);
}

/// Gigantic Big Bear can't be countered: Confusticate and Bebother's
/// counter mode targets it, its controller declines to pay, and it still
/// resolves.
#[test]
fn gigantic_big_bear_resolves_through_an_unpaid_counter() {
    use crate::support::{
        inspect::{stack_spell_card, zone_of},
        play::{cast, choose, spend_colorless},
    };
    use managym::{agent::action::Action, state::zone::ZoneType};

    let mut s = five_color_setup(&["Gigantic Big Bear", "Confusticate and Bebother"]);
    cast(&mut s, "Gigantic Big Bear");
    spend_colorless(&mut s);
    let bear = stack_spell_card(&s, "Gigantic Big Bear");
    cast_choosing(
        &mut s,
        "Confusticate and Bebother",
        Some(0),
        Some(Target::StackSpell(bear)),
    );
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, bear), Some(ZoneType::Battlefield));
    let view = s
        .game()
        .characteristics(permanent_named(&s, "Gigantic Big Bear"));
    assert!(view.keywords.has(Keyword::Hexproof) && view.keywords.has(Keyword::Haste));
}

/// Warg Tactics destroys only a flier, or grows your creature and gives it
/// trample and hexproof until end of turn.
#[test]
fn warg_tactics_destroys_a_flier_or_shields_your_creature() {
    use crate::support::play::{cast, choose_mode};

    let mut s = five_color_setup(&["Warg Tactics", "Ravenhill Flock", "Gray Ogre"]);
    let flock = s.force_permanent_on_battlefield(1, "Ravenhill Flock");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ours = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let mut destroy = s.clone();
    cast(&mut destroy, "Warg Tactics");
    choose_mode(&mut destroy, 0);
    assert_eq!(offered_targets(&destroy), [Target::Permanent(flock)]);

    cast_choosing(
        &mut s,
        "Warg Tactics",
        Some(1),
        Some(Target::Permanent(ours)),
    );
    settle(&mut s);
    let view = s.game().characteristics(ours);
    assert_eq!(view.pt(), (3, 3));
    assert!(view.keywords.has(Keyword::Trample) && view.keywords.has(Keyword::Hexproof));
    s.advance_to_active_step(1, StepKind::Main);
    let view = s.game().characteristics(ours);
    assert_eq!(view.pt(), (3, 3));
    assert!(!view.keywords.has(Keyword::Hexproof));
}

/// Bejeweled Warg's combat damage grows a Wolf you control or makes a
/// Treasure; Attercop's landfall pumps it; Nori gives an attacking creature
/// first strike.
#[test]
fn green_combat_triggers_grow_wolves_pump_attercop_and_nori_grants_first_strike() {
    use crate::support::{
        game::{clear_summoning_sickness, move_from_library},
        inspect::counters_of,
        play::{attack_with, attack_with_group, choose_mode},
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&[
        "Bejeweled Warg",
        "Duskwatch Hunter",
        "Attercop",
        "Nori, Teller of Tales",
        "Gray Ogre",
    ]);
    let warg = s.force_permanent_on_battlefield(0, "Bejeweled Warg");
    let hunter = s.force_permanent_on_battlefield(0, "Duskwatch Hunter");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let attercop = s.force_permanent_on_battlefield(0, "Attercop");
    let nori = s.force_permanent_on_battlefield(0, "Nori, Teller of Tales");
    for id in [warg, ogre, nori] {
        clear_summoning_sickness(&mut s, id);
    }

    move_from_library(&mut s, 0, "Forest", ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    crate::support::play::resolve_everything(&mut s);
    assert_eq!(s.game().characteristics(attercop).pt(), (3, 2));

    let mut nori_fork = s.clone();
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, warg);
    pass_until(&mut s, ActionSpaceKind::Modal);
    assert_eq!(s.life(1), 17);
    let mut treasure = s.clone();
    choose_mode(&mut s, 0);
    let mut wolves = offered_targets(&s);
    wolves.sort_by_key(|target| format!("{target:?}"));
    let mut expected = vec![Target::Permanent(warg), Target::Permanent(hunter)];
    expected.sort_by_key(|target| format!("{target:?}"));
    assert_eq!(wolves, expected);
    assert!(s.choose_target(Target::Permanent(hunter)));
    settle(&mut s);
    assert_eq!(counters_of(&s, hunter, CounterKind::PlusOnePlusOne), 1);
    choose_mode(&mut treasure, 1);
    settle(&mut treasure);
    assert_eq!(
        treasure
            .battlefield_permanents_named(0, "Treasure Token")
            .len(),
        1
    );

    nori_fork.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut nori_fork, &[nori, ogre]);
    pass_until(&mut nori_fork, ActionSpaceKind::ChooseTarget);
    let offered = offered_targets(&nori_fork);
    assert!(offered.contains(&Target::Permanent(ogre)));
    assert!(!offered.contains(&Target::Permanent(warg)), "not attacking");
    assert!(nori_fork.choose_target(Target::Permanent(ogre)));
    settle(&mut nori_fork);
    assert!(nori_fork
        .game()
        .characteristics(ogre)
        .keywords
        .has(Keyword::FirstStrike));
}

#[test]
fn cantankerous_keepers_affinity_pays_the_tax_but_not_the_green_mana() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_from_library},
        play::{cast_card, castable},
    };
    use managym::state::{
        cost_modification::{CostModification, CostSubject},
        player::ManaPayment,
        zone::ZoneType,
    };

    let mut s = five_color_unfunded_setup(&["Cantankerous Keepers"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    for _ in 0..5 {
        s.game_mut()
            .create_token("token.elf_warrior", PlayerId(0))
            .unwrap();
    }

    for (zone, tax, color) in [(ZoneType::Hand, 1, "G"), (ZoneType::Exile, 6, "U")] {
        let mut s = s.clone();
        let keepers = move_from_library(&mut s, 0, "Cantankerous Keepers", zone);
        if zone == ZoneType::Exile {
            grant_alternative_cast(&mut s, keepers, "{U}");
        }
        s.game_mut().state[keepers]
            .statics
            .push(CostModification::increase(CostSubject::This, tax).into());
        s.set_player_mana_pool(0, color);
        assert!(
            !castable(&mut s, keepers),
            "five Elves leave one generic owed"
        );
        s.game_mut()
            .create_token("token.elf_warrior", PlayerId(0))
            .unwrap();
        s.set_player_mana_pool(0, "6");
        assert!(
            !castable(&mut s, keepers),
            "six Elves cannot pay colored mana"
        );
        s.set_player_mana_pool(0, color);
        cast_card(&mut s, keepers);
        assert_cast_price(&s, color, 6);
    }
}

/// Cantankerous Keepers costs {1} less per Elf you control and returns every
/// Elf card it mills; Guardian of the Halls grows by three counters.
#[test]
fn cantankerous_keepers_costs_less_per_elf_and_keeps_every_milled_elf() {
    use crate::support::{
        game::pin_top,
        inspect::{counters_of, hand, top_spell, zone_of},
        play::cast,
    };
    use managym::state::{player::ManaPayment, zone::ZoneType};

    let mut s = five_color_setup(&[
        "Cantankerous Keepers",
        "Guardian of the Halls",
        "Llanowar Elves",
        "Gray Ogre",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let guardian = s.force_permanent_on_battlefield(0, "Guardian of the Halls");
    let milled = pin_top(
        &mut s,
        &[
            "Llanowar Elves",
            "Island",
            "Guardian of the Halls",
            "Gray Ogre",
        ],
    );
    cast(&mut s, "Cantankerous Keepers");
    assert_eq!(top_spell(&s).spent.total(), 4);
    settle(&mut s);
    let in_hand = hand(&s, 0);
    assert_eq!(in_hand.len(), 2);
    let zones: Vec<_> = milled.iter().map(|card| zone_of(&s, *card)).collect();
    assert_eq!(
        zones,
        [
            Some(ZoneType::Hand),
            Some(ZoneType::Graveyard),
            Some(ZoneType::Hand),
            Some(ZoneType::Graveyard)
        ]
    );

    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    activate(&mut s, guardian, 0);
    settle(&mut s);
    assert_eq!(counters_of(&s, guardian, CounterKind::PlusOnePlusOne), 3);
    assert_eq!(s.game().characteristics(guardian).pt(), (5, 5));
}

/// Giant's Boulder scries 2 on entry and sacrifices to destroy a permanent;
/// Thrór's Map finds a basic land for your hand and loots; Well-Worn
/// Spatula gains 2 life and equips for +1/+1.
#[test]
fn hob_artifacts_scry_destroy_fetch_loot_and_equip() {
    use crate::support::{
        game::move_card,
        inspect::{hand, library_card, offered_cards},
        play::{select_card, spend_colorless},
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&[
        "Giant's Boulder",
        "Thrór's Map",
        "Well-Worn Spatula",
        "Gray Ogre",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");

    let boulder = library_card(&s, 0, "Giant's Boulder");
    move_card(&mut s, boulder, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::Scry);
    settle(&mut s);
    let boulder = permanent_named(&s, "Giant's Boulder");
    activate(&mut s, boulder, 1);
    assert!(s.choose_target(Target::Permanent(theirs)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[theirs].is_none());
    assert!(s.game().state.permanents[boulder].is_none(), "sacrificed");

    let before = hand(&s, 0).len();
    let map = library_card(&s, 0, "Thrór's Map");
    move_card(&mut s, map, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let offered = offered_cards(&s);
    assert!(offered
        .iter()
        .all(|card| ["Plains", "Island", "Swamp", "Mountain", "Forest"]
            .contains(&s.game().state[*card].name.as_str())));
    let forest = *offered
        .iter()
        .find(|card| s.game().state[**card].name == "Forest")
        .unwrap();
    select_card(&mut s, forest);
    settle(&mut s);
    assert_eq!(
        crate::support::inspect::zone_of(&s, forest),
        Some(ZoneType::Hand)
    );
    let map = permanent_named(&s, "Thrór's Map");
    activate(&mut s, map, 0);
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Discard);
    assert_eq!(hand(&s, 0).len(), before + 2);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 1);

    let life = s.life(0);
    enter_and_settle(&mut s, "Well-Worn Spatula");
    assert_eq!(s.life(0), life + 2);
    let spatula = permanent_named(&s, "Well-Worn Spatula");
    activate(&mut s, spatula, 0);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(ogre)));
    }
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 3));
}

/// Bard replaces every draw but the first one its controller draws in each
/// of their draw steps (CR 504.1): an upkeep draw is replaced, the draw
/// step's turn-based draw is not, a later draw that step is. Each replaced
/// draw draws exactly two: Bard does not apply to the draws it made (CR
/// 614.5). An opponent's draws are untouched.
#[test]
fn bard_draws_two_except_the_first_card_of_each_draw_step() {
    use crate::support::inspect::hand;
    let mut s = five_color_setup(&["Bard, King of Dale"]);
    enter_and_settle(&mut s, "Bard, King of Dale");
    s.advance_to_active_step(1, StepKind::Main);
    let opponent = hand(&s, 1).len();
    s.game_mut().draw_cards(PlayerId(1), 1);
    assert_eq!(
        hand(&s, 1).len(),
        opponent + 1,
        "only its controller's draws"
    );

    s.advance_to_active_step(0, StepKind::Upkeep);
    let before = hand(&s, 0).len();
    s.game_mut().draw_cards(PlayerId(0), 1);
    assert_eq!(hand(&s, 0).len(), before + 2, "upkeep draws are replaced");

    s.advance_to_active_step(0, StepKind::Draw);
    assert_eq!(hand(&s, 0).len(), before + 3, "the draw step's first draw");
    s.game_mut().draw_cards(PlayerId(0), 1);
    assert_eq!(hand(&s, 0).len(), before + 5, "a second draw that step");

    s.advance_to_active_step(0, StepKind::Main);
    s.game_mut().draw_cards(PlayerId(0), 1);
    assert_eq!(hand(&s, 0).len(), before + 7);
    assert_eq!(s.game().state.turn.history[0].cards_drawn, 7);

    // One creation under its controller makes twice as many tokens.
    s.game_mut().create_token("token.treasure", PlayerId(0));
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 2);
}

/// "The number of cards drawn this way" counts the draws a replacement
/// made in the draw's place: Rise of the Deathbringer draws three (Bard's
/// power), each replaced by two, and its caster loses six.
#[test]
fn bard_doubles_the_cards_drawn_this_way() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::hand,
        play::{cast_card, choose_mode, pay_rest, resolve_top},
    };
    let mut s = five_color_setup(&["Bard, King of Dale", "Rise of the Deathbringer"]);
    enter_and_settle(&mut s, "Bard, King of Dale");
    let spell = force_new_card_in_hand(&mut s, 0, "Rise of the Deathbringer");
    let before = hand(&s, 0).len() - 1;
    let life = s.life(0);
    cast_card(&mut s, spell);
    choose_mode(&mut s, 0);
    pay_rest(&mut s);
    resolve_top(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 6);
    assert_eq!(s.life(0), life - 6);
}

/// With Bard and Eruth, the affected player orders the two draw
/// replacements for each draw (CR 616.1). Bard first draws two cards, and
/// Eruth replaces each of those: four cards exiled per draw. Eruth first
/// exiles two cards and draws nothing for Bard to replace.
#[test]
fn bard_and_eruth_draw_replacements_are_ordered_per_draw() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{hand, offer_labels},
        play::{cast_card, choose_mode, pay_rest, resolve_top},
    };
    use managym::state::zone::ZoneType;
    for bard_first in [true, false] {
        let mut s = five_color_setup(&[
            "Bard, King of Dale",
            "Eruth, Tormented Prophet",
            "Divination",
        ]);
        enter_and_settle(&mut s, "Bard, King of Dale");
        enter_and_settle(&mut s, "Eruth, Tormented Prophet");
        let divination = force_new_card_in_hand(&mut s, 0, "Divination");
        let before = hand(&s, 0).len() - 1;
        let exiled = s.game().state.zones.size(ZoneType::Exile, PlayerId(0));
        cast_card(&mut s, divination);
        pay_rest(&mut s);
        resolve_top(&mut s);
        let mut orders = 0;
        while s.action_space().kind == ActionSpaceKind::Modal {
            let labels = offer_labels(&s);
            let bard = labels
                .iter()
                .position(|label| label.contains("Bard"))
                .unwrap_or_else(|| panic!("Bard offered: {labels:?}"));
            choose_mode(&mut s, if bard_first { bard } else { 1 - bard });
            orders += 1;
        }
        settle(&mut s);
        assert_eq!(orders, 2, "one order per Divination draw");
        assert_eq!(hand(&s, 0).len(), before, "every draw was replaced");
        assert_eq!(s.game().state.turn.history[0].cards_drawn, 0);
        assert_eq!(
            s.game().state.zones.size(ZoneType::Exile, PlayerId(0)),
            exiled + if bard_first { 8 } else { 4 }
        );
    }
}

#[test]
fn bard_replacements_multiply_for_each_bard() {
    use crate::support::{inspect::hand, play::cast};
    use managym::state::player::ManaPayment;

    for bards in 1..=3 {
        let mut s = five_color_setup(&[
            "Bard, King of Dale",
            "Sakashima of a Thousand Faces",
            "Divination",
            "Long-Bodied Grey Dog",
        ]);
        s.game_mut().mana_payment = [ManaPayment::Auto; 2];
        s.force_permanent_on_battlefield(0, "Sakashima of a Thousand Faces");
        for _ in 0..bards {
            enter_and_settle(&mut s, "Bard, King of Dale");
        }
        assert_eq!(
            s.battlefield_permanents_named(0, "Bard, King of Dale")
                .len(),
            bards
        );

        let before = hand(&s, 0).len();
        cast(&mut s, "Divination");
        settle(&mut s);
        assert_eq!(hand(&s, 0).len() - before, 2 * (1 << bards));

        enter_and_settle(&mut s, "Long-Bodied Grey Dog");
        assert_eq!(
            s.battlefield_permanents_named(0, "Treasure Token").len(),
            1 << bards
        );
    }
}

#[test]
fn bard_doubles_each_kind_in_one_token_creation_in_either_replacement_order() {
    use crate::support::{
        inspect::offer_labels,
        play::{cast, choose_mode, resolve_top},
    };
    use managym::state::player::ManaPayment;

    for bard_first in [true, false] {
        let mut s = five_color_setup(&[
            "Bard, King of Dale",
            "Draconic Visitor",
            "Face Yourself",
            "Gray Ogre",
            "Solemn Simulacrum",
        ]);
        s.game_mut().mana_payment = [ManaPayment::Auto; 2];
        enter_and_settle(&mut s, "Bard, King of Dale");
        enter_and_settle(&mut s, "Draconic Visitor");
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        s.force_permanent_on_battlefield(1, "Solemn Simulacrum");
        cast(&mut s, "Face Yourself");
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        resolve_top(&mut s);
        assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
        let labels = offer_labels(&s);
        assert_eq!(labels.len(), 2, "{labels:?}");
        let bard = labels
            .iter()
            .position(|label| label.contains("Bard"))
            .expect("Bard's replacement");
        choose_mode(&mut s, if bard_first { bard } else { 1 - bard });
        settle(&mut s);

        assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 2);
        assert_eq!(s.battlefield_permanents_named(0, "Dragon Token").len(), 2);
        assert!(s
            .battlefield_permanents_named(0, "Solemn Simulacrum")
            .is_empty());
    }
}

#[test]
fn bard_doubled_twins_enter_together_and_both_leave_at_the_end_step() {
    use crate::support::{
        game::{clear_summoning_sickness, inject_ability},
        inspect::{card_of, zone_of},
        play::cast,
    };
    use managym::flow::event::GameEvent;
    use managym::state::{
        ability::{Ability, Condition, Effect, ObjectSelector, TriggerCondition, TriggerSubject},
        player::ManaPayment,
        predicate::CardPredicate,
        zone::ZoneType,
    };

    let mut s = five_color_setup(&["Bard, King of Dale", "Gray Ogre", "Splinter Twin"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let bard = enter_and_settle(&mut s, "Bard, King of Dale");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let tokens = CardPredicate::token();
    // Each entry must already see both twins for its trigger to be created.
    inject_ability(
        &mut s,
        bard,
        Ability::Triggered {
            condition: TriggerCondition::EntersTheBattlefield {
                subject: TriggerSubject::you_control(tokens.clone()),
                per: managym_state::ability::Per::Object,
            },
            intervening_if: Some(Condition::at_least(
                ObjectSelector::each_you_control(tokens).count(),
                2,
            )),
            program: vec![Effect::gain_life(1)].into(),
        },
    );
    clear_summoning_sickness(&mut s, ogre);
    cast(&mut s, "Splinter Twin");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let life = s.life(0);
    activate(&mut s, ogre, 0);
    settle(&mut s);
    let copies: Vec<_> = s
        .battlefield_permanents_named(0, "Gray Ogre")
        .into_iter()
        .filter(|&id| id != ogre)
        .collect();
    let &[first, second] = copies.as_slice() else {
        panic!("two twins")
    };
    let values = s.game().characteristics(first);
    assert_eq!(values, s.game().characteristics(second));
    assert_eq!(values.pt(), (2, 2));
    assert!(values.keywords.has(Keyword::Haste));
    assert_eq!(s.life(0), life + 2, "both entries saw the full batch");

    let twins = [first, second].map(|id| card_of(&s, id));
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre"), [ogre]);
    let events = s.drain_events();
    for token in twins {
        assert!(events.iter().any(|event| matches!(
            event,
            GameEvent::CardMoved { departed: Some(id), from: Some(ZoneType::Battlefield), to: ZoneType::Exile, .. }
                if *id == token
        )));
        assert_eq!(zone_of(&s, token), None);
    }
}

#[test]
fn bard_doubled_token_copies_make_independent_entry_choices() {
    use crate::support::{
        game::{clear_summoning_sickness, set_counters},
        inspect::counters,
        play::{cast, choose_mode, resolve_top},
    };
    use managym::state::player::ManaPayment;

    let mut s = five_color_setup(&[
        "Bard, King of Dale",
        "Clone",
        "Mossborn Hydra",
        "Wind Drake",
        "Splinter Twin",
    ]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    enter_and_settle(&mut s, "Bard, King of Dale");
    let clone = s.force_permanent_on_battlefield(0, "Clone");
    let hydra = s.force_permanent_on_battlefield(1, "Mossborn Hydra");
    let drake = s.force_permanent_on_battlefield(1, "Wind Drake");
    // Keep the uncopied Clone and its donor alive without changing their copiable values.
    set_counters(&mut s, clone, CounterKind::PlusOnePlusOne, 2);
    set_counters(&mut s, hydra, CounterKind::PlusOnePlusOne, 3);
    clear_summoning_sickness(&mut s, clone);
    cast(&mut s, "Splinter Twin");
    assert!(s.choose_target(Target::Permanent(clone)));
    settle(&mut s);
    activate(&mut s, clone, 0);
    resolve_top(&mut s);
    assert_eq!(
        s.action_space().kind,
        ActionSpaceKind::Modal,
        "choose which token to decide first"
    );
    choose_mode(&mut s, 0);
    assert!(s.choose_target(Target::Permanent(hydra)));
    assert!(
        s.battlefield_permanents_named(0, "Mossborn Hydra")
            .is_empty(),
        "neither token has entered"
    );
    assert!(s.choose_target(Target::Permanent(drake)));
    settle(&mut s);
    let hydra_copy = permanent_named(&s, "Mossborn Hydra");
    let drake_copy = permanent_named(&s, "Wind Drake");
    assert_eq!(counters(&s, hydra_copy), 1);
    assert_eq!(counters(&s, drake_copy), 0);
    assert_eq!(s.game().characteristics(hydra_copy).pt(), (1, 1));
    assert!(s
        .game()
        .characteristics(drake_copy)
        .keywords
        .has(Keyword::Flying));
}

const ARMY: &str = "Goblin Army Token";

fn army_counters(s: &crate::support::game::Scenario, player: usize) -> Vec<i32> {
    s.battlefield_permanents_named(player, ARMY)
        .into_iter()
        .map(|army| crate::support::inspect::counters_of(s, army, CounterKind::PlusOnePlusOne))
        .collect()
}

/// Enter `name` for player 0 and stop at its first decision that is not
/// priority, passing to put its entry trigger on the stack and resolve it.
fn enter_until_decision(s: &mut crate::support::game::Scenario, name: &str) {
    use crate::support::{game::move_card, inspect::library_card};
    use managym::state::zone::ZoneType;
    let card = library_card(s, 0, name);
    move_card(s, card, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    for _ in 0..10 {
        if s.action_space().kind != ActionSpaceKind::Priority
            || s.game().state.stack_objects.is_empty() && s.game().state.pending_triggers.is_empty()
        {
            return;
        }
        s.pass_priority();
    }
}

// Release notes: hob/amass #1 (CR 701.47a)
#[test]
fn amass_creates_an_army_only_when_you_control_none() {
    use crate::support::{game::until_end_of_turn, inspect::card_of};
    use managym::state::{effect::Modification, game_object::ObjectKind, mana::Color};

    let mut s = five_color_setup(&["Goblin-town Flunkies"]);
    enter_and_settle(&mut s, "Goblin-town Flunkies");
    let [army] = s.battlefield_permanents_named(0, ARMY)[..] else {
        panic!("one new Goblin Army");
    };
    let token = card_of(&s, army);
    let printed = &s.game().state[token];
    assert_eq!(printed.kind(), ObjectKind::Token);
    assert_eq!((printed.power, printed.toughness), (Some(0), Some(0)));
    let view = s.game().characteristics(army);
    assert!(view.types.is_creature() && view.has_subtype("Goblin") && view.has_subtype("Army"));
    assert_eq!(view.colors, [Color::Black].into());
    assert_eq!(view.pt(), (1, 1));
    assert_eq!(army_counters(&s, 0), [1]);

    until_end_of_turn(
        &mut s,
        army,
        Modification::SetCreatureTypes(vec!["Army".into()]),
    );
    enter_and_settle(&mut s, "Goblin-town Flunkies");
    assert_eq!(s.battlefield_permanents_named(0, ARMY), [army]);
    assert_eq!(card_of(&s, army), token);
    assert_eq!(army_counters(&s, 0), [2]);
    let view = s.game().characteristics(army);
    assert_eq!(view.pt(), (2, 2));
    assert!(view.has_subtype("Goblin") && view.has_subtype("Army"));
}

/// CR 111.13: a permanent spell copy resolves as a token, but the token is
/// not created. The same Bard does double explicitly created tokens.
#[test]
fn bard_doubles_created_tokens_but_not_permanent_spell_copies() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{card_of, now, offered_cards_with_aliases, permanent_of},
        play::{cast, cast_card, resolve_top, spend_colorless},
    };
    use managym::state::ability::{CopyTargets, Effect, ObjectSelector, TargetSpec};

    let mut s = five_color_setup(&[
        "Bard, King of Dale",
        "Gray Ogre",
        "Lightning Bolt",
        "Goblin-town Flunkies",
    ]);
    enter_and_settle(&mut s, "Bard, King of Dale");
    let copier = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    let spec = TargetSpec::spell();
    s.game_mut().state[copier].spell_effects = vec![Effect::CopySpell {
        what: ObjectSelector::target(spec),
        exceptions: Vec::new(),
        targets: CopyTargets::MayChooseNew,
    }]
    .into();

    let ogre = cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    let original = now(&s, ogre);
    cast_card(&mut s, copier);
    assert!(s.choose_target(Target::StackSpell(original)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 2);
    resolve_top(&mut s);
    let [copy] = s.battlefield_permanents_named(0, "Gray Ogre")[..] else {
        panic!("one resolving copy becomes one token");
    };
    assert!(!s.game().state[card_of(&s, copy)].is_card());
    assert!(
        permanent_of(&s, ogre).is_none(),
        "the original is still a spell"
    );
    resolve_top(&mut s);
    assert!(permanent_of(&s, ogre).is_some());
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 2);

    // Creating an Army offers two candidates before the unchosen 0/0 dies.
    enter_until_decision(&mut s, "Goblin-town Flunkies");
    assert_eq!(offered_cards_with_aliases(&s).len(), 2);
    settle(&mut s);
}

/// Bard doubles the amassed Army token (CR 701.47a creates "a" token, and
/// Bard's replacement makes two). The controller chooses which receives the
/// counter; Goblin Plate Mail attaches to that one, and the other 0/0 dies.
#[test]
fn amass_under_bard_chooses_the_army_goblin_plate_mail_attaches_to() {
    use crate::support::inspect::{offered_cards_with_aliases, permanent};
    use crate::support::play::select_card;
    use managym::{flow::event::GameEvent, state::zone::ZoneType};
    let mut s = five_color_setup(&["Bard, King of Dale", "Goblin Plate Mail"]);
    enter_and_settle(&mut s, "Bard, King of Dale");
    enter_until_decision(&mut s, "Goblin Plate Mail");
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    // The two identical Armies fold into one offer with an alias.
    let armies = offered_cards_with_aliases(&s);
    assert_eq!(armies.len(), 2, "both created Armies are offered");
    select_card(&mut s, armies[0]);
    settle(&mut s);
    assert!(
        s.game().state.events.iter().any(|event| matches!(
            event,
            GameEvent::CardMoved {
                departed: Some(object),
                from: Some(ZoneType::Battlefield),
                to: ZoneType::Graveyard,
                ..
            } if *object == armies[1]
        )),
        "the unchosen 0/0 goes to the graveyard before ceasing to exist"
    );
    let survivors = s.battlefield_permanents_named(0, ARMY);
    assert_eq!(survivors.len(), 1, "the unchosen 0/0 Army dies");
    let chosen = survivors[0];
    assert_eq!(army_counters(&s, 0), vec![1]);
    let mail = permanent_named(&s, "Goblin Plate Mail");
    assert_eq!(
        permanent(&s, mail).attached_object(),
        Some(permanent(&s, chosen).object)
    );
    let view = s.game().characteristics(chosen);
    assert_eq!((view.power, view.toughness), (2, 1));
    assert!(view.keywords.has(Keyword::Menace));
}

// Release notes: hob/amass #3 (CR 701.47a)
#[test]
fn goblin_plate_mail_can_choose_either_distinct_army() {
    use crate::support::{
        game::until_end_of_turn,
        inspect::{card_of, counters_of, permanent},
        play::select_card,
    };
    use managym::state::effect::Modification;
    let mut s = five_color_setup(&[
        "Goblin-town Flunkies",
        "Taurean Mauler",
        "Goblin Plate Mail",
    ]);
    enter_and_settle(&mut s, "Goblin-town Flunkies");
    let [orc] = s.battlefield_permanents_named(0, ARMY)[..] else {
        panic!("one Goblin Army");
    };
    // Set up a non-Goblin Army alongside an Army with changeling.
    until_end_of_turn(
        &mut s,
        orc,
        Modification::SetCreatureTypes(vec!["Orc".into(), "Army".into()]),
    );
    let mauler = s.force_permanent_on_battlefield(0, "Taurean Mauler");
    enter_until_decision(&mut s, "Goblin Plate Mail");
    let count =
        |s: &crate::support::game::Scenario, id| counters_of(s, id, CounterKind::PlusOnePlusOne);
    for army in [orc, mauler] {
        let mut branch = s.clone();
        let selected = card_of(&branch, army);
        select_card(&mut branch, selected);
        settle(&mut branch);
        assert_eq!(count(&branch, orc), 1 + i32::from(army == orc));
        assert_eq!(count(&branch, mauler), i32::from(army == mauler));
        let view = branch.game().characteristics(orc);
        assert!(view.has_subtype("Orc") && view.has_subtype("Army"));
        assert_eq!(view.has_subtype("Goblin"), army == orc);
        let mail = permanent_named(&branch, "Goblin Plate Mail");
        assert_eq!(permanent(&branch, mail).attached_object(), Some(selected));
    }
}

/// The Army an amass chose is part of the resolving frame the policy reads.
/// Doubling Season makes two Armies; after one is chosen, Doubling Season
/// and Caradora both apply to its counter, so the frame waits on a
/// replacement choice with the Army bound under "amassed".
#[test]
fn amass_shows_the_chosen_army_while_a_counter_replacement_is_pending() {
    use crate::support::inspect::offered_cards_with_aliases;
    use crate::support::play::select_card;
    use managym::cards::tokens::{name_value, TokenKind};
    let mut s = five_color_setup(&[
        "Doubling Season",
        "Caradora, Heart of Alacria",
        "Goblin Plate Mail",
    ]);
    s.force_permanent_on_battlefield(0, "Doubling Season");
    s.force_permanent_on_battlefield(0, "Caradora, Heart of Alacria");
    enter_until_decision(&mut s, "Goblin Plate Mail");
    let armies = offered_cards_with_aliases(&s);
    assert_eq!(armies.len(), 2, "Doubling Season made two Armies");
    select_card(&mut s, armies[0]);
    assert_ne!(s.action_space().kind, ActionSpaceKind::Priority);
    let army = s.game().state[crate::support::inspect::now(&s, armies[0])]
        .definition_id
        .0;
    let amassed = (TokenKind::Text as u16, name_value("amassed"));
    let frame = Observation::for_player(s.game(), PlayerId(0))
        .continuation
        .into_iter()
        .find(|frame| frame.effect_execution.contains(&amassed))
        .expect("the pending frame names the amassed Army");
    assert!(frame
        .effect_execution_references
        .iter()
        .any(|reference| reference.definition == Some(army)));
    let capture = s.game().capture_decision(PlayerId(0), 0).unwrap();
    assert!(capture.frames.iter().any(|frame| frame
        .effect_execution_description
        .as_deref()
        .is_some_and(|description| description.contains("amassed: "))));
}

/// Rage into the Valley under Bard draws two for its one draw, then its
/// amass makes two Armies and grows the one chosen.
#[test]
fn rage_into_the_valley_draws_then_amasses_under_bard() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{hand, offered_cards_with_aliases},
        play::{cast_card, pay_rest, resolve_top, select_card},
    };
    let mut s = five_color_setup(&["Bard, King of Dale", "Rage into the Valley"]);
    enter_and_settle(&mut s, "Bard, King of Dale");
    let spell = force_new_card_in_hand(&mut s, 0, "Rage into the Valley");
    let before = hand(&s, 0).len() - 1;
    let life = s.life(0);
    cast_card(&mut s, spell);
    pay_rest(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    let armies = offered_cards_with_aliases(&s);
    assert_eq!(armies.len(), 2);
    select_card(&mut s, armies[1]);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 2);
    assert_eq!(s.life(0), life - 1);
    assert_eq!(army_counters(&s, 0), vec![2]);
}

/// Azog destroys another creature and that creature's controller amasses
/// Goblins equal to its last known power; Azog's controller draws only for
/// their own creature.
#[test]
fn azog_makes_the_destroyed_creatures_controller_amass_its_power() {
    use crate::support::inspect::hand;
    for own in [false, true] {
        let mut s = five_color_setup(&["Azog, Moria's Ruin", "Craw Wurm"]);
        let victim = s.force_permanent_on_battlefield(usize::from(!own), "Craw Wurm");
        let controller = usize::from(!own);
        let cards = hand(&s, 0).len();
        enter_until_decision(&mut s, "Azog, Moria's Ruin");
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::Permanent(victim)));
        }
        settle(&mut s);
        assert!(s.game().state.permanents[victim].is_none(), "destroyed");
        assert_eq!(army_counters(&s, controller), vec![6]);
        assert!(army_counters(&s, 1 - controller).is_empty());
        assert_eq!(hand(&s, 0).len(), cards + usize::from(own));
    }
}

/// Bolg sacrifices a 6-power creature to deal 6 damage to a 2/2: the 4
/// excess damage amasses Goblins 4.
#[test]
fn bolg_amasses_the_excess_of_the_sacrificed_creatures_power() {
    use crate::support::{inspect::offered_cards, play::select_card};
    let mut s = five_color_setup(&["Bolg of the North", "Craw Wurm", "Gray Ogre"]);
    let wurm = s.force_permanent_on_battlefield(0, "Craw Wurm");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let wurm_object = crate::support::inspect::permanent(&s, wurm).object;
    enter_until_decision(&mut s, "Bolg of the North");
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    assert_eq!(offered_cards(&s), vec![wurm_object]);
    select_card(&mut s, wurm_object);
    for _ in 0..10 {
        match s.action_space().kind {
            ActionSpaceKind::ChooseTarget => {
                assert!(s.choose_target(Target::Permanent(ogre)));
            }
            ActionSpaceKind::Priority
                if s.game().state.stack_objects.is_empty()
                    && s.game().state.pending_triggers.is_empty() =>
            {
                break
            }
            // The one Army the amass creates.
            ActionSpaceKind::LookAndSelect => s.step_action(0),
            _ => s.pass_priority(),
        }
    }
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_none());
    assert_eq!(army_counters(&s, 0), vec![4]);
}

/// "When this creature dies, amass Goblins X, where X is this creature's
/// power" reads its last known power, counters included (CR 608.2h).
#[test]
fn rhovanion_rampager_amasses_its_last_known_power() {
    use crate::support::{game::set_counters, play::bolt};
    let mut s = five_color_setup(&["Rhovanion Rampager", "Lightning Bolt"]);
    let rampager = s.force_permanent_on_battlefield(0, "Rhovanion Rampager");
    set_counters(&mut s, rampager, CounterKind::PlusOnePlusOne, 1);
    bolt(&mut s, rampager);
    settle(&mut s);
    assert_eq!(army_counters(&s, 0), vec![4]);
}

#[test]
fn rampager_and_tom_count_sacrificed_power_with_counters() {
    use crate::support::{
        game::{clear_summoning_sickness, set_counters},
        inspect::{card_of, counters_of, hand, zone_of},
        play::{attack_with, select_card, spend_colorless},
    };
    use managym::state::zone::ZoneType;

    for name in ["Rhovanion Rampager", "Tom, Bert, and William"] {
        let mut s = five_color_setup(&[name, "Gray Ogre", "Hill Giant"]);
        let source = s.force_permanent_on_battlefield(0, name);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let food = card_of(&s, ogre);
        let other = s.force_permanent_on_battlefield(0, "Hill Giant");
        set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 3);
        if name == "Rhovanion Rampager" {
            clear_summoning_sickness(&mut s, source);
            s.advance_to_active_step(0, StepKind::DeclareAttackers);
            attack_with(&mut s, source);
            pass_until(&mut s, ActionSpaceKind::LookAndSelect);
            select_card(&mut s, food);
            settle(&mut s);
            assert_eq!(counters_of(&s, source, CounterKind::PlusOnePlusOne), 5);
        } else {
            let held = hand(&s, 0).len();
            activate(&mut s, source, 0);
            select_card(&mut s, food);
            spend_colorless(&mut s);
            pass_until(&mut s, ActionSpaceKind::Discard);
            assert_eq!(hand(&s, 0).len(), held + 5, "draw before discarding");
            s.step_action(0);
            settle(&mut s);
            assert_eq!(hand(&s, 0).len(), held + 4);
        }
        assert_eq!(zone_of(&s, food), Some(ZoneType::Graveyard));
        assert!(s.game().state.permanents[other].is_some());
    }
}

/// Along the Crooked Way triggers once for each creature card that leaves
/// its controller's graveyard in one event (CR 603.10a), never for
/// noncreature cards or another player's graveyard.
#[test]
fn along_the_crooked_way_amasses_per_creature_card_leaving_your_graveyard() {
    use crate::support::game::plant_in_graveyard;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&[
        "Along the Crooked Way",
        "Angel of Finality",
        "Gray Ogre",
        "Craw Wurm",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "Along the Crooked Way");
    for name in [
        "Gray Ogre",
        "Gray Ogre",
        "Craw Wurm",
        "Lightning Bolt",
        "Lightning Bolt",
    ] {
        plant_in_graveyard(&mut s, 0, name);
        plant_in_graveyard(&mut s, 1, name);
    }
    for target in [1, 0] {
        enter_until_decision(&mut s, "Angel of Finality");
        assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Player(PlayerId(target))));
        s.pass_priority();
        s.pass_priority();
        assert_eq!(s.zone_size(target, ZoneType::Graveyard), 0);
        settle(&mut s);
        // Three Goblins 1 occurrences: one creates the Army, each adds a counter.
        let expected: Vec<i32> = if target == 0 { vec![3] } else { Vec::new() };
        assert_eq!(army_counters(&s, 0), expected);
    }
}

/// With no creature card to return, Gathering of Darkness still resolves
/// and amasses; a Goblin Pair dying amasses onto that same Army.
#[test]
fn gathering_of_darkness_amasses_without_a_target_and_goblin_pair_grows_it() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{bolt, cast_card, pay_rest, resolve_top},
    };
    let mut s = five_color_setup(&[
        "Gathering of Darkness",
        "Fearsome Goblin Pair",
        "Lightning Bolt",
    ]);
    let spell = force_new_card_in_hand(&mut s, 0, "Gathering of Darkness");
    cast_card(&mut s, spell);
    pay_rest(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(army_counters(&s, 0), vec![3]);
    let pair = s.force_permanent_on_battlefield(0, "Fearsome Goblin Pair");
    bolt(&mut s, pair);
    settle(&mut s);
    assert_eq!(army_counters(&s, 0), vec![7]);
}

/// Bothersome Noisemaker amasses for a noncreature spell; Misty Mountains
/// Raider amasses when its controller attacks with any creature.
#[test]
fn noisemaker_and_raider_amass_on_spells_and_attacks() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{attack_with, bolt},
    };
    let mut s = five_color_setup(&[
        "Bothersome Noisemaker",
        "Misty Mountains Raider",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "Bothersome Noisemaker");
    s.force_permanent_on_battlefield(0, "Misty Mountains Raider");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    bolt(&mut s, ogre);
    settle(&mut s);
    assert_eq!(army_counters(&s, 0), vec![1]);
    let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, attacker);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, attacker);
    settle(&mut s);
    assert_eq!(army_counters(&s, 0), vec![3]);
}

/// Head of the Hunt: an opposing creature that would die is exiled instead,
/// and only an exile its own replacement performs creates the reflexive
/// Wolf trigger, which uses the stack (CR 603.12). Dying alongside the
/// creatures in one board wipe, it still applies to them; a competing exile
/// replacement chosen first leaves nothing for it to do (CR 616.1).
#[test]
fn head_of_the_hunt_simultaneous_wrath_and_competing_exile() {
    use crate::support::{
        inspect::{card_of, mode_labels, zone_of},
        play::{cast, resolve_top, spend_colorless},
    };
    use managym::state::zone::ZoneType;

    let names = [
        "Head of the Hunt",
        "Fearsome Goblin Pair",
        "Day of Judgment",
        "Scorching Dragonfire",
    ];

    // A board wipe destroys Head of the Hunt and two opposing creatures at once.
    let mut s = five_color_setup(&names);
    let head = s.force_permanent_on_battlefield(0, "Head of the Hunt");
    let head = card_of(&s, head);
    let pairs = [0, 1].map(|_| {
        let pair = s.force_permanent_on_battlefield(1, "Fearsome Goblin Pair");
        card_of(&s, pair)
    });
    cast(&mut s, "Day of Judgment");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    pass_until(&mut s, ActionSpaceKind::Priority);
    assert_eq!(
        zone_of(&s, head),
        Some(ZoneType::Graveyard),
        "its own creature dies"
    );
    for pair in pairs {
        assert_eq!(zone_of(&s, pair), Some(ZoneType::Exile));
    }
    assert_eq!(
        s.game().state.stack_objects.len(),
        2,
        "one reflexive Wolf trigger per exiled creature, on the stack"
    );
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Wolf Token").len(), 2);
    assert!(army_counters(&s, 1).is_empty(), "neither Pair died");

    // A creature dealt damage by Scorching Dragonfire has two exile
    // replacements; its controller chooses which applies.
    let mut s = five_color_setup(&names);
    s.force_permanent_on_battlefield(0, "Head of the Hunt");
    let pair = s.force_permanent_on_battlefield(1, "Fearsome Goblin Pair");
    let pair_card = card_of(&s, pair);
    cast(&mut s, "Scorching Dragonfire");
    assert!(s.choose_target(Target::Permanent(pair)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    let labels = mode_labels(&s);
    assert_eq!(labels.len(), 2, "{labels:?}");
    for (label, wolves) in [
        ("Scorching Dragonfire: Exile instead", 0),
        ("Head of the Hunt: Exile instead of dying", 1),
    ] {
        let mut branch = s.clone();
        let index = labels.iter().position(|offered| offered == label).unwrap();
        branch.step_action(index);
        assert_eq!(zone_of(&branch, pair_card), Some(ZoneType::Exile));
        settle(&mut branch);
        assert_eq!(
            branch.battlefield_permanents_named(0, "Wolf Token").len(),
            wolves,
            "{label}"
        );
        assert!(army_counters(&branch, 1).is_empty(), "the Pair did not die");
    }
}

#[test]
fn head_of_the_hunt_ignores_creature_cards_discarded_or_milled() {
    use crate::support::{
        game::{force_new_card_in_hand, pin_library_top},
        inspect::zone_of,
        play::{cast, resolve_top, select_card, spend_colorless},
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&[
        "Head of the Hunt",
        "Corrupt Court Official",
        "The Master of Lake-town",
        "Lightning Bolt",
        "Gray Ogre",
        "Hill Giant",
    ]);
    s.force_permanent_on_battlefield(0, "Head of the Hunt");
    s.force_permanent_on_battlefield(0, "The Master of Lake-town");
    let discarded = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    let kept = force_new_card_in_hand(&mut s, 1, "Hill Giant");
    cast(&mut s, "Corrupt Court Official");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    pass_until(&mut s, ActionSpaceKind::Discard);
    select_card(&mut s, discarded);
    settle(&mut s);
    assert_eq!(zone_of(&s, kept), Some(ZoneType::Hand));

    let milled = pin_library_top(&mut s, 1, &["Gray Ogre", "Gray Ogre", "Gray Ogre"]);
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    spend_colorless(&mut s);
    settle(&mut s);
    for card in milled.into_iter().chain([discarded]) {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    }
    assert!(s.battlefield_permanents_named(0, "Wolf Token").is_empty());
}

/// Old Fat Spider Can't See Me: chapter I's hexproof and chapter II's
/// prevention last while the Saga remains on the battlefield (CR 611.2b), so
/// they survive a change of the Saga's control and end when it is sacrificed
/// after IV. The prevention is an effect on the creature, not an ability, so
/// losing all abilities keeps it (CR 615.1a), and "damage can't be
/// prevented" lets the damage through (CR 615.12).
#[test]
fn old_fat_spider_duration_control_change_ability_loss_and_unpreventable() {
    use crate::support::{
        game::{
            clear_summoning_sickness, player_effect, put_onto_battlefield, set_counters,
            until_end_of_turn,
        },
        inspect::{keywords, permanent},
        play::attack_with,
    };
    use managym::state::effect::{EffectDuration, Modification};

    let mut s = five_color_setup(&["Old Fat Spider Can't See Me", "Gray Ogre"]);
    let guarded = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let pacified = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let saga = put_onto_battlefield(&mut s, 0, "Old Fat Spider Can't See Me");
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(guarded)));
    settle(&mut s);
    assert!(keywords(&s, guarded).has(Keyword::Hexproof));

    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(pacified)));
    settle(&mut s);
    let prevents = |s: &crate::support::game::Scenario| {
        s.game().effects_on(pacified).any(|effect| {
            effect.modification
                == Modification::replacement(ReplacementEffect::ModifyDamage {
                    source: DamageSource::This,
                    recipient: DamageRecipient::any(),
                    kind: DamageKind::Any,
                    transform: DamageTransform::PreventAll,
                })
        })
    };
    assert!(prevents(&s));

    // Control of the Saga changes: it is still on the battlefield.
    let mut stolen = s.clone();
    let affected = stolen.game().affected_permanent(saga).unwrap();
    stolen.game_mut().apply_continuous(
        None,
        PlayerId(1),
        [affected],
        Modification::Control,
        EffectDuration::Indefinite,
    );
    assert_eq!(permanent(&stolen, saga).controller, PlayerId(1));
    assert!(prevents(&stolen));
    assert!(keywords(&stolen, guarded).has(Keyword::Hexproof));

    // The creature loses all abilities and attacks: its damage is prevented
    // unless damage can't be prevented.
    until_end_of_turn(&mut s, pacified, Modification::LoseAllAbilities);
    clear_summoning_sickness(&mut s, pacified);
    for (unpreventable, life) in [(false, 20), (true, 18)] {
        let mut combat = s.clone();
        if unpreventable {
            player_effect(
                &mut combat,
                1,
                Modification::DamageCantBePrevented(DamageKind::Any),
                EffectDuration::EndOfTurn,
            );
        }
        combat.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut combat, pacified);
        combat.advance_to_active_step(0, StepKind::PostcombatMain);
        assert_eq!(combat.life(1), life, "unpreventable: {unpreventable}");
    }

    // III and IV draw; the Saga is sacrificed after IV and both effects end.
    set_counters(&mut s, saga, CounterKind::Lore, 3);
    s.advance_to_active_step(1, StepKind::Main);
    let hand_before = s.zone_size(0, managym::state::zone::ZoneType::Hand);
    s.advance_to_active_step(0, StepKind::Main);
    settle(&mut s);
    assert!(
        s.game().state.permanents[saga].is_none(),
        "sacrificed after IV"
    );
    assert_eq!(
        s.zone_size(0, managym::state::zone::ZoneType::Hand),
        hand_before + 2,
        "the draw step's card and chapter IV's"
    );
    assert!(!prevents(&s));
    assert!(!keywords(&s, guarded).has(Keyword::Hexproof));
}

/// Under Bard, Dáin's entry creates two Axes and one reflexive trigger
/// attaches both to the chosen creature (CR 603.12). When Dáin attacks, only
/// an equipped attacker gains double strike: an Aura does not make a
/// creature equipped (CR 301.5c), and Dáin itself carries nothing.
#[test]
fn dain_ironfoot_bard_double_axe_and_equipped_vs_aura() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::permanent,
        play::{attack_with_group, cast},
    };
    let mut s = five_color_setup(&[
        "Bard, King of Dale",
        "Dáin Ironfoot",
        "Gray Ogre",
        "Ferocity of the Hunt",
    ]);
    enter_and_settle(&mut s, "Bard, King of Dale");
    let equipped = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let enchanted = s.force_permanent_on_battlefield(0, "Gray Ogre");
    enter_until_decision(&mut s, "Dáin Ironfoot");
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(equipped)));
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "one reflexive trigger for both Axes"
    );
    assert!(s.game().state.pending_triggers.is_empty());
    settle(&mut s);
    let axes = s.battlefield_permanents_named(0, "Axe");
    assert_eq!(axes.len(), 2, "Bard doubles the Axe");
    let host = permanent(&s, equipped).object;
    for axe in axes {
        assert_eq!(permanent(&s, axe).attached_object(), Some(host));
    }
    assert_eq!(s.game().characteristics(equipped).pt(), (4, 2));

    s.set_player_mana_pool(0, "1G");
    cast(&mut s, "Ferocity of the Hunt");
    assert!(s.choose_target(Target::Permanent(enchanted)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(enchanted).pt(), (3, 2));

    let dain = permanent_named(&s, "Dáin Ironfoot");
    for id in [dain, equipped, enchanted] {
        clear_summoning_sickness(&mut s, id);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[dain, equipped, enchanted]);
    settle(&mut s);
    let double_strike = |id| {
        s.game()
            .characteristics(id)
            .keywords
            .has(Keyword::DoubleStrike)
    };
    assert!(double_strike(equipped));
    assert!(!double_strike(enchanted), "an Aura does not equip");
    assert!(!double_strike(dain), "Dáin is not equipped");
}

#[test]
fn the_eagles_are_coming_adds_kicker_once_before_applying_the_discount() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_from_library},
        inspect::top_spell,
        play::{cast_card, choose},
    };
    use managym::{
        agent::action::Action,
        state::{player::ManaPayment, zone::ZoneType},
    };

    let name = "The Eagles Are Coming!";
    let mut s = five_color_unfunded_setup(&[name, "Glamdring, Foe-hammer", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let sword = s.force_permanent_on_battlefield(0, "Glamdring, Foe-hammer");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let other = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "2");
    activate(&mut s, sword, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);

    for (zone, pool, spent, kicked) in [
        (ZoneType::Hand, "1WWW", "1WWW", true),
        (ZoneType::Exile, "2UWWWW", "UWW", true),
        (ZoneType::Exile, "2UWWWW", "U", false),
    ] {
        let mut s = s.clone();
        let eagles = move_from_library(&mut s, 0, name, zone);
        if zone == ZoneType::Exile {
            grant_alternative_cast(&mut s, eagles, "{U}");
        }
        s.set_player_mana_pool(0, pool);
        cast_card(&mut s, eagles);
        assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
        choose(&mut s, |action| {
            if kicked {
                matches!(action, Action::PayCost { .. })
            } else {
                matches!(action, Action::Decline { .. })
            }
        });
        assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(ogre)));
        if kicked {
            assert!(s.choose_target(Target::Permanent(other)));
        }
        assert_eq!(top_spell(&s).kicked, kicked);
        assert_eq!(
            top_spell(&s).answers.chosen.len(),
            if kicked { 2 } else { 1 }
        );
        assert_cast_price(&s, spent, 2);
    }
}

/// CR 603.7c: kicked, The Eagles Are Coming! counts the creatures that
/// actually reached its controller's hand, tokens included; a target that
/// left in response is not returned. The count is fixed when the delayed
/// trigger is created, so a returned card leaving the hand changes nothing,
/// and the next upkeep creates that many Birds once.
#[test]
fn the_eagles_are_coming_kicked_captures_actual_returned_count() {
    use crate::support::{
        game::move_card,
        inspect::{card_of, zone_of},
        play::{cast, choose},
    };
    use managym::{agent::action::Action, state::zone::ZoneType};
    let mut s = five_color_setup(&["The Eagles Are Coming!", "Gray Ogre"]);
    let first = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let second = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let leaves = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let token = s
        .game_mut()
        .create_token("token.knight_3_3_w", PlayerId(0))
        .unwrap();
    let first_card = card_of(&s, first);
    let leaves_card = card_of(&s, leaves);
    s.set_player_mana_pool(0, "WWWWWW");
    cast(&mut s, "The Eagles Are Coming!");
    choose(&mut s, |action| matches!(action, Action::PayCost { .. }));
    for target in [first, second, leaves, token] {
        assert!(s.choose_target(Target::Permanent(target)));
    }
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "every legal target chosen"
    );
    move_card(&mut s, leaves_card, ZoneType::Graveyard);
    settle(&mut s);
    let delayed = &s.game().state.delayed_triggers;
    assert_eq!(delayed.len(), 1);
    assert_eq!(delayed[0].x, 3, "two Ogres and the token reached the hand");
    assert_eq!(zone_of(&s, first_card), Some(ZoneType::Hand));
    move_card(&mut s, first_card, ZoneType::Graveyard);

    s.advance_to_active_step(1, StepKind::Upkeep);
    settle(&mut s);
    let birds = |s: &crate::support::game::Scenario| {
        s.battlefield_permanents_named(0, "Bird Soldier Token")
            .len()
    };
    assert_eq!(birds(&s), 3);
    assert!(s.game().state.delayed_triggers.is_empty());
    s.advance_to_active_step(0, StepKind::Upkeep);
    settle(&mut s);
    assert_eq!(birds(&s), 3, "the next upkeep only");
}

#[test]
fn the_eagles_are_coming_kicked_returns_two_creatures_for_two_birds() {
    use crate::support::{
        inspect::{card_of, now, zone_of},
        play::{cast, choose},
    };
    use managym::{agent::action::Action, state::zone::ZoneType};

    let mut s = five_color_setup(&["The Eagles Are Coming!", "Gray Ogre"]);
    let ogres =
        std::array::from_fn::<_, 2, _>(|_| s.force_permanent_on_battlefield(0, "Gray Ogre"));
    let cards = ogres.map(|id| card_of(&s, id));
    s.set_player_mana_pool(0, "WWWWWW");
    cast(&mut s, "The Eagles Are Coming!");
    choose(&mut s, |action| matches!(action, Action::PayCost { .. }));
    for ogre in ogres {
        assert!(s.choose_target(Target::Permanent(ogre)));
    }
    settle(&mut s);
    for card in cards {
        assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Hand));
    }
    assert!(s
        .battlefield_permanents_named(0, "Bird Soldier Token")
        .is_empty());
    s.advance_to_active_step(1, StepKind::Upkeep);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Bird Soldier Token")
            .len(),
        2
    );
}

/// CR 108.3: a stolen Gandalf, Wandering Wizard goes into its owner's
/// library and its owner draws. If Gandalf left in response, it stays where
/// it went and its owner still draws.
#[test]
fn gandalf_wandering_wizard_owner_library_when_stolen() {
    use crate::support::{
        game::move_card,
        inspect::{card_of, zone_of},
    };
    use managym::state::{
        effect::{EffectDuration, Modification},
        zone::ZoneType,
    };
    let mut s = five_color_setup(&["Gandalf, Wandering Wizard"]);
    s.advance_to_active_step(1, StepKind::PostcombatMain);
    let gandalf = s.force_permanent_on_battlefield(0, "Gandalf, Wandering Wizard");
    let card = card_of(&s, gandalf);
    let affected = s.game().affected_permanent(gandalf).unwrap();
    s.game_mut().apply_continuous(
        None,
        PlayerId(1),
        [affected],
        Modification::Control,
        EffectDuration::Indefinite,
    );
    s.set_player_mana_pool(1, "UUUUUU");
    let hands = |s: &crate::support::game::Scenario| {
        (
            s.zone_size(0, ZoneType::Hand),
            s.zone_size(1, ZoneType::Hand),
        )
    };
    let libraries = |s: &crate::support::game::Scenario| {
        (
            s.zone_size(0, ZoneType::Library),
            s.zone_size(1, ZoneType::Library),
        )
    };
    let (hand0, hand1) = hands(&s);
    let (library0, library1) = libraries(&s);
    activate(&mut s, gandalf, 0);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    let root = s.snapshot();

    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Library));
    assert_eq!(hands(&s), (hand0 + 3, hand1), "the owner draws");
    assert_eq!(libraries(&s), (library0 + 1 - 3, library1));

    s.restore(&root);
    move_card(&mut s, card, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    assert_eq!(hands(&s), (hand0 + 3, hand1));
}

/// CR 603.3d: Gandalf, Spark Starter's shares are fixed as the trigger is
/// put on the stack. A target that becomes illegal loses its share; the
/// others are dealt exactly theirs.
#[test]
fn gandalf_spark_starter_divided_damage_and_illegal_target() {
    use crate::support::{
        game::move_card,
        inspect::card_of,
        play::{choose, choose_mode},
    };
    use managym::{
        agent::action::Action,
        experience::{PresentationKind, PresentationRule},
        state::{stack_object::StackObject, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Gandalf, Spark Starter", "Gray Ogre"]);
    s.game_mut().enable_presentation();
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let other = s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_until_decision(&mut s, "Gandalf, Spark Starter");
    let root = s.snapshot();
    let divisions = |s: &crate::support::game::Scenario| match s.game().state.stack_objects.last() {
        Some(StackObject::TriggeredAbility(trigger)) => trigger.answers.divisions.clone(),
        other => panic!("expected Gandalf's trigger, found {other:?}"),
    };

    // One target takes all three; three targets take one each. Neither asks.
    assert!(s.choose_target(Target::Permanent(ogre)));
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    assert_eq!(divisions(&s), vec![3]);
    let trigger = s.game().state.stack_objects.last().unwrap().id();
    let ogre_card = card_of(&s, ogre);
    move_card(&mut s, ogre_card, ZoneType::Graveyard);
    settle(&mut s);
    assert!(s.game().presentation_facts(PlayerId(0)).iter().any(|fact| {
        fact.rule == Some(PresentationRule::IllegalTargets)
            && fact.lines.iter().any(|line| {
                matches!(line.kind, PresentationKind::Countered { stack } if stack.0 == u64::from(trigger.0))
            })
    }));

    s.restore(&root);
    for target in [
        Target::Permanent(ogre),
        Target::Permanent(other),
        Target::Player(PlayerId(1)),
    ] {
        assert!(s.choose_target(target));
    }
    assert_eq!(divisions(&s), vec![1, 1, 1]);

    // Two targets: 2 to the Ogre, the remaining 1 to the player.
    s.restore(&root);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().actions.len(), 2, "shares 1 or 2");
    let obs = Observation::for_player(s.game(), PlayerId(0));
    let frame = obs.continuation.iter().find(|f| f.kind == 4).unwrap();
    assert_eq!(frame.division_remaining, 3);
    assert!(obs
        .action_space
        .actions
        .iter()
        .enumerate()
        .all(|(i, a)| a.division_amount == Some((i + 1) as i32)));
    let stage = s.game().semantic_decision_frame().unwrap();
    assert!(
        stage
            .offers
            .iter()
            .all(|offer| offer.label.contains("Gray Ogre")),
        "{:?}",
        stage.offers.iter().map(|o| &o.label).collect::<Vec<_>>()
    );
    choose_mode(&mut s, 2);
    assert_eq!(divisions(&s), vec![2, 1]);
    let divided = s.snapshot();
    settle(&mut s);
    assert_eq!(s.life(1), 19);
    assert_eq!(s.zone_size(1, ZoneType::Battlefield), 1, "the Ogre died");

    s.restore(&divided);
    move_card(&mut s, ogre_card, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(s.life(1), 19, "the player still takes exactly 1");
}

/// Discard the named card from player 0's hand at the next discard decision.
fn discard_named(s: &mut crate::support::game::Scenario, name: &str) {
    use crate::support::{inspect::hand, play::select_card};
    pass_until(s, ActionSpaceKind::Discard);
    let card = hand(s, 0)
        .into_iter()
        .find(|&id| s.game().state[id].name == name)
        .unwrap_or_else(|| panic!("{name} in hand"));
    select_card(s, card);
}

/// Move player 0's library copy of `name` onto the battlefield and put its
/// entry triggers on the stack without resolving them.
fn enter_with_triggers(s: &mut crate::support::game::Scenario, name: &str) {
    use crate::support::{game::move_card, inspect::library_card};
    use managym::state::zone::ZoneType;
    let card = library_card(s, 0, name);
    move_card(s, card, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    if !s.game().state.pending_triggers.is_empty() {
        s.pass_priority();
    }
}

/// Recruit draws, discards, and makes a Human Soldier only for a nonland
/// discard. Under Bard the draw is two cards and the token is doubled; a
/// nonland card a replacement exiles instead of discarding to the graveyard
/// was still discarded (CR 701.9a), so it still makes the token.
#[test]
fn recruit_under_bard_counts_the_discarded_card_wherever_it_went() {
    use crate::support::{
        game::pin_top,
        inspect::{hand, zone_of},
    };
    use managym::state::zone::ZoneType;
    for (discard, exiled, soldiers) in [
        ("Gray Ogre", false, 2),
        ("Plains", false, 0),
        ("Gray Ogre", true, 2),
    ] {
        let mut s = five_color_setup(&[
            "Bard, King of Dale",
            "Patient Instructor",
            "Gray Ogre",
            "Necrodominance",
        ]);
        enter_and_settle(&mut s, "Bard, King of Dale");
        if exiled {
            enter_and_settle(&mut s, "Necrodominance");
        }
        let top = pin_top(&mut s, &["Gray Ogre", "Plains"]);
        enter_with_triggers(&mut s, "Patient Instructor");
        pass_until(&mut s, ActionSpaceKind::Discard);
        assert_eq!(s.action_space().player, Some(PlayerId(0)));
        assert_eq!(
            hand(&s, 0).len(),
            2,
            "both draws happened before the choice"
        );
        assert!(s
            .battlefield_permanents_named(0, "Human Soldier Token")
            .is_empty());
        discard_named(&mut s, discard);
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), 1, "Bard draws two, one is discarded");
        assert_eq!(
            s.battlefield_permanents_named(0, "Human Soldier Token")
                .len(),
            soldiers,
            "discarding {discard}"
        );
        let discarded = if discard == "Gray Ogre" {
            top[0]
        } else {
            top[1]
        };
        let expected = if exiled {
            ZoneType::Exile
        } else {
            ZoneType::Graveyard
        };
        assert_eq!(zone_of(&s, discarded), Some(expected));
    }
}

// Release notes: hob/recruit #1 (CR 117.2e, 701.70a)
#[test]
fn recruit_allows_responses_before_the_draw_and_after_the_soldier() {
    use crate::support::{
        game::{force_new_card_in_hand, pin_top, response_priority_setup},
        inspect::{can_cast, hand},
        play::{cast_card, resolve_top},
    };
    use managym::agent::action::Action;

    let mut s = response_priority_setup(&["Patient Instructor", "Gray Ogre", "Giant Growth"]);
    s.game_mut().skip_trivial = false;
    let response = force_new_card_in_hand(&mut s, 1, "Giant Growth");
    let later = force_new_card_in_hand(&mut s, 1, "Giant Growth");
    force_new_card_in_hand(&mut s, 0, "Plains");
    pin_top(&mut s, &["Gray Ogre"]);
    enter_with_triggers(&mut s, "Patient Instructor");
    assert_eq!(s.game().state.stack_objects.len(), 1);
    let instructor = permanent_named(&s, "Patient Instructor");

    // The helper's pass places the trigger and hands priority to the opponent.
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert_eq!(hand(&s, 0).len(), 1, "recruit has not drawn yet");
    assert!(can_cast(&s, response));
    cast_card(&mut s, response);
    assert!(s.choose_target(Target::Permanent(instructor)));
    resolve_top(&mut s);
    assert_eq!(s.game().characteristics(instructor).pt(), (5, 5));
    assert_eq!(hand(&s, 0).len(), 1, "the response resolved first");

    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert_eq!(hand(&s, 0).len(), 2);
    assert!(s
        .action_space()
        .actions
        .iter()
        .all(|a| matches!(a, Action::SelectCard { .. })));
    assert!(s
        .battlefield_permanents_named(0, "Human Soldier Token")
        .is_empty());
    discard_named(&mut s, "Gray Ogre");

    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(hand(&s, 0).len(), 1);
    assert_eq!(
        s.battlefield_permanents_named(0, "Human Soldier Token")
            .len(),
        1
    );
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert!(
        can_cast(&s, later),
        "another instant can be cast after recruit"
    );
}

/// Dwarven Shortsword attaches to the Dwarf it created. Under Bard two
/// Dwarves are created and the controller chooses which one it equips.
#[test]
fn dwarven_shortsword_equips_the_chosen_dwarf_it_created() {
    use crate::support::{
        inspect::{offered_cards_with_aliases, permanent},
        play::select_card,
    };
    const DWARF: &str = "Dwarf Token";
    let mut s = five_color_setup(&["Dwarven Shortsword"]);
    enter_and_settle(&mut s, "Dwarven Shortsword");
    let sword = permanent_named(&s, "Dwarven Shortsword");
    let dwarf = s.battlefield_permanents_named(0, DWARF)[0];
    assert_eq!(
        permanent(&s, sword).attached_object(),
        Some(permanent(&s, dwarf).object)
    );
    assert_eq!(s.game().characteristics(dwarf).pt(), (3, 4));

    let mut s = five_color_setup(&["Bard, King of Dale", "Dwarven Shortsword"]);
    enter_and_settle(&mut s, "Bard, King of Dale");
    enter_until_decision(&mut s, "Dwarven Shortsword");
    let offered = offered_cards_with_aliases(&s);
    assert_eq!(offered.len(), 2, "both created Dwarves are offered");
    select_card(&mut s, offered[1]);
    settle(&mut s);
    let sword = permanent_named(&s, "Dwarven Shortsword");
    let dwarves = s.battlefield_permanents_named(0, DWARF);
    assert_eq!(dwarves.len(), 2);
    let equipped: Vec<_> = dwarves
        .iter()
        .map(|&dwarf| permanent(&s, sword).attached_object() == Some(permanent(&s, dwarf).object))
        .collect();
    assert_eq!(equipped.iter().filter(|&&e| e).count(), 1);
    for (&dwarf, equipped) in dwarves.iter().zip(equipped) {
        let pt = if equipped { (3, 4) } else { (2, 2) };
        assert_eq!(s.game().characteristics(dwarf).pt(), pt);
    }
}

/// Silvan Reveler puts a discarded land onto the battlefield tapped only
/// from the graveyard: a land exiled instead stays in exile. From the
/// graveyard, a land entering under its owner's control offers to pay
/// {1}{G}{U} to return it to hand.
#[test]
fn silvan_reveler_lands_a_discarded_land_from_the_graveyard_and_returns_on_landfall() {
    use crate::support::{
        game::{pin_top, plant_in_graveyard},
        inspect::{tapped, zone_of},
        play::choose,
    };
    use managym::{agent::action::Action, state::zone::ZoneType};
    for exiled in [false, true] {
        let mut s = five_color_setup(&["Silvan Reveler", "Necrodominance"]);
        if exiled {
            enter_and_settle(&mut s, "Necrodominance");
        }
        let forest = pin_top(&mut s, &["Forest"])[0];
        enter_with_triggers(&mut s, "Silvan Reveler");
        settle(&mut s);
        let zone = zone_of(&s, forest);
        if exiled {
            assert_eq!(zone, Some(ZoneType::Exile));
        } else {
            assert_eq!(zone, Some(ZoneType::Battlefield));
            let land = crate::support::inspect::permanent_of(&s, forest).unwrap();
            assert!(tapped(&s, land));
        }
    }

    let mut s = five_color_setup(&["Silvan Reveler"]);
    let reveler = plant_in_graveyard(&mut s, 0, "Silvan Reveler");
    let land = crate::support::inspect::library_card(&s, 0, "Forest");
    crate::support::game::move_card(&mut s, land, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, reveler), Some(ZoneType::Hand));
}

/// The Black Arrow deals 1 damage to any target and destroys a Dragon it
/// damaged; a non-Dragon creature survives.
#[test]
fn the_black_arrow_destroys_only_a_damaged_dragon() {
    use crate::support::play::enter_until_target;
    for dragon in [true, false] {
        let mut s = five_color_setup(&["The Black Arrow", "Gray Ogre"]);
        let target = if dragon {
            s.game_mut()
                .create_token("token.dragon_6_6_r_flying", PlayerId(1));
            s.battlefield_permanents_named(1, "Dragon Token")[0]
        } else {
            s.force_permanent_on_battlefield(1, "Gray Ogre")
        };
        s.game_mut().scenario_refresh_priority().unwrap();
        enter_until_target(&mut s, "The Black Arrow");
        assert!(s.choose_target(Target::Permanent(target)));
        settle(&mut s);
        let survivors = if dragon {
            s.battlefield_permanents_named(1, "Dragon Token")
        } else {
            s.battlefield_permanents_named(1, "Gray Ogre")
        };
        assert_eq!(survivors.len(), usize::from(!dragon));
    }
}

/// Pinecone Strike with both modes exiles the creature its damage kills and
/// destroys an artifact token; Gnashing of Teeth's -5/-5 mode exiles too.
#[test]
fn pinecone_strike_and_gnashing_of_teeth_exile_the_creature_they_kill() {
    use crate::support::{
        inspect::zone_of,
        play::{cast, choose_mode},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Pinecone Strike", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = crate::support::inspect::card_of(&s, ogre);
    s.game_mut().create_token("token.treasure", PlayerId(1));
    let treasure = s.battlefield_permanents_named(1, "Treasure Token")[0];
    cast(&mut s, "Pinecone Strike");
    choose_mode(&mut s, 0);
    choose_mode(&mut s, 1);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(treasure)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Exile));
    assert!(s
        .battlefield_permanents_named(1, "Treasure Token")
        .is_empty());

    let mut s = five_color_setup(&["Gnashing of Teeth", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = crate::support::inspect::card_of(&s, ogre);
    cast(&mut s, "Gnashing of Teeth");
    choose_mode(&mut s, 0);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Exile));
}

/// Sound the Trumpets recruits after countering a spell of mana value 2 or
/// less, read from the spell as it last existed on the stack.
#[test]
fn sound_the_trumpets_recruits_only_for_a_cheap_spell() {
    use crate::support::{
        game::pin_top,
        inspect::{hand, top_spell},
        play::{cast, cast_card, spend_colorless},
    };
    for (spell, recruits) in [("Lake-town Lookout", true), ("Gray Ogre", false)] {
        let mut s = five_color_setup(&["Sound the Trumpets", "Lake-town Lookout", "Gray Ogre"]);
        cast(&mut s, spell);
        spend_colorless(&mut s);
        let target = top_spell(&s).object;
        pass_until(&mut s, ActionSpaceKind::Priority);
        pin_top(&mut s, &["Gray Ogre"]);
        let trumpets =
            crate::support::game::force_new_card_in_hand(&mut s, 0, "Sound the Trumpets");
        cast_card(&mut s, trumpets);
        assert!(s.choose_target(Target::StackSpell(target)));
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(
            s.game()
                .state
                .zones
                .size(managym::state::zone::ZoneType::Graveyard, PlayerId(0)),
            if recruits { 3 } else { 2 },
            "the countered spell and Sound the Trumpets, plus a discard"
        );
        assert!(hand(&s, 0).is_empty());
        assert_eq!(
            s.battlefield_permanents_named(0, "Human Soldier Token")
                .len(),
            usize::from(recruits)
        );
    }
}

/// The Misty Mountains Cold's fourth Treasure sacrifices the Saga for a 6/6
/// red Dragon with flying.
#[test]
fn the_misty_mountains_cold_trades_itself_for_a_dragon_at_four_treasures() {
    let mut s = five_color_setup(&["The Misty Mountains Cold"]);
    for _ in 0..3 {
        s.game_mut().create_token("token.treasure", PlayerId(0));
    }
    enter_and_settle(&mut s, "The Misty Mountains Cold");
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 4);
    assert!(s
        .battlefield_permanents_named(0, "The Misty Mountains Cold")
        .is_empty());
    let dragon = s.battlefield_permanents_named(0, "Dragon Token");
    assert_eq!(dragon.len(), 1);
    let view = s.game().characteristics(dragon[0]);
    assert_eq!(view.pt(), (6, 6));
    assert!(view.keywords.has(Keyword::Flying));
}

/// The Sackville-Bagginses may sacrifice another creature or artifact to
/// draw and make a Treasure. Sacrificing a token also triggers its drain;
/// declining does nothing.
#[test]
fn the_sackville_bagginses_sacrifice_draws_and_drains_for_a_token() {
    use crate::support::{
        inspect::{card_of, hand},
        play::{choose, select_card},
    };
    use managym::agent::action::Action;
    for sacrificed in [Some("Gray Ogre"), Some("Treasure Token"), None] {
        let mut s = five_color_setup(&["The Sackville-Bagginses", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.game_mut().create_token("token.treasure", PlayerId(0));
        let treasure = s.battlefield_permanents_named(0, "Treasure Token")[0];
        let life = s.life(1);
        let choices = [card_of(&s, ogre), card_of(&s, treasure)];
        enter_until_decision(&mut s, "The Sackville-Bagginses");
        match sacrificed {
            Some("Gray Ogre") => select_card(&mut s, choices[0]),
            Some(_) => select_card(&mut s, choices[1]),
            None => choose(&mut s, |a| matches!(a, Action::Decline { .. })),
        }
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), usize::from(sacrificed.is_some()));
        let treasures = s.battlefield_permanents_named(0, "Treasure Token").len();
        let made = usize::from(sacrificed.is_some());
        let spent = usize::from(sacrificed == Some("Treasure Token"));
        assert_eq!(treasures, 1 + made - spent, "{sacrificed:?}");
        assert_eq!(
            s.battlefield_permanents_named(0, "Gray Ogre").len(),
            usize::from(sacrificed != Some("Gray Ogre"))
        );
        let drained = i32::from(sacrificed == Some("Treasure Token"));
        assert_eq!(s.life(1), life - drained);
    }
}

/// Esgaroth Garrison's power counts the creatures you control, itself
/// included; Mirkwood Nurturer grows only when it returns a permanent.
#[test]
fn esgaroth_garrison_counts_creatures_and_mirkwood_nurturer_grows_on_a_return() {
    use crate::support::play::enter_until_target;
    let mut s = five_color_setup(&["Esgaroth Garrison", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    crate::support::game::pin_top(&mut s, &["Plains"]);
    enter_with_triggers(&mut s, "Esgaroth Garrison");
    discard_named(&mut s, "Plains");
    settle(&mut s);
    let garrison = permanent_named(&s, "Esgaroth Garrison");
    assert_eq!(s.game().characteristics(garrison).pt(), (2, 5));

    for returned in [true, false] {
        let mut s = five_color_setup(&["Mirkwood Nurturer", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        enter_until_target(&mut s, "Mirkwood Nurturer");
        if returned {
            assert!(s.choose_target(Target::Permanent(ogre)));
        } else {
            crate::support::play::choose(&mut s, |a| {
                matches!(a, managym::agent::action::Action::Decline { .. })
            });
        }
        settle(&mut s);
        let nurturer = permanent_named(&s, "Mirkwood Nurturer");
        assert_eq!(
            crate::support::inspect::counters_of(&s, nurturer, CounterKind::PlusOnePlusOne),
            i32::from(returned)
        );
        assert_eq!(
            s.battlefield_permanents_named(0, "Gray Ogre").is_empty(),
            returned
        );
    }
}

#[test]
fn garrison_and_pathmaker_define_power_and_toughness_across_zones() {
    use crate::support::{
        game::{force_lands, move_card, move_to_hand, pin_top},
        inspect::{library_card, now, top_spell, zone_of},
        play::cast_card,
    };
    use managym::state::{player::ManaPayment, zone::ZoneType};

    for (name, outside, on_battlefield) in [
        ("Esgaroth Garrison", (2, 5), (3, 5)),
        ("Mirkwood Pathmaker", (3, 3), (3, 3)),
    ] {
        let mut s = five_color_setup(&[name, "Gray Ogre"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        force_lands(&mut s, 0, "Forest", 3);
        force_lands(&mut s, 1, "Forest", 1);
        s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        assert_eq!(
            s.game().object_pt(library_card(&s, 0, name)),
            outside,
            "{name} in library"
        );
        let card = move_to_hand(&mut s, name);
        assert_eq!(s.game().object_pt(card), outside, "{name} in hand");
        pin_top(&mut s, &["Plains"]);
        cast_card(&mut s, card);
        assert_eq!(
            s.game().object_pt(top_spell(&s).object),
            outside,
            "{name} on stack"
        );
        if name == "Esgaroth Garrison" {
            discard_named(&mut s, "Plains");
        }
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
        assert_eq!(
            s.game().object_pt(now(&s, card)),
            on_battlefield,
            "{name} on battlefield"
        );
        for zone in [ZoneType::Graveyard, ZoneType::Exile] {
            let object = move_card(&mut s, card, zone);
            assert_eq!(s.game().object_pt(object), outside, "{name} in {zone:?}");
        }
    }
}

/// Roll-Roll-Roll-Roll exiles a creature you control and returns it at the
/// next end step as a new object.
#[test]
fn roll_roll_roll_roll_returns_the_exiled_creature_at_the_next_end_step() {
    use crate::support::{inspect::zone_of, play::enter_until_target};
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Roll-Roll-Roll-Roll", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = crate::support::inspect::card_of(&s, ogre);
    enter_until_target(&mut s, "Roll-Roll-Roll-Roll");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
}

/// Stone-Giant of High Pass makes a Stone Boulder as it enters and can
/// sacrifice an artifact to deal 4 damage.
#[test]
fn stone_giant_makes_a_boulder_and_sacrifices_an_artifact_for_damage() {
    use crate::support::play::{activate, target_opponent};
    let mut s = five_color_setup(&["Stone-Giant of High Pass"]);
    enter_and_settle(&mut s, "Stone-Giant of High Pass");
    let boulder = s.battlefield_permanents_named(0, "Stone Boulder");
    assert_eq!(boulder.len(), 1);
    let view = s.game().characteristics(boulder[0]);
    assert_eq!(view.pt(), (3, 1));
    assert!(view.keywords.has(Keyword::Defender));
    let giant = permanent_named(&s, "Stone-Giant of High Pass");
    let life = s.life(1);
    activate(&mut s, giant, 0);
    target_opponent(&mut s);
    settle(&mut s);
    assert_eq!(s.life(1), life - 4);
    assert!(s
        .battlefield_permanents_named(0, "Stone Boulder")
        .is_empty());
}

/// Bard's Company has flash while you control a Human, pumps your other
/// creatures, and recruits as it enters.
#[test]
fn bards_company_has_flash_with_a_human_and_recruits() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{cast, castable},
    };
    for human in [false, true] {
        let mut s = five_color_setup(&[
            "Bard's Company",
            "Patient Instructor",
            "Gray Ogre",
            "Giant Growth",
        ]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        if human {
            s.force_permanent_on_battlefield(0, "Patient Instructor");
        }
        let company = force_new_card_in_hand(&mut s, 0, "Bard's Company");
        cast(&mut s, "Giant Growth");
        assert!(s.choose_target(Target::Permanent(ogre)));
        assert_eq!(castable(&mut s, company), human, "{human}");
    }

    let mut s = five_color_setup(&["Bard's Company", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    crate::support::game::pin_top(&mut s, &["Gray Ogre"]);
    enter_with_triggers(&mut s, "Bard's Company");
    discard_named(&mut s, "Gray Ogre");
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 3));
    let soldier = s.battlefield_permanents_named(0, "Human Soldier Token");
    assert_eq!(soldier.len(), 1);
    assert_eq!(s.game().characteristics(soldier[0]).pt(), (2, 2));
}

/// Celebrate the Mountain-king exiles an opponent's nonland permanent until
/// it leaves, then recruits.
#[test]
fn celebrate_the_mountain_king_exiles_until_it_leaves_and_recruits() {
    use crate::support::{
        game::{move_card, pin_top, set_counters},
        inspect::{card_of, counters, library_card, now, permanent, permanent_of, zone_of},
    };
    use managym::state::{game_object::AttachmentTarget, zone::ZoneType};
    let mut s = five_color_setup(&[
        "Celebrate the Mountain-king",
        "Gray Ogre",
        "Eagle's Rescue",
        "Colossus Hammer",
    ]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = card_of(&s, ogre);
    let aura = s.force_permanent_on_battlefield(1, "Eagle's Rescue");
    let equipment = s.force_permanent_on_battlefield(1, "Colossus Hammer");
    let aura_card = card_of(&s, aura);
    let equipment_card = card_of(&s, equipment);
    for id in [aura, equipment] {
        s.game_mut().state.permanents[id]
            .as_mut()
            .unwrap()
            .attached_to = Some(AttachmentTarget::Permanent(card));
    }
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    assert_eq!(s.game().characteristics(ogre).pt(), (15, 15));
    pin_top(&mut s, &["Gray Ogre"]);
    let celebrate = library_card(&s, 0, "Celebrate the Mountain-king");
    move_card(&mut s, celebrate, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    for _ in 0..10 {
        match s.action_space().kind {
            ActionSpaceKind::ChooseTarget => {
                assert!(s.choose_target(Target::Permanent(ogre)));
            }
            ActionSpaceKind::Discard => discard_named(&mut s, "Gray Ogre"),
            ActionSpaceKind::OrderTriggers => s.step_action(0),
            _ if s.game().state.stack_objects.is_empty()
                && s.game().state.pending_triggers.is_empty() =>
            {
                break
            }
            _ => s.pass_priority(),
        }
    }
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, aura_card), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, equipment_card), Some(ZoneType::Battlefield));
    assert!(permanent(&s, equipment).attached_to.is_none());
    assert_eq!(
        s.battlefield_permanents_named(0, "Human Soldier Token")
            .len(),
        1
    );
    move_card(&mut s, celebrate, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    settle(&mut s);
    let returned = permanent_of(&s, card).expect("Ogre returns");
    assert_ne!(now(&s, card), card);
    assert_eq!(counters(&s, returned), 0);
}

#[test]
fn celebrate_the_mountain_king_returns_the_card_before_state_based_actions() {
    use crate::support::{
        game::move_to_hand,
        inspect::{card_of, permanent, permanent_of, zone_of},
        play::{cast_card, enter_until_target, resolve_top},
    };
    use managym::state::{
        ability::{Effect, ObjectClause, ObjectSelector},
        player::ManaPayment,
        zone::ZoneType,
    };

    let mut s = five_color_setup(&[
        "Celebrate the Mountain-king",
        "Anthem of Champions",
        "Disenchant",
    ]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let anthem = s.force_permanent_on_battlefield(1, "Anthem of Champions");
    let anthem_card = card_of(&s, anthem);
    let soldier = s
        .game_mut()
        .create_token("token.human_soldier", PlayerId(1))
        .unwrap();
    let celebrate = enter_until_target(&mut s, "Celebrate the Mountain-king");
    assert!(s.choose_target(Target::Permanent(anthem)));
    settle(&mut s);
    assert_eq!(zone_of(&s, anthem_card), Some(ZoneType::Exile));
    assert_eq!(s.game().characteristics(soldier).pt(), (1, 1));

    // Deal lethal damage earlier in the same resolution that destroys Celebrate.
    let removal = move_to_hand(&mut s, "Disenchant");
    s.game_mut().state[removal]
        .spell_effects
        .effects_mut()
        .unwrap()
        .insert(
            0,
            Effect::deal_damage(1, ObjectSelector::each(ObjectClause::creature())),
        );
    let source = permanent_of(&s, celebrate).unwrap();
    cast_card(&mut s, removal);
    assert!(s.choose_target(Target::Permanent(source)));
    resolve_top(&mut s);

    assert_eq!(zone_of(&s, celebrate), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, anthem_card), Some(ZoneType::Battlefield));
    assert!(
        s.game().state.stack_objects.is_empty(),
        "return does not use the stack"
    );
    assert_eq!(s.game().characteristics(soldier).pt(), (2, 2));
    assert_eq!(
        permanent(&s, soldier).damage,
        1,
        "Anthem returned in time to save the Soldier"
    );
}

#[test]
fn celebrate_the_mountain_king_exiles_nothing_if_removed_in_response() {
    use crate::support::{
        inspect::{card_of, now, permanent_of, zone_of},
        play::{cast, enter_until_target, resolve_top},
    };
    use managym::state::{player::ManaPayment, zone::ZoneType};

    let mut s = five_color_setup(&["Celebrate the Mountain-king", "Gray Ogre", "Disenchant"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = card_of(&s, ogre);
    let celebrate = enter_until_target(&mut s, "Celebrate the Mountain-king");
    assert!(s.choose_target(Target::Permanent(ogre)));
    if s.action_space().player == Some(PlayerId(1)) {
        s.pass_priority();
    }
    assert_eq!(
        zone_of(&s, card),
        Some(ZoneType::Battlefield),
        "exile trigger still pending"
    );
    assert!(!s.game().state.stack_objects.is_empty());
    let source = permanent_of(&s, celebrate).unwrap();
    cast(&mut s, "Disenchant");
    assert!(s.choose_target(Target::Permanent(source)));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, celebrate), Some(ZoneType::Graveyard));
    settle(&mut s);
    assert_eq!(permanent_of(&s, card), Some(ogre));
    assert_eq!(now(&s, card), card, "the Ogre never changed zones");
}

#[test]
fn celebrate_the_mountain_king_cannot_return_an_exiled_token() {
    use crate::support::{
        inspect::{card_of, permanent_of, zone_of},
        play::{cast, enter_until_target},
    };
    use managym::{
        flow::event::GameEvent,
        state::{player::ManaPayment, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Celebrate the Mountain-king", "Disenchant"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let token = s
        .game_mut()
        .create_token("token.knight_3_3_w", PlayerId(1))
        .unwrap();
    let object = card_of(&s, token);
    let celebrate = enter_until_target(&mut s, "Celebrate the Mountain-king");
    assert!(s.choose_target(Target::Permanent(token)));
    settle(&mut s);
    assert!(s.drain_events().iter().any(|event| matches!(
        event,
        GameEvent::CardMoved { departed: Some(id), from: Some(ZoneType::Battlefield), to: ZoneType::Exile, .. }
            if *id == object
    )));
    assert_eq!(
        s.zone_size(1, ZoneType::Exile),
        0,
        "the exiled token ceased to exist"
    );

    let source = permanent_of(&s, celebrate).unwrap();
    cast(&mut s, "Disenchant");
    assert!(s.choose_target(Target::Permanent(source)));
    settle(&mut s);
    assert_eq!(zone_of(&s, celebrate), Some(ZoneType::Graveyard));
    assert!(s.battlefield_permanents_named(1, "Knight Token").is_empty());
}

/// Long-Bodied Grey Dog's Treasure enters tapped; Lake-town Lookout recruits
/// as it dies; Ragged Short Spear may discard a card to draw two.
#[test]
fn grey_dog_treasure_lookout_death_recruit_and_spear_rummage() {
    use crate::support::{
        game::{force_new_card_in_hand, move_card, pin_top},
        inspect::{hand, tapped},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Long-Bodied Grey Dog"]);
    enter_and_settle(&mut s, "Long-Bodied Grey Dog");
    let treasure = s.battlefield_permanents_named(0, "Treasure Token");
    assert_eq!(treasure.len(), 1);
    assert!(tapped(&s, treasure[0]));

    let mut s = five_color_setup(&["Lake-town Lookout", "Gray Ogre"]);
    let lookout = s.force_permanent_on_battlefield(0, "Lake-town Lookout");
    pin_top(&mut s, &["Gray Ogre"]);
    let card = crate::support::inspect::card_of(&s, lookout);
    move_card(&mut s, card, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    discard_named(&mut s, "Gray Ogre");
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Human Soldier Token")
            .len(),
        1
    );

    let mut s = five_color_setup(&["Ragged Short Spear", "Gray Ogre"]);
    force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    enter_with_triggers(&mut s, "Ragged Short Spear");
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let ogre = hand(&s, 0)[0];
    crate::support::play::select_card(&mut s, ogre);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 2);
}

mod storied {
    use crate::support::{
        game::{five_color_setup, move_card, Scenario},
        inspect::{keywords, permanent_named, tapped},
        play::{cast, enter_and_settle, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{
            card::{Keyword, StaticAbility},
            game_object::PermanentId,
            zone::ZoneType,
        },
    };

    const STORY_DWARVES: [&str; 7] = [
        "Ori, Keeper of Songs",
        "Bombur, Gentle Dreamer",
        "Óin the Brave",
        "Fíli the Pathfinder",
        "Thorin Oakenshield",
        "Balin, Loremaster",
        "Bifur, Melodic Rider",
    ];

    fn has_story(s: &Scenario) -> bool {
        s.game().state.players[0].enduring_story
    }

    fn force(s: &mut Scenario, name: &str) -> PermanentId {
        let id = s.force_permanent_on_battlefield(0, name);
        s.game_mut().scenario_refresh_priority().unwrap();
        id
    }

    fn pt(s: &Scenario, id: PermanentId) -> (i32, i32) {
        s.game().characteristics(id).pt()
    }

    #[test]
    fn storied_counts_each_controllers_permanents_at_the_same_boundary() {
        for expected in [[false, true], [true, true]] {
            let mut s = five_color_setup(&STORY_DWARVES);
            for (seat, qualifies) in expected.into_iter().enumerate() {
                s.force_permanent_on_battlefield(seat, "Thorin Oakenshield");
                s.force_permanent_on_battlefield(seat, "Ori, Keeper of Songs");
                if qualifies {
                    s.force_permanent_on_battlefield(seat, "Óin the Brave");
                }
            }
            s.game_mut().scenario_refresh_priority().unwrap();
            assert_eq!(
                s.game().state.players.each_ref().map(|p| p.enduring_story),
                expected
            );
        }
    }

    /// CR 702.195a: the third legendary latches the designation before the
    /// legend rule removes a duplicate, and the designation outlives every
    /// permanent that earned it.
    #[test]
    fn storied_establishes_before_legend_rule() {
        let mut s = five_color_setup(&STORY_DWARVES);
        force(&mut s, "Thorin Oakenshield");
        force(&mut s, "Ori, Keeper of Songs");
        assert!(!has_story(&s), "two legendaries tell no story");

        cast(&mut s, "Ori, Keeper of Songs");
        settle(&mut s);
        let oris = s
            .game()
            .state
            .permanents
            .iter()
            .flatten()
            .filter(|permanent| s.game().state[permanent.object].name == "Ori, Keeper of Songs")
            .count();
        assert_eq!(oris, 1, "the legend rule kept one Ori");
        assert!(
            has_story(&s),
            "the duplicate counted before the legend rule"
        );

        for name in ["Thorin Oakenshield", "Ori, Keeper of Songs"] {
            let object = s.game().state.permanents[permanent_named(&s, name)]
                .as_ref()
                .unwrap()
                .object;
            move_card(&mut s, object, ZoneType::Graveyard);
        }
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(
            has_story(&s),
            "an enduring story lasts for the rest of the game"
        );
    }

    /// Ori, Óin and Fíli switch on together as the third legendary arrives.
    #[test]
    fn enduring_story_turns_on_ori_oin_and_filis_anthem() {
        let mut s = five_color_setup(&STORY_DWARVES);
        let ori = force(&mut s, "Ori, Keeper of Songs");
        let oin = force(&mut s, "Óin the Brave");
        assert!(!has_story(&s));
        assert_eq!(pt(&s, ori), (3, 3));
        assert!(!keywords(&s, ori).has(Keyword::Vigilance));
        assert_eq!(pt(&s, oin), (1, 3));
        assert!(!keywords(&s, oin).has(Keyword::Haste));

        let fili = force(&mut s, "Fíli the Pathfinder");
        assert!(has_story(&s));
        assert_eq!(pt(&s, ori), (5, 4));
        assert!(keywords(&s, ori).has(Keyword::Vigilance));
        assert_eq!(pt(&s, oin), (3, 4));
        assert!(keywords(&s, oin).has(Keyword::Haste));
        assert_eq!(pt(&s, fili), (3, 3));
    }

    /// Thorin's grant adds one ward {1} to an artifact creature, not one per
    /// matching card type, and nothing before the story.
    #[test]
    fn thorin_grants_one_ward_to_artifacts_and_creatures_you_control() {
        let mut s = five_color_setup(&STORY_DWARVES);
        let thorin = force(&mut s, "Thorin Oakenshield");
        let wards = |s: &Scenario, id| {
            s.game()
                .characteristics(id)
                .static_abilities
                .iter()
                .filter(|ability| matches!(ability, StaticAbility::Ward(_)))
                .count()
        };
        assert_eq!(wards(&s, thorin), 0);
        let opponent = s.force_permanent_on_battlefield(1, "Ori, Keeper of Songs");
        let ori = force(&mut s, "Ori, Keeper of Songs");
        force(&mut s, "Óin the Brave");
        assert!(has_story(&s));
        assert_eq!(wards(&s, thorin), 1);
        assert_eq!(wards(&s, ori), 1);
        assert_eq!(wards(&s, opponent), 0, "only your permanents have ward");
    }

    /// Bombur stays tapped through its controller's untap step until the
    /// story is told.
    #[test]
    fn bombur_untaps_only_with_an_enduring_story() {
        for story in [false, true] {
            let mut s = five_color_setup(&STORY_DWARVES);
            let bombur = force(&mut s, "Bombur, Gentle Dreamer");
            s.game_mut().state.players[0].enduring_story = story;
            s.game_mut().state.permanents[bombur]
                .as_mut()
                .unwrap()
                .tapped = true;
            s.advance_to_active_step(1, StepKind::Main);
            s.advance_to_active_step(0, StepKind::Main);
            assert_eq!(tapped(&s, bombur), !story);
        }
    }

    /// Fíli's own entry and a nontoken Dwarf's each make a Dwarf; the tokens
    /// it makes are Dwarves but trigger nothing.
    #[test]
    fn fili_makes_a_dwarf_for_each_nontoken_dwarf_but_not_for_its_tokens() {
        let mut s = five_color_setup(&STORY_DWARVES);
        enter_and_settle(&mut s, "Fíli the Pathfinder");
        enter_and_settle(&mut s, "Bombur, Gentle Dreamer");
        let tokens: Vec<_> = s
            .game()
            .state
            .permanents
            .iter()
            .flatten()
            .filter(|p| s.game().state[p.object].name == "Dwarf Token")
            .map(|p| s.game().state.permanent_of(p.object).unwrap())
            .collect();
        assert_eq!(tokens.len(), 2);
        for token in tokens {
            assert_eq!(pt(&s, token), (2, 2));
        }
    }
}

/// Balin may discard even an empty hand. The draw counts discarded cards,
/// and only with an enduring story does it deal that much damage.
#[test]
fn balin_draws_and_burns_for_each_discarded_card() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::hand,
        play::{choose_mode, resolve_top},
    };

    for (discard, story, cards) in [
        (false, true, 2),
        (true, false, 2),
        (true, true, 2),
        (true, true, 0),
    ] {
        let mut s = five_color_setup(&["Balin, Loremaster"]);
        s.game_mut().skip_trivial = false;
        s.game_mut().state.players[0].enduring_story = story;
        for _ in 0..cards {
            force_new_card_in_hand(&mut s, 0, "Mountain");
        }
        let before = hand(&s, 0);
        let life = s.life(1);
        enter_with_triggers(&mut s, "Balin, Loremaster");
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        assert_eq!(s.game().state.stack_objects.len(), 1);
        resolve_top(&mut s);
        assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
        assert_eq!(s.action_space().player, Some(PlayerId(0)));
        assert_eq!(hand(&s, 0), before, "the choice precedes the discard");
        choose_mode(&mut s, if discard { 0 } else { 1 });
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        assert!(s.game().state.stack_objects.is_empty());
        let after = hand(&s, 0);
        assert_eq!(after.len(), cards);
        assert_eq!(
            after.iter().filter(|card| before.contains(card)).count(),
            if discard { 0 } else { cards },
            "discarding replaces the hand"
        );
        let burned = if discard && story { cards as i32 } else { 0 };
        assert_eq!(s.life(1), life - burned);
    }
}

mod attack_tax {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup, set_counters, Scenario},
        play::pass_until,
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::combat::AttackTarget,
        state::{
            game_object::{PermanentId, PlayerId},
            permanent::CounterKind,
        },
    };

    pub(super) const CHANDRA: &str = "Chandra, Chill of Compliance";

    pub(super) fn setup(dain: &str, story: bool) -> Scenario {
        let mut s = five_color_unfunded_setup(&[
            dain,
            CHANDRA,
            "Gray Ogre",
            "Juggernaut",
            "Llanowar Elves",
            "Militia Rallier",
        ]);
        s.force_permanent_on_battlefield(1, dain);
        s.game_mut().state.players[1].enduring_story = story;
        s
    }

    pub(super) fn attacker(s: &mut Scenario, name: &str) -> PermanentId {
        let id = s.force_permanent_on_battlefield(0, name);
        clear_summoning_sickness(s, id);
        id
    }

    pub(super) fn must_attack_elves(s: &mut Scenario) -> PermanentId {
        use managym::state::{
            card::{Restriction, StaticAbility, StaticRestriction, StaticScope},
            effect::Modification,
        };

        let elves = attacker(s, "Llanowar Elves");
        crate::support::game::until_end_of_turn(
            s,
            elves,
            Modification::GrantStatic(Box::new(StaticAbility::Restriction(StaticRestriction {
                kind: Restriction::AttacksEachCombat,
                scope: StaticScope::This,
                unless: None,
            }))),
        );
        elves
    }

    pub(super) fn walker(s: &mut Scenario) -> PermanentId {
        let id = s.force_permanent_on_battlefield(1, CHANDRA);
        set_counters(s, id, CounterKind::Loyalty, 3);
        id
    }

    /// The attacks offered to the creature now asked, `None` for declining.
    pub(super) fn offers(s: &Scenario) -> Vec<Option<AttackTarget>> {
        s.action_space()
            .actions
            .iter()
            .filter_map(|action| match action {
                Action::DeclareAttacker { attack, .. } => Some(*attack),
                _ => None,
            })
            .collect()
    }

    pub(super) fn declare(s: &mut Scenario, attack: Option<AttackTarget>) {
        let index = offers(s)
            .iter()
            .position(|offer| *offer == attack)
            .expect("offered attack");
        s.step_action(index);
    }

    pub(super) fn to_declaration(s: &mut Scenario) {
        s.game_mut().scenario_refresh_priority().unwrap();
        pass_until(s, ActionSpaceKind::DeclareAttacker);
    }

    pub(super) fn attackers(s: &Scenario) -> Vec<PermanentId> {
        s.game()
            .state
            .combat
            .as_ref()
            .map(|combat| combat.attackers().collect())
            .unwrap_or_default()
    }

    pub(super) const PLAYER: Option<AttackTarget> = Some(AttackTarget::Player(PlayerId(1)));
}

/// Player 1 controls Dáin, with or without an enduring story.
fn dain_board(story: bool) -> crate::support::game::Scenario {
    attack_tax::setup("Dáin, Lord of the Iron Hills", story)
}

/// Dáin taxes nothing until its controller has an enduring story; then
/// each creature attacking that player costs {1}, every attack offered
/// keeps the declaration's total payable, and the total is paid after
/// the last creature answers (CR 508.1h).
#[test]
fn dain_taxes_attacks_on_its_controller_once_storied() {
    let mut s = dain_board(false);
    attack_tax::attacker(&mut s, "Gray Ogre");
    attack_tax::to_declaration(&mut s);
    assert_eq!(
        attack_tax::offers(&s),
        vec![attack_tax::PLAYER, None],
        "dormant without a story"
    );

    let mut s = dain_board(true);
    let ogres = [
        attack_tax::attacker(&mut s, "Gray Ogre"),
        attack_tax::attacker(&mut s, "Gray Ogre"),
    ];
    let plains = s.force_permanent_on_battlefield(0, "Plains");
    attack_tax::to_declaration(&mut s);
    assert_eq!(
        attack_tax::offers(&s),
        vec![attack_tax::PLAYER, None],
        "one {{1}} is payable"
    );
    attack_tax::declare(&mut s, attack_tax::PLAYER);
    assert_eq!(
        attack_tax::offers(&s),
        vec![None],
        "one land can't pay for a second attacker, so the decline is forced"
    );
    attack_tax::declare(&mut s, None);
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    assert_eq!(
        attack_tax::attackers(&s),
        vec![ogres[1]],
        "first asked attacks"
    );
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|action| matches!(action, managym::agent::action::Action::Decline { .. })));

    let pending = s.game().clone();
    let mut fork = s.game().clone();
    fork.step(0).unwrap();
    s.step_action(0);
    assert_eq!(
        fork.action_space().map(|space| space.actions.clone()),
        s.game().action_space().map(|space| space.actions.clone()),
        "a fork mid-payment reproduces the next offers"
    );
    assert!(
        crate::support::inspect::tapped(&s, plains),
        "the tax tapped the Plains"
    );
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 18);
    assert!(pending.state.combat.as_ref().unwrap().attack_tax_charged);
}

/// CR 508.1d: paying is never required by an attack requirement, so a
/// creature that attacks each combat may stay home rather than pay, but
/// must still attack an untaxed planeswalker if able (CR 506.2).
#[test]
fn dain_exempts_must_attack_but_spares_planeswalkers() {
    let mut s = dain_board(true);
    attack_tax::attacker(&mut s, "Juggernaut");
    s.force_permanent_on_battlefield(0, "Plains");
    attack_tax::to_declaration(&mut s);
    assert_eq!(
        attack_tax::offers(&s),
        vec![attack_tax::PLAYER, None],
        "Juggernaut may decline the tax"
    );
    attack_tax::declare(&mut s, None);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 20);

    let mut s = dain_board(true);
    attack_tax::attacker(&mut s, "Juggernaut");
    s.force_permanent_on_battlefield(0, "Plains");
    let chandra = attack_tax::walker(&mut s);
    let chandra_object = s.game().permanent_object(chandra).unwrap();
    attack_tax::to_declaration(&mut s);
    assert_eq!(
        attack_tax::offers(&s),
        vec![
            attack_tax::PLAYER,
            Some(managym::flow::combat::AttackTarget::Permanent(
                chandra_object
            ))
        ],
        "the untaxed planeswalker keeps the requirement"
    );
}

/// A creature without vigilance taps as it attacks (CR 508.1f), before
/// the tax is paid, so Llanowar Elves can't pay its own way; a second
/// Elves can pay for the first.
#[test]
fn dain_tax_cant_be_paid_by_the_attacker_tapping_for_mana() {
    let mut s = dain_board(true);
    attack_tax::attacker(&mut s, "Llanowar Elves");
    attack_tax::attacker(&mut s, "Gray Ogre");
    attack_tax::to_declaration(&mut s);
    // The Ogre (asked first) can't be paid for by the Elves without the
    // Elves staying home; the Elves alone can't pay for itself.
    let first = attack_tax::offers(&s);
    assert_eq!(first, vec![attack_tax::PLAYER, None]);
    attack_tax::declare(&mut s, attack_tax::PLAYER);
    assert_eq!(
        attack_tax::offers(&s),
        vec![None],
        "the Elves must stay home to pay, so its declaration is forced"
    );
    attack_tax::declare(&mut s, None);
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    s.step_action(0);
    assert_eq!(attack_tax::attackers(&s).len(), 1);

    let mut s = dain_board(true);
    attack_tax::attacker(&mut s, "Llanowar Elves");
    attack_tax::to_declaration(&mut s);
    assert_eq!(
        attack_tax::offers(&s),
        vec![None],
        "a lone Elves has no affordable attack"
    );
}

#[test]
fn dain_tax_stays_payable_when_another_attacker_targets_a_planeswalker() {
    use managym::flow::combat::AttackTarget;

    for spare_land in [false, true] {
        let mut s = dain_board(true);
        attack_tax::attacker(&mut s, "Llanowar Elves");
        attack_tax::attacker(&mut s, "Gray Ogre");
        let walker = attack_tax::walker(&mut s);
        let walker = Some(AttackTarget::Permanent(
            s.game().permanent_object(walker).unwrap(),
        ));
        if spare_land {
            s.force_permanent_on_battlefield(0, "Plains");
        }
        attack_tax::to_declaration(&mut s);
        attack_tax::declare(&mut s, attack_tax::PLAYER);

        let offers = attack_tax::offers(&s);
        assert!(offers.contains(&None));
        assert_eq!(offers.contains(&walker), spare_land);
        attack_tax::declare(&mut s, if spare_land { walker } else { None });
        assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
        s.step_action(0);
        assert_eq!(
            attack_tax::attackers(&s).len(),
            if spare_land { 2 } else { 1 }
        );
    }
}

#[test]
fn dain_tax_checks_that_a_creature_that_cant_attack_alone_can_afford_a_partner() {
    let mut s = dain_board(true);
    attack_tax::attacker(&mut s, "Gray Ogre");
    attack_tax::attacker(&mut s, "Militia Rallier");
    s.force_permanent_on_battlefield(0, "Plains");
    attack_tax::to_declaration(&mut s);
    assert_eq!(attack_tax::offers(&s), vec![None]);
    attack_tax::declare(&mut s, None);
    assert_eq!(attack_tax::offers(&s), vec![attack_tax::PLAYER, None]);
    attack_tax::declare(&mut s, attack_tax::PLAYER);
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    s.step_action(0);
    assert_eq!(attack_tax::attackers(&s).len(), 1);
}

#[test]
fn dain_tax_preserves_a_later_required_attack_on_a_planeswalker() {
    use managym::flow::combat::AttackTarget;

    let mut s = dain_board(true);
    let elves = attack_tax::must_attack_elves(&mut s);
    attack_tax::attacker(&mut s, "Gray Ogre");
    let walker = attack_tax::walker(&mut s);
    let walker = Some(AttackTarget::Permanent(
        s.game().permanent_object(walker).unwrap(),
    ));
    attack_tax::to_declaration(&mut s);
    assert_eq!(attack_tax::offers(&s), vec![walker, None]);
    attack_tax::declare(&mut s, None);
    assert_eq!(attack_tax::offers(&s), vec![walker]);
    attack_tax::declare(&mut s, walker);
    assert_eq!(attack_tax::attackers(&s), vec![elves]);
}

#[test]
fn dain_tax_can_be_paid_by_a_required_attacker_with_vigilance() {
    use managym::{
        flow::combat::AttackTarget,
        state::{card::Keywords, effect::Modification},
    };

    let mut s = dain_board(true);
    let elves = attack_tax::must_attack_elves(&mut s);
    crate::support::game::until_end_of_turn(
        &mut s,
        elves,
        Modification::AddKeywords(Keywords::of(&[Keyword::Vigilance])),
    );
    attack_tax::attacker(&mut s, "Gray Ogre");
    let walker = attack_tax::walker(&mut s);
    let walker = Some(AttackTarget::Permanent(
        s.game().permanent_object(walker).unwrap(),
    ));
    attack_tax::to_declaration(&mut s);
    attack_tax::declare(&mut s, attack_tax::PLAYER);
    assert_eq!(attack_tax::offers(&s), vec![walker]);
    attack_tax::declare(&mut s, walker);
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    assert!(!crate::support::inspect::tapped(&s, elves));
    s.step_action(0);
    assert!(crate::support::inspect::tapped(&s, elves));
}

#[test]
fn dain_tax_allows_an_attack_when_only_the_second_completion_is_payable() {
    use managym::flow::combat::AttackTarget;

    let mut s = dain_board(true);
    let elves = attack_tax::must_attack_elves(&mut s);
    let juggernaut = attack_tax::attacker(&mut s, "Juggernaut");
    let ogre = attack_tax::attacker(&mut s, "Gray Ogre");
    let plains = s.force_permanent_on_battlefield(0, "Plains");
    let walker = attack_tax::walker(&mut s);
    let walker = Some(AttackTarget::Permanent(
        s.game().permanent_object(walker).unwrap(),
    ));

    attack_tax::to_declaration(&mut s);
    assert_eq!(
        attack_tax::offers(&s),
        vec![attack_tax::PLAYER, None, walker]
    );
    attack_tax::declare(&mut s, attack_tax::PLAYER);
    // Juggernaut could pay a second tax with the Elves, but they must also attack.
    assert_eq!(attack_tax::offers(&s), vec![walker]);
    attack_tax::declare(&mut s, walker);
    assert_eq!(attack_tax::offers(&s), vec![walker]);
    attack_tax::declare(&mut s, walker);
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    s.step_action(0);
    assert!(crate::support::inspect::tapped(&s, plains));
    assert_eq!(attack_tax::attackers(&s), vec![ogre, juggernaut, elves]);
}

#[test]
fn dain_tax_keeps_both_choices_after_forced_planeswalker_attacks() {
    use managym::{decision::Command, flow::combat::AttackTarget};

    let mut s = dain_board(true);
    let optional = attack_tax::attacker(&mut s, "Gray Ogre");
    let elves = attack_tax::must_attack_elves(&mut s);
    let forced = (0..3)
        .map(|_| attack_tax::attacker(&mut s, "Juggernaut"))
        .collect::<Vec<_>>();
    attack_tax::attacker(&mut s, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Plains");
    let walker = attack_tax::walker(&mut s);
    let target = Some(AttackTarget::Permanent(
        s.game().permanent_object(walker).unwrap(),
    ));
    s.game_mut().skip_trivial = true;
    attack_tax::to_declaration(&mut s);
    let start = s.snapshot();
    attack_tax::declare(&mut s, attack_tax::PLAYER);
    let combat = s.game().state.combat.as_ref().unwrap();
    assert!(forced
        .into_iter()
        .chain([elves])
        .all(|id| combat.defender(id) == target));
    assert_eq!(attack_tax::offers(&s), vec![target, None]);
    let frame = s.game().semantic_decision_frame().unwrap();
    let [defender] = frame.object_candidates.as_slice() else {
        panic!("expected one planeswalker defender");
    };
    let command = Command {
        command_id: "ogre-attacks-chandra".into(),
        expected_revision: frame.revision,
        offer_id: frame.offers[0].id.0,
        object_preconditions: vec![defender.clone()],
    };
    s.game_mut().execute_semantic_command(&command).unwrap();
    assert_eq!(
        s.game().state.combat.as_ref().unwrap().defender(optional),
        target
    );
    let end = s.snapshot();

    s.restore(&start);
    attack_tax::declare(&mut s, attack_tax::PLAYER);
    assert_eq!(
        s.game().semantic_decision_frame().unwrap().offers,
        frame.offers
    );
    s.game_mut().execute_semantic_command(&command).unwrap();
    assert_eq!(s.snapshot().state_digest(), end.state_digest());
}

mod treasure_provenance {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand, move_to_hand, Scenario},
        inspect::{now, permanent_named, tapped, zone_of},
        play::{
            activate_named, cast_card, choose, enter_and_settle, resolve_everything, resolve_top,
            select_card, tap_for_mana,
        },
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{
            game_object::{ObjectId, PlayerId, Target},
            stack_object::StackObject,
            zone::ZoneType,
        },
    };

    fn hand(s: &Scenario) -> usize {
        s.game().state.zones.size(ZoneType::Hand, PlayerId(0))
    }

    /// Smaug on player 0's battlefield and an untapped Treasure beside it.
    fn board(names: &[&str]) -> Scenario {
        let mut names = names.to_vec();
        names.push("Smaug, Wicked Worm");
        let mut s = five_color_unfunded_setup(&names);
        s.allow_priority_floats();
        enter_and_settle(&mut s, "Smaug, Wicked Worm");
        s.game_mut().create_token("token.treasure", PlayerId(0));
        s.game_mut().scenario_refresh_priority().unwrap();
        s
    }

    /// Sacrifice the Treasure for a floating {G}, then spend it on the spell.
    fn cast_with_treasure(s: &mut Scenario, name: &str) -> ObjectId {
        let spell = move_to_hand(s, name);
        activate_named(s, "Treasure Token", 0);
        choose(s, |a| matches!(a, Action::ChooseMode { mode: 4, .. }));
        assert!(s
            .battlefield_permanents_named(0, "Treasure Token")
            .is_empty());
        cast_card(s, spell);
        let spell = now(s, spell);
        assert_eq!(zone_of(s, spell), Some(ZoneType::Stack));
        spell
    }

    /// Smaug's entry counts the artifacts its controller's opponents
    /// control and creates that many Treasures, tapped.
    #[test]
    fn smaug_creates_a_tapped_treasure_per_opposing_artifact() {
        let mut s = five_color_unfunded_setup(&["Smaug, Wicked Worm"]);
        for _ in 0..2 {
            s.game_mut().create_token("token.treasure", PlayerId(1));
        }
        enter_and_settle(&mut s, "Smaug, Wicked Worm");
        let treasures = s.battlefield_permanents_named(0, "Treasure Token");
        assert_eq!(treasures.len(), 2);
        assert!(treasures.iter().all(|treasure| tapped(&s, *treasure)));
    }

    /// "If mana from a Treasure was spent to cast it" reads the mana's
    /// producer (CR 601.2h), checked as Smaug triggers and again as it
    /// resolves, from the spell's last known information once it has been
    /// countered (CR 603.4). Sacrificing a Treasure for a non-mana cost
    /// spends no mana from it.
    #[test]
    fn smaug_wicked_worm_reads_actual_treasure_mana_not_sacrifice_history() {
        let mut s = board(&["Llanowar Elves"]);
        let before = hand(&s);
        cast_with_treasure(&mut s, "Llanowar Elves");
        assert_eq!(s.game().state.stack_objects.len(), 2, "Smaug triggered");
        resolve_everything(&mut s);
        assert_eq!(hand(&s), before + 1);
        s.assert_life(0, 19);

        let mut s = board(&["Llanowar Elves", "Runeclaw Bear", "Counterspell"]);
        s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
        // Both Forests will be tapped. Only the second helped cast the spell
        // whose mana sources Smaug will check again.
        let first = s.force_permanent_on_battlefield(0, "Forest");
        s.game_mut().scenario_refresh_priority().unwrap();
        tap_for_mana(&mut s, first);
        let elves = move_to_hand(&mut s, "Llanowar Elves");
        cast_card(&mut s, elves);
        resolve_everything(&mut s);
        let second = s.force_permanent_on_battlefield(0, "Forest");
        s.game_mut().scenario_refresh_priority().unwrap();
        tap_for_mana(&mut s, second);
        let forests = [first, second].map(|id| s.game().permanent_object(id).unwrap());
        let counter = force_new_card_in_hand(&mut s, 1, "Counterspell");
        s.set_player_mana_pool(1, "UU");
        let before = hand(&s);
        let bear = cast_with_treasure(&mut s, "Runeclaw Bear");
        assert!(matches!(
            s.game().state.stack_objects.first(),
            Some(StackObject::Spell(spell)) if spell.object == bear
        ));
        s.pass_priority();
        choose(
            &mut s,
            |a| matches!(a, Action::CastSpell { object, .. } if *object == counter),
        );
        assert!(s.choose_target(Target::StackSpell(bear)));
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        resolve_top(&mut s);
        assert_eq!(zone_of(&s, now(&s, bear)), Some(ZoneType::Graveyard));
        assert!(!s.game().interchangeable(forests[0], forests[1]));
        resolve_everything(&mut s);
        assert!(s.game().interchangeable(forests[0], forests[1]));
        assert_eq!(hand(&s), before + 1, "the countered spell still draws");
        s.assert_life(0, 19);

        let mut s = board(&["Deadly Dispute"]);
        let treasure = permanent_named(&s, "Treasure Token");
        let treasure = s.game().state.permanents[treasure].as_ref().unwrap().object;
        s.set_player_mana_pool(0, "1B");
        let dispute = move_to_hand(&mut s, "Deadly Dispute");
        cast_card(&mut s, dispute);
        select_card(&mut s, treasure);
        assert_eq!(zone_of(&s, now(&s, dispute)), Some(ZoneType::Stack));
        assert_eq!(
            s.game().state.stack_objects.len(),
            1,
            "a Treasure sacrificed as a cost spent no mana"
        );
    }
}

/// Woodland Weavemaster adds X mana of one color for its power as it is
/// when tapped, after another Elf's entry pumped it, and that mana pays
/// only for Elf spells and abilities of Elf sources (CR 106.6).
#[test]
fn woodland_weavemaster_adds_its_power_in_elf_only_mana() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand, ready},
        inspect::{now, tapped, zone_of},
        play::{activate_named, cast_card, castable, choose},
    };
    use managym::{agent::action::Action, state::zone::ZoneType};

    let mut s = five_color_unfunded_setup(&[
        "Woodland Weavemaster",
        "Llanowar Elves",
        "Giant Growth",
        "Dwynen's Elite",
    ]);
    s.allow_priority_floats();
    enter_and_settle(&mut s, "Woodland Weavemaster");
    ready(&mut s, "Woodland Weavemaster");
    enter_and_settle(&mut s, "Llanowar Elves");
    let growth = move_to_hand(&mut s, "Giant Growth");
    let elves = move_to_hand(&mut s, "Llanowar Elves");
    let elite = move_to_hand(&mut s, "Dwynen's Elite");
    activate_named(&mut s, "Woodland Weavemaster", 0);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 4, .. }));
    assert!(
        s.game().state.stack_objects.is_empty(),
        "a mana ability doesn't use the stack"
    );
    let pool = &s.game().state.players[0].mana_pool;
    assert_eq!(pool.total(), 2, "power 2 after the Elf's entry");
    assert!(
        !castable(&mut s, growth),
        "{{G}}{{G}} can't pay for a non-Elf spell costing {{G}}"
    );
    let mut two_mana = s.clone();
    assert!(castable(&mut two_mana, elite));
    cast_card(&mut two_mana, elite);
    assert_eq!(two_mana.game().state.players[0].mana_pool.total(), 0);
    assert!(tapped(
        &two_mana,
        permanent_named(&two_mana, "Woodland Weavemaster")
    ));
    settle(&mut two_mana);
    assert_eq!(
        zone_of(&two_mana, now(&two_mana, elite)),
        Some(ZoneType::Battlefield)
    );

    assert!(castable(&mut s, elves));
    cast_card(&mut s, elves);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 1);
}

/// Bolg's Company's "{T}, Sacrifice another Goblin: Add {B}{R}" is a mana
/// ability (CR 605.1a) that pays for Deadly Dispute during its cast. The
/// Goblin chosen for the spell's sacrifice is reserved, so it can't also pay
/// Bolg's Company's cost, and Bolg's Company never sacrifices itself. An
/// activation that would draw a card moves a library card, so it uses the
/// stack (CR 605.1a).
#[test]
fn bolgs_company_mana_ability_reserves_goblin_jointly_and_library_mover_uses_stack() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand, ready},
        inspect::{keywords, now, zone_of},
        play::{cast_card, castable, choose, select_card},
    };
    use managym::{
        agent::action::Action,
        state::{
            ability::{Effect, EffectValue, PaymentCost},
            card::ActivatedAbilityDefinition,
            game_object::ObjectId,
            mana::Mana,
            payment::How,
            zone::ZoneType,
        },
    };

    fn selectable(s: &crate::support::game::Scenario) -> Vec<ObjectId> {
        s.action_space()
            .actions
            .iter()
            .filter_map(|action| match action {
                Action::SelectCard { object, .. } => Some(*object),
                _ => None,
            })
            .collect()
    }
    // Take the forced spending steps until the cast reaches priority.
    fn finish_payment(s: &mut crate::support::game::Scenario) {
        while s.action_space().kind != ActionSpaceKind::Priority {
            assert_eq!(s.action_space().actions.len(), 1, "{:?}", s.action_space());
            choose(s, |_| true);
        }
    }
    let object = |s: &crate::support::game::Scenario, name: &str| {
        let id = permanent_named(s, name);
        s.game().state.permanents[id].as_ref().unwrap().object
    };
    let goblins = ["Front Porch Sentries", "Stony-Voiced Goblins"];
    let board = |others: &[&str]| {
        let mut s = five_color_unfunded_setup(&[
            "Bolg's Company",
            goblins[0],
            goblins[1],
            "Deadly Dispute",
        ]);
        let company = s.force_permanent_on_battlefield(0, "Bolg's Company");
        assert!(!keywords(&s, company).has(Keyword::Haste));
        for name in others {
            s.force_permanent_on_battlefield(0, name);
        }
        assert!(
            keywords(&s, company).has(Keyword::Haste),
            "another Goblin grants haste"
        );
        ready(&mut s, "Bolg's Company");
        let dispute = move_to_hand(&mut s, "Deadly Dispute");
        (s, dispute)
    };

    // With one other Goblin, the spell may sacrifice only Bolg's Company:
    // the Sentries must pay for the mana.
    let (mut s, dispute) = board(&goblins[..1]);
    assert!(castable(&mut s, dispute));
    cast_card(&mut s, dispute);
    let company = object(&s, "Bolg's Company");
    let sentries = object(&s, goblins[0]);
    assert_eq!(selectable(&s), vec![company]);
    select_card(&mut s, company);
    choose(&mut s, |a| matches!(a, Action::ActivateAbility { .. }));
    assert_eq!(selectable(&s), vec![sentries], "only another Goblin");
    select_card(&mut s, sentries);
    finish_payment(&mut s);
    assert_eq!(zone_of(&s, now(&s, dispute)), Some(ZoneType::Stack));
    assert_eq!(zone_of(&s, now(&s, company)), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, now(&s, sentries)), Some(ZoneType::Graveyard));
    assert_eq!(
        s.game().state.players[0].mana_pool.total(),
        0,
        "{{B}}{{R}} paid {{1}}{{B}}"
    );

    // The Goblin chosen for the spell is owed to it; Bolg's Company must
    // sacrifice the other one.
    let (mut s, dispute) = board(&goblins);
    cast_card(&mut s, dispute);
    let sentries = object(&s, goblins[0]);
    let stony = object(&s, goblins[1]);
    assert_eq!(selectable(&s).len(), 3);
    select_card(&mut s, sentries);
    choose(&mut s, |a| matches!(a, Action::ActivateAbility { .. }));
    assert_eq!(selectable(&s), vec![stony]);
    select_card(&mut s, stony);
    finish_payment(&mut s);
    assert_eq!(zone_of(&s, now(&s, dispute)), Some(ZoneType::Stack));
    assert_eq!(zone_of(&s, now(&s, sentries)), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, now(&s, stony)), Some(ZoneType::Graveyard));

    // CR 605.1a: an activation that moves a library card isn't a mana ability.
    let tap_for_green = |effects: Vec<Effect>| ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: std::iter::once(Effect::add_mana(Mana::parse("G")))
            .chain(effects)
            .collect(),
        ..Default::default()
    };
    assert!(tap_for_green(vec![]).is_mana_ability());
    assert!(!tap_for_green(vec![Effect::draw_cards(EffectValue::Fixed(1))]).is_mana_ability());
    assert!(!tap_for_green(vec![Effect::mill(1)]).is_mana_ability());
}

/// CR 602.2a, 113.7a: an activated ability is on the stack before its costs
/// are paid, so sacrificing its source to Bolg's Company's mana ability while
/// paying for it leaves the ability on the stack, resolving from last known
/// information.
#[test]
fn an_ability_whose_source_is_sacrificed_for_its_own_mana_still_resolves() {
    use crate::support::{
        game::{five_color_unfunded_setup, ready},
        inspect::{keywords, now, zone_of},
        play::{activate, choose, select_card, settle},
    };
    use managym::{agent::action::Action, state::zone::ZoneType};
    let mut s =
        five_color_unfunded_setup(&["Bolg's Company", "Dropkick Bomber", "Front Porch Sentries"]);
    s.force_permanent_on_battlefield(0, "Bolg's Company");
    let bomber = s.force_permanent_on_battlefield(0, "Dropkick Bomber");
    let sentries = s.force_permanent_on_battlefield(0, "Front Porch Sentries");
    ready(&mut s, "Bolg's Company");
    let bomber_object = s.game().state.permanents[bomber].as_ref().unwrap().object;
    activate(&mut s, bomber, 0);
    assert!(s.choose_target(Target::Permanent(sentries)));
    choose(&mut s, |a| matches!(a, Action::ActivateAbility { .. }));
    select_card(&mut s, bomber_object);
    settle(&mut s);
    assert_eq!(
        zone_of(&s, now(&s, bomber_object)),
        Some(ZoneType::Graveyard)
    );
    assert!(
        keywords(&s, sentries).has(Keyword::Flying),
        "the ability resolved without its source"
    );
}

/// Storied Kíli lets its controller pay {0} rather than the whole equip
/// cost (My Precious's {2} and 2 life) of the first equip ability they
/// activate each turn; the payer chooses between the two. Later equips pay
/// in full, less Dwarven Mauler's {2} only when it is the target, and a
/// target the reduced price can't reach is not offered. Declining the
/// {0} still uses the turn's first equip. Kíli draws once each turn.
#[test]
fn kili_zero_equip_replaces_life_cost_once_and_mauler_reduces_only_when_targeted() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{hand, mode_labels},
        play::choose_mode,
    };
    use managym::agent::action::{Action, ActionSpaceKind};
    let names = [
        "Kíli the Resourceful",
        "Dwarven Mauler",
        "My Precious",
        "Pirate's Cutlass",
        "Gray Ogre",
    ];
    let board = || {
        let mut s = five_color_unfunded_setup(&names);
        s.force_permanent_on_battlefield(0, "Kíli the Resourceful");
        s.game_mut().state.players[0].enduring_story = true;
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let mauler = s.force_permanent_on_battlefield(0, "Dwarven Mauler");
        let precious = s.force_permanent_on_battlefield(0, "My Precious");
        let cutlass = s.force_permanent_on_battlefield(0, "Pirate's Cutlass");
        (s, ogre, mauler, precious, cutlass)
    };
    let equipped = |s: &crate::support::game::Scenario, equipment, creature| {
        let seen = crate::support::inspect::observed;
        seen(s, equipment).attached_to == Some(seen(s, creature).id)
    };
    let equips = |s: &crate::support::game::Scenario| {
        s.game().state.turn.history[0].equip_abilities_activated
    };

    let (mut s, ogre, mauler, precious, cutlass) = board();
    s.set_player_mana_pool(0, "2");
    activate(&mut s, precious, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert_eq!(mode_labels(&s), ["Pay {2}, Pay 2 life", "Pay {0}"]);
    choose_mode(&mut s, 1);
    settle(&mut s);
    assert!(equipped(&s, precious, ogre));
    assert_eq!(s.life(0), 20, "the {{0}} replaced the life too");
    assert_eq!(s.game().state.players[0].mana_pool.total(), 2);
    assert_eq!(equips(&s), 1);

    // The second equip pays its cost: {2} less on the Mauler only.
    activate(&mut s, cutlass, 0);
    assert!(s.choose_target(Target::Permanent(mauler)));
    settle(&mut s);
    assert!(equipped(&s, cutlass, mauler));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 2);
    activate(&mut s, cutlass, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(equipped(&s, cutlass, ogre));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    assert_eq!(equips(&s), 3);

    // With no mana, only the Mauler is in reach; its reduction keeps the life.
    activate(&mut s, precious, 0);
    assert_eq!(
        crate::support::inspect::offered_targets(&s),
        [Target::Permanent(mauler)]
    );
    assert!(s.choose_target(Target::Permanent(mauler)));
    settle(&mut s);
    assert!(equipped(&s, precious, mauler));
    assert_eq!(s.life(0), 18);

    // Declining the {0} spends the first equip all the same.
    let (mut s, ogre, _, precious, cutlass) = board();
    s.set_player_mana_pool(0, "4");
    activate(&mut s, precious, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(s.life(0), 18);
    activate(&mut s, cutlass, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert_ne!(
        s.action_space().kind,
        ActionSpaceKind::Modal,
        "no second {{0}} this turn"
    );
    settle(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);

    // Without an enduring story the cost is never waived.
    let (mut s, ogre, _, precious, _) = board();
    s.game_mut().state.players[0].enduring_story = false;
    s.set_player_mana_pool(0, "2");
    activate(&mut s, precious, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.life(0), 18);

    // Kíli draws for the first Dwarf or Equipment to enter each turn only.
    let (mut s, ..) = board();
    let before = hand(&s, 0).len();
    enter_and_settle(&mut s, "Dwarven Mauler");
    enter_and_settle(&mut s, "Pirate's Cutlass");
    assert_eq!(hand(&s, 0).len(), before + 1);
    assert!(!crate::support::inspect::has_action(&s, |action| matches!(
        action,
        Action::ChooseTarget { .. }
    )));
}

/// Elrond draws for the first creature activation each turn, a mana ability
/// included (CR 605.3b), and not for the second. Its {5}{U}{U} exiles two
/// other permanents and returns them under their owner's control at the
/// next end step.
#[test]
fn elrond_draws_once_for_creature_mana_abilities_and_returns_two_exiled_permanents() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand},
        inspect::{hand, now, zone_of},
        play::cast_card,
    };
    use managym::state::zone::ZoneType;
    let mut s =
        five_color_unfunded_setup(&["Elrond, Moon-Reader", "Llanowar Elves", "Raging Goblin"]);
    let elrond = s.force_permanent_on_battlefield(0, "Elrond, Moon-Reader");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let goblin = s.force_permanent_on_battlefield(0, "Raging Goblin");
    let ready = |s: &mut crate::support::game::Scenario,
                 id: managym::state::game_object::PermanentId| {
        s.game_mut().state.permanents[id]
            .as_mut()
            .unwrap()
            .without_continuous_control = false;
    };
    ready(&mut s, elves);
    // The Elves' mana ability pays for another Elves: Elrond draws once
    // the payment is done.
    let drawn = hand(&s, 0).len();
    let spell = move_to_hand(&mut s, "Llanowar Elves");
    cast_card(&mut s, spell);
    settle(&mut s);
    assert!(s.game().state.permanents[elves].as_ref().unwrap().tapped);
    assert_eq!(hand(&s, 0).len(), drawn + 1, "a creature's mana ability");
    let second = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    ready(&mut s, second);
    let spell = move_to_hand(&mut s, "Llanowar Elves");
    cast_card(&mut s, spell);
    settle(&mut s);
    assert!(s.game().state.permanents[second].as_ref().unwrap().tapped);
    assert_eq!(hand(&s, 0).len(), drawn + 1, "only once each turn");

    let exiled = [elves, goblin].map(|id| s.game().state.permanents[id].as_ref().unwrap().object);
    s.set_player_mana_pool(0, "5UU");
    activate(&mut s, elrond, 0);
    assert!(
        !offered_targets(&s).contains(&Target::Permanent(elrond)),
        "other permanents"
    );
    assert!(s.choose_target(Target::Permanent(elves)));
    assert!(s.choose_target(Target::Permanent(goblin)));
    settle(&mut s);
    for object in exiled {
        assert_eq!(zone_of(&s, now(&s, object)), Some(ZoneType::Exile));
    }
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    for object in exiled {
        assert_eq!(zone_of(&s, now(&s, object)), Some(ZoneType::Battlefield));
    }
}

/// Great Fierce Bee scries once for one other creature's death and once for
/// a wrath that kills it with three other creatures (CR 603.10a).
#[test]
fn great_fierce_bee_scries_once_per_simultaneous_death_batch() {
    use crate::support::play::bolt;
    use managym::flow::event::GameEvent;
    let scried = |s: &crate::support::game::Scenario| {
        s.game()
            .state
            .events
            .iter()
            .filter(|event| {
                matches!(
                    event,
                    GameEvent::Scried {
                        player: PlayerId(0)
                    }
                )
            })
            .count()
    };
    let mut s = five_color_setup(&[
        "Great Fierce Bee",
        "Lightning Bolt",
        "Llanowar Elves",
        "Raging Goblin",
        "Day of Judgment",
    ]);
    let bee = s.force_permanent_on_battlefield(0, "Great Fierce Bee");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    bolt(&mut s, elves);
    settle(&mut s);
    assert_eq!(scried(&s), 1);

    s.force_permanent_on_battlefield(0, "Llanowar Elves");
    s.force_permanent_on_battlefield(0, "Raging Goblin");
    s.force_permanent_on_battlefield(1, "Raging Goblin");
    s.set_player_mana_pool(0, "2WW");
    crate::support::play::cast(&mut s, "Day of Judgment");
    settle(&mut s);
    assert!(s.game().state.permanents[bee].is_none());
    assert!(s
        .battlefield_permanents_named(1, "Raging Goblin")
        .is_empty());
    assert_eq!(scried(&s), 2, "one occurrence for the whole wrath");
}

/// The Great Goblin deals 2 for counters put on a Goblin you control, not on
/// an Elf, and a Goblin's death exiles your top card, playable this turn.
#[test]
fn great_goblin_burns_for_counters_on_goblins_and_impulses_on_their_deaths() {
    use crate::support::{
        inspect::{has_action, library_top, now, zone_of},
        play::{bolt, cast, settle_targeting_opponent},
    };
    use managym::{agent::action::Action, state::zone::ZoneType};
    let mut s = five_color_setup(&[
        "The Great Goblin",
        "Lightning Bolt",
        "Raging Goblin",
        "Llanowar Elves",
        "Snakeskin Veil",
    ]);
    s.force_permanent_on_battlefield(0, "The Great Goblin");
    let raging = s.force_permanent_on_battlefield(0, "Raging Goblin");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    for (target, life) in [(raging, 18), (elves, 18)] {
        cast(&mut s, "Snakeskin Veil");
        assert!(s.choose_target(Target::Permanent(target)));
        settle_targeting_opponent(&mut s);
        assert_eq!(
            s.game().state.permanents[target]
                .as_ref()
                .unwrap()
                .counters
                .get(CounterKind::PlusOnePlusOne),
            1
        );
        s.assert_life(1, life);
    }

    let top = library_top(&s, 0);
    bolt(&mut s, raging);
    settle(&mut s);
    let top = now(&s, top);
    assert_eq!(zone_of(&s, top), Some(ZoneType::Exile));
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(has_action(&s, |action| matches!(
        action,
        Action::CastSpell { object, .. } | Action::PlayLand { object, .. } if *object == top
    )));
}

/// Desert Were-Worm triggers on its controller's first declaration this
/// turn whose attackers total 12 or more power, wherever the creatures
/// came from: an earlier small attack leaves it armed, and a new Were-Worm
/// object after the first qualifying attack is not rearmed. Its untap and
/// additional combat follow the current combat with no main phase.
#[test]
fn desert_were_worm_triggers_on_first_12_power_attack_only() {
    use crate::support::{
        game::{clear_summoning_sickness, move_card},
        inspect::{card_of, permanent_of, tapped},
        play::attack_with_group,
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Desert Were-Worm", "Aurelia, the Warleader", "Gray Ogre"]);
    for _ in 0..4 {
        s.force_permanent_on_battlefield(0, "Mountain");
    }
    let worm = s.force_permanent_on_battlefield(0, "Desert Were-Worm");
    let aurelia = s.force_permanent_on_battlefield(0, "Aurelia, the Warleader");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    for id in [worm, aurelia, ogre] {
        clear_summoning_sickness(&mut s, id);
    }
    s.game_mut().state.players[1].life = 100;
    let history = |s: &crate::support::game::Scenario| s.game().state.turn.history[0];
    // Reaches the next declaration, reporting whether a main phase passed.
    let to_declaration = |s: &mut crate::support::game::Scenario| {
        let mut main = false;
        s.advance_until(
            |sc| {
                main |= sc.current_phase() != managym::flow::turn::PhaseKind::Combat;
                sc.action_space().kind == ActionSpaceKind::DeclareAttacker
            },
            "the next declare-attackers decision".into(),
        );
        main
    };

    // Combat 1: 3 + 2 power. Only Aurelia's first-attack trigger adds a combat.
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    to_declaration(&mut s);
    attack_with_group(&mut s, &[aurelia, ogre]);
    assert_eq!(history(&s).max_attack_batch_power, 5);
    settle(&mut s);
    assert_eq!(
        s.game().state.turn.additional_combats.len(),
        1,
        "Aurelia's combat only"
    );

    // Combat 2: 3 + 2 + 8 (four Mountains) = 13 power arms the Were-Worm.
    assert!(!to_declaration(&mut s), "no main phase between combats");
    attack_with_group(&mut s, &[aurelia, ogre, worm]);
    assert_eq!(history(&s).max_attack_batch_power, 13);
    settle(&mut s);
    assert_eq!(
        s.game().state.turn.additional_combats.len(),
        1,
        "the Were-Worm's combat"
    );
    for id in [worm, aurelia, ogre] {
        assert!(!tapped(&s, id), "the Were-Worm untapped every attacker");
    }

    // A new Were-Worm object does not get a first time of its own. Leaving
    // removes it from combat 2 before damage.
    let card = card_of(&s, worm);
    let card = move_card(&mut s, card, ZoneType::Hand);
    move_card(&mut s, card, ZoneType::Battlefield);
    let worm = permanent_of(&s, card).expect("the Were-Worm returned");
    clear_summoning_sickness(&mut s, worm);

    assert!(!to_declaration(&mut s), "no main phase between combats");
    attack_with_group(&mut s, &[aurelia, ogre, worm]);
    settle(&mut s);
    assert!(
        s.game().state.turn.additional_combats.is_empty(),
        "no third trigger"
    );
    assert!(tapped(&s, ogre), "nothing untapped the attackers");
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 100 - 5 - 5 - 13);
}

#[test]
fn desert_were_worm_counts_power_before_attack_triggers_resolve() {
    use crate::support::{
        game::{clear_summoning_sickness, set_counters},
        inspect::tapped,
        play::attack_with_group,
    };

    for starting_power in [11, 12] {
        let mut s = five_color_setup(&["Desert Were-Worm", "Wargling"]);
        for _ in 0..4 {
            s.force_permanent_on_battlefield(0, "Mountain");
        }
        let worm = s.force_permanent_on_battlefield(0, "Desert Were-Worm");
        let wargling = s.force_permanent_on_battlefield(0, "Wargling");
        set_counters(
            &mut s,
            wargling,
            CounterKind::PlusOnePlusOne,
            starting_power - 10,
        );
        for id in [worm, wargling] {
            clear_summoning_sickness(&mut s, id);
        }
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with_group(&mut s, &[worm, wargling]);
        pass_until(&mut s, ActionSpaceKind::Priority);
        let qualifies = starting_power == 12;
        assert_eq!(
            s.game().state.stack_objects.len(),
            1 + usize::from(qualifies)
        );
        settle(&mut s);

        let total_power =
            s.game().characteristics(worm).pt().0 + s.game().characteristics(wargling).pt().0;
        assert_eq!(total_power, starting_power + 1);
        assert_eq!(
            s.game().state.turn.additional_combats.len(),
            usize::from(qualifies)
        );
        assert_eq!(tapped(&s, wargling), !qualifies);
    }
}

#[test]
fn gollum_parity_counts_x_on_the_stack_and_spends_each_mode_once() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{assert_execution_tokens, counters, hand},
        play::{cast, cast_card, choose_entry_value, choose_mode, resolve_top},
    };
    use managym::agent::action::Action;
    use managym::cards::tokens::TokenKind::Variant;
    use managym::state::{
        permanent::{Parity, ValueChoice},
        player::ManaPayment,
    };

    assert_eq!(Parity::of(0), Parity::Even, "zero is even (CR 107.1b)");
    // Entering asks odd or even and records the answer on the permanent.
    let mut s = five_color_setup(&[
        "Gollum, Riddle Master",
        "Wildwood Scourge",
        "Chimeric Staff",
        "Lightning Bolt",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    cast(&mut s, "Gollum, Riddle Master");
    resolve_top(&mut s);
    let labels: Vec<_> = s
        .game()
        .semantic_decision_frame()
        .unwrap()
        .offers
        .iter()
        .map(|offer| offer.label.clone())
        .collect();
    assert_eq!(labels, ["Choose odd", "Choose even"]);
    assert_execution_tokens(&s, &[(Variant, "EntryChoiceKind::Parity")]);
    choose_entry_value(&mut s, "even");
    let mine = permanent_named(&s, "Gollum, Riddle Master");
    assert_eq!(
        s.game().state.permanents[mine]
            .as_ref()
            .unwrap()
            .chosen
            .as_deref(),
        Some(&ValueChoice::Parity(Parity::Even))
    );

    // The opponent's Gollum chose even; player 0 casts into it.
    let gollum = s.force_permanent_on_battlefield(1, "Gollum, Riddle Master");
    s.game_mut().state.permanents[gollum]
        .as_mut()
        .unwrap()
        .chosen = Some(std::sync::Arc::new(ValueChoice::Parity(Parity::Even)));
    s.game_mut().state.players[0].life = 20;
    s.game_mut().state.players[1].life = 20;
    let modes_offered = |s: &crate::support::game::Scenario| -> Vec<usize> {
        s.action_space()
            .actions
            .iter()
            .filter_map(|action| match action {
                Action::ChooseMode { mode, player } if *player == PlayerId(1) => Some(*mode),
                _ => None,
            })
            .collect()
    };
    // Wildwood Scourge costs {X}{G}: its mana value on the stack is X + 1.
    let cast_scourge = |s: &mut crate::support::game::Scenario, x: usize| {
        let scourge = force_new_card_in_hand(s, 0, "Wildwood Scourge");
        cast_card(s, scourge);
        choose_mode(s, x);
    };

    cast_scourge(&mut s, 1);
    assert_eq!(modes_offered(&s), [0, 1, 2]);
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(counters(&s, gollum), 1);

    // Lightning Bolt and X = 0 are odd: no trigger.
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    cast_scourge(&mut s, 0);
    assert!(modes_offered(&s).is_empty());
    settle(&mut s);
    s.assert_life(1, 17);

    // X = 3 is even; the counter mode is spent.
    cast_scourge(&mut s, 3);
    assert_eq!(modes_offered(&s), [1, 2]);
    choose_mode(&mut s, 1);
    settle(&mut s);
    s.assert_life(0, 18);
    s.assert_life(1, 19);

    // The last unchosen mode is forced (Chimeric Staff, mana value 4); then
    // an even spell finds no mode, and Gollum stays.
    let opponent_hand = hand(&s, 1).len();
    let staff = force_new_card_in_hand(&mut s, 0, "Chimeric Staff");
    cast_card(&mut s, staff);
    settle(&mut s);
    assert_eq!(hand(&s, 1).len(), opponent_hand + 1);
    cast_scourge(&mut s, 1);
    assert!(modes_offered(&s).is_empty());
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "only the spell remains"
    );
    settle(&mut s);
    assert_eq!(hand(&s, 1).len(), opponent_hand + 1);
    assert_eq!(counters(&s, gollum), 1);
    s.assert_life(0, 18);
    s.assert_life(1, 19);
    assert!(s.game().state.permanents[gollum].is_some(), "Gollum stays");
}

#[test]
fn key_to_the_side_door_discards_only_a_namesake_of_a_legendary_you_control() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::hand,
        play::{activate, offers_ability},
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&[
        "Key to the Side-Door",
        "The Master of Lake-town",
        "Gollum, Riddle Master",
    ]);
    let key = s.force_permanent_on_battlefield(0, "Key to the Side-Door");
    force_new_card_in_hand(&mut s, 0, "Gollum, Riddle Master");
    assert!(!offers_ability(&mut s, key, 1), "no legendary permanent");
    s.force_permanent_on_battlefield(0, "The Master of Lake-town");
    assert!(
        !offers_ability(&mut s, key, 1),
        "Gollum names nothing you control"
    );
    // An opponent's Gollum is not a permanent you control.
    s.force_permanent_on_battlefield(1, "Gollum, Riddle Master");
    assert!(
        !offers_ability(&mut s, key, 1),
        "the namesake is the opponent's"
    );

    let namesake = force_new_card_in_hand(&mut s, 0, "The Master of Lake-town");
    assert!(offers_ability(&mut s, key, 1));
    let before = hand(&s, 0).len();
    activate(&mut s, key, 1);
    settle(&mut s);
    assert_eq!(
        s.game().state.zones.zone_of(namesake),
        None,
        "the discarded namesake left the hand"
    );
    assert_eq!(
        s.game()
            .state
            .zones
            .zone_objects(ZoneType::Graveyard, PlayerId(0))
            .len(),
        1
    );
    assert_eq!(hand(&s, 0).len(), before - 1 + 2);
}

#[test]
fn threshold_graveyards_pump_councillors_and_master_of_laketown_mills_and_draws() {
    use crate::support::{
        game::{force_new_card_in_hand, plant_in_graveyard},
        inspect::hand,
        play::{bolt, cast_card},
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&[
        "Master's Councillors",
        "The Master of Lake-town",
        "Lightning Bolt",
    ]);
    let councillors = s.force_permanent_on_battlefield(0, "Master's Councillors");
    let master = s.force_permanent_on_battlefield(0, "The Master of Lake-town");
    let graveyard = |s: &crate::support::game::Scenario, player: usize| {
        s.game()
            .state
            .zones
            .zone_objects(ZoneType::Graveyard, PlayerId(player))
            .len()
    };
    assert_eq!(s.game().characteristics(councillors).pt(), (1, 3));
    for _ in 0..7 {
        plant_in_graveyard(&mut s, 0, "Plains");
    }
    assert_eq!(s.game().characteristics(councillors).pt(), (3, 3));

    // Bolting player 1 makes them lose 3 life: they mill 3.
    let bolt_card = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    cast_card(&mut s, bolt_card);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(graveyard(&s, 1), 3);
    for _ in 0..4 {
        plant_in_graveyard(&mut s, 1, "Plains");
    }
    assert_eq!(s.game().characteristics(councillors).pt(), (5, 3));

    // It dies with both graveyards at seven or more: draw two.
    let before = hand(&s, 0).len();
    bolt(&mut s, master);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 2);
}

#[test]
fn master_of_laketown_orders_combat_mill_and_death_draw() {
    use crate::support::{
        game::{clear_summoning_sickness, plant_in_graveyard},
        inspect::{card_of, hand, zone_of},
        play::{attack_with_group, choose, resolve_top},
    };
    use managym::{agent::action::Action, state::zone::ZoneType};

    let mut s = five_color_setup(&["The Master of Lake-town", "Gray Ogre", "Hill Giant"]);
    let master = s.force_permanent_on_battlefield(0, "The Master of Lake-town");
    let source = card_of(&s, master);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    for (player, count) in [(0, 6), (1, 4)] {
        for _ in 0..count {
            plant_in_graveyard(&mut s, player, "Plains");
        }
    }

    for attacker in [master, ogre] {
        clear_summoning_sickness(&mut s, attacker);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[master, ogre]);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    choose(&mut s, |action| {
        matches!(action, Action::DeclareBlocker { blocker, attacker: Some(attacker), .. }
            if *blocker == giant && *attacker == master)
    });
    pass_until(&mut s, ActionSpaceKind::OrderTriggers);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert_eq!(s.action_space().actions.len(), 2);
    assert_eq!(zone_of(&s, source), Some(ZoneType::Graveyard));
    s.assert_life(1, 18);
    s.assert_zone_size(0, ZoneType::Graveyard, 7);
    s.assert_zone_size(1, ZoneType::Graveyard, 5);
    let held = hand(&s, 0).len();

    let mut drawn = [0, 1].map(|order| {
        let mut branch = s.clone();
        branch.step_action(order);
        assert_eq!(branch.game().state.stack_objects.len(), 2);
        resolve_top(&mut branch);
        let mill_first = branch.zone_size(1, ZoneType::Graveyard) == 7;
        assert_eq!(hand(&branch, 0).len(), held + usize::from(!mill_first));
        resolve_top(&mut branch);
        branch.assert_zone_size(1, ZoneType::Graveyard, 7);
        let count = hand(&branch, 0).len() - held;
        assert_eq!(count, if mill_first { 2 } else { 1 });
        count
    });
    drawn.sort_unstable();
    assert_eq!(drawn, [1, 2]);
}

/// Paying life is losing life (CR 119.4): Desolation Prowler's 2-life cost
/// makes its controller mill 2 to The Master of Lake-town.
#[test]
fn paying_life_for_desolation_prowler_mills_to_the_master_of_laketown() {
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Desolation Prowler", "The Master of Lake-town"]);
    let prowler = s.force_permanent_on_battlefield(0, "Desolation Prowler");
    s.force_permanent_on_battlefield(1, "The Master of Lake-town");
    let graveyard = |s: &crate::support::game::Scenario, player: usize| {
        s.game()
            .state
            .zones
            .zone_objects(ZoneType::Graveyard, PlayerId(player))
            .len()
    };
    let life = s.game().state.players[0].life;
    let before = (graveyard(&s, 0), graveyard(&s, 1));
    activate(&mut s, prowler, 0);
    settle(&mut s);
    s.assert_life(0, life - 2);
    assert_eq!(s.game().characteristics(prowler).pt(), (4, 4));
    assert_eq!(
        (graveyard(&s, 0), graveyard(&s, 1)),
        (before.0 + 2, before.1),
        "the player who paid mills that many"
    );
}

#[test]
fn gleaming_splendor_draws_for_both_targets_and_pays_off_the_second_draw() {
    use crate::support::{inspect::hand, play::activate};

    let mut s = five_color_setup(&["Gleaming Splendor"]);
    let splendor = s.force_permanent_on_battlefield(0, "Gleaming Splendor");
    let treasures = |s: &crate::support::game::Scenario| {
        s.battlefield_permanents_named(0, "Treasure Token").len()
    };
    let (mine, theirs) = (hand(&s, 0).len(), hand(&s, 1).len());
    activate(&mut s, splendor, 0);
    let targets = offered_targets(&s);
    assert!(targets.contains(&Target::Player(PlayerId(0))));
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    assert!(
        !offered_targets(&s).contains(&Target::Player(PlayerId(0))),
        "two different players"
    );
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(
        (hand(&s, 0).len(), hand(&s, 1).len()),
        (mine + 1, theirs + 1)
    );
    assert_eq!(treasures(&s), 0, "the opponent's first draw");

    activate(&mut s, splendor, 0);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(
        (hand(&s, 0).len(), hand(&s, 1).len()),
        (mine + 2, theirs + 2)
    );
    assert_eq!(treasures(&s), 1, "the opponent's second draw");
}

#[test]
fn gleaming_splendor_checks_the_opponents_draw_count_at_the_event() {
    for arrives_after in [1, 2] {
        let mut s = five_color_setup(&["Gleaming Splendor"]);
        s.game_mut().draw_cards(PlayerId(1), arrives_after);
        enter_and_settle(&mut s, "Gleaming Splendor");

        s.game_mut().draw_cards(PlayerId(0), 2);
        assert!(s.game().state.pending_triggers.is_empty(), "own draws");
        for draw in (arrives_after + 1)..=4 {
            s.game_mut().draw_cards(PlayerId(1), 1);
            assert_eq!(
                s.game().state.pending_triggers.len(),
                usize::from(draw == 2)
            );
            if draw == 2 {
                s.pass_priority();
                settle(&mut s);
            }
        }
        assert_eq!(
            s.battlefield_permanents_named(0, "Treasure Token").len(),
            usize::from(arrives_after == 1)
        );
    }
}

/// Give player 0 a Gray Ogre with "{0}: Create a Treasure token." so a test
/// can make tokens one stacked ability at a time.
fn token_maker(s: &mut crate::support::game::Scenario) -> managym::state::game_object::PermanentId {
    use crate::support::inspect::card_of;
    use managym::state::{ability::Effect, card::ActivatedAbilityDefinition};
    let maker = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let object = card_of(s, maker);
    s.game_mut().state[object]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            effects: vec![Effect::create_tokens("token.treasure", 1)],
            ..Default::default()
        });
    maker
}

/// Step the first offered action until a decision of `kind`.
fn step_until(s: &mut crate::support::game::Scenario, kind: ActionSpaceKind) {
    for _ in 0..40 {
        if s.action_space().kind == kind {
            return;
        }
        let index = s
            .action_space()
            .actions
            .iter()
            .position(|a| {
                matches!(
                    a,
                    managym::agent::action::Action::PassPriority { .. }
                        | managym::agent::action::Action::Decline { .. }
                )
            })
            .unwrap_or(0);
        s.step_action(index);
    }
    assert_eq!(s.action_space().kind, kind);
}

/// Belladonna Took counts resolutions, not triggers: a countered second
/// trigger leaves the next resolution the second one.
#[test]
fn belladonna_took_counts_resolutions_of_its_token_trigger() {
    use crate::support::{
        inspect::{counters, hand},
        play::{counter_stacked_ability, resolve_top},
    };
    let mut s = five_color_setup(&["Belladonna Took", "Gray Ogre"]);
    let took = s.force_permanent_on_battlefield(0, "Belladonna Took");
    let maker = token_maker(&mut s);
    let life = s.game().state.players[0].life;
    let cards = hand(&s, 0).len();
    let make = |s: &mut crate::support::game::Scenario| {
        activate(s, maker, 0);
        resolve_top(s);
        assert_eq!(s.game().state.stack_objects.len(), 1, "Belladonna triggers");
    };

    make(&mut s);
    settle(&mut s);
    s.assert_life(0, life + 1);

    make(&mut s);
    counter_stacked_ability(&mut s);
    assert_eq!(
        hand(&s, 0).len(),
        cards,
        "a countered trigger did not resolve"
    );

    make(&mut s);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), cards + 1, "the second resolution draws");
    assert_eq!(counters(&s, took), 0);

    make(&mut s);
    settle(&mut s);
    assert_eq!(
        counters(&s, took),
        1,
        "the third resolution grows each creature"
    );
    assert_eq!(counters(&s, maker), 1);
    s.assert_life(0, life + 1);

    for _ in 0..2 {
        make(&mut s);
        resolve_top(&mut s);
        assert!(s.game().state.stack_objects.is_empty());
        s.assert_life(0, life + 1);
        assert_eq!(hand(&s, 0).len(), cards + 1);
        assert_eq!(counters(&s, took), 1);
        assert_eq!(counters(&s, maker), 1);
    }
}

/// Lake-town Toymaker checks two draws as combat begins and pumps another
/// creature, never itself.
#[test]
fn lake_town_toymaker_arms_another_creature_after_two_draws() {
    use crate::support::inspect::keywords;
    for drawn in [1, 2] {
        let mut s = five_color_setup(&["Lake-town Toymaker", "Gray Ogre"]);
        let toymaker = s.force_permanent_on_battlefield(0, "Lake-town Toymaker");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.game_mut().state.turn.history[0].cards_drawn = drawn;
        s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        if drawn < 2 {
            assert!(
                s.game().state.stack_objects.is_empty(),
                "one draw: no trigger"
            );
            continue;
        }
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        let targets = offered_targets(&s);
        assert!(
            !targets.contains(&Target::Permanent(toymaker)),
            "another creature"
        );
        assert!(s.choose_target(Target::Permanent(ogre)));
        settle(&mut s);
        assert_eq!(s.game().characteristics(ogre).pt(), (5, 2));
        assert!(keywords(&s, ogre).has(Keyword::FirstStrike));
    }
}

/// Magnificent End costs {1}{W} only when it targets a tapped creature.
#[test]
fn magnificent_end_is_cheap_against_a_tapped_creature() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{cast_card, castable},
    };
    use managym::state::player::ManaPayment;
    let mut s = five_color_setup(&["Magnificent End", "Hill Giant"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.set_player_mana_pool(0, "1W");
    let spell = force_new_card_in_hand(&mut s, 0, "Magnificent End");
    assert!(
        !castable(&mut s, spell),
        "{{4}}{{W}} against an untapped creature"
    );
    s.game_mut().state.permanents[giant]
        .as_mut()
        .unwrap()
        .tapped = true;
    assert!(castable(&mut s, spell));
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    assert!(s.game().state.permanents[giant].is_none(), "5 damage");
}

/// The Queen of Dale recruits for an opponent's first noncreature spell
/// each turn only.
#[test]
fn the_queen_of_dale_recruits_for_the_first_noncreature_spell_only() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{cast_card, play_and_settle},
    };
    use managym::state::{player::ManaPayment, zone::ZoneType};
    for arrives_after in [0, 1] {
        let mut s = five_color_setup(&["The Queen of Dale", "Lightning Bolt", "Gray Ogre"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        if arrives_after == 0 {
            s.force_permanent_on_battlefield(1, "The Queen of Dale");
        }
        play_and_settle(&mut s, "Gray Ogre");
        s.assert_zone_size(1, ZoneType::Graveyard, 0);
        for cast_before in 0..2 {
            if arrives_after == 1 && cast_before == 1 {
                s.force_permanent_on_battlefield(1, "The Queen of Dale");
            }
            let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
            cast_card(&mut s, bolt);
            assert!(s.choose_target(Target::Player(PlayerId(1))));
            assert_eq!(
                s.game().state.stack_objects.len(),
                1 + usize::from(arrives_after == 0 && cast_before == 0),
                "only the first noncreature spell can stack a recruit trigger"
            );
            settle(&mut s);
            s.assert_zone_size(1, ZoneType::Graveyard, usize::from(arrives_after == 0));
        }
    }
}

#[test]
fn apothecary_and_councillors_only_trigger_on_their_controllers_second_draw() {
    use crate::support::inspect::counters;
    use managym::state::zone::ZoneType;

    for card in ["Lakeshore Apothecary", "Master's Councillors"] {
        let mills = card == "Master's Councillors";
        for arrives_after in [1, 2] {
            let mut s = five_color_setup(&[card]);
            s.game_mut().draw_cards(PlayerId(0), arrives_after);
            enter_and_settle(&mut s, card);
            let source = permanent_named(&s, card);
            s.game_mut().draw_cards(PlayerId(1), 2);
            assert!(s.game().state.pending_triggers.is_empty(), "opponent draws");

            for draw in (arrives_after + 1)..=4 {
                s.game_mut().draw_cards(PlayerId(0), 1);
                assert_eq!(
                    s.game().state.pending_triggers.len(),
                    usize::from(draw == 2)
                );
                if draw == 2 {
                    if mills {
                        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
                        assert!(s.choose_target(Target::Player(PlayerId(1))));
                    } else {
                        s.pass_priority();
                    }
                    settle(&mut s);
                }
            }
            let triggered = arrives_after == 1;
            assert_eq!(counters(&s, source), i32::from(triggered && !mills));
            s.assert_zone_size(
                1,
                ZoneType::Graveyard,
                if triggered && mills { 3 } else { 0 },
            );
        }
    }
}

/// Uncover the Moon-Letters draws the mana spent on the spell and discards
/// two; the second draw pays off Lakeshore Apothecary and Bard the Bowman.
#[test]
fn uncover_draws_mana_spent_and_the_second_draw_pays_off() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{counters, hand, keywords},
        play::{cast_card, choose_mode},
    };
    use managym::state::player::ManaPayment;
    let mut s = five_color_setup(&[
        "Uncover the Moon-Letters",
        "Lakeshore Apothecary",
        "Bard the Bowman",
        "Lightning Bolt",
        "Gray Ogre",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_cards_in_hand(0, "Gray Ogre", 4);
    s.force_permanent_on_battlefield(0, "Uncover the Moon-Letters");
    let apothecary = s.force_permanent_on_battlefield(0, "Lakeshore Apothecary");
    s.force_permanent_on_battlefield(0, "Bard the Bowman");
    let drawn = |s: &crate::support::game::Scenario| s.game().state.turn.history[0].cards_drawn;
    let bolt = |s: &mut crate::support::game::Scenario, draw: bool| {
        let card = force_new_card_in_hand(s, 0, "Lightning Bolt");
        cast_card(s, card);
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        step_until(s, ActionSpaceKind::Modal);
        choose_mode(s, if draw { 0 } else { 1 });
    };
    let start = drawn(&s);
    let cards = hand(&s, 0).len();

    // Declining draws and discards nothing.
    bolt(&mut s, false);
    settle(&mut s);
    assert_eq!((drawn(&s), hand(&s, 0).len()), (start, cards));

    // One mana spent: draw one, discard two.
    bolt(&mut s, true);
    settle(&mut s);
    assert_eq!(drawn(&s), start + 1);
    assert_eq!(hand(&s, 0).len(), cards - 1);

    // The next draw is the second this turn.
    assert_eq!(start, 0);
    bolt(&mut s, true);
    step_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(apothecary)));
    settle(&mut s);
    assert_eq!(counters(&s, apothecary), 2, "its own and Bard's counter");
    assert!(keywords(&s, apothecary).has(Keyword::Lifelink));
}

#[test]
fn bard_the_bowman_can_target_the_soldier_created_by_his_second_draw() {
    use crate::support::{
        game::pin_top,
        inspect::{counters, keywords},
    };

    const BARD: &str = "Bard the Bowman";
    for arrives_after in 0..=2 {
        let mut s = five_color_setup(&[BARD, "Patient Instructor", "Gray Ogre"]);
        if arrives_after == 0 {
            s.force_permanent_on_battlefield(0, BARD);
        }
        pin_top(&mut s, &["Forest"]);
        s.game_mut().draw_cards(PlayerId(0), 1);
        assert!(s.game().state.pending_triggers.is_empty(), "first draw");
        if arrives_after == 1 {
            s.force_permanent_on_battlefield(0, BARD);
        }

        pin_top(&mut s, &["Gray Ogre"]);
        enter_with_triggers(&mut s, "Patient Instructor");
        discard_named(&mut s, "Gray Ogre");
        assert_eq!(s.game().state.turn.history[0].cards_drawn, 2);
        let soldier = permanent_named(&s, "Human Soldier Token");
        if arrives_after < 2 {
            pass_until(&mut s, ActionSpaceKind::ChooseTarget);
            assert!(s.choose_target(Target::Permanent(soldier)));
            settle(&mut s);
            assert_eq!(counters(&s, soldier), 1);
            assert!(keywords(&s, soldier).has(Keyword::Lifelink));
        } else {
            assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
            assert!(s.game().state.pending_triggers.is_empty());
            assert!(s.game().state.stack_objects.is_empty());
            s.force_permanent_on_battlefield(0, BARD);
        }

        s.game_mut().draw_cards(PlayerId(0), 2);
        assert_eq!(s.game().state.turn.history[0].cards_drawn, 4);
        assert!(
            s.game().state.pending_triggers.is_empty(),
            "no third or fourth draw trigger"
        );
    }
}

#[test]
fn uncover_discards_on_acceptance_even_when_no_mana_was_spent() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::hand,
        play::{cast_card, choose_mode},
    };

    for accept in [false, true] {
        let mut s = five_color_unfunded_setup(&[
            "Uncover the Moon-Letters",
            "Omniscience",
            "Lightning Bolt",
            "Gray Ogre",
        ]);
        s.force_permanent_on_battlefield(0, "Uncover the Moon-Letters");
        s.force_permanent_on_battlefield(0, "Omniscience");
        for _ in 0..3 {
            force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        }
        let cards = hand(&s, 0).len();
        let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
        cast_card(&mut s, bolt);
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        step_until(&mut s, ActionSpaceKind::Modal);
        choose_mode(&mut s, usize::from(!accept));
        settle(&mut s);

        assert_eq!(s.game().state.turn.history[0].cards_drawn, 0);
        assert_eq!(hand(&s, 0).len(), cards - if accept { 2 } else { 0 });
        s.assert_life(1, 17);
    }
}

#[test]
fn the_lord_of_the_eagles_locks_flying_power_before_sacrificing_for_mana() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_from_library, move_to_hand},
        inspect::{card_of, zone_of},
        play::{cast_card, castable, pay_rest, tap_for_mana},
    };
    use managym::{
        agent::action::Action,
        state::{
            ability::{Effect, PaymentCost},
            card::ActivatedAbilityDefinition,
            cost_modification::{CostModification, CostSubject},
            mana::Mana,
            payment::How,
            player::ManaPayment,
            zone::ZoneType,
        },
    };

    let lord = "The Lord of the Eagles";
    let mut s = five_color_unfunded_setup(&[lord, "Wind Drake", "Unsummon"]);
    s.game_mut().skip_trivial = false;
    s.game_mut().mana_payment = [ManaPayment::Manual, ManaPayment::Auto];
    let drakes: [_; 3] = std::array::from_fn(|_| s.force_permanent_on_battlefield(0, "Wind Drake"));
    let fodder = card_of(&s, drakes[0]);
    s.game_mut().state[fodder]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            costs: vec![PaymentCost::source(How::Sacrificed)],
            effects: vec![Effect::add_mana(Mana::parse("1"))],
            ..Default::default()
        });
    let unsummon = move_from_library(&mut s, 1, "Unsummon", ZoneType::Hand);
    s.set_player_mana_pool(1, "U");
    let lord_in_hand = move_to_hand(&mut s, lord);

    s.set_player_mana_pool(0, "2U");
    assert!(
        !castable(&mut s, lord_in_hand),
        "two blue mana are still required"
    );
    s.set_player_mana_pool(0, "UU");

    let mut alternate = s.clone();
    let lord_in_exile = move_from_library(&mut alternate, 0, lord, ZoneType::Exile);
    grant_alternative_cast(&mut alternate, lord_in_exile, "{U}{U}");
    alternate.game_mut().state[lord_in_exile]
        .statics
        .push(CostModification::increase(CostSubject::This, 2).into());
    cast_card(&mut alternate, lord_in_exile);
    pay_rest(&mut alternate);
    assert_cast_price(&alternate, "UU", 9);
    assert_eq!(zone_of(&alternate, fodder), Some(ZoneType::Battlefield));

    cast_card(&mut s, lord_in_hand);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert!(s.action_space().actions.iter().all(|action| !matches!(
        action,
        Action::PassPriority { .. } | Action::CastSpell { .. }
    )));
    tap_for_mana(&mut s, drakes[0]);
    pay_rest(&mut s);
    assert_eq!(zone_of(&s, fodder), Some(ZoneType::Graveyard));
    assert_cast_price(&s, "1UU", 9);

    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    cast_card(&mut s, unsummon);
    assert!(s.choose_target(Target::Permanent(drakes[1])));
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Wind Drake"), [drakes[2]]);
    assert_eq!(s.battlefield_permanents_named(0, lord).len(), 1);
}

/// The Lord of the Eagles costs {X} less for flyers' total power.
#[test]
fn the_lord_of_the_eagles_costs_less_for_flying_power() {
    use crate::support::{
        game::{force_new_card_in_hand, set_counters},
        play::{cast_card, castable},
    };
    use managym::state::player::ManaPayment;
    let mut s = five_color_setup(&["The Lord of the Eagles", "Wind Drake", "Hill Giant"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let drake = s.force_permanent_on_battlefield(0, "Wind Drake");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    set_counters(&mut s, giant, CounterKind::PlusOnePlusOne, 5);
    set_counters(&mut s, drake, CounterKind::PlusOnePlusOne, 4);
    s.set_player_mana_pool(0, "UU");
    let lord = force_new_card_in_hand(&mut s, 0, "The Lord of the Eagles");
    assert!(
        !castable(&mut s, lord),
        "6 flying power leaves {{1}}{{U}}{{U}}"
    );
    set_counters(&mut s, drake, CounterKind::PlusOnePlusOne, 5);
    assert!(castable(&mut s, lord), "7 flying power");
    cast_card(&mut s, lord);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "The Lord of the Eagles")
            .len(),
        1
    );
}

/// Desolation Prowler pays life once each turn; Dreaded Bat-Cloud is cheap
/// after a creature died this turn.
#[test]
fn desolation_prowler_and_dreaded_bat_cloud() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{bolt, castable, offers_ability},
    };
    let mut s = five_color_setup(&[
        "Desolation Prowler",
        "Dreaded Bat-Cloud",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    let prowler = s.force_permanent_on_battlefield(0, "Desolation Prowler");
    let life = s.game().state.players[0].life;
    activate(&mut s, prowler, 0);
    settle(&mut s);
    s.assert_life(0, life - 2);
    assert_eq!(s.game().characteristics(prowler).pt(), (4, 4));
    assert!(!offers_ability(&mut s, prowler, 0), "once each turn");

    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "1B");
    let bat = force_new_card_in_hand(&mut s, 0, "Dreaded Bat-Cloud");
    assert!(!castable(&mut s, bat), "no creature died");
    s.set_player_mana_pool(0, "R");
    bolt(&mut s, ogre);
    settle(&mut s);
    s.set_player_mana_pool(0, "1B");
    assert!(castable(&mut s, bat), "a creature died this turn");
}

#[test]
fn nasty_little_rabbit_checks_power_at_trigger_and_resolution() {
    use crate::support::{game::set_counters, inspect::counters};

    for (at_trigger, at_resolution) in [(false, true), (true, false), (true, true)] {
        let mut s = five_color_setup(&["Nasty Little Rabbit", "Gray Ogre"]);
        let rabbit = s.force_permanent_on_battlefield(0, "Nasty Little Rabbit");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        set_counters(
            &mut s,
            ogre,
            CounterKind::PlusOnePlusOne,
            2 * i32::from(at_trigger),
        );
        s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        assert_eq!(s.game().state.stack_objects.len(), usize::from(at_trigger));
        set_counters(
            &mut s,
            ogre,
            CounterKind::PlusOnePlusOne,
            2 * i32::from(at_resolution),
        );
        settle(&mut s);
        assert_eq!(counters(&s, rabbit), i32::from(at_trigger && at_resolution));
    }
}

#[test]
fn ferocious_warg_triggers_check_power_only_at_declaration() {
    use crate::support::{
        game::{clear_summoning_sickness, set_counters},
        inspect::hand,
        play::attack_with_group,
    };
    for ferocious in [false, true] {
        let mut s = five_color_setup(&[
            "Nighthowl Pursuer",
            "Ravening Warg",
            "The Chief Warg",
            "Gray Ogre",
        ]);
        let pursuer = s.force_permanent_on_battlefield(0, "Nighthowl Pursuer");
        let warg = s.force_permanent_on_battlefield(0, "Ravening Warg");
        s.force_permanent_on_battlefield(0, "The Chief Warg");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        if ferocious {
            set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 2);
        }
        for id in [pursuer, warg] {
            clear_summoning_sickness(&mut s, id);
        }
        let life = s.life(0);
        let cards = hand(&s, 0).len();
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with_group(&mut s, &[pursuer, warg]);
        pass_until(&mut s, ActionSpaceKind::Priority);
        assert_eq!(
            s.game().state.stack_objects.len(),
            if ferocious { 3 } else { 0 }
        );

        set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 0);
        settle(&mut s);
        let pt = if ferocious { (3, 3) } else { (1, 1) };
        assert_eq!(s.game().characteristics(pursuer).pt(), pt);
        s.assert_life(0, life + i32::from(ferocious)); // Ravening gains 2, Chief loses 1.
        assert_eq!(hand(&s, 0).len(), cards + usize::from(ferocious));
    }
}

#[test]
fn wargling_and_wilderland_scrounger_check_power_only_at_declaration() {
    use crate::support::{
        game::{clear_summoning_sickness, set_counters},
        inspect::{counters, keywords},
        play::attack_with,
    };
    // Attack separately so the Scrounger's counters can't satisfy Wargling's check.
    for name in ["Wargling", "Wilderland Scrounger"] {
        for ferocious in [false, true] {
            let mut s = five_color_setup(&[name, "Gray Ogre"]);
            let wolf = s.force_permanent_on_battlefield(0, name);
            let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
            if ferocious {
                set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 2);
            }
            clear_summoning_sickness(&mut s, wolf);
            s.advance_to_active_step(0, StepKind::DeclareAttackers);
            pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
            attack_with(&mut s, wolf);
            assert_eq!(
                s.game().state.stack_objects.len(),
                usize::from(ferocious),
                "{name}"
            );

            set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 0);
            settle(&mut s);
            let grows = ferocious && name == "Wilderland Scrounger";
            let tramples = ferocious && name == "Wargling";
            assert_eq!(counters(&s, wolf), i32::from(grows), "{name}");
            assert_eq!(counters(&s, ogre), i32::from(grows), "{name}");
            assert_eq!(keywords(&s, ogre).has(Keyword::Trample), tramples, "{name}");
            if name == "Wargling" {
                assert_eq!(
                    s.game().characteristics(wolf).pt(),
                    (2 + i32::from(tramples), 2)
                );
            }
        }
    }
}

/// Stir Up Trouble's additional cost is a sacrifice or {4}.
#[test]
fn stir_up_trouble_sacrifices_or_pays_four() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::card_of,
        play::{cast_card, castable, choose_mode, select_card},
    };
    use managym::state::player::ManaPayment;
    let mut s = five_color_unfunded_setup(&["Stir Up Trouble", "Gray Ogre", "Hill Giant"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.set_player_mana_pool(0, "B");
    let spell = force_new_card_in_hand(&mut s, 0, "Stir Up Trouble");
    assert!(
        !castable(&mut s, spell),
        "nothing to sacrifice and no {{4}}"
    );
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(castable(&mut s, spell));
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(giant)));
    let ogre_card = card_of(&s, ogre);
    select_card(&mut s, ogre_card);
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_none());
    assert!(s.game().state.permanents[giant].is_none());

    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "4B");
    let spell = force_new_card_in_hand(&mut s, 0, "Stir Up Trouble");
    cast_card(&mut s, spell);
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    assert!(
        s.game().state.permanents[ogre].is_some(),
        "paid {{4}} instead"
    );
    assert!(s.game().state.permanents[giant].is_none());
}

/// Desolation of Smaug spares Dragons and adds four chosen colors that only
/// Dragon spells may spend.
#[test]
fn desolation_of_smaug_spares_dragons_and_funds_only_dragons() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        play::{cast_card, castable, choose_mode},
    };
    use managym::state::player::ManaPayment;
    let mut s = five_color_unfunded_setup(&[
        "Desolation of Smaug",
        "Smaug the Magnificent",
        "Gray Ogre",
        "Hill Giant",
    ]);
    s.allow_priority_floats();
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let dragon = s.force_permanent_on_battlefield(1, "Smaug the Magnificent");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "2RR");
    let spell = force_new_card_in_hand(&mut s, 0, "Desolation of Smaug");
    cast_card(&mut s, spell);
    s.pass_priority();
    s.pass_priority();
    for _ in 0..4 {
        choose_mode(&mut s, 3);
    }
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_none());
    assert!(s.game().state.permanents[dragon].is_some(), "a Dragon");
    assert_eq!(s.game().state.players[0].mana_pool.total(), 4);

    let giant = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    assert!(!castable(&mut s, giant), "only Dragon spells");
    let smaug = force_new_card_in_hand(&mut s, 0, "Smaug the Magnificent");
    assert!(castable(&mut s, smaug));
}

/// Smaug the Magnificent burns for each Treasure as he attacks and makes a
/// Treasure each upkeep.
#[test]
fn smaug_the_magnificent_burns_for_treasures_and_makes_one_each_upkeep() {
    use crate::support::{game::clear_summoning_sickness, play::attack_with};
    let mut s = five_color_setup(&["Smaug the Magnificent", "Gray Ogre"]);
    let smaug = s.force_permanent_on_battlefield(0, "Smaug the Magnificent");
    clear_summoning_sickness(&mut s, smaug);
    let maker = token_maker(&mut s);
    for _ in 0..2 {
        activate(&mut s, maker, 0);
        settle(&mut s);
    }
    s.game_mut().state.players[1].life = 20;
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.advance_until(
        |sc| sc.action_space().kind == ActionSpaceKind::DeclareAttacker,
        "declare attackers".into(),
    );
    attack_with(&mut s, smaug);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    s.assert_life(1, 18);
    s.advance_to_active_step(0, StepKind::Upkeep);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 3);
}

/// Dancing from Dark to Dawn puts the cast creature's mana value in counters
/// on a creature and makes a 2/2 Bear on landfall.
#[test]
fn dancing_from_dark_to_dawn_counts_mana_value_and_makes_bears() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{counters, top_spell},
        play::{cast_card, choose_mode, play_land, resolve_top},
    };
    use managym::state::player::ManaPayment;
    let mut s = five_color_setup(&[
        "Dancing from Dark to Dawn",
        "Hill Giant",
        "Gray Ogre",
        "Wildwood Scourge",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "Dancing from Dark to Dawn");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    cast_card(&mut s, giant);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(counters(&s, ogre), 4, "Hill Giant's mana value");

    let scourge = force_new_card_in_hand(&mut s, 0, "Wildwood Scourge");
    s.set_player_mana_pool(0, "3G");
    cast_card(&mut s, scourge);
    choose_mode(&mut s, 3);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    assert_eq!(top_spell(&s).x, 3, "Scourge is still on the stack");
    assert_eq!(counters(&s, ogre), 8, "{{X}}{{G}} adds four counters");
    settle(&mut s);

    play_land(&mut s, "Forest");
    settle(&mut s);
    let bears = s.battlefield_permanents_named(0, "Bear Token");
    assert_eq!(bears.len(), 1);
    assert_eq!(s.game().characteristics(bears[0]).pt(), (2, 2));
}

/// The HOB tapped duals tap for either color and sacrifice to grow their
/// tribe; The Lonely Mountain enters untapped with an Equipment and its
/// Dwarf costs {1} less per Equipment.
#[test]
fn hob_lands_tap_for_two_colors_grow_their_tribe_and_make_dwarves() {
    use crate::support::{
        inspect::{counters, tapped},
        play::{offers_ability, play_land, tapped_dual_land_pays_either_color},
    };
    for (name, colors) in [
        ("Elvenking's Halls", "GU"),
        ("Goblin-town", "BR"),
        ("Iron Hills", "RW"),
        ("Lake-town", "WU"),
        ("Mirkwood", "BG"),
    ] {
        tapped_dual_land_pays_either_color(name, colors, |_, _| {});
    }

    let mut s = five_color_setup(&["Mirkwood", "Ravening Warg", "Gray Ogre"]);
    let wood = s.force_permanent_on_battlefield(0, "Mirkwood");
    let warg = s.force_permanent_on_battlefield(0, "Ravening Warg");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "2BG");
    activate(&mut s, wood, 1);
    let targets = offered_targets(&s);
    assert!(
        !targets.contains(&Target::Permanent(ogre)),
        "an Ogre isn't a Wolf"
    );
    assert!(s.choose_target(Target::Permanent(warg)));
    settle(&mut s);
    assert_eq!(counters(&s, warg), 2);
    assert!(s.game().state.permanents[wood].is_none());

    for equipped in [false, true] {
        let mut s = five_color_setup(&["The Lonely Mountain", "Dwarven Shortsword"]);
        if equipped {
            s.force_permanent_on_battlefield(0, "Dwarven Shortsword");
        }
        let mountain = play_land(&mut s, "The Lonely Mountain");
        settle(&mut s);
        assert_eq!(tapped(&s, mountain), !equipped);
        if equipped {
            s.set_player_mana_pool(0, "4");
            assert!(!offers_ability(&mut s, mountain, 0), "{{3}}{{R}} needs red");
            s.set_player_mana_pool(0, "3R");
            assert!(
                offers_ability(&mut s, mountain, 0),
                "{{1}} less for the Equipment"
            );
            activate(&mut s, mountain, 0);
            settle(&mut s);
            assert_eq!(s.battlefield_permanents_named(0, "Dwarf Token").len(), 1);
        }
    }
}

/// CR 613.1f, 607.5: Thranduil has the battlefield activated abilities of
/// Elf cards in its controller's graveyard (not an opponent's graveyard, a
/// non-Elf card or an Elf on the battlefield), and "this creature" in them
/// is Thranduil. Each donor card's abilities form their own acquired set: a
/// link made by that set ends when the donor leaves the graveyard or when
/// Thranduil loses its abilities, so a regained set is a new one.
#[test]
fn thranduil_graveyard_elf_abilities_owner_zone_and_lost_regained_links() {
    use crate::support::{
        game::{
            clear_summoning_sickness, five_color_unfunded_setup, move_card, pin_top,
            plant_in_graveyard, until_end_of_turn,
        },
        inspect::zone_of,
        play::{resolve_top, tap_for_mana},
    };
    use managym::state::{
        ability::{Aggregate, Effect, LinkedExile, ObjectProperty, ObjectSelector},
        card::ActivatedAbilityDefinition,
        effect::Modification,
        game_object::ObjectId,
        zone::ZoneType,
    };

    let mut s = five_color_unfunded_setup(&[
        "Thranduil, the Elvenking",
        "Viridian Joiner",
        "Elvish Archdruid",
        "Shivan Dragon",
        "Opt",
        "Hill Giant",
        "Lightning Bolt",
    ]);
    let thranduil = s.force_permanent_on_battlefield(0, "Thranduil, the Elvenking");
    clear_summoning_sickness(&mut s, thranduil);
    // Both players pass: the next step's priority stabilizes the board.
    let next_step = |s: &mut crate::support::game::Scenario| {
        let step = s.game().state.turn.current_step_kind();
        while s.game().state.turn.current_step_kind() == step {
            s.pass_priority();
        }
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    };
    let inherited = |s: &crate::support::game::Scenario| {
        s.game()
            .characteristics(thranduil)
            .activated_abilities
            .iter()
            .map(|ability| ability.acquired.expect("acquired set").key)
            .collect::<Vec<_>>()
    };

    plant_in_graveyard(&mut s, 0, "Shivan Dragon");
    plant_in_graveyard(&mut s, 1, "Viridian Joiner");
    s.force_permanent_on_battlefield(0, "Elvish Archdruid");
    assert!(inherited(&s).is_empty(), "no Elf card in your graveyard");

    let joiner = plant_in_graveyard(&mut s, 0, "Viridian Joiner");
    let keys = inherited(&s);
    assert_eq!(keys.len(), 1);
    assert_eq!(keys[0].donor, Some(joiner));

    // Viridian Joiner's original printing uses its own name. The acquired
    // ability reads Thranduil's power (6 with the Archdruid), not Joiner's 1.
    assert_eq!(s.game().characteristics(thranduil).pt(), (6, 7));
    s.allow_priority_floats();
    s.game_mut().scenario_refresh_priority().unwrap();
    tap_for_mana(&mut s, thranduil);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 6);

    // No cataloged Elf donates a linked exile pair. Put both halves on the
    // same graveyard object so the real static grants them as a set.
    let pair = [
        ActivatedAbilityDefinition {
            effects: vec![Effect::exile_linked(
                ObjectSelector::LibraryTop(Box::new(1.into())),
                LinkedExile::WithSource,
            )],
            ..Default::default()
        },
        ActivatedAbilityDefinition {
            effects: vec![Effect::gain_life(
                ObjectSelector::ExiledWithSource
                    .property(ObjectProperty::ManaValue, Aggregate::Sum),
            )],
            ..Default::default()
        },
    ];
    let give_pair = |s: &mut crate::support::game::Scenario, donor: ObjectId| {
        s.game_mut().state[donor].activated_abilities = pair.to_vec();
    };
    give_pair(&mut s, joiner);
    let gain = |s: &mut crate::support::game::Scenario, expected, why| {
        let life = s.life(0);
        activate(s, thranduil, 1);
        resolve_top(s);
        assert_eq!(s.life(0) - life, expected, "{why}");
    };
    let exile = |s: &mut crate::support::game::Scenario, name| {
        let card = pin_top(s, &[name])[0];
        activate(s, thranduil, 0);
        resolve_top(s);
        assert_eq!(zone_of(s, card), Some(ZoneType::Exile));
        card
    };
    let old_exile = exile(&mut s, "Opt");
    next_step(&mut s);
    gain(&mut s, 1, "both abilities remain linked across priorities");

    let mut donor_returns = s.clone();
    let away = move_card(&mut donor_returns, joiner, ZoneType::Exile);
    next_step(&mut donor_returns);
    let returned = move_card(&mut donor_returns, away, ZoneType::Graveyard);
    give_pair(&mut donor_returns, returned);
    gain(
        &mut donor_returns,
        0,
        "a new donor object starts a new link",
    );

    until_end_of_turn(&mut s, thranduil, Modification::LoseAllAbilities);
    assert!(inherited(&s).is_empty());
    next_step(&mut s);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    gain(&mut s, 0, "the same donor did not restore the old link");
    exile(&mut s, "Hill Giant");
    gain(
        &mut s,
        4,
        "only the card exiled by the regained pair counts",
    );
    assert_eq!(zone_of(&s, old_exile), Some(ZoneType::Exile));
}

/// Thranduil's draw-two-then-discard triggers on another legendary Elf you
/// control entering, not a nonlegendary Elf.
#[test]
fn thranduil_loots_when_another_legendary_elf_enters() {
    use crate::support::{game::five_color_unfunded_setup, inspect::hand};

    let mut s = five_color_unfunded_setup(&[
        "Thranduil, the Elvenking",
        "Thranduil, Sindarin Liege",
        "Llanowar Elves",
    ]);
    s.force_permanent_on_battlefield(0, "Thranduil, the Elvenking");
    enter_and_settle(&mut s, "Llanowar Elves");
    assert!(hand(&s, 0).is_empty());
    enter_and_settle(&mut s, "Thranduil, Sindarin Liege");
    assert_eq!(hand(&s, 0).len(), 1, "drew two, discarded one");
}

/// CR 611.2e: Supper for Spiders' returned creature cards are Food
/// artifacts as they enter, so artifact-entry observers see them and
/// creature-entry observers do not. Legendary and printed abilities stay.
/// Tom, Bert, and William return once as a noncreature artifact and stay
/// in the graveyard when they leave as one.
#[test]
fn supper_for_spiders_and_tom_bert_william_enter_as_noncreature_artifacts() {
    use crate::support::{
        game::{move_card, plant_in_graveyard},
        inspect::{hand, zone_of},
        play::{cast, move_and_settle, spend_colorless},
    };
    use managym::state::{card::CardType, mana::ManaCost, zone::ZoneType};

    let types = |s: &crate::support::game::Scenario, id| {
        let view = s.game().characteristics(id);
        (
            view.types.types.iter().copied().collect::<Vec<_>>(),
            view.subtypes.clone(),
            view.is_legendary,
        )
    };

    // Tom's own dies trigger goes on the stack above Supper and returns Tom
    // first, as a noncreature artifact under its owner; Supper returns the
    // rest as Food.
    let mut s = five_color_setup(&[
        "Supper for Spiders",
        "Tom, Bert, and William",
        "Thranduil, the Elvenking",
        "Gray Ogre",
        "Hinterland Sanctifier",
        "Fateful Discovery",
    ]);
    s.force_permanent_on_battlefield(0, "Hinterland Sanctifier");
    s.force_permanent_on_battlefield(0, "Fateful Discovery");
    let dying = [
        s.force_permanent_on_battlefield(1, "Tom, Bert, and William"),
        s.force_permanent_on_battlefield(1, "Thranduil, the Elvenking"),
        s.force_permanent_on_battlefield(1, "Gray Ogre"),
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
    ];
    let milled = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    for id in dying {
        let object = s.game().permanent_object(id).unwrap();
        move_card(&mut s, object, ZoneType::Graveyard);
    }
    let (hand_before, life_before) = (hand(&s, 0).len(), s.life(0));
    cast(&mut s, "Supper for Spiders");
    spend_colorless(&mut s);
    settle(&mut s);

    let tom = s.battlefield_permanents_named(1, "Tom, Bert, and William");
    assert_eq!(tom.len(), 1);
    let (card_types, subtypes, legendary) = types(&s, tom[0]);
    assert_eq!(card_types, vec![CardType::Artifact]);
    assert!(subtypes.is_empty() && legendary);

    let ogres = s.battlefield_permanents_named(0, "Gray Ogre");
    assert_eq!(
        ogres.len(),
        1,
        "the opponent's Ogre, not mine or the milled one"
    );
    assert_eq!(zone_of(&s, milled), Some(ZoneType::Graveyard));
    let thranduil = s.battlefield_permanents_named(0, "Thranduil, the Elvenking");
    assert_eq!(thranduil.len(), 1);
    for id in [ogres[0], thranduil[0]] {
        let (card_types, subtypes, _) = types(&s, id);
        assert_eq!(card_types, vec![CardType::Artifact]);
        assert_eq!(subtypes, vec!["Food".to_string()]);
    }
    let elf = thranduil[0];
    let returned = s.game().permanent_object(elf).unwrap();
    let cost = ManaCost::parse("{2}{B}{G}{U}");
    let traits = s.game().characteristics(elf);
    assert_eq!(traits.name, "Thranduil, the Elvenking");
    assert!(traits.is_legendary);
    assert_eq!(s.game().state[returned].mana_cost, Some(cost));
    assert_eq!(
        traits.triggered_abilities.len(),
        1,
        "printed ETB watcher stays"
    );
    assert_eq!(traits.static_abilities.len(), 1, "printed static stays");
    // Two artifacts entered under your control (Fateful Discovery draws
    // twice); no creature did (Hinterland Sanctifier gains nothing).
    assert_eq!(hand(&s, 0).len(), hand_before + 2);
    assert_eq!(s.life(0), life_before);

    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(
        types(&s, elf),
        (vec![CardType::Artifact], vec!["Food".into()], true)
    );
    assert_eq!(
        types(&s, ogres[0]),
        (vec![CardType::Artifact], vec!["Food".into()], false)
    );
    // The granted Food ability also survives cleanup.
    assert_eq!(
        s.game().characteristics(ogres[0]).activated_abilities.len(),
        1
    );
    s.set_player_mana_pool(0, "2");
    activate(&mut s, ogres[0], 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.life(0), life_before + 3);
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
    move_and_settle(&mut s, returned, ZoneType::Graveyard);
    assert_eq!(
        s.game()
            .object_lki(returned)
            .unwrap()
            .battlefield
            .mana_value,
        5
    );

    // Tom draws for the sacrificed creature's power, dies as a creature and
    // returns once as a noncreature legendary artifact.
    let mut s = five_color_setup(&["Tom, Bert, and William", "Gray Ogre"]);
    let tom = s.force_permanent_on_battlefield(0, "Tom, Bert, and William");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let before = hand(&s, 0).len();
    activate(&mut s, tom, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
    assert_eq!(
        hand(&s, 0).len(),
        before + 2 - 1,
        "draw two for the Ogre, discard one"
    );

    let object = s.game().permanent_object(tom).unwrap();
    move_and_settle(&mut s, object, ZoneType::Graveyard);
    let tom = s.battlefield_permanents_named(0, "Tom, Bert, and William")[0];
    let (card_types, subtypes, supertypes) = types(&s, tom);
    assert_eq!(card_types, vec![CardType::Artifact]);
    assert!(subtypes.is_empty(), "no longer a Troll");
    assert!(supertypes, "still legendary");
    assert_eq!(s.game().characteristics(tom).activated_abilities.len(), 1);

    let object = s.game().permanent_object(tom).unwrap();
    let gone = move_and_settle(&mut s, object, ZoneType::Graveyard);
    assert_eq!(zone_of(&s, gone), Some(ZoneType::Graveyard));
    assert!(s
        .battlefield_permanents_named(0, "Tom, Bert, and William")
        .is_empty());
}

/// Gift is a cast choice; the gift comes first, the spell returns to hand
/// even if it can't be countered, and only a promised gift locks casting
/// for both players this turn.
#[test]
fn bilbos_gambit_gift_order_uncounterable_return_and_prohibition() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{can_cast, zone_of},
        play::{cast, cast_card, choose, spend_colorless},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::event::GameEvent,
        state::{
            card::StaticAbility, effect::Affected, effect::EffectDuration, effect::Modification,
            game_object::PlayerId, zone::ZoneType,
        },
    };

    for promise in [true, false] {
        let mut s = five_color_setup(&["Bilbo's Gambit", "Gray Ogre", "Lightning Bolt"]);
        let ogre = cast(&mut s, "Gray Ogre");
        spend_colorless(&mut s);
        let ogre = crate::support::inspect::now(&s, ogre);
        s.game_mut().apply_continuous(
            None,
            PlayerId(0),
            [Affected::Object(ogre)],
            Modification::GrantStatic(Box::new(StaticAbility::CantBeCountered)),
            EffectDuration::EndOfTurn,
        );
        let gambit = force_new_card_in_hand(&mut s, 0, "Bilbo's Gambit");
        cast_card(&mut s, gambit);
        assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
        assert_eq!(s.action_space().player, Some(PlayerId(0)));
        assert!(s
            .game()
            .decision_context(PlayerId(0))
            .unwrap()
            .instruction
            .starts_with("Choose whether to promise an opponent a gift (a Treasure)"));
        choose(&mut s, |a| {
            if promise {
                matches!(a, Action::PayCost { .. })
            } else {
                matches!(a, Action::Decline { .. })
            }
        });
        assert!(s.choose_target(Target::StackSpell(ogre)));
        spend_colorless(&mut s);
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        let spell = crate::support::inspect::top_spell(&s);
        assert_eq!(spell.kicked, promise, "one optional additional cost");
        assert_eq!(spell.answers.chosen, [Target::StackSpell(ogre)]);
        for player in [0, 1] {
            assert!(s
                .battlefield_permanents_named(player, "Treasure Token")
                .is_empty());
        }
        let events_before = s.game().state.events.len();
        settle(&mut s);

        let returned = crate::support::inspect::now(&s, ogre);
        assert_eq!(
            zone_of(&s, returned),
            Some(ZoneType::Hand),
            "returned, not countered"
        );
        let treasures = s.battlefield_permanents_named(1, "Treasure Token");
        assert_eq!(treasures.len(), usize::from(promise));
        if promise {
            // The Treasure enters before the spell leaves the stack.
            let events: Vec<_> = s.game().state.events.iter().skip(events_before).collect();
            let position =
                |wanted: &dyn Fn(&GameEvent) -> bool| events.iter().position(|e| wanted(e));
            let created = position(&|e| {
                matches!(
                    e,
                    GameEvent::CardMoved {
                        to: ZoneType::Battlefield,
                        ..
                    }
                )
            });
            let bounced = position(&|e| {
                matches!(
                    e,
                    GameEvent::CardMoved {
                        from: Some(ZoneType::Stack),
                        to: ZoneType::Hand,
                        ..
                    }
                )
            });
            assert!(
                created.unwrap() < bounced.unwrap(),
                "gift before the return"
            );
        }
        let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert_eq!(can_cast(&s, bolt), !promise, "you can't cast spells");
        assert_eq!(can_cast(&s, returned), !promise);
        // The opponent is locked out too (CR 101.2).
        let theirs = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
        assert_eq!(
            s.game().state.effects.as_slice().iter().any(|effect| {
                effect.affects_player(PlayerId(1))
                    && matches!(effect.modification, Modification::CantCast(_))
            }),
            promise
        );
        let _ = theirs;
    }
}

#[test]
fn bilbos_gambit_gives_no_gift_if_it_does_not_resolve() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{now, top_spell, zone_of},
        play::{cast, cast_card, resolve_top, spend_colorless},
    };
    use managym::{agent::action::ActionType, state::zone::ZoneType};

    let mut s = five_color_setup(&["Bilbo's Gambit", "Gray Ogre", "Counterspell"]);
    let ogre = cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    let ogre = now(&s, ogre);
    let gambit = cast(&mut s, "Bilbo's Gambit");
    assert!(s.take_action_by_type(ActionType::PayCost));
    assert!(s.choose_target(Target::StackSpell(ogre)));
    spend_colorless(&mut s);
    let spell = top_spell(&s).object;
    let counter = force_new_card_in_hand(&mut s, 1, "Counterspell");

    for target in [spell, ogre] {
        let mut branch = s.clone();
        branch.pass_priority();
        cast_card(&mut branch, counter);
        assert!(branch.choose_target(Target::StackSpell(target)));
        resolve_top(&mut branch);
        if target == ogre {
            assert_eq!(top_spell(&branch).object, spell, "target already gone");
            resolve_top(&mut branch);
        } else {
            assert_eq!(top_spell(&branch).object, ogre, "Gambit never returned it");
            resolve_top(&mut branch);
        }
        assert_eq!(zone_of(&branch, gambit), Some(ZoneType::Graveyard));
        assert!(branch
            .battlefield_permanents_named(1, "Treasure Token")
            .is_empty());
        let next_ogre = force_new_card_in_hand(&mut branch, 0, "Gray Ogre");
        assert!(crate::support::play::castable(&mut branch, next_ogre));
    }

    let other_gambit = force_new_card_in_hand(&mut s, 1, "Bilbo's Gambit");
    s.pass_priority();
    cast_card(&mut s, other_gambit);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    assert!(s.choose_target(Target::StackSpell(spell)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, gambit), Some(ZoneType::Hand));
    assert_eq!(top_spell(&s).object, ogre);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(1, "Treasure Token")
        .is_empty());
    let next_ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    assert!(crate::support::play::castable(&mut s, next_ogre));
}

#[test]
#[ignore = "3acdbe: a spell copy gives the gift to the copy controller's opponent"]
fn bilbos_gambit_copied_by_opponent_gives_to_the_original_recipient() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{now, top_spell, zone_of},
        play::{cast, cast_card, choose, resolve_top, spend_colorless},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind, ActionType},
        state::zone::ZoneType,
    };

    let mut s = five_color_setup(&["Bilbo's Gambit", "Gray Ogre", "Fork"]);
    let ogre = cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    let ogre_spell = now(&s, ogre);
    cast(&mut s, "Bilbo's Gambit");
    assert!(s.take_action_by_type(ActionType::PayCost));
    assert!(s.choose_target(Target::StackSpell(ogre_spell)));
    spend_colorless(&mut s);
    let original = top_spell(&s).object;

    let fork = force_new_card_in_hand(&mut s, 1, "Fork");
    s.pass_priority();
    cast_card(&mut s, fork);
    assert!(s.choose_target(Target::StackSpell(original)));
    resolve_top(&mut s);
    if s.action_space().kind != ActionSpaceKind::Priority {
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    let copy = top_spell(&s);
    assert_ne!(copy.object, original);
    assert_eq!(copy.controller, PlayerId(1));
    assert_eq!(copy.answers.chosen, [Target::StackSpell(ogre_spell)]);
    resolve_top(&mut s);
    assert_eq!(top_spell(&s).object, original, "only the copy resolved");
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Hand));
    assert_eq!(
        [0, 1].map(|p| s.battlefield_permanents_named(p, "Treasure Token").len()),
        [0, 1],
        "the copy controller was already the promised recipient"
    );
}

#[test]
fn entering_as_a_copy_of_a_gift_permanent_does_not_promise_the_gift() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{card_of, permanent_of},
        play::{cast_card, cast_clone_as, spend_colorless},
    };
    use managym::{
        agent::action::ActionType,
        state::card::{AdditionalCost, GiftKind},
    };

    // The built Gift card is an instant. Put that keyword on a fixture
    // permanent spell and use the real Clone for the battlefield copy.
    let mut s = five_color_setup(&["Gray Ogre", "Clone"]);
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.game_mut().state[ogre]
        .additional_costs
        .push(AdditionalCost::Gift(GiftKind::Treasure));
    cast_card(&mut s, ogre);
    assert!(s.take_action_by_type(ActionType::PayCost));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(1, "Treasure Token").len(),
        1,
        "the original has given the promised gift"
    );
    let original = permanent_of(&s, ogre).unwrap();
    let clone = cast_clone_as(&mut s, original);
    let copy = permanent_of(&s, clone).unwrap();
    assert_eq!(
        s.game().state[card_of(&s, copy)].gift(),
        Some(GiftKind::Treasure)
    );
    assert_eq!(
        s.battlefield_permanents_named(0, "Gray Ogre"),
        [original, copy]
    );
    assert_eq!(s.battlefield_permanents_named(1, "Treasure Token").len(), 1);
}

/// Inside Information plays lands and casts spells at their normal timing
/// from the opponent's exiled top X. Spells cost life equal to mana value
/// plus any tax in mana.
#[test]
fn inside_information_exiles_opponent_top_x_plays_lands_and_pays_life_with_taxes() {
    use crate::support::{
        game::{force_new_card_in_hand, pin_library_top},
        inspect::{can_cast, has_action, now, top_spell, zone_of},
        play::{cast_card, choose, play_land, spend_colorless, target_opponent},
    };
    use managym::{
        agent::{action::Action, observation_encoder::PLAY_GRANT, observation_layout::fact},
        cards::tokens::name_value,
        state::zone::ZoneType,
    };

    let mut s = five_color_setup(&[
        "Inside Information",
        "Gray Ogre",
        "Lightning Bolt",
        "Serra Angel",
        "Thalia, Guardian of Thraben",
        "Choco-Comet",
    ]);
    s.force_permanent_on_battlefield(1, "Thalia, Guardian of Thraben");
    let top = pin_library_top(
        &mut s,
        1,
        &[
            "Island",
            "Lightning Bolt",
            "Gray Ogre",
            "Serra Angel",
            "Choco-Comet",
        ],
    );
    let card = force_new_card_in_hand(&mut s, 0, "Inside Information");
    cast_card(&mut s, card);
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == 5),
    );
    spend_colorless(&mut s);
    settle(&mut s);
    let exiled: Vec<_> = top.iter().map(|card| now(&s, *card)).collect();
    for card in &exiled {
        assert_eq!(zone_of(&s, *card), Some(ZoneType::Exile));
    }
    let [island, bolt, ogre, angel, comet] = exiled[..] else {
        unreachable!()
    };

    let observation = Observation::for_player(s.game(), PlayerId(0));
    let rows = InputRows::read(&observation, &ObservationEncoderConfig::default()).unwrap();
    assert!(rows.rows("facts").iter().any(|row| {
        let id = ((row[fact::ID_HIGH] as u32) << 16) | row[fact::ID_LOW] as u32;
        let detail = ((row[fact::DETAIL_HIGH] as u32) << 16) | row[fact::DETAIL_LOW] as u32;
        id == name_value(PLAY_GRANT) as u32 && detail == name_value("pay_life") as u32
    }));

    s.game_mut().state.players[0].life = 4;
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, ogre), "three life for the Ogre");
    assert!(!can_cast(&s, angel), "five life is more than you have");

    // The life alternative cost has no X (CR 107.3b). Extra mana cannot
    // increase X, and the tax does not increase mana value or life paid.
    let mut x_spell = s.clone();
    cast_card(&mut x_spell, comet);
    target_opponent(&mut x_spell);
    spend_colorless(&mut x_spell);
    let spell = top_spell(&x_spell);
    assert_eq!(spell.x, 0);
    assert_eq!(x_spell.life(0), 2);
    assert_eq!(spell.spent.mana().len(), 1);
    settle(&mut x_spell);
    x_spell.assert_life(1, 20);

    let island_play =
        |a: &Action| matches!(a, Action::PlayLand { object, .. } if *object == island);
    assert!(has_action(&s, island_play));
    let mut drop_used = s.clone();
    play_land(&mut drop_used, "Forest");
    assert!(!has_action(&drop_used, island_play));

    let mut combat = s.clone();
    combat.advance_to_active_step(0, StepKind::BeginningOfCombat);
    combat.set_player_mana_pool(0, "1");
    combat.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        can_cast(&combat, bolt),
        "an instant can still be cast in combat"
    );
    assert!(!can_cast(&combat, ogre));
    assert!(!has_action(&combat, island_play));

    // Lightning Bolt pays one life and Thalia's {1}.
    let pool = s.game().state.players[0].mana_pool.total();
    cast_card(&mut s, bolt);
    target_opponent(&mut s);
    spend_colorless(&mut s);
    assert_eq!(s.action_space().actions[0].player(), PlayerId(0));
    assert!(!can_cast(&s, ogre));
    assert!(!has_action(&s, island_play));
    settle(&mut s);
    assert_eq!(s.life(0), 3);
    assert_eq!(
        s.game().state.players[0].mana_pool.total(),
        pool - 1,
        "only the tax is mana"
    );
    assert_eq!(s.life(1), 20 - 3);

    choose(&mut s, island_play);
    assert_eq!(s.battlefield_permanents_named(0, "Island").len(), 1);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, ogre));
    cast_card(&mut s, ogre);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.life(0), 0);
}

#[test]
fn inside_information_disallows_cleave_but_keeps_mandatory_additional_costs() {
    use crate::support::{
        game::{move_from_library, pin_library_top},
        inspect::{card_of, top_spell},
        play::{
            cast, cast_card, cast_profiles, castable, choose_mode, select_card, target_opponent,
        },
    };
    use managym::state::{player::ManaPayment, zone::ZoneType};

    let mut s = five_color_setup(&[
        "Inside Information",
        "Stir Up Trouble",
        "Dread Fugue",
        "Gray Ogre",
        "Hill Giant",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let hand_fugue = move_from_library(&mut s, 0, "Dread Fugue", ZoneType::Hand);
    assert!(cast_profiles(&mut s, hand_fugue).contains(&SpellProfile::Swapped(TextSwap::Cleave)));
    let top = pin_library_top(&mut s, 1, &["Stir Up Trouble", "Dread Fugue"]);
    cast(&mut s, "Inside Information");
    choose_mode(&mut s, 2);
    target_opponent(&mut s);
    settle(&mut s);
    assert_eq!(cast_profiles(&mut s, top[1]), [SpellProfile::Front]);

    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.set_player_mana_pool(0, "");
    assert!(
        !castable(&mut s, top[0]),
        "one life alone cannot cast Stir Up Trouble"
    );
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast_card(&mut s, top[0]);
    assert!(s.choose_target(Target::Permanent(giant)));
    let payment = card_of(&s, ogre);
    select_card(&mut s, payment);
    assert_eq!(top_spell(&s).cast_from, Some(ZoneType::Exile));
    assert_cast_price(&s, "", 1);
    s.assert_life(0, 19);
    assert!(s.game().state.permanents[ogre].is_none());
    settle(&mut s);
    assert!(s.game().state.permanents[giant].is_none());
}

/// Only a countered permanent spell goes to exile with a free-cast grant;
/// an instant exiled by another replacement gets none.
#[test]
fn thranduils_decree_exiles_permanent_spells_and_respects_casting_timing() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{can_cast, now, zone_of},
        play::{cast, cast_card, castable, spend_colorless, target_opponent},
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&[
        "Thranduil's Decree",
        "Gray Ogre",
        "Lightning Bolt",
        "Dryad Militant",
        "High Fae Trickster",
    ]);
    let ogre = cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    let decree = force_new_card_in_hand(&mut s, 0, "Thranduil's Decree");
    cast_card(&mut s, decree);
    spend_colorless(&mut s);
    settle(&mut s);
    let ogre = now(&s, ogre);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Exile));
    // Normal timing: not while a spell is on the stack.
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    cast_card(&mut s, bolt);
    target_opponent(&mut s);
    spend_colorless(&mut s);
    assert!(!can_cast(&s, ogre), "a creature waits for an empty stack");
    settle(&mut s);
    let mut combat = s.clone();
    combat.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(
        !can_cast(&combat, ogre),
        "a creature normally waits for a main phase"
    );
    combat.force_permanent_on_battlefield(0, "High Fae Trickster");
    assert!(
        castable(&mut combat, ogre),
        "a separate flash permission still applies"
    );

    s.set_player_mana_pool(0, "");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, ogre), "free, with no mana");
    cast_card(&mut s, ogre);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);

    // An instant goes to the graveyard; under Dryad Militant it is exiled,
    // but not by the Decree, so it can't be cast.
    for militant in [false, true] {
        let mut s = five_color_setup(&["Thranduil's Decree", "Lightning Bolt", "Dryad Militant"]);
        if militant {
            s.force_permanent_on_battlefield(1, "Dryad Militant");
        }
        let bolt = cast(&mut s, "Lightning Bolt");
        target_opponent(&mut s);
        spend_colorless(&mut s);
        let decree = force_new_card_in_hand(&mut s, 0, "Thranduil's Decree");
        cast_card(&mut s, decree);
        spend_colorless(&mut s);
        settle(&mut s);
        let bolt = now(&s, bolt);
        let expected = if militant {
            ZoneType::Exile
        } else {
            ZoneType::Graveyard
        };
        assert_eq!(zone_of(&s, bolt), Some(expected));
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(!can_cast(&s, bolt));
        assert_eq!(s.life(1), 20);
    }
}

#[test]
fn thranduils_decree_keeps_additional_costs_but_not_another_alternative_or_positive_x() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{now, permanent, permanent_of, top_spell, zone_of},
        play::{cast, cast_card, castable, choose, choose_mode, spend_colorless},
    };
    use managym::{
        agent::action::Action,
        state::{
            ability::{Condition, PaymentCost},
            card::{AdditionalCost, AlternativeCost},
            mana::ManaCost,
            player::ManaPayment,
            zone::ZoneType,
        },
    };

    let mut s = five_color_setup(&["Thranduil's Decree", "Gnarlid Colony", "Wildwood Scourge"]);
    let counter_with_decree = |s: &mut crate::support::game::Scenario| {
        let decree = force_new_card_in_hand(s, 0, "Thranduil's Decree");
        cast_card(s, decree);
        spend_colorless(s);
        settle(s);
    };

    let mut colony = s.clone();
    let card = cast(&mut colony, "Gnarlid Colony");
    choose(&mut colony, |a| matches!(a, Action::Decline { .. }));
    spend_colorless(&mut colony);
    counter_with_decree(&mut colony);
    let card = now(&colony, card);
    assert_eq!(zone_of(&colony, card), Some(ZoneType::Exile));
    colony.game_mut().state[card]
        .additional_costs
        .push(AdditionalCost::Pay(PaymentCost::Life(2)));
    colony.game_mut().state.players[0].life = 1;
    assert!(
        !castable(&mut colony, card),
        "the mandatory additional cost still applies"
    );
    colony.game_mut().state.players[0].life = 20;
    colony.game_mut().mana_payment[0] = ManaPayment::Auto;
    colony.set_player_mana_pool(0, "2G");
    cast_card(&mut colony, card);
    choose(&mut colony, |a| matches!(a, Action::PayCost { .. }));
    assert!(top_spell(&colony).kicked);
    assert_cast_price(&colony, "2G", 2);
    colony.assert_life(0, 18);
    settle(&mut colony);
    assert_eq!(
        permanent(&colony, permanent_of(&colony, card).unwrap())
            .counter_count(CounterKind::PlusOnePlusOne),
        2
    );

    let hydra = cast(&mut s, "Wildwood Scourge");
    choose_mode(&mut s, 3);
    spend_colorless(&mut s);
    assert_eq!(top_spell(&s).x, 3);
    counter_with_decree(&mut s);
    let hydra = now(&s, hydra);
    assert_eq!(zone_of(&s, hydra), Some(ZoneType::Exile));
    s.game_mut().state[hydra]
        .alternative_costs
        .push(AlternativeCost::pay_mana(
            ManaCost::parse("{1}"),
            Condition::Always,
        ));
    s.set_player_mana_pool(0, "5G");
    cast_card(&mut s, hydra);
    assert_eq!(
        s.action_space().kind,
        ActionSpaceKind::Priority,
        "no second alternative or X choice"
    );
    assert_eq!(top_spell(&s).x, 0);
    assert_cast_price(&s, "", 1);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, hydra)), Some(ZoneType::Graveyard));
}

#[test]
fn burglars_plot_requires_a_shared_card_type_to_cast() {
    use crate::support::{game::move_from_library, inspect::has_action, play::cast_profile};
    use managym::{agent::action::Action, state::zone::ZoneType};

    let mut s = five_color_setup(&[
        "Bilbo, Luckwearer",
        "Gray Ogre",
        "Dwarven Shortsword",
        "Runeclaw Bear",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Dwarven Shortsword");
    let bilbo = move_from_library(&mut s, 0, "Bilbo, Luckwearer", ZoneType::Hand);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!has_action(&s, |action| matches!(action,
        Action::CastSpell { object, profile: SpellProfile::Adventure, .. } if *object == bilbo
    )));

    let bear = s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    cast_profile(&mut s, bilbo, SpellProfile::Adventure);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert_eq!(offered_targets(&s).len(), 2);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert_eq!(offered_targets(&s), vec![Target::Permanent(bear)]);
    assert!(s.choose_target(Target::Permanent(bear)));
}

#[test]
fn burglars_plot_exchange_shared_type_departure_and_same_controller() {
    use crate::support::{
        game::move_from_library,
        inspect::{now, permanent, zone_of},
        play::{cast, cast_profile, resolve_top, spend_colorless},
    };
    use managym::state::{game_object::PermanentId, zone::ZoneType};
    let names = [
        "Bilbo, Luckwearer",
        "Gray Ogre",
        "Virulent Silencer",
        "Dwarven Shortsword",
        "Eaten by Piranhas",
        "Lightning Bolt",
        "Midnight Snack",
    ];
    let controller =
        |s: &crate::support::game::Scenario, id: PermanentId| permanent(s, id).controller;
    let plot = |s: &mut crate::support::game::Scenario, targets: [PermanentId; 2]| {
        let card = move_from_library(s, 0, "Bilbo, Luckwearer", ZoneType::Hand);
        cast_profile(s, card, SpellProfile::Adventure);
        for target in targets {
            assert!(s.choose_target(Target::Permanent(target)));
        }
        spend_colorless(s);
        card
    };

    // Two creatures under different controllers trade; Bilbo goes on an
    // Adventure. A lone enchantment has no partner, and a land is not offered.
    let mut s = five_color_setup(&names);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let silencer = s.force_permanent_on_battlefield(1, "Virulent Silencer");
    let sword = s.force_permanent_on_battlefield(0, "Dwarven Shortsword");
    let rest = s.force_permanent_on_battlefield(1, "Midnight Snack");
    let mut offered = s.clone();
    let card = move_from_library(&mut offered, 0, "Bilbo, Luckwearer", ZoneType::Hand);
    cast_profile(&mut offered, card, SpellProfile::Adventure);
    let first = offered_targets(&offered);
    assert!(first.contains(&Target::Permanent(sword)));
    assert!(
        !first.contains(&Target::Permanent(rest)),
        "no enchantment partner"
    );
    assert!(offered.choose_target(Target::Permanent(sword)));
    assert_eq!(offered_targets(&offered), vec![Target::Permanent(silencer)]);
    let rest = s.game().permanent_object(rest).unwrap();
    s.game_mut().move_object(rest, ZoneType::Exile);

    let mut exchange = s.clone();
    let card = plot(&mut exchange, [ogre, silencer]);
    settle(&mut exchange);
    assert_eq!(controller(&exchange, ogre), PlayerId(1));
    assert_eq!(controller(&exchange, silencer), PlayerId(0));
    assert_eq!(
        zone_of(&exchange, now(&exchange, card)),
        Some(ZoneType::Exile)
    );

    // Two of your own creatures: legal, but nothing changes hands.
    let mut same = s.clone();
    let mine = same.force_permanent_on_battlefield(0, "Virulent Silencer");
    let card = plot(&mut same, [ogre, mine]);
    settle(&mut same);
    assert_eq!(controller(&same, ogre), PlayerId(0));
    assert_eq!(controller(&same, mine), PlayerId(0));
    assert_eq!(zone_of(&same, now(&same, card)), Some(ZoneType::Exile));

    // One target leaves: the other still shares a type with its last known
    // information, so the spell resolves, exchanges nothing and still exiles.
    let mut departed = s.clone();
    let card = plot(&mut departed, [ogre, silencer]);
    cast(&mut departed, "Lightning Bolt");
    assert!(departed.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut departed);
    resolve_top(&mut departed);
    assert!(departed.game().state.permanents[ogre].is_none());
    settle(&mut departed);
    assert_eq!(controller(&departed, silencer), PlayerId(1));
    assert_eq!(
        zone_of(&departed, now(&departed, card)),
        Some(ZoneType::Exile)
    );

    // The artifact creature stops being an artifact: neither target shares a
    // type with the other, so the Adventure fizzles to the graveyard.
    let mut changed = s.clone();
    let card = plot(&mut changed, [sword, silencer]);
    cast(&mut changed, "Eaten by Piranhas");
    assert!(changed.choose_target(Target::Permanent(silencer)));
    spend_colorless(&mut changed);
    resolve_top(&mut changed);
    settle(&mut changed);
    assert_eq!(controller(&changed, sword), PlayerId(0));
    assert_eq!(controller(&changed, silencer), PlayerId(1));
    assert_eq!(
        zone_of(&changed, now(&changed, card)),
        Some(ZoneType::Graveyard)
    );
}

// Release notes: hob/adventure #4 (CR 716.3d)
#[test]
fn thranduils_decree_treats_an_adventure_on_the_stack_as_a_sorcery() {
    use crate::support::{
        game::{force_new_card_in_hand, move_from_library},
        inspect::{can_cast, now, permanent, top_spell, zone_of},
        play::{cast_card, cast_profile, spend_colorless},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Bilbo, Luckwearer", "Thranduil's Decree", "Gray Ogre"]);
    let ogres = [0, 1].map(|seat| s.force_permanent_on_battlefield(seat, "Gray Ogre"));
    let card = move_from_library(&mut s, 0, "Bilbo, Luckwearer", ZoneType::Hand);
    cast_profile(&mut s, card, SpellProfile::Adventure);
    for ogre in ogres {
        assert!(s.choose_target(Target::Permanent(ogre)));
    }
    spend_colorless(&mut s);
    let plot = top_spell(&s).object;
    let decree = force_new_card_in_hand(&mut s, 0, "Thranduil's Decree");
    cast_card(&mut s, decree);
    assert!(s.choose_target(Target::StackSpell(plot)));
    spend_colorless(&mut s);
    settle(&mut s);
    // Burglar's Plot is a sorcery spell, though Bilbo is a creature card:
    // countered, it goes to the graveyard without a cast permission.
    let card = now(&s, card);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, card));
    assert_eq!(permanent(&s, ogres[0]).controller, PlayerId(0));
}

#[test]
fn eagles_rescue_returns_attached_from_the_graveyard_until_power_exceeds_one() {
    use crate::support::{
        game::move_from_library,
        inspect::{keywords, now, permanent, permanent_of, zone_of},
        play::{activate_card, cast, resolve_top, spend_colorless, spend_named},
    };
    // Generic from colorless, hybrid from white.
    let pay = |s: &mut crate::support::game::Scenario| {
        while s.game().state.suspended_decision.is_some() {
            spend_named(s, |label| {
                label.starts_with("Spend {C}")
                    || label.starts_with("Spend {W}") && !label.contains("{C}")
            });
        }
    };
    use managym::state::{game_object::AttachmentTarget, zone::ZoneType};
    let mut s = five_color_setup(&[
        "Eagle's Rescue",
        "Llanowar Elves",
        "Gray Ogre",
        "Giant Growth",
    ]);
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let foe = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    let rescue = move_from_library(&mut s, 0, "Eagle's Rescue", ZoneType::Graveyard);
    let mut offered = s.clone();
    activate_card(&mut offered, rescue, 0);
    let targets = offered_targets(&offered);
    assert!(!targets.contains(&Target::Permanent(ogre)), "power 2");
    assert!(!targets.contains(&Target::Permanent(foe)), "not yours");

    // Returned attached to a creature with power 1 or less: +2/+2 and flying.
    let mut returned = s.clone();
    activate_card(&mut returned, rescue, 0);
    assert!(returned.choose_target(Target::Permanent(elves)));
    pay(&mut returned);
    settle(&mut returned);
    let aura = permanent_of(&returned, now(&returned, rescue)).expect("on the battlefield");
    let host = returned.game().permanent_object(elves).unwrap();
    assert_eq!(
        permanent(&returned, aura).attached_to,
        Some(AttachmentTarget::Permanent(host)),
        "enters attached (CR 303.4)"
    );
    assert_eq!(returned.game().characteristics(elves).pt(), (3, 3));
    assert!(keywords(&returned, elves).has(Keyword::Flying));

    // Pumped above power 1 in response: the target is illegal and the card
    // stays in the graveyard.
    let mut pumped = s.clone();
    activate_card(&mut pumped, rescue, 0);
    assert!(pumped.choose_target(Target::Permanent(elves)));
    pay(&mut pumped);
    cast(&mut pumped, "Giant Growth");
    assert!(pumped.choose_target(Target::Permanent(elves)));
    spend_colorless(&mut pumped);
    resolve_top(&mut pumped);
    settle(&mut pumped);
    assert_eq!(
        zone_of(&pumped, now(&pumped, rescue)),
        Some(ZoneType::Graveyard)
    );
    assert_eq!(pumped.game().characteristics(elves).pt(), (4, 4));
}

#[test]
fn thorin_actual_attachment_reflexive_trigger_and_vow_to_erebor_optional_attach() {
    use crate::support::{
        inspect::{permanent, tapped},
        play::{activate, cast, choose, enter_until_target, resolve_top, spend_colorless},
    };
    use managym::{
        agent::action::Action,
        state::{game_object::PermanentId, zone::ZoneType},
    };
    let mut s = five_color_setup(&[
        "Thorin, Mountain-king",
        "Vow to Erebor",
        "Gray Ogre",
        "Well-Worn Spatula",
        "Wall of Stone",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let worn = s.force_permanent_on_battlefield(0, "Well-Worn Spatula");
    let fresh = s.force_permanent_on_battlefield(0, "Well-Worn Spatula");
    let wall = s.force_permanent_on_battlefield(1, "Wall of Stone");
    activate(&mut s, worn, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 3));
    let host = |s: &crate::support::game::Scenario, equipment: PermanentId| {
        permanent(s, equipment).attached_to
    };
    let worn_on = host(&s, worn);

    // Announce the chosen Equipment, then the creature, and resolve the
    // entry trigger. Whether a reflexive trigger asks for a target follows.
    let thorin = |s: &mut crate::support::game::Scenario, equipment: &[PermanentId]| {
        enter_until_target(s, "Thorin, Mountain-king");
        for &id in equipment {
            assert!(s.choose_target(Target::Permanent(id)));
        }
        // Stop adding Equipment while the clause still offers more.
        if !offered_targets(s).contains(&Target::Permanent(ogre)) {
            choose(s, |a| matches!(a, Action::Decline { .. }));
        }
        assert!(s.choose_target(Target::Permanent(ogre)));
        resolve_top(s);
        s.action_space().kind == ActionSpaceKind::ChooseTarget
    };

    // A newly attached Equipment fires the reflexive trigger with the
    // creature's power after equipping.
    let mut attached = s.clone();
    assert!(thorin(&mut attached, &[fresh]));
    assert_eq!(host(&attached, fresh), worn_on);
    assert!(attached.choose_target(Target::Permanent(wall)));
    settle(&mut attached);
    assert_eq!(permanent(&attached, wall).damage, 4);

    // Re-attaching only the Equipment already on that creature, or none,
    // attaches nothing and triggers nothing (CR 701.3b).
    for equipment in [&[worn][..], &[]] {
        let mut idle = s.clone();
        assert!(!thorin(&mut idle, equipment));
        settle(&mut idle);
        assert_eq!(host(&idle, worn), worn_on);
        assert_eq!(permanent(&idle, wall).damage, 0);
        assert!(idle.game().state.stack_objects.is_empty());
    }

    // The creature leaves before the reflexive trigger resolves: its last
    // known power (with both Equipment) is the damage.
    let mut departed = s.clone();
    assert!(thorin(&mut departed, &[fresh, worn]));
    assert!(departed.choose_target(Target::Permanent(wall)));
    let ogre_object = departed.game().permanent_object(ogre).unwrap();
    departed
        .game_mut()
        .move_object(ogre_object, ZoneType::Graveyard);
    settle(&mut departed);
    assert_eq!(permanent(&departed, wall).damage, 4);

    // Vow to Erebor: a non-Dwarf only untaps and grows; a Dwarf may take a
    // chosen Equipment without targeting it, or decline.
    let mut vow = s.clone();
    let dwarf = vow.force_permanent_on_battlefield(0, "Thorin, Mountain-king");
    vow.game_mut().scenario_refresh_priority().unwrap();
    for (creature, attaches) in [(ogre, None), (dwarf, Some(false)), (dwarf, Some(true))] {
        let mut branch = vow.clone();
        cast(&mut branch, "Vow to Erebor");
        assert!(branch.choose_target(Target::Permanent(creature)));
        spend_colorless(&mut branch);
        resolve_top(&mut branch);
        let asked = branch.action_space().kind == ActionSpaceKind::LookAndSelect;
        assert_eq!(asked, attaches.is_some());
        match attaches {
            Some(true) => {
                let fresh_object = branch.game().permanent_object(fresh).unwrap();
                choose(
                    &mut branch,
                    |a| matches!(a, Action::SelectCard { object, .. } if *object == fresh_object),
                )
            }
            Some(false) => choose(&mut branch, |a| matches!(a, Action::Decline { .. })),
            None => {}
        }
        settle(&mut branch);
        assert!(!tapped(&branch, creature));
        let dwarf_object = branch.game().permanent_object(dwarf).unwrap();
        let expected = if attaches == Some(true) {
            Some(managym::state::game_object::AttachmentTarget::Permanent(
                dwarf_object,
            ))
        } else {
            None
        };
        assert_eq!(host(&branch, fresh), expected);
    }
}

/// Hone counters belong to the Equipment: they boost whatever it equips now,
/// follow it to a new creature, and survive the Equipment losing all
/// abilities. Sting counts the target opponent's creatures, and Dwalin's
/// entry hones every Equipment its controller has.
// Release notes: hob/hone #1 (CR 122.1j)
#[test]
fn dwalin_hone_counters_survive_ability_loss_and_follow_reattachment() {
    use crate::support::{
        game::until_end_of_turn,
        inspect::counters_of,
        play::{enter_until_target, spend_colorless},
    };
    use managym::state::effect::Modification;
    let mut s = five_color_setup(&[
        "Dwalin, Weaponmaster",
        "Sting, Bilbo's Sword",
        "Gray Ogre",
        "Wall of Stone",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let other = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Wall of Stone");
    s.force_permanent_on_battlefield(1, "Wall of Stone");
    enter_until_target(&mut s, "Sting, Bilbo's Sword");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let sting = permanent_named(&s, "Sting, Bilbo's Sword");
    assert_eq!(counters_of(&s, sting, CounterKind::Hone), 2);
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 2));

    enter_and_settle(&mut s, "Dwalin, Weaponmaster");
    let dwalin = permanent_named(&s, "Dwalin, Weaponmaster");
    assert_eq!(counters_of(&s, sting, CounterKind::Hone), 3);
    // A creature with a hone counter equips nothing.
    assert_eq!(counters_of(&s, dwalin, CounterKind::Hone), 0);
    assert_eq!(s.game().characteristics(ogre).pt(), (5, 2));

    activate(&mut s, sting, 0);
    assert!(s.choose_target(Target::Permanent(other)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
    assert_eq!(s.game().characteristics(other).pt(), (5, 2));

    until_end_of_turn(&mut s, sting, Modification::LoseAllAbilities);
    assert!(s
        .game()
        .characteristics(sting)
        .activated_abilities
        .is_empty());
    assert_eq!(s.game().characteristics(other).pt(), (5, 2));
}

/// Radagast's first creature spell each turn costs {2} less and has flash;
/// a creature cast earlier in the turn, even before Radagast entered, uses
/// up the turn's first.
#[test]
fn radagast_first_creature_each_turn_flash_discount_and_prior_cast_history() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        play::{cast, cast_card, castable},
    };
    let setup = || {
        let mut s =
            five_color_unfunded_setup(&["Radagast of Rhosgobel", "Gray Ogre", "Giant Growth"]);
        let radagast = s.force_permanent_on_battlefield(0, "Radagast of Rhosgobel");
        (s, radagast)
    };

    // With an instant on the stack, the first creature is castable for {R}.
    let (mut s, radagast) = setup();
    let first = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let second = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "GR");
    cast(&mut s, "Giant Growth");
    assert!(s.choose_target(Target::Permanent(radagast)));
    assert!(castable(&mut s, first));
    cast_card(&mut s, first);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
    // The second creature this turn has neither flash nor the discount.
    s.set_player_mana_pool(0, "GR");
    cast(&mut s, "Giant Growth");
    assert!(s.choose_target(Target::Permanent(radagast)));
    s.set_player_mana_pool(0, "2R");
    assert!(!castable(&mut s, second));
    settle(&mut s);
    s.set_player_mana_pool(0, "R");
    assert!(!castable(&mut s, second));
    s.set_player_mana_pool(0, "2R");
    assert!(castable(&mut s, second));

    // A creature cast before Radagast entered was this turn's first.
    let mut s = five_color_unfunded_setup(&["Radagast of Rhosgobel", "Gray Ogre"]);
    let early = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let late = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "2R");
    cast_card(&mut s, early);
    settle(&mut s);
    s.force_permanent_on_battlefield(0, "Radagast of Rhosgobel");
    s.set_player_mana_pool(0, "R");
    assert!(!castable(&mut s, late));

    let mut s = five_color_unfunded_setup(&["Radagast of Rhosgobel", "Gray Ogre"]);
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "2GG");
    cast(&mut s, "Radagast of Rhosgobel");
    settle(&mut s);
    s.set_player_mana_pool(0, "R");
    assert!(
        !castable(&mut s, ogre),
        "Radagast was the first creature spell"
    );
    s.set_player_mana_pool(0, "2R");
    cast_card(&mut s, ogre);
    assert_cast_price(&s, "2R", 3);
}

#[test]
fn radagast_reduces_announced_x_and_alternative_plus_additional_costs() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_from_library},
        inspect::{counters_of, permanent_of, top_spell},
        play::{cast, cast_card, castable, choose_mode},
    };
    use managym::state::{
        ability::PaymentCost,
        card::AdditionalCost,
        cost_modification::{CostModification, CostSubject},
        mana::ManaCost,
        player::ManaPayment,
        zone::ZoneType,
    };

    let mut s = five_color_unfunded_setup(&[
        "Radagast of Rhosgobel",
        "Wildwood Scourge",
        "Gray Ogre",
        "Divination",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "Radagast of Rhosgobel");
    s.set_player_mana_pool(0, "2U");
    cast(&mut s, "Divination");
    settle(&mut s);

    let mut alternate = s.clone();
    let ogre = move_from_library(&mut alternate, 0, "Gray Ogre", ZoneType::Exile);
    grant_alternative_cast(&mut alternate, ogre, "{R}");
    alternate.game_mut().state[ogre]
        .additional_costs
        .push(AdditionalCost::Pay(PaymentCost::Mana(ManaCost::parse(
            "{1}",
        ))));
    alternate.game_mut().state[ogre]
        .statics
        .push(CostModification::increase(CostSubject::This, 1).into());
    alternate.set_player_mana_pool(0, "3");
    assert!(!castable(&mut alternate, ogre));
    alternate.set_player_mana_pool(0, "R");
    cast_card(&mut alternate, ogre);
    assert_cast_price(&alternate, "R", 3);

    let scourge = move_from_library(&mut s, 0, "Wildwood Scourge", ZoneType::Hand);
    s.set_player_mana_pool(0, "3");
    assert!(!castable(&mut s, scourge));
    s.set_player_mana_pool(0, "G");
    cast_card(&mut s, scourge);
    choose_mode(&mut s, 2);
    let spell = top_spell(&s);
    assert_eq!(spell.x, 2);
    assert_eq!(
        s.game().state[spell.object].mana_cost,
        Some(ManaCost::parse("{X}{G}"))
    );
    assert_cast_price(&s, "G", 3);
    settle(&mut s);
    assert_eq!(
        counters_of(
            &s,
            permanent_of(&s, scourge).unwrap(),
            CounterKind::PlusOnePlusOne
        ),
        2
    );
}

/// Walk the attack declaration, declining each creature, and report
/// whether `id` was ever offered an attack.
fn offers_attack(
    s: &mut crate::support::game::Scenario,
    id: managym::state::game_object::PermanentId,
) -> bool {
    use managym::agent::action::Action;
    let mut offered = false;
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        offered |= s.action_space().actions.iter().any(|action| {
            matches!(action, Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == id)
        });
        s.decline_attack();
    }
    offered
}

/// Chief Warg's Company needs two other Wolves on the battlefield to attack,
/// can always block, stays attacking once declared, and makes a Wolf each upkeep.
#[test]
fn chief_wargs_company_attack_restriction_and_upkeep_wolf() {
    use crate::support::{
        game::{clear_summoning_sickness, move_card},
        inspect::{card_of, permanent},
        play::attack_with,
    };
    use managym::state::zone::ZoneType;
    let wolves = |s: &crate::support::game::Scenario| {
        s.game()
            .state
            .permanents
            .iter()
            .flatten()
            .filter(|p| p.controller == PlayerId(0))
            .filter_map(|p| s.game().state.permanent_of(p.object))
            .filter(|&id| s.game().characteristics(id).has_subtype("Wolf"))
            .count()
    };
    for others in 0..=2 {
        let mut s = five_color_setup(&["Chief Warg's Company", "Gray Ogre"]);
        let packs: Vec<_> = (0..=others)
            .map(|_| s.force_permanent_on_battlefield(0, "Chief Warg's Company"))
            .collect();
        for &pack in &packs {
            clear_summoning_sickness(&mut s, pack);
        }
        let warg = packs[0];
        let warg_id = permanent(&s, warg).id.0;
        let details = s.game().permanent_details(PlayerId(1))[&warg_id]
            .restrictions
            .clone();
        assert_eq!(details.is_empty(), others == 2, "{others} {details:?}");

        let mut attack = s.clone();
        attack.advance_to_active_step(0, StepKind::DeclareAttackers);
        assert_eq!(
            offers_attack(&mut attack.clone(), warg),
            others == 2,
            "{others}"
        );
        if others == 2 {
            attack_with(&mut attack, warg);
            // Losing the other Wolves after declaration doesn't remove it
            // from combat (CR 506.4a).
            for &pack in &packs[1..] {
                let object = card_of(&attack, pack);
                move_card(&mut attack, object, ZoneType::Graveyard);
            }
            settle(&mut attack);
            assert_eq!(wolves(&attack), 1);
            let combat = attack.game().state.combat.as_ref().unwrap();
            assert!(combat.attackers().any(|id| id == warg));
            attack.advance_to_active_step(0, StepKind::PostcombatMain);
            attack.assert_life(1, 15);
        }

        // It can block whatever the count.
        let mut block = s.clone();
        let ogre = block.force_permanent_on_battlefield(1, "Gray Ogre");
        clear_summoning_sickness(&mut block, ogre);
        block.advance_to_active_step(1, StepKind::DeclareAttackers);
        attack_with(&mut block, ogre);
        pass_until(&mut block, ActionSpaceKind::DeclareBlocker);
        let mut asked = false;
        while block.action_space().kind == ActionSpaceKind::DeclareBlocker {
            asked |= block.action_space().actions.iter().any(|action| matches!(
                action,
                managym::agent::action::Action::DeclareBlocker { blocker, attacker: Some(_), .. }
                    if *blocker == warg
            ));
            block.decline_block();
        }
        assert!(asked, "{others}");
    }

    let mut s = five_color_setup(&["Chief Warg's Company"]);
    s.force_permanent_on_battlefield(0, "Chief Warg's Company");
    assert_eq!(wolves(&s), 1);
    s.advance_to_active_step(0, StepKind::Upkeep);
    settle(&mut s);
    assert_eq!(wolves(&s), 2);
}

/// Thranduil's Company grants a second land play only while its controller
/// has another Elf, read live; landfall grows a target and gives vigilance.
#[test]
fn thranduils_company_land_allowance_follows_another_elf_and_landfall() {
    use crate::support::{
        game::{force_new_card_in_hand, move_card},
        inspect::{card_of, counters_of, keywords},
        play::play_land,
    };
    use managym::{agent::action::ActionType, state::zone::ZoneType};
    let mut s = five_color_setup(&["Thranduil's Company"]);
    let company = s.force_permanent_on_battlefield(0, "Thranduil's Company");
    play_land(&mut s, "Forest");
    assert!(s.choose_target(Target::Permanent(company)));
    settle(&mut s);
    assert_eq!(counters_of(&s, company, CounterKind::PlusOnePlusOne), 2);
    assert!(keywords(&s, company).has(Keyword::Vigilance));
    force_new_card_in_hand(&mut s, 0, "Forest");
    s.game_mut().scenario_refresh_priority().unwrap();
    s.assert_action_not_available(ActionType::PriorityPlayLand);

    let elf = s.force_permanent_on_battlefield(0, "Thranduil's Company");
    s.game_mut().scenario_refresh_priority().unwrap();
    s.assert_action_available(ActionType::PriorityPlayLand);
    let elf_object = card_of(&s, elf);
    move_card(&mut s, elf_object, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.assert_action_not_available(ActionType::PriorityPlayLand);
}

/// Wizard's Staff gives prowess, makes each of the equipped creature's
/// triggered abilities trigger twice (a dies trigger included), and its
/// Wizard-only equip targets only Wizards.
#[test]
fn wizards_staff_doubles_equipped_prowess_and_dies_triggers_and_equip_routes() {
    use crate::support::play::{cast, spend_colorless};
    let mut s = five_color_setup(&[
        "Wizard's Staff",
        "Radagast of Rhosgobel",
        "Curious Farm Animals",
        "Giant Growth",
        "Lightning Bolt",
    ]);
    let staff = s.force_permanent_on_battlefield(0, "Wizard's Staff");
    let wizard = s.force_permanent_on_battlefield(0, "Radagast of Rhosgobel");
    let animals = s.force_permanent_on_battlefield(0, "Curious Farm Animals");
    for (index, targets) in [(0, vec![wizard]), (1, vec![wizard, animals])] {
        let mut equip = s.clone();
        activate(&mut equip, staff, index);
        let offered = offered_targets(&equip);
        let mut offered: Vec<_> = offered
            .into_iter()
            .filter_map(|target| match target {
                Target::Permanent(id) => Some(id),
                _ => None,
            })
            .collect();
        offered.sort();
        let mut targets = targets;
        targets.sort();
        assert_eq!(offered, targets, "equip {index}");
    }

    activate(&mut s, staff, 1);
    assert!(s.choose_target(Target::Permanent(animals)));
    spend_colorless(&mut s);
    settle(&mut s);
    let mut dies = s.clone();
    let life = dies.life(0);
    cast(&mut dies, "Lightning Bolt");
    assert!(dies.choose_target(Target::Permanent(animals)));
    spend_colorless(&mut dies);
    settle(&mut dies);
    assert!(dies
        .battlefield_permanents_named(0, "Curious Farm Animals")
        .is_empty());
    assert_eq!(dies.life(0), life + 6);

    cast(&mut s, "Giant Growth");
    assert!(s.choose_target(Target::Permanent(animals)));
    spend_colorless(&mut s);
    // Two prowess triggers wait to be ordered above the spell.
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    settle(&mut s);
    assert_eq!(s.game().characteristics(animals).pt(), (6, 6));
}

#[test]
fn wizards_staff_doubles_prowess_but_not_a_replacement_effect() {
    use crate::support::{
        inspect::{card_of, mode_labels, zone_of},
        play::{cast, resolve_top, spend_colorless},
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&[
        "Wizard's Staff",
        "Head of the Hunt",
        "Gray Ogre",
        "Scorching Dragonfire",
    ]);
    let staff = s.force_permanent_on_battlefield(0, "Wizard's Staff");
    let head = s.force_permanent_on_battlefield(0, "Head of the Hunt");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    activate(&mut s, staff, 1);
    assert!(s.choose_target(Target::Permanent(head)));
    spend_colorless(&mut s);
    settle(&mut s);

    cast(&mut s, "Scorching Dragonfire");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Priority);
    resolve_top(&mut s);
    resolve_top(&mut s);
    assert_eq!(
        s.game().characteristics(head).pt(),
        (6, 5),
        "two prowess triggers"
    );
    resolve_top(&mut s);
    let labels = mode_labels(&s);
    assert_eq!(labels.len(), 2, "{labels:?}");
    let head = labels
        .iter()
        .position(|label| label == "Head of the Hunt: Exile instead of dying")
        .unwrap();
    s.step_action(head);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Exile));
    assert_eq!(s.battlefield_permanents_named(0, "Wolf Token").len(), 1);
}

#[test]
fn enduring_story_and_wizards_staff_each_add_one_dwarf_trigger() {
    use crate::support::play::{cast, spend_colorless};
    let mut s = five_color_setup(&[
        "Bifur, Melodic Rider",
        "Ori, Keeper of Songs",
        "Wizard's Staff",
        "Giant Growth",
    ]);
    let bifur = s.force_permanent_on_battlefield(0, "Bifur, Melodic Rider");
    s.force_permanent_on_battlefield(0, "Ori, Keeper of Songs");
    let staff = s.force_permanent_on_battlefield(0, "Wizard's Staff");
    activate(&mut s, staff, 1);
    assert!(s.choose_target(Target::Permanent(bifur)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.game().state.players[0].enduring_story);

    cast(&mut s, "Giant Growth");
    assert!(s.choose_target(Target::Permanent(bifur)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.game().characteristics(bifur).pt(), (10, 11));
}

#[test]
fn bifur_doubles_his_own_entry_when_he_establishes_the_story() {
    use crate::support::{
        inspect::counters_of,
        play::{cast, pay_rest},
    };

    let mut s = five_color_setup(&[
        "Thorin Oakenshield",
        "Ori, Keeper of Songs",
        "Bifur, Melodic Rider",
    ]);
    let thorin = s.force_permanent_on_battlefield(0, "Thorin Oakenshield");
    let ori = s.force_permanent_on_battlefield(0, "Ori, Keeper of Songs");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!s.game().state.players[0].enduring_story);
    cast(&mut s, "Bifur, Melodic Rider");
    pay_rest(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.game().state.players[0].enduring_story);
    assert!(s.choose_target(Target::Permanent(thorin)));
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ori)));
    settle(&mut s);
    assert_eq!(counters_of(&s, thorin, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(counters_of(&s, ori, CounterKind::PlusOnePlusOne), 1);
}

#[test]
fn bifur_and_wizards_staff_each_double_linked_exile_without_losing_the_sum() {
    use crate::support::{
        game::{move_from_library, pin_top},
        inspect::{card_of, zone_of},
        play::{cast, resolve_top, spend_colorless},
    };
    use managym::state::{
        ability::{
            Ability, Aggregate, Effect, LinkedExile, ObjectProperty, ObjectSelector, TriggerSubject,
        },
        card::ActivatedAbilityDefinition,
        predicate::CardPredicate,
        zone::ZoneType,
    };

    for doubler in ["Bifur, Melodic Rider", "Wizard's Staff"] {
        let mut s = five_color_setup(&[
            doubler,
            "Ori, Keeper of Songs",
            "Thorin Oakenshield",
            "Gray Ogre",
            "Opt",
            "Hill Giant",
            "Lightning Bolt",
        ]);
        let host = s.force_permanent_on_battlefield(0, "Ori, Keeper of Songs");
        let source = s.force_permanent_on_battlefield(0, doubler);
        if doubler == "Wizard's Staff" {
            activate(&mut s, source, 1);
            assert!(s.choose_target(Target::Permanent(host)));
            spend_colorless(&mut s);
            settle(&mut s);
        } else {
            s.force_permanent_on_battlefield(0, "Thorin Oakenshield");
            s.game_mut().scenario_refresh_priority().unwrap();
            assert!(s.game().state.players[0].enduring_story);
        }

        // Give the Dwarf a linked pair without changing either printed doubler.
        let host_object = card_of(&s, host);
        let dwarf = &mut s.game_mut().state[host_object];
        dwarf.abilities.push(Ability::when_enters(
            TriggerSubject::you_control(CardPredicate::creature()),
            vec![Effect::exile_linked(
                ObjectSelector::LibraryTop(Box::new(1.into())),
                LinkedExile::WithSource,
            )],
        ));
        dwarf.activated_abilities.push(ActivatedAbilityDefinition {
            effects: vec![Effect::gain_life(
                ObjectSelector::ExiledWithSource
                    .property(ObjectProperty::ManaValue, Aggregate::Sum),
            )],
            ..Default::default()
        });

        let unrelated = move_from_library(&mut s, 0, "Lightning Bolt", ZoneType::Exile);
        let [first, second]: [_; 2] = pin_top(&mut s, &["Opt", "Hill Giant"]).try_into().unwrap();
        cast(&mut s, "Gray Ogre");
        spend_colorless(&mut s);
        resolve_top(&mut s);
        assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
        while s.action_space().kind == ActionSpaceKind::OrderTriggers {
            s.step_action(0);
        }
        assert_eq!(s.game().state.stack_objects.len(), 2, "{doubler}");
        resolve_top(&mut s);
        assert_eq!(zone_of(&s, first), Some(ZoneType::Exile));
        assert_eq!(zone_of(&s, second), Some(ZoneType::Library));
        resolve_top(&mut s);
        assert_eq!(zone_of(&s, second), Some(ZoneType::Exile));

        let life = s.life(0);
        activate(&mut s, host, 0);
        resolve_top(&mut s);
        assert_eq!(s.life(0), life + 5, "{doubler}: only Opt + Hill Giant");
        assert_eq!(zone_of(&s, unrelated), Some(ZoneType::Exile));
    }
}

/// At the Door makes X Dwarves and exiles the card; the enchantment cast
/// from exile pumps only the creature type chosen as it enters.
#[test]
fn an_unexpected_party_makes_x_dwarves_then_pumps_the_chosen_type() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{now, zone_of},
        play::{cast_card, cast_profile, choose, choose_entry_value, resolve_top, spend_colorless},
    };
    use managym::{agent::action::Action, state::zone::ZoneType};
    let mut s = five_color_setup(&["An Unexpected Party", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = force_new_card_in_hand(&mut s, 0, "An Unexpected Party");
    cast_profile(&mut s, card, SpellProfile::Adventure);
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == 2),
    );
    spend_colorless(&mut s);
    settle(&mut s);
    let dwarves = s.battlefield_permanents_named(0, "Dwarf Token");
    assert_eq!(dwarves.len(), 2);
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Exile));

    let current = now(&s, card);
    cast_card(&mut s, current);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert_ne!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_ne!(zone_of(&s, card), Some(ZoneType::Battlefield));
    for &dwarf in &dwarves {
        assert_eq!(s.game().characteristics(dwarf).pt(), (2, 2));
    }
    choose_entry_value(&mut s, "Dwarf");
    assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    for dwarf in dwarves {
        assert_eq!(s.game().characteristics(dwarf).pt(), (4, 4));
    }
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
}

/// Each flashback spell takes its base branch from hand and its enhanced
/// branch from the graveyard, then exiles.
#[test]
fn hob_flashback_spells_enhance_only_when_cast_from_a_graveyard() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{counters_of, hand, now, zone_of},
        play::{cast_card, spend_colorless},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&[
        "Moment of Glory",
        "Plunder the Trollshaws",
        "Tidings of War",
        "Gray Ogre",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let other = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let flash = |s: &mut crate::support::game::Scenario, card, target: Option<_>| {
        s.set_player_mana_pool(0, "WUBRG55");
        let current = now(s, card);
        cast_card(s, current);
        if let Some(target) = target {
            assert!(s.choose_target(Target::Permanent(target)));
        }
        spend_colorless(s);
        settle(s);
    };

    let glory = force_new_card_in_hand(&mut s, 0, "Moment of Glory");
    flash(&mut s, glory, Some(ogre));
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(counters_of(&s, other, CounterKind::PlusOnePlusOne), 0);
    assert_eq!(zone_of(&s, now(&s, glory)), Some(ZoneType::Graveyard));
    flash(&mut s, glory, Some(ogre));
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 2);
    assert_eq!(counters_of(&s, other, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(zone_of(&s, now(&s, glory)), Some(ZoneType::Exile));

    let plunder = force_new_card_in_hand(&mut s, 0, "Plunder the Trollshaws");
    let cards = hand(&s, 0).len();
    flash(&mut s, plunder, None);
    assert_eq!(hand(&s, 0).len(), cards - 1 + 1);
    flash(&mut s, plunder, None);
    assert_eq!(hand(&s, 0).len(), cards + 2);
    assert_eq!(zone_of(&s, now(&s, plunder)), Some(ZoneType::Exile));

    let tidings = force_new_card_in_hand(&mut s, 0, "Tidings of War");
    flash(&mut s, tidings, None);
    let [army] = s.battlefield_permanents_named(0, "Goblin Army Token")[..] else {
        panic!("one Army")
    };
    assert_eq!(counters_of(&s, army, CounterKind::PlusOnePlusOne), 1);
    flash(&mut s, tidings, None);
    assert_eq!(counters_of(&s, army, CounterKind::PlusOnePlusOne), 4);
    assert_eq!(zone_of(&s, now(&s, tidings)), Some(ZoneType::Exile));
}

/// Clap! Snap! amasses two and exiles the card; the Goblin cast from exile
/// gives menace only to creatures with a +1/+1 counter.
#[test]
fn great_ugly_looking_goblin_amasses_then_grants_menace_to_countered_creatures() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{counters_of, keywords, now, zone_of},
        play::{cast_card, cast_profile, spend_colorless},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Great Ugly-Looking Goblin", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = force_new_card_in_hand(&mut s, 0, "Great Ugly-Looking Goblin");
    cast_profile(&mut s, card, SpellProfile::Adventure);
    spend_colorless(&mut s);
    settle(&mut s);
    let [army] = s.battlefield_permanents_named(0, "Goblin Army Token")[..] else {
        panic!("one Army")
    };
    assert_eq!(counters_of(&s, army, CounterKind::PlusOnePlusOne), 2);
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Exile));
    assert!(!keywords(&s, army).has(Keyword::Menace));

    s.set_player_mana_pool(0, "BBBBBB");
    let current = now(&s, card);
    cast_card(&mut s, current);
    spend_colorless(&mut s);
    settle(&mut s);
    let goblin = permanent_named(&s, "Great Ugly-Looking Goblin");
    assert!(keywords(&s, army).has(Keyword::Menace));
    assert!(!keywords(&s, ogre).has(Keyword::Menace));
    assert!(!keywords(&s, goblin).has(Keyword::Menace));
}

/// Galion snapshots its P/T on resolution. The target's own modifiers
/// apply on top, even when the base-setting effects have earlier timestamps.
#[test]
fn galion_sets_another_creatures_base_pt_to_its_own_until_end_of_turn() {
    use crate::support::{
        game::{clear_summoning_sickness, set_counters, until_end_of_turn},
        play::attack_with,
    };
    use managym::state::effect::Modification;
    let mut s = five_color_setup(&["Galion, Elvenking's Butler", "Gray Ogre"]);
    let galion = s.force_permanent_on_battlefield(0, "Galion, Elvenking's Butler");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, galion);
    until_end_of_turn(&mut s, ogre, Modification::pump(1, 0));
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::SetBasePt {
            power: Some(2),
            toughness: Some(7),
        },
    );
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 8));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, galion);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(!offered_targets(&s).contains(&Target::Permanent(galion)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(!s.game().state.stack_objects.is_empty());
    until_end_of_turn(&mut s, galion, Modification::pump(1, 2));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (7, 7));

    until_end_of_turn(&mut s, galion, Modification::pump(2, 1));
    assert_eq!(s.game().characteristics(galion).pt(), (7, 7));
    assert_eq!(s.game().characteristics(ogre).pt(), (7, 7));
    until_end_of_turn(&mut s, ogre, Modification::pump(0, 2));
    assert_eq!(s.game().characteristics(ogre).pt(), (7, 9));
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::SetBasePt {
            power: Some(1),
            toughness: None,
        },
    );
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 9));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 3));
}

/// The Aura taps its creature, removes every counter, strips its abilities
/// and keeps it tapped through its controller's untap step.
#[test]
fn enchanted_rivers_grasp_taps_clears_counters_and_silences() {
    use crate::support::{
        game::set_counters,
        inspect::{counters_of, keywords, tapped},
        play::{cast, spend_colorless},
    };
    let mut s = five_color_setup(&["Enchanted River's Grasp", "Serra Angel"]);
    let angel = s.force_permanent_on_battlefield(1, "Serra Angel");
    set_counters(&mut s, angel, CounterKind::PlusOnePlusOne, 2);
    cast(&mut s, "Enchanted River's Grasp");
    assert!(s.choose_target(Target::Permanent(angel)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(tapped(&s, angel));
    assert_eq!(counters_of(&s, angel, CounterKind::PlusOnePlusOne), 0);
    assert!(!keywords(&s, angel).has(Keyword::Flying));
    assert_eq!(s.game().characteristics(angel).pt(), (4, 4));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(tapped(&s, angel), "doesn't untap");
}

/// Mirkwood Pathmaker and the animated Beorn's Hospitality count lands;
/// Hospitality's landfall puts a counter on a creature you control, and the
/// granted P/T ability is lost to a later ability loss.
#[test]
fn land_count_pt_on_pathmaker_and_beorns_hospitality_tracks_lands_and_ability_loss() {
    use crate::support::{
        inspect::counters_of,
        play::{cast, play_land, spend_colorless},
    };
    let mut s = five_color_setup(&[
        "Mirkwood Pathmaker",
        "Beorn's Hospitality",
        "Enchanted River's Grasp",
        "Forest",
    ]);
    let pathmaker = s.force_permanent_on_battlefield(0, "Mirkwood Pathmaker");
    let hospitality = s.force_permanent_on_battlefield(0, "Beorn's Hospitality");
    let lands = |s: &crate::support::game::Scenario| {
        s.game()
            .state
            .zones
            .zone_objects(managym::state::zone::ZoneType::Battlefield, PlayerId(0))
            .iter()
            .filter(|object| s.game().state[**object].types.is_land())
            .count() as i32
    };
    let before = lands(&s);
    assert_eq!(s.game().characteristics(pathmaker).pt(), (before, before));

    play_land(&mut s, "Forest");
    assert!(s.choose_target(Target::Permanent(pathmaker)));
    settle(&mut s);
    assert_eq!(counters_of(&s, pathmaker, CounterKind::PlusOnePlusOne), 1);
    let lands_now = lands(&s);
    assert_eq!(lands_now, before + 1);
    assert_eq!(
        s.game().characteristics(pathmaker).pt(),
        (lands_now + 1, lands_now + 1)
    );

    s.set_player_mana_pool(0, "GG55");
    activate(&mut s, hospitality, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    let bear = s.game().characteristics(hospitality);
    assert!(bear.is_creature());
    assert!(bear.has_subtype("Bear"));
    assert_eq!(bear.pt(), (lands_now, lands_now));

    s.advance_to_active_step(1, StepKind::Main);
    let bear = s.game().characteristics(hospitality);
    assert!(bear.is_creature() && bear.types.is_enchantment() && bear.has_subtype("Bear"));
    assert_eq!(bear.pt(), (lands_now, lands_now));
    s.advance_to_active_step(0, StepKind::Main);
    play_land(&mut s, "Forest");
    assert!(s.choose_target(Target::Permanent(pathmaker)));
    settle(&mut s);
    assert_eq!(
        s.game().characteristics(hospitality).pt(),
        (lands_now + 1, lands_now + 1)
    );

    s.set_player_mana_pool(0, "UUU");
    cast(&mut s, "Enchanted River's Grasp");
    assert!(s.choose_target(Target::Permanent(hospitality)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(
        s.game().state.permanents[hospitality].is_none(),
        "a 0/0 Bear without its P/T ability dies"
    );
}

/// Dwarven Mattock attaches itself to a Dwarf as it enters; Iron Hills
/// Stalwart moves it to another creature, or to none.
#[test]
fn dwarven_mattock_enters_on_a_dwarf_and_iron_hills_stalwart_moves_it() {
    use crate::support::play::enter_until_target;
    let mut s = five_color_setup(&["Dwarven Mattock", "Iron Hills Stalwart", "Gray Ogre"]);
    let dwarf = s.force_permanent_on_battlefield(0, "Iron Hills Stalwart");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    enter_until_target(&mut s, "Dwarven Mattock");
    assert_eq!(offered_targets(&s), vec![Target::Permanent(dwarf)]);
    assert!(s.choose_target(Target::Permanent(dwarf)));
    settle(&mut s);
    let mattock = permanent_named(&s, "Dwarven Mattock");
    assert_eq!(s.game().characteristics(dwarf).pt(), (6, 7));
    assert!(s.game().characteristics(dwarf).ward.is_some());

    let mut none = s.clone();
    enter_until_target(&mut s, "Iron Hills Stalwart");
    assert!(s.choose_target(Target::Permanent(mattock)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 4));
    assert!(s.game().characteristics(ogre).ward.is_some());
    assert_eq!(s.game().characteristics(dwarf).pt(), (4, 5));

    enter_until_target(&mut none, "Iron Hills Stalwart");
    assert!(none.choose_target(Target::Permanent(mattock)));
    crate::support::play::choose(&mut none, |a| {
        matches!(a, managym::agent::action::Action::Decline { .. })
    });
    settle(&mut none);
    assert_eq!(none.game().characteristics(dwarf).pt(), (6, 7));
}

/// Gollum drains each opponent with or without a graveyard target and
/// returns from the graveyard by sacrificing an artifact or creature.
#[test]
fn gollum_the_abandoned_exiles_drains_and_returns_by_sacrifice() {
    use crate::support::{
        game::plant_in_graveyard,
        inspect::{can_activate_card, now, zone_of},
        play::{activate_card, enter_until_target, spend_colorless},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Gollum the Abandoned", "Gray Ogre", "Lightning Bolt"]);
    let bolt = plant_in_graveyard(&mut s, 1, "Lightning Bolt");
    enter_until_target(&mut s, "Gollum the Abandoned");
    assert!(s.choose_target(Target::GraveyardCard(bolt)));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, bolt)), Some(ZoneType::Exile));
    assert_eq!(s.life(1), 18);

    let gollum = permanent_named(&s, "Gollum the Abandoned");
    let card = s.game().permanent_object(gollum).unwrap();
    s.game_mut().move_object(card, ZoneType::Graveyard);
    let card = now(&s, card);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate_card(&s, card), "nothing to sacrifice");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_activate_card(&s, card));
    activate_card(&mut s, card, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_none());
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Hand));
}

/// With its only target gone, Gollum's enter trigger does not resolve at
/// all (CR 608.2b): no card is exiled and no opponent loses life.
#[test]
fn gollum_the_abandoned_enter_trigger_fizzles_when_its_target_leaves() {
    use crate::support::{
        game::plant_in_graveyard,
        inspect::{now, zone_of},
        play::enter_until_target,
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Gollum the Abandoned", "Gray Ogre", "Lightning Bolt"]);
    let bolt = plant_in_graveyard(&mut s, 1, "Lightning Bolt");
    enter_until_target(&mut s, "Gollum the Abandoned");
    assert!(s.choose_target(Target::GraveyardCard(bolt)));
    let hand = s.game_mut().move_object(bolt, ZoneType::Hand);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, hand)), Some(ZoneType::Hand));
    assert_eq!(s.life(1), 20, "the drain is part of the fizzled ability");
}

/// Gundabad Opportunist and Snowslope Hunter exile the top card playable
/// through your next turn; the Hunter sacrifices another creature or
/// artifact once each turn, only on your turn.
#[test]
fn gundabad_opportunist_and_snowslope_hunter_exile_top_cards_to_play() {
    use crate::support::{
        game::pin_library_top,
        inspect::{can_activate, can_cast, now, zone_of},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&[
        "Gundabad Opportunist",
        "Snowslope Hunter",
        "Gray Ogre",
        "Lightning Bolt",
        "Island",
    ]);
    let top = pin_library_top(&mut s, 0, &["Island", "Lightning Bolt"]);
    enter_and_settle(&mut s, "Gundabad Opportunist");
    let island = now(&s, top[0]);
    assert_eq!(zone_of(&s, island), Some(ZoneType::Exile));

    let hunter = s.force_permanent_on_battlefield(0, "Snowslope Hunter");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let opportunist = permanent_named(&s, "Gundabad Opportunist");
    activate(&mut s, hunter, 0);
    settle(&mut s);
    let bolt = now(&s, top[1]);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Exile));
    let sacrificed = [ogre, opportunist]
        .iter()
        .filter(|id| s.game().state.permanents[**id].is_none())
        .count();
    assert_eq!(sacrificed, 1, "another creature paid the cost");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, hunter), "once each turn");

    // Both last through the next turn, then expire.
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, bolt));
    assert!(can_activate(&s, hunter), "a new turn");
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, bolt));
    assert!(!can_cast(&s, island));
}

#[test]
fn hunter_and_goblin_land_grants_still_require_your_own_main_phase() {
    use crate::support::{
        game::pin_top,
        inspect::{has_action, now, permanent_of, zone_of},
        play::{bolt, choose},
    };
    use managym::{agent::action::Action, state::zone::ZoneType};

    for source in ["Snowslope Hunter", "The Great Goblin"] {
        let mut s = five_color_setup(&[source, "Raging Goblin", "Lightning Bolt"]);
        let permanent = s.force_permanent_on_battlefield(0, source);
        let goblin = s.force_permanent_on_battlefield(0, "Raging Goblin");
        let island = pin_top(&mut s, &["Island"])[0];
        if source == "Snowslope Hunter" {
            activate(&mut s, permanent, 0);
        } else {
            bolt(&mut s, goblin);
        }
        settle(&mut s);
        let island = now(&s, island);
        assert_eq!(zone_of(&s, island), Some(ZoneType::Exile));
        let land_action =
            |a: &Action| matches!(a, Action::PlayLand { object, .. } if *object == island);
        assert!(has_action(&s, land_action));

        s.advance_to_active_step(1, StepKind::Main);
        if s.action_space().player != Some(PlayerId(0)) {
            s.pass_priority();
        }
        assert_eq!(s.action_space().player, Some(PlayerId(0)));
        assert!(!has_action(&s, land_action));

        s.advance_to_active_step(0, StepKind::Main);
        choose(&mut s, land_action);
        assert!(permanent_of(&s, island).is_some());
    }
}

/// The nontoken Notary Hobbits make two nonlegendary token copies whose own
/// entries copy nothing; each taps for {C} per Halfling.
#[test]
fn the_notary_hobbits_copy_themselves_once_and_tap_for_each_halfling() {
    use crate::support::{game::clear_summoning_sickness, play::tap_for_mana};
    let mut s = five_color_setup(&["The Notary Hobbits"]);
    enter_and_settle(&mut s, "The Notary Hobbits");
    let hobbits = s.battlefield_permanents_named(0, "The Notary Hobbits");
    assert_eq!(hobbits.len(), 3);
    let legendary = hobbits
        .iter()
        .filter(|id| s.game().characteristics(**id).is_legendary)
        .count();
    assert_eq!(legendary, 1, "the tokens aren't legendary");
    let token = *hobbits
        .iter()
        .find(|id| !s.game().characteristics(**id).is_legendary)
        .unwrap();
    clear_summoning_sickness(&mut s, token);
    s.set_player_mana_pool(0, "");
    s.allow_priority_floats();
    s.game_mut().scenario_refresh_priority().unwrap();
    tap_for_mana(&mut s, token);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 3);
}

/// Chapter I finds a basic land; chapter II gives the Saga landfall Elves;
/// chapters III and IV pump Elves and grant vigilance until end of turn.
#[test]
fn down_in_the_valley_finds_a_basic_then_makes_and_pumps_elves() {
    use crate::support::{
        game::{enter_battlefield, set_counters},
        inspect::{keywords, now, offered_cards, zone_of},
        play::{play_land, select_card},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Down in the Valley", "Forest", "Mirkwood Pathmaker"]);
    enter_battlefield(&mut s, "Down in the Valley");
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let forest = offered_cards(&s)[0];
    select_card(&mut s, forest);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, forest)), Some(ZoneType::Hand));
    let saga = permanent_named(&s, "Down in the Valley");

    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    settle(&mut s);
    play_land(&mut s, "Forest");
    settle(&mut s);
    let elves = s.battlefield_permanents_named(0, "Elf Token");
    assert_eq!(elves.len(), 1);

    let pathmaker = s.force_permanent_on_battlefield(0, "Mirkwood Pathmaker");
    let base = s.game().characteristics(pathmaker).pt();
    set_counters(&mut s, saga, CounterKind::Lore, 2);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    settle(&mut s);
    assert_eq!(
        s.game().characteristics(pathmaker).pt(),
        (base.0 + 1, base.1)
    );
    assert!(keywords(&s, elves[0]).has(Keyword::Vigilance));
}

#[test]
fn azog_amasses_only_for_the_targets_controller_even_with_changelings() {
    use crate::support::inspect::hand;
    for opponent_has_army in [false, true] {
        let mut s = five_color_setup(&["Azog, Moria's Ruin", "Chameleon Colossus", "Hill Giant"]);
        let ours = s.force_permanent_on_battlefield(0, "Chameleon Colossus");
        let theirs =
            opponent_has_army.then(|| s.force_permanent_on_battlefield(1, "Chameleon Colossus"));
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        let cards = hand(&s, 0).len();
        enter_until_decision(&mut s, "Azog, Moria's Ruin");
        assert!(s.choose_target(Target::Permanent(giant)));
        settle(&mut s);
        assert!(s.game().state.permanents[giant].is_none());
        assert_eq!(s.game().characteristics(ours).pt(), (4, 4));
        assert!(army_counters(&s, 0).is_empty());
        assert_eq!(hand(&s, 0).len(), cards);
        if let Some(theirs) = theirs {
            assert_eq!(s.game().characteristics(theirs).pt(), (7, 7));
            assert!(army_counters(&s, 1).is_empty());
        } else {
            assert_eq!(army_counters(&s, 1), vec![3]);
        }
    }
}

#[test]
fn azog_reads_boosted_power_and_amasses_even_if_destruction_fails() {
    use crate::support::{
        game::{move_to_hand, response_priority_setup},
        inspect::{card_of, hand, now, zone_of},
        play::{cast, resolve_top},
    };
    use managym::state::zone::ZoneType;

    for indestructible in [false, true] {
        let mut s = response_priority_setup(&["Azog, Moria's Ruin", "Hill Giant", "Giant Growth"]);
        let controller = usize::from(!indestructible);
        let giant = s.force_permanent_on_battlefield(controller, "Hill Giant");
        let object = card_of(&s, giant);
        if indestructible {
            s.game_mut().state[object]
                .keywords
                .insert(Keyword::Indestructible);
        }
        if !indestructible {
            move_to_hand(&mut s, "Giant Growth");
        }
        enter_until_decision(&mut s, "Azog, Moria's Ruin");
        assert!(s.choose_target(Target::Permanent(giant)));
        if !indestructible {
            s.pass_priority(); // the caster holds priority until they pass (CR 117.3c)
            cast(&mut s, "Giant Growth");
            assert!(s.choose_target(Target::Permanent(giant)));
            resolve_top(&mut s);
            assert_eq!(s.game().characteristics(giant).pt(), (6, 6));
        }
        let cards = hand(&s, 0).len();
        settle(&mut s);
        let (zone, power) = if indestructible {
            (ZoneType::Battlefield, 3)
        } else {
            (ZoneType::Graveyard, 6)
        };
        assert_eq!(zone_of(&s, now(&s, object)), Some(zone));
        assert_eq!(army_counters(&s, controller), vec![power]);
        assert!(army_counters(&s, 1 - controller).is_empty());
        assert_eq!(hand(&s, 0).len(), cards + usize::from(indestructible));
    }
}

#[test]
fn azog_does_nothing_with_no_target_or_after_the_target_blinks() {
    use crate::support::{
        game::{move_to_hand, response_priority_setup, until_end_of_turn},
        inspect::{card_of, hand, now, zone_of},
        play::{choose, flicker_permanent},
    };
    use managym::{
        agent::action::Action,
        state::{effect::Modification, zone::ZoneType},
    };

    for blink in [false, true] {
        let mut s =
            response_priority_setup(&["Azog, Moria's Ruin", "Hill Giant", "Gray Ogre", "Unsummon"]);
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        let object = card_of(&s, giant);
        // Even amassing zero would add Goblin to an existing Army.
        let armies = [0, 1].map(|seat| {
            let army = s.force_permanent_on_battlefield(seat, "Gray Ogre");
            until_end_of_turn(
                &mut s,
                army,
                Modification::SetCreatureTypes(vec!["Army".into()]),
            );
            army
        });
        if blink {
            move_to_hand(&mut s, "Unsummon");
        }
        enter_until_decision(&mut s, "Azog, Moria's Ruin");
        if blink {
            assert!(s.choose_target(Target::Permanent(giant)));
            s.pass_priority(); // the caster holds priority until they pass (CR 117.3c)
            flicker_permanent(&mut s, giant);
            assert_ne!(now(&s, object), object);
        } else {
            choose(&mut s, |action| matches!(action, Action::Decline { .. }));
        }
        let cards = hand(&s, 0).len();
        settle(&mut s);
        assert_eq!(zone_of(&s, now(&s, object)), Some(ZoneType::Battlefield));
        assert!(army_counters(&s, 0).is_empty());
        assert!(army_counters(&s, 1).is_empty());
        for army in armies {
            let view = s.game().characteristics(army);
            assert!(view.has_subtype("Army") && !view.has_subtype("Goblin"));
            assert_eq!(view.pt(), (2, 2));
        }
        assert_eq!(hand(&s, 0).len(), cards);
    }
}

#[test]
fn bolg_counts_damage_actually_dealt_over_lethal() {
    use crate::support::{
        game::response_priority_setup,
        inspect::{card_of, now, permanent, zone_of},
        play::{cast, resolve_top, select_card},
    };
    use managym::state::zone::ZoneType;

    for (sacrifice, boosted, indestructible, prevented, excess) in [
        ("Fire Elemental", false, false, false, 3),
        ("Fire Elemental", true, false, false, 6),
        ("Fire Elemental", false, true, false, 4),
        ("Fire Elemental", false, false, true, 0),
        ("Gray Ogre", false, false, false, 0),
    ] {
        let mut s = response_priority_setup(&[
            "Bolg of the North",
            "Fire Elemental",
            "Gray Ogre",
            "Llanowar Elves",
            "Giant Growth",
            "Crystal Barricade",
            "Hill Giant",
        ]);
        let food = s.force_permanent_on_battlefield(0, sacrifice);
        let food_object = card_of(&s, food);
        let victim = s.force_permanent_on_battlefield(
            1,
            if indestructible {
                "Llanowar Elves"
            } else {
                "Gray Ogre"
            },
        );
        let victim_object = card_of(&s, victim);
        s.force_permanent_on_battlefield(1, "Hill Giant");
        if indestructible {
            s.game_mut().state[victim_object]
                .keywords
                .insert(Keyword::Indestructible);
        }
        if prevented {
            s.force_permanent_on_battlefield(1, "Crystal Barricade");
        }
        if boosted {
            cast(&mut s, "Giant Growth");
            assert!(s.choose_target(Target::Permanent(food)));
            resolve_top(&mut s);
            assert_eq!(s.game().characteristics(food).pt(), (8, 7));
        }
        enter_until_decision(&mut s, "Bolg of the North");
        select_card(&mut s, food_object);
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert_eq!(zone_of(&s, now(&s, food_object)), Some(ZoneType::Graveyard));
        assert!(!offered_targets(&s)
            .contains(&Target::Permanent(permanent_named(&s, "Bolg of the North"))));
        assert!(s.choose_target(Target::Permanent(victim)));
        settle(&mut s);
        if indestructible || prevented {
            assert_eq!(permanent(&s, victim).damage, if prevented { 0 } else { 5 });
        } else {
            assert_eq!(
                zone_of(&s, now(&s, victim_object)),
                Some(ZoneType::Graveyard)
            );
        }
        assert_eq!(
            army_counters(&s, 0),
            if excess == 0 { vec![] } else { vec![excess] }
        );
    }
}

#[test]
fn bolg_declining_the_sacrifice_leaves_no_damage_trigger() {
    use crate::support::{inspect::permanent, play::choose};
    use managym::agent::action::Action;
    let mut s = five_color_setup(&["Bolg of the North", "Fire Elemental", "Gray Ogre"]);
    let food = s.force_permanent_on_battlefield(0, "Fire Elemental");
    let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_until_decision(&mut s, "Bolg of the North");
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    settle(&mut s);
    permanent(&s, food);
    permanent_named(&s, "Bolg of the North");
    assert_eq!(permanent(&s, victim).damage, 0);
    assert!(army_counters(&s, 0).is_empty());
}

#[test]
fn bolg_has_separate_response_windows_and_only_its_own_sacrifice_triggers_damage() {
    use crate::support::{
        inspect::{card_of, offered_cards, permanent, zone_of},
        play::{cast, resolve_top, select_card, spend_colorless},
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&[
        "Bolg of the North",
        "Altar's Reap",
        "Giant Growth",
        "Gray Ogre",
        "Fire Elemental",
        "Savannah Lions",
        "Hill Giant",
    ]);
    let unrelated = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let food = s.force_permanent_on_battlefield(0, "Fire Elemental");
    let spare = s.force_permanent_on_battlefield(0, "Savannah Lions");
    let victim = s.force_permanent_on_battlefield(1, "Hill Giant");
    let unrelated = card_of(&s, unrelated);
    let food = card_of(&s, food);
    let spare_card = card_of(&s, spare);

    let bolg = cast(&mut s, "Bolg of the North");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    let initial = s.game().state.stack_objects.last().unwrap().clone();
    assert_eq!(
        initial.source_object(),
        Some(crate::support::inspect::now(&s, bolg))
    );
    assert!(initial.targets().is_empty());
    cast(&mut s, "Altar's Reap");
    select_card(&mut s, unrelated);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, unrelated), Some(ZoneType::Graveyard));
    assert_eq!(s.game().state.stack_objects.as_slice(), &[initial]);
    assert_eq!(permanent(&s, victim).damage, 0);

    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), 2);
    assert!(offered.contains(&food) && offered.contains(&spare_card));
    select_card(&mut s, food);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert_eq!(zone_of(&s, food), Some(ZoneType::Graveyard));
    assert!(s.choose_target(Target::Permanent(victim)));
    let [damage] = s.game().state.stack_objects.as_slice() else {
        panic!("only the reflexive trigger should remain");
    };
    assert_eq!(damage.targets(), &[Target::Permanent(victim)]);
    assert_eq!(permanent(&s, victim).damage, 0);

    cast(&mut s, "Giant Growth");
    assert!(s.choose_target(Target::Permanent(victim)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.game().characteristics(victim).pt(), (6, 6));
    assert_eq!(permanent(&s, victim).damage, 0);
    resolve_top(&mut s);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(
        permanent(&s, victim).damage,
        5,
        "exactly one damage trigger"
    );
    assert_eq!(zone_of(&s, spare_card), Some(ZoneType::Battlefield));
}

#[test]
fn bolgs_company_resolves_immediately_or_pays_for_a_spell() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand},
        inspect::{card_of, now, tapped, zone_of},
        play::{cast_card, choose, choose_mode, pay_rest, select_card},
    };
    use managym::{
        agent::action::Action,
        state::{mana::Mana, zone::ZoneType},
    };

    for paying in [false, true] {
        let mut s = five_color_unfunded_setup(&[
            "Bolg's Company",
            "Raging Goblin",
            "Gray Ogre",
            "Lightning Bolt",
        ]);
        s.force_permanent_on_battlefield(0, "Forest");
        s.allow_priority_floats();
        let company = s.force_permanent_on_battlefield(0, "Bolg's Company");
        let goblin = s.force_permanent_on_battlefield(0, "Raging Goblin");
        let food = card_of(&s, goblin);
        let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let target = card_of(&s, victim);
        let spell = move_to_hand(&mut s, "Lightning Bolt");
        if paying {
            // Price the generic removal exactly like the upstream Terminate.
            s.game_mut().state[spell].mana_cost =
                Some(managym::state::mana::ManaCost::parse("{B}{R}"));
            s.game_mut().scenario_refresh_priority().unwrap();
            cast_card(&mut s, spell);
            assert!(s.choose_target(Target::Permanent(victim)));
            choose(&mut s, |action| {
                matches!(action, Action::ActivateAbility { .. })
            });
        } else {
            activate(&mut s, company, 0);
        }
        if s.action_space().kind == ActionSpaceKind::LookAndSelect {
            select_card(&mut s, food);
        }
        if s.action_space().kind == ActionSpaceKind::Modal {
            choose_mode(&mut s, 0);
        }
        assert!(tapped(&s, company));
        assert_eq!(zone_of(&s, now(&s, food)), Some(ZoneType::Graveyard));
        if paying {
            if s.game().state.stack_objects.is_empty() {
                pay_rest(&mut s);
            }
            assert_eq!(s.game().state.stack_objects.len(), 1);
            settle(&mut s);
            assert_eq!(zone_of(&s, now(&s, spell)), Some(ZoneType::Graveyard));
            assert_eq!(zone_of(&s, now(&s, target)), Some(ZoneType::Graveyard));
        } else {
            assert!(s.game().state.stack_objects.is_empty());
            assert_eq!(
                s.game().state.players[0].mana_pool.mana(),
                &Mana::parse("BR")
            );
        }
    }
}

#[test]
fn elrond_draws_for_your_creature_activations_once_each_turn() {
    use crate::support::{
        game::{clear_summoning_sickness, combat_priority_setup},
        inspect::{card_of, hand},
        play::{tap_for_mana, target_opponent},
    };
    use managym::state::{ability::PaymentCost, payment::How};

    let mut s = combat_priority_setup(&[
        "Elrond, Moon-Reader",
        "Fanatical Firebrand",
        "Llanowar Elves",
    ]);
    s.force_permanent_on_battlefield(0, "Elrond, Moon-Reader");
    let own = s.force_permanent_on_battlefield(0, "Fanatical Firebrand");
    let foe = s.force_permanent_on_battlefield(1, "Fanatical Firebrand");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    clear_summoning_sickness(&mut s, elves);
    // Use the Pyromancer's repeatable tap cost with the identical damage effect.
    for pinger in [own, foe] {
        let object = card_of(&s, pinger);
        s.game_mut().state[object].activated_abilities[0].costs =
            vec![PaymentCost::source(How::Tapped)];
    }
    let cards = hand(&s, 0).len();
    let mut nonmana_first = s.clone();
    activate(&mut nonmana_first, own, 0);
    target_opponent(&mut nonmana_first);
    settle(&mut nonmana_first);
    assert_eq!(hand(&nonmana_first, 0).len(), cards + 1);
    assert_eq!(nonmana_first.life(1), 19);

    s.game_mut().scenario_refresh_priority().unwrap();
    tap_for_mana(&mut s, elves);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), cards + 1);
    activate(&mut s, own, 0);
    target_opponent(&mut s);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), cards + 1, "second activation this turn");

    s.advance_to_active_step(1, StepKind::Main);
    activate(&mut s, foe, 0);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    settle(&mut s);
    assert_eq!(s.life(0), 19);
    assert_eq!(hand(&s, 0).len(), cards + 1, "opponent's activation");

    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(hand(&s, 0).len(), cards + 2, "turn draw");
    activate(&mut s, own, 0);
    target_opponent(&mut s);
    settle(&mut s);
    assert_eq!(s.life(1), 18);
    assert_eq!(hand(&s, 0).len(), cards + 3, "Elrond triggers again");
}

#[test]
fn elrond_ignores_noncreature_permanents_and_creature_cards_in_hand() {
    use crate::support::{
        game::{combat_priority_setup, move_to_hand},
        inspect::{hand, now, tapped, zone_of},
        play::{activate_card, select_card, spend_colorless, tap_for_mana},
    };
    use managym::state::zone::ZoneType;

    let mut s = combat_priority_setup(&["Elrond, Moon-Reader", "Sol Ring", "Giant Koi"]);
    s.force_permanent_on_battlefield(0, "Elrond, Moon-Reader");
    let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
    let mountain = permanent_named(&s, "Mountain");
    let koi = move_to_hand(&mut s, "Giant Koi");
    let cards = hand(&s, 0).len();
    tap_for_mana(&mut s, mountain);
    settle(&mut s);
    tap_for_mana(&mut s, ring);
    settle(&mut s);
    assert!(tapped(&s, mountain));
    assert!(tapped(&s, ring));
    assert_eq!(hand(&s, 0).len(), cards);

    activate_card(&mut s, koi, 0);
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let island = crate::support::inspect::offered_cards(&s)[0];
    select_card(&mut s, island);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, koi)), Some(ZoneType::Graveyard));
    assert_eq!(
        hand(&s, 0),
        vec![now(&s, island)],
        "only Islandcycling put a card in hand"
    );
}

#[test]
fn elrond_draws_for_a_mana_ability_that_sacrifices_its_source_without_tapping() {
    use crate::support::{
        game::combat_priority_setup,
        inspect::{card_of, hand, now, zone_of},
    };
    use managym::state::{
        ability::{Effect, PaymentCost},
        card::ActivatedAbilityDefinition,
        mana::Mana,
        payment::How,
        zone::ZoneType,
    };

    let mut s = combat_priority_setup(&["Elrond, Moon-Reader", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Elrond, Moon-Reader");
    let fodder = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let object = card_of(&s, fodder);
    s.game_mut().state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Sacrificed)],
        effects: vec![Effect::add_mana(Mana::parse("B"))],
        ..Default::default()
    }];
    let cards = hand(&s, 0).len();
    activate(&mut s, fodder, 0);
    assert_eq!(zone_of(&s, now(&s, object)), Some(ZoneType::Graveyard));
    assert_eq!(
        s.game().state.players[0].mana_pool.mana(),
        &Mana::parse("20WWWWUUUUBBBBBRRRRGGGG")
    );
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), cards + 1);
}

#[test]
fn elrond_flicker_returns_cards_as_new_objects_and_leaves_tokens_gone() {
    use crate::support::{
        game::{combat_priority_setup, set_counters},
        inspect::{card_of, counters, hand, now, permanent_of, zone_of},
        play::{choose, spend_colorless},
    };
    use managym::{agent::action::Action, state::zone::ZoneType};

    for token_target in [false, true] {
        let mut s = combat_priority_setup(&["Elrond, Moon-Reader", "Gray Ogre", "Hedron Archive"]);
        let elrond = s.force_permanent_on_battlefield(0, "Elrond, Moon-Reader");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let archive = s.force_permanent_on_battlefield(0, "Hedron Archive");
        let originals = [card_of(&s, ogre), card_of(&s, archive)];
        set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
        let token_id = s
            .game_mut()
            .create_token("token.knight_3_3_w", PlayerId(0))
            .unwrap();
        let cards = hand(&s, 0).len();
        activate(&mut s, elrond, 0);
        assert!(!offered_targets(&s).contains(&Target::Permanent(elrond)));
        if token_target {
            assert!(s.choose_target(Target::Permanent(token_id)));
            choose(&mut s, |action| matches!(action, Action::Decline { .. }));
        } else {
            assert!(s.choose_target(Target::Permanent(ogre)));
            assert!(s.choose_target(Target::Permanent(archive)));
        }
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(
            hand(&s, 0).len(),
            cards + 1,
            "Elrond activated his own creature ability"
        );
        if token_target {
            assert!(s.game().state.permanents[token_id].is_none());
        } else {
            for object in originals {
                assert_eq!(zone_of(&s, now(&s, object)), Some(ZoneType::Exile));
            }
        }
        s.advance_to_active_step(0, StepKind::End);
        settle(&mut s);
        if token_target {
            assert!(s.battlefield_permanents_named(0, "Knight Token").is_empty());
            assert!(s.game().state.permanents[token_id].is_none());
        } else {
            for object in originals {
                let returned = now(&s, object);
                assert_ne!(returned, object);
                let id = permanent_of(&s, returned).expect("returned to the battlefield");
                assert_eq!(counters(&s, id), 0);
            }
        }
    }
}

#[test]
fn hob_flicker_leaves_combat_counters_abilities_and_attachments_behind() {
    use crate::support::{
        game::{clear_summoning_sickness, move_to_hand, set_counters},
        inspect::{card_of, counters, keywords, now, permanent, permanent_of, zone_of},
        play::{attack_with, cast, cast_profile, enter_until_target, equip_hammer},
    };
    use managym::state::{game_object::AttachmentTarget, player::ManaPayment, zone::ZoneType};

    const ELROND: &str = "Elrond, Moon-Reader";
    const MARINERS: &str = "Lake-town Mariners";
    const ROLL: &str = "Roll-Roll-Roll-Roll";

    for source in [ELROND, MARINERS, ROLL] {
        let mut s = five_color_setup(&[
            source,
            "Gray Ogre",
            "Eagle's Rescue",
            "Colossus Hammer",
            "Overrun",
        ]);
        s.game_mut().mana_payment = [ManaPayment::Auto; 2];
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let original = card_of(&s, ogre);
        let hammer = s.force_permanent_on_battlefield(0, "Colossus Hammer");
        equip_hammer(&mut s, hammer, ogre);
        s.set_player_mana_pool(0, "20WWWUUUGGG");
        let aura = cast(&mut s, "Eagle's Rescue");
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::Permanent(ogre)));
        }
        settle(&mut s);
        let attached = Some(AttachmentTarget::Permanent(original));
        assert_eq!(permanent(&s, hammer).attached_to, attached);
        assert_eq!(
            permanent(&s, permanent_of(&s, aura).unwrap()).attached_to,
            attached
        );
        set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
        cast(&mut s, "Overrun");
        settle(&mut s);
        assert!(keywords(&s, ogre).has(Keyword::Trample));
        assert_eq!(counters(&s, ogre), 1);

        if source != ROLL {
            clear_summoning_sickness(&mut s, ogre);
            s.advance_to_active_step(0, StepKind::DeclareAttackers);
            attack_with(&mut s, ogre);
            assert!(s
                .game()
                .state
                .combat
                .as_ref()
                .unwrap()
                .attackers()
                .any(|id| id == ogre));
            s.set_player_mana_pool(0, "5UU");
        }
        match source {
            ELROND => {
                let elrond = s.force_permanent_on_battlefield(0, source);
                activate(&mut s, elrond, 0);
                assert!(s.choose_target(Target::Permanent(ogre)));
            }
            MARINERS => {
                let land = s.force_permanent_on_battlefield(0, "Island");
                let card = move_to_hand(&mut s, source);
                cast_profile(&mut s, card, SpellProfile::Adventure);
                assert!(s.choose_target(Target::Permanent(ogre)));
                assert!(s.choose_target(Target::Permanent(land)));
            }
            ROLL => {
                enter_until_target(&mut s, source);
                assert!(s.choose_target(Target::Permanent(ogre)));
            }
            _ => unreachable!(),
        }
        settle(&mut s);
        if source != MARINERS {
            assert_eq!(zone_of(&s, now(&s, original)), Some(ZoneType::Exile));
            s.advance_to_active_step(0, StepKind::End);
            settle(&mut s);
        }

        let returned = now(&s, original);
        let id = permanent_of(&s, returned).unwrap();
        assert_ne!(returned, original, "{source}");
        assert_eq!(counters(&s, id), 0, "{source}");
        assert!(!keywords(&s, id).has(Keyword::Trample), "{source}");
        assert_eq!(zone_of(&s, now(&s, aura)), Some(ZoneType::Graveyard));
        assert!(permanent(&s, hammer).attached_to.is_none(), "{source}");
        assert!(!permanent(&s, id).attacking, "{source}");
        if source == MARINERS {
            assert!(!s
                .game()
                .state
                .combat
                .as_ref()
                .unwrap()
                .attackers()
                .any(|attacker| attacker == id));
        }
        s.advance_to_active_step(0, StepKind::End);
        assert_eq!(s.life(1), 20, "the returned Ogre did not attack");
    }
}

#[test]
fn flameshape_permission_tracks_wizard_control_and_exact_exiled_objects() {
    use crate::support::{
        game::{move_card, move_to_hand, pin_library_top, response_priority_setup},
        inspect::{can_cast, card_of, now, zone_of},
        play::{cast, cast_card, cast_profile, choose_mode, spend_colorless, target_opponent},
    };
    use managym::state::zone::ZoneType;
    let mut s = response_priority_setup(&[
        "Gandalf, Goblins' Bane",
        "Radagast of Rhosgobel",
        "Lightning Bolt",
        "Consider",
        "Heartless Act",
        "Gray Ogre",
    ]);
    let wizard = s.force_permanent_on_battlefield(0, "Radagast of Rhosgobel");
    let wizard_card = card_of(&s, wizard);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let [first, second] = pin_library_top(&mut s, 0, &["Consider", "Lightning Bolt"])
        .try_into()
        .unwrap();
    let gandalf = move_to_hand(&mut s, "Gandalf, Goblins' Bane");
    cast_profile(&mut s, gandalf, SpellProfile::Adventure);
    settle(&mut s);
    for card in [first, second] {
        assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Exile));
        assert!(can_cast(&s, now(&s, card)));
    }
    let first_exiled = now(&s, first);
    cast_card(&mut s, first_exiled);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, first)), Some(ZoneType::Graveyard));

    let mut reexiled = s.clone();
    let graveyard = now(&reexiled, first);
    let new_exile = move_card(&mut reexiled, graveyard, ZoneType::Exile);
    reexiled.game_mut().scenario_refresh_priority().unwrap();
    assert_ne!(new_exile, first_exiled);
    assert_eq!(zone_of(&reexiled, new_exile), Some(ZoneType::Exile));
    assert!(!can_cast(&reexiled, new_exile));
    assert!(can_cast(&reexiled, now(&reexiled, second)));

    cast(&mut s, "Heartless Act");
    choose_mode(&mut s, 0);
    assert!(s.choose_target(Target::Permanent(wizard)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, wizard_card)), Some(ZoneType::Graveyard));
    assert!(!can_cast(&s, now(&s, second)));
    cast(&mut s, "Radagast of Rhosgobel");
    spend_colorless(&mut s);
    settle(&mut s);
    let bolt = now(&s, second);
    assert!(can_cast(&s, bolt));
    cast_card(&mut s, bolt);
    target_opponent(&mut s);
    settle(&mut s);
    assert_eq!(s.life(1), 17);
    assert_eq!(zone_of(&s, now(&s, second)), Some(ZoneType::Graveyard));
}

#[test]
fn sting_adds_hone_counters_without_a_creature_to_equip() {
    use crate::support::inspect::{counters_of, permanent};

    let mut s = five_color_setup(&["Sting, Bilbo's Sword", "Gray Ogre"]);
    for _ in 0..3 {
        s.force_permanent_on_battlefield(1, "Gray Ogre");
    }
    enter_and_settle(&mut s, "Sting, Bilbo's Sword");
    let sting = permanent_named(&s, "Sting, Bilbo's Sword");
    assert_eq!(counters_of(&s, sting, CounterKind::Hone), 3);
    assert!(permanent(&s, sting).attached_to.is_none());
}

#[test]
fn wizards_staff_doubles_both_prowess_abilities_on_only_its_wearer() {
    use crate::support::{
        game::combat_priority_setup,
        inspect::{card_of, permanent},
        play::{cast, spend_colorless},
    };
    use managym::state::{ability::Ability, game_object::AttachmentTarget};

    let mut s = combat_priority_setup(&["Wizard's Staff", "High Fae Trickster", "Opt"]);
    let staff = s.force_permanent_on_battlefield(0, "Wizard's Staff");
    let wizards = [
        s.force_permanent_on_battlefield(0, "High Fae Trickster"),
        s.force_permanent_on_battlefield(0, "High Fae Trickster"),
    ];
    let base = s.game().characteristics(wizards[0]).pt();
    for wizard in wizards {
        let object = card_of(&s, wizard);
        s.game_mut().state[object]
            .abilities
            .push(Ability::prowess());
    }

    let mut equipped_from_start = s.clone();
    for (s, before_equip) in [(&mut s, 1), (&mut equipped_from_start, 0)] {
        if before_equip == 1 {
            cast(s, "Opt");
            settle(s);
            for wizard in wizards {
                assert_eq!(
                    s.game().characteristics(wizard).pt(),
                    (base.0 + 1, base.1 + 1)
                );
            }
        }
        activate(s, staff, 0);
        assert!(s.choose_target(Target::Permanent(wizards[0])));
        spend_colorless(s);
        settle(s);
        assert_eq!(
            permanent(s, staff).attached_to,
            Some(AttachmentTarget::Permanent(card_of(s, wizards[0])))
        );

        cast(s, "Opt");
        settle(s);
        assert_eq!(
            s.game().characteristics(wizards[0]).pt(),
            (base.0 + before_equip + 4, base.1 + before_equip + 4)
        );
        assert_eq!(
            s.game().characteristics(wizards[1]).pt(),
            (base.0 + before_equip + 1, base.1 + before_equip + 1)
        );
    }
}

#[test]
fn wizards_staff_doubles_equipped_creatures_alliance_trigger() {
    use crate::support::{
        game::combat_priority_setup,
        inspect::card_of,
        play::{cast, spend_colorless},
    };
    use managym::state::{
        ability::{Ability, Effect, ObjectSelector, TriggerSubject},
        effect::Modification,
        predicate::CardPredicate,
    };

    let mut s = combat_priority_setup(&["Wizard's Staff", "Gray Ogre", "Raging Goblin"]);
    let staff = s.force_permanent_on_battlefield(0, "Wizard's Staff");
    let host = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let host_object = card_of(&s, host);
    s.game_mut().state[host_object]
        .abilities
        .push(Ability::when_enters(
            TriggerSubject::another_you_control(CardPredicate::creature()),
            vec![Effect::until_end_of_turn(
                ObjectSelector::This,
                Modification::pump(1, 1),
            )],
        ));
    cast(&mut s, "Raging Goblin");
    settle(&mut s);
    assert_eq!(s.game().characteristics(host).pt(), (3, 3));
    activate(&mut s, staff, 1);
    assert!(s.choose_target(Target::Permanent(host)));
    spend_colorless(&mut s);
    settle(&mut s);
    cast(&mut s, "Raging Goblin");
    settle(&mut s);
    assert_eq!(s.game().characteristics(host).pt(), (5, 5));
}

#[test]
fn wizards_staff_doubles_dies_damage_after_a_sacrifice() {
    check_wizards_staff_dies_damage(false);
}

#[test]
fn wizards_staff_doubles_dies_damage_when_destroyed_with_its_wearer() {
    check_wizards_staff_dies_damage(true);
}

fn check_wizards_staff_dies_damage(simultaneous: bool) {
    use crate::support::{
        game::{combat_priority_setup, move_to_hand},
        inspect::{card_of, now, zone_of},
        play::{cast_card, select_card, spend_colorless},
    };
    use managym::flow::event::{DamageTarget, GameEvent};
    use managym::state::{
        ability::{
            Ability, Actor, Aggregate, Effect, ObjectClause, ObjectProperty, ObjectSelector,
            PlayerSelector, TriggerCondition, TriggerSubject,
        },
        predicate::CardPredicate,
        zone::ZoneType,
    };

    let mut s = combat_priority_setup(&[
        "Wizard's Staff",
        "Llanowar Elves",
        "Vampiric Rites",
        "Day of Judgment",
        "Gray Ogre",
    ]);
    let staff = s.force_permanent_on_battlefield(0, "Wizard's Staff");
    let staff_object = card_of(&s, staff);
    let host = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let host_object = card_of(&s, host);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    // Heartfire Hero's two triggered abilities on a 1/1 stand-in.
    s.game_mut().state[host_object]
        .abilities
        .push(Ability::Triggered {
            condition: TriggerCondition::dies(TriggerSubject::This),
            intervening_if: None,
            program: vec![Effect::deal_damage(
                ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum),
                ObjectSelector::Players(PlayerSelector::EachOpponent),
            )]
            .into(),
        });
    s.game_mut().state[host_object]
        .abilities
        .push(Ability::Triggered {
            condition: TriggerCondition::OnceEachTurn {
                condition: Box::new(TriggerCondition::BecomesTargeted {
                    subject: TriggerSubject::This,
                    by: Actor::You,
                    spell: None,
                    players: false,
                    spells: false,
                    abilities_only: false,
                }),
            },
            intervening_if: None,
            program: vec![Effect::put_counters(
                ObjectSelector::This,
                CounterKind::PlusOnePlusOne,
                1,
            )]
            .into(),
        });
    let wipe = simultaneous.then(|| move_to_hand(&mut s, "Day of Judgment"));
    activate(&mut s, staff, 1);
    assert!(s.choose_target(Target::Permanent(host)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.current_step(), StepKind::Main);
    assert_eq!(s.game().characteristics(host).pt(), (2, 2));
    s.set_player_mana_pool(0, "10WWBB");
    if let Some(wipe) = wipe {
        // Let the World Burn destroys both types in the same event.
        let mut victims = CardPredicate::creature();
        victims.card_type = None;
        victims.card_types_any = vec![
            managym::state::card::CardType::Artifact,
            managym::state::card::CardType::Creature,
        ];
        s.game_mut().state[wipe].spell_effects = vec![Effect::destroy(ObjectSelector::each(
            ObjectClause::permanent(victims),
        ))]
        .into();
        assert_eq!(zone_of(&s, wipe), Some(ZoneType::Hand));
        cast_card(&mut s, wipe);
    } else {
        let rites = s.force_permanent_on_battlefield(0, "Vampiric Rites");
        activate(&mut s, rites, 0);
        if s.action_space().kind == ActionSpaceKind::LookAndSelect {
            select_card(&mut s, host_object);
        }
    }
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, host_object)), Some(ZoneType::Graveyard));
    assert_eq!(
        zone_of(&s, now(&s, staff_object)),
        Some(if simultaneous {
            ZoneType::Graveyard
        } else {
            ZoneType::Battlefield
        })
    );
    let amounts: Vec<_> = s
        .drain_events()
        .into_iter()
        .filter_map(|event| match event {
            GameEvent::DamageDealt {
                target: DamageTarget::Player(PlayerId(1)),
                amount,
                ..
            } => Some(amount),
            _ => None,
        })
        .collect();
    let power = if simultaneous { 4 } else { 2 };
    assert_eq!(
        amounts,
        vec![power, power],
        "both dies triggers use the wearer's last power"
    );
    assert_eq!(s.life(1), 20 - 2 * i32::try_from(power).unwrap());
}

#[test]
fn woodland_weavemaster_offers_elf_activations_and_pays_for_one() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand, ready},
        inspect::{can_activate, tapped},
        play::{castable, choose},
    };
    use managym::agent::action::Action;

    let mut s = five_color_unfunded_setup(&[
        "Woodland Weavemaster",
        "Llanowar Elves",
        "Giant Growth",
        "Imperious Perfect",
        "Thrashing Brontodon",
        "Hedron Archive",
    ]);
    let weaver = s.force_permanent_on_battlefield(0, "Woodland Weavemaster");
    let perfect = s.force_permanent_on_battlefield(0, "Imperious Perfect");
    let brontodon = s.force_permanent_on_battlefield(0, "Thrashing Brontodon");
    s.force_permanent_on_battlefield(1, "Hedron Archive");
    let nonelf = crate::support::inspect::card_of(&s, brontodon);
    s.game_mut().state[nonelf].activated_abilities[0].mana_cost =
        managym::state::mana::ManaCost::parse("{G}");
    let elves = move_to_hand(&mut s, "Llanowar Elves");
    let growth = move_to_hand(&mut s, "Giant Growth");
    ready(&mut s, "Woodland Weavemaster");
    ready(&mut s, "Imperious Perfect");
    assert!(castable(&mut s, elves));
    assert!(!castable(&mut s, growth));
    assert!(can_activate(&s, perfect));
    assert!(!can_activate(&s, brontodon));
    s.allow_priority_floats();
    activate(&mut s, weaver, 0);
    choose(&mut s, |action| {
        matches!(action, Action::ChooseMode { mode: 4, .. })
    });
    assert!(!can_activate(&s, brontodon));
    activate(&mut s, perfect, 0);
    settle(&mut s);
    assert!(tapped(&s, weaver));
    assert!(tapped(&s, perfect));
    assert_eq!(
        s.battlefield_permanents_named(0, "Elf Warrior Token").len(),
        1
    );
}

/// The Mountain-king's Return chapter II returns a small creature card from
/// its controller's graveyard to the battlefield.
#[test]
fn the_mountain_kings_return_chapter_two_reanimates_a_small_creature() {
    use crate::support::game::{plant_in_graveyard, set_counters};
    let mut s = five_color_setup(&["The Mountain-king's Return", "Gray Ogre"]);
    let saga = s.force_permanent_on_battlefield(0, "The Mountain-king's Return");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    set_counters(&mut s, saga, CounterKind::Lore, 1);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
}

/// Great Gilded Boat recruits whenever its controller attacks.
#[test]
fn great_gilded_boat_recruits_when_you_attack() {
    use crate::support::{
        game::{clear_summoning_sickness, pin_top},
        play::attack_with,
    };
    let mut s = five_color_setup(&["Great Gilded Boat", "Hill Giant", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Great Gilded Boat");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    clear_summoning_sickness(&mut s, giant);
    pin_top(&mut s, &["Gray Ogre"]);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, giant);
    discard_named(&mut s, "Gray Ogre");
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Human Soldier Token")
            .len(),
        1
    );
}

// Release notes: hob/landfall #1–3 (CR 603.6a, 603.3b)
#[test]
fn attercop_and_thranduils_company_see_land_entry_not_type_change() {
    crate::support::cards::landfall_entry_and_trigger_order(["Attercop", "Thranduil's Company"], 0);
}

// Release notes: hob/storied #1–6 (CR 702.195a–c, 110.1)
#[test]
fn thorin_counts_distinct_permanents_and_finishes_the_story_before_the_legend_rule() {
    use crate::support::{
        game::{force_new_card_in_hand, response_priority_setup, set_counters, until_end_of_turn},
        inspect::{card_of, top_spell, zone_of},
        play::{cast_card, move_and_settle, resolve_top},
    };
    use managym::state::{card::CardType, effect::Modification, zone::ZoneType};
    let thorin = "Thorin Oakenshield";
    let sting = "Sting, Bilbo's Sword";
    let mut s = response_priority_setup(&[
        thorin,
        sting,
        "Dwarven Shortsword",
        "Dori, Bearer of Friends",
        "Forest",
        "The Mountain-king's Return",
        "Chandra, Dressed to Kill",
        "Counterspell",
        "Ori, Keeper of Songs",
    ]);
    let weapon = s.force_permanent_on_battlefield(0, sting);
    let first = s.force_permanent_on_battlefield(0, thorin);
    assert!(s.game().characteristics(weapon).is_legendary);
    assert!(s.game().characteristics(weapon).types.is_artifact());
    let story = |s: &crate::support::game::Scenario| s.game().state.players[0].enduring_story;
    assert!(!story(&s), "the legendary Equipment counts only once");

    let mut without_storied = s.clone();
    until_end_of_turn(&mut without_storied, first, Modification::LoseAllAbilities);
    without_storied.force_permanent_on_battlefield(0, "Dwarven Shortsword");
    without_storied
        .game_mut()
        .scenario_refresh_priority()
        .unwrap();
    assert!(!story(&without_storied));

    let mut saga = s.clone();
    until_end_of_turn(&mut saga, first, Modification::Nonlegendary);
    saga.force_permanent_on_battlefield(0, "The Mountain-king's Return");
    saga.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        !story(&saga),
        "a legendary artifact and a Saga count as two"
    );
    saga.force_permanent_on_battlefield(0, "Dwarven Shortsword");
    saga.game_mut().scenario_refresh_priority().unwrap();
    assert!(story(&saga), "the Saga counts alongside both artifacts");

    let mut artifact_land = s.clone();
    let forest = artifact_land.force_permanent_on_battlefield(0, "Forest");
    assert!(!story(&artifact_land), "an ordinary land does not qualify");
    until_end_of_turn(
        &mut artifact_land,
        forest,
        Modification::AddTypes(vec![CardType::Artifact]),
    );
    artifact_land
        .game_mut()
        .scenario_refresh_priority()
        .unwrap();
    assert!(story(&artifact_land), "an artifact land does qualify");

    let mut token = s.clone();
    move_and_settle(&mut token, card_of(&s, weapon), ZoneType::Graveyard);
    let dori = force_new_card_in_hand(&mut token, 0, "Dori, Bearer of Friends");
    cast_card(&mut token, dori);
    resolve_top(&mut token);
    assert!(!story(&token), "Dori alone brings the count to two");
    settle(&mut token);
    assert_eq!(
        token
            .battlefield_permanents_named(0, "Treasure Token")
            .len(),
        1
    );
    assert!(story(&token));

    let mut emblem = s.clone();
    move_and_settle(&mut emblem, card_of(&s, weapon), ZoneType::Graveyard);
    let chandra = emblem.force_permanent_on_battlefield(0, "Chandra, Dressed to Kill");
    set_counters(&mut emblem, chandra, CounterKind::Loyalty, 7);
    activate(&mut emblem, chandra, 2);
    settle(&mut emblem);
    assert_eq!(emblem.zone_size(0, ZoneType::Command), 1);
    assert!(emblem
        .battlefield_permanents_named(0, "Chandra, Dressed to Kill")
        .is_empty());
    emblem.force_permanent_on_battlefield(0, "Dwarven Shortsword");
    emblem.game_mut().scenario_refresh_priority().unwrap();
    assert!(!story(&emblem), "an emblem cannot complete the story");

    let mut zero_toughness = s.clone();
    let ori = force_new_card_in_hand(&mut zero_toughness, 0, "Ori, Keeper of Songs");
    zero_toughness.game_mut().state[ori].define_base_pt(2, 0);
    cast_card(&mut zero_toughness, ori);
    resolve_top(&mut zero_toughness);
    assert_eq!(zone_of(&zero_toughness, ori), Some(ZoneType::Graveyard));
    assert!(
        story(&zero_toughness),
        "Ori counted before dying at zero toughness"
    );

    let card = force_new_card_in_hand(&mut s, 0, thorin);
    cast_card(&mut s, card);
    assert!(!story(&s), "a third qualifying spell is not a permanent");

    let mut countered = s.clone();
    countered.game_mut().skip_trivial = false;
    let spell = top_spell(&countered).object;
    let counter = force_new_card_in_hand(&mut countered, 1, "Counterspell");
    countered.pass_priority();
    cast_card(&mut countered, counter);
    assert!(countered.choose_target(Target::StackSpell(spell)));
    settle(&mut countered);
    assert_eq!(zone_of(&countered, card), Some(ZoneType::Graveyard));
    assert!(!story(&countered), "the opponent can respond to the spell");

    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LegendRule);
    assert!(
        story(&s),
        "the designation is earned before the legend rule"
    );
    assert!(
        s.game().state.stack_objects.is_empty(),
        "storied is never stacked"
    );
    settle(&mut s);
    let [survivor] = s.battlefield_permanents_named(0, thorin)[..] else {
        panic!("the legend rule leaves just one Thorin");
    };
    let survivor = card_of(&s, survivor);
    move_and_settle(&mut s, survivor, ZoneType::Graveyard);
    let weapon = card_of(&s, weapon);
    move_and_settle(&mut s, weapon, ZoneType::Graveyard);
    assert!(
        story(&s),
        "even with both the source and qualifying permanents gone"
    );
}

// Release notes: hob/hone #2–3 (CR 122.1j)
#[test]
fn dwalin_hones_a_plain_shortsword_and_its_bonus_leaves_with_it() {
    use crate::support::{
        game::{set_counters, until_end_of_turn},
        inspect::{card_of, counters_of, permanent},
        play::move_and_settle,
    };
    use managym::state::{effect::Modification, zone::ZoneType};
    let mut s = five_color_setup(&["Dwarven Shortsword", "Dwalin, Weaponmaster"]);
    enter_and_settle(&mut s, "Dwarven Shortsword");
    let sword = permanent_named(&s, "Dwarven Shortsword");
    let dwarf = s
        .game()
        .state
        .permanent_of(permanent(&s, sword).attached_object().unwrap())
        .unwrap();
    let base = s.game().characteristics(dwarf).pt();
    enter_and_settle(&mut s, "Dwalin, Weaponmaster");
    assert_eq!(s.game().characteristics(dwarf).pt(), (base.0 + 1, base.1));
    let mut removed = s.clone();
    set_counters(&mut removed, sword, CounterKind::Hone, 0);
    assert_eq!(removed.game().characteristics(dwarf).pt(), base);

    let unequipped = (base.0 - 1, base.1 - 2);
    let mut detached = s.clone();
    until_end_of_turn(&mut detached, sword, Modification::BecomeCreature);
    until_end_of_turn(
        &mut detached,
        sword,
        Modification::SetBasePt {
            power: Some(1),
            toughness: Some(1),
        },
    );
    detached.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert_eq!(permanent(&detached, sword).attached_object(), None);
    assert_eq!(counters_of(&detached, sword, CounterKind::Hone), 1);
    assert_eq!(detached.game().characteristics(dwarf).pt(), unequipped);

    let card = card_of(&s, sword);
    move_and_settle(&mut s, card, ZoneType::Graveyard);
    assert_eq!(s.game().characteristics(dwarf).pt(), unequipped);
}

fn hob_adventurers() -> impl Iterator<Item = &'static managym::state::card::CardDefinition> {
    use managym::state::card::InsetSpell;
    managym_cards::catalog().iter().filter(|card| {
        card.key.starts_with("hob.")
            && matches!(&card.printed.inset, Some(InsetSpell::Adventure(_)))
    })
}

// Release notes: hob/adventure #1, #8 (CR 716.2a, 716.4)
#[test]
fn hob_adventurers_keep_their_primary_characteristics_without_casting_the_inset() {
    use crate::support::{
        game::{move_card, response_priority_setup},
        inspect::{library_card, now, permanent_of, top_spell, zone_of},
        play::cast_profile,
    };
    use managym::state::zone::ZoneType;

    assert_eq!(hob_adventurers().count(), 17);
    for definition in hob_adventurers() {
        let printed = &definition.printed;
        let name = &printed.name;
        let mut s = response_priority_setup(&[name]);
        s.game_mut().skip_trivial = false;
        let card = library_card(&s, 0, name);
        let assert_front = |s: &crate::support::game::Scenario, zone| {
            assert_eq!(zone_of(s, card), Some(zone), "{name}");
            let shown = &s.game().state[now(s, card)];
            assert_eq!(shown.name, *name, "{zone:?}");
            assert!(shown.types.is_permanent(), "{name} in {zone:?}");
            assert_eq!(shown.types, printed.types, "{name} in {zone:?}");
            assert_eq!(shown.mana_cost, printed.mana_cost, "{name} in {zone:?}");
            assert_eq!(shown.colors(), printed.colors(), "{name} in {zone:?}");
            assert_eq!(shown.inset, printed.inset, "{name} in {zone:?}");
        };
        assert_front(&s, ZoneType::Library);
        for zone in [ZoneType::Graveyard, ZoneType::Exile, ZoneType::Hand] {
            move_card(&mut s, card, zone);
            assert_front(&s, zone);
        }
        cast_profile(&mut s, card, SpellProfile::Front);
        assert_eq!(top_spell(&s).object, now(&s, card));
        assert_front(&s, ZoneType::Stack);
        settle(&mut s);
        assert!(permanent_of(&s, card).is_some(), "{name}");
        assert_front(&s, ZoneType::Battlefield);
    }
}

#[test]
fn speak_secrets_cannot_recover_bilbo_as_burglars_plot() {
    use crate::support::{
        game::{move_to_hand, pin_top, response_priority_setup},
        inspect::zone_of,
        play::{cast_profile, settle},
    };
    use managym::state::{mana::Color, zone::ZoneType};
    let bilbo = "Bilbo, Luckwearer";
    let bird = "Most Decrepit Old Bird";
    let mut s = response_priority_setup(&[bilbo, bird, "Think Twice"]);
    s.set_player_mana_pool(0, "1U");
    let milled = pin_top(&mut s, &[bilbo, "Think Twice", "Island", "Mountain"]);
    let bird = move_to_hand(&mut s, bird);
    cast_profile(&mut s, bird, SpellProfile::Adventure);
    settle(&mut s);
    assert_eq!(zone_of(&s, milled[1]), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, milled[0]), Some(ZoneType::Graveyard));
    let bilbo = &s.game().state[crate::support::inspect::now(&s, milled[0])];
    assert!(bilbo.types.is_creature());
    assert_eq!(bilbo.colors(), [Color::Blue].into_iter().collect());
    assert_eq!(bilbo.mana_value_with_x(0), 2);
}

// Release notes: hob/adventure #2, #9 (CR 716.2a, 716.3b, 716.4)
#[test]
fn gleam_of_death_uses_only_its_adventure_characteristics_on_the_stack() {
    use crate::support::{
        game::{move_to_hand, response_priority_setup},
        inspect::{now, top_spell, zone_of},
        play::cast_profile,
    };
    use managym::state::{
        card::{CardType, CardTypes, InsetSpell},
        mana::{Color, Mana, ManaCost},
        zone::ZoneType,
    };
    let name = "Glamdring, Foe-hammer";
    let mut s = response_priority_setup(&[name]);
    s.game_mut().skip_trivial = false;
    let card = move_to_hand(&mut s, name);
    s.set_player_mana_pool(0, "3U");
    cast_profile(&mut s, card, SpellProfile::Adventure);
    let spell = top_spell(&s);
    let adventure = &s.game().state[spell.object];
    assert_eq!(adventure.name, "Gleam of Death");
    assert_eq!(adventure.types, CardTypes::new([CardType::Sorcery]));
    assert!(adventure.has_subtype("Adventure"));
    assert_eq!(adventure.colors(), [Color::Blue].into_iter().collect());
    assert_eq!(adventure.mana_cost, Some(ManaCost::parse("{3}{U}")));
    assert_eq!(adventure.mana_value_with_x(spell.x), 4);
    assert_eq!(spell.spent.amounts(), Mana::parse("3U").mana);
    assert!(
        adventure.inset.is_none(),
        "the spell does not have an Adventure"
    );

    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    let artifact = &s.game().state[now(&s, card)];
    assert_eq!(artifact.name, name);
    assert_eq!(artifact.types, CardTypes::new([CardType::Artifact]));
    assert_eq!(artifact.colors(), Default::default());
    assert_eq!(artifact.mana_cost, Some(ManaCost::parse("{2}")));
    assert_eq!(artifact.mana_value_with_x(0), 2);
    assert!(matches!(&artifact.inset, Some(InsetSpell::Adventure(_))));
}

// Release notes: hob/adventure #4–6 (CR 716.3d, 117.1a)
#[test]
fn concerted_care_grants_only_its_caster_a_timed_cast_from_exile() {
    use crate::support::{
        game::{move_card, move_from_library, move_to_hand, response_priority_setup},
        inspect::{card_of, now, permanent, permanent_of, top_spell, zone_of},
        play::{cast_card, cast_profile, cast_profiles, castable},
    };
    use managym::{flow::cast_permission::PlayGrant, state::zone::ZoneType};
    let bofur = "Bofur, Reliable Guardian";
    let mut s = response_priority_setup(&[
        bofur,
        "Gray Ogre",
        "Counterspell",
        "Lightning Bolt",
        "High Fae Trickster",
    ]);
    s.game_mut().skip_trivial = false;
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = move_from_library(&mut s, 1, bofur, ZoneType::Exile);
    assert!(!castable(&mut s, card), "unrelated exile grants nothing");

    // Let player 0 cast player 1's card. This grant is tied to the first
    // exiled object and doesn't follow it through the stack and back.
    s.game_mut().state.cast_permissions.grant(PlayGrant::new(
        card,
        PlayerId(0),
        PlayDuration::WhileInZone,
        PlayTerms::default(),
    ));
    cast_profile(&mut s, card, SpellProfile::Adventure);
    assert!(s.choose_target(Target::Permanent(ogre)));
    let adventure = top_spell(&s).object;

    let mut countered = s.clone();
    let counter = move_from_library(&mut countered, 1, "Counterspell", ZoneType::Hand);
    countered.pass_priority();
    cast_card(&mut countered, counter);
    assert!(countered.choose_target(Target::StackSpell(adventure)));

    let mut lost_target = s.clone();
    let target = card_of(&lost_target, ogre);
    move_card(&mut lost_target, target, ZoneType::Graveyard);
    for failed in [&mut countered, &mut lost_target] {
        settle(failed);
        assert_eq!(zone_of(failed, card), Some(ZoneType::Graveyard));
        assert_eq!(failed.game().state[now(failed, card)].name, bofur);
        assert!(!castable(failed, card));
    }

    settle(&mut s);
    let exiled = now(&s, card);
    assert_eq!(zone_of(&s, exiled), Some(ZoneType::Exile));
    assert_eq!(s.game().state[exiled].owner, PlayerId(1));

    let mut off_turn = s.clone();
    off_turn.advance_to_active_step(1, StepKind::Main);
    assert_eq!(off_turn.action_space().player, Some(PlayerId(1)));
    off_turn.set_player_mana_pool(1, "5WW");
    assert!(!castable(&mut off_turn, exiled), "the owner has no grant");
    off_turn.pass_priority();
    assert_eq!(off_turn.action_space().player, Some(PlayerId(0)));
    off_turn.set_player_mana_pool(0, "5WW");
    assert!(
        !castable(&mut off_turn, exiled),
        "the caster must wait for their main phase"
    );
    off_turn.force_permanent_on_battlefield(0, "High Fae Trickster");
    assert_eq!(cast_profiles(&mut off_turn, exiled), [SpellProfile::Front]);

    let mut combat = s.clone();
    combat.advance_to_active_step(0, StepKind::BeginningOfCombat);
    combat.set_player_mana_pool(0, "5WW");
    assert_eq!(combat.action_space().player, Some(PlayerId(0)));
    assert!(!castable(&mut combat, exiled), "combat is not a main phase");

    let mut pending = s.clone();
    let bolt = move_to_hand(&mut pending, "Lightning Bolt");
    cast_card(&mut pending, bolt);
    assert!(pending.choose_target(Target::Player(PlayerId(1))));
    assert_eq!(pending.action_space().player, Some(PlayerId(0)));
    assert!(!castable(&mut pending, exiled), "the stack must be empty");

    let mut returned = s.clone();
    move_card(&mut returned, card, ZoneType::Hand);
    let reexiled = move_card(&mut returned, card, ZoneType::Exile);
    assert!(
        !castable(&mut returned, reexiled),
        "the old grant does not follow it"
    );

    s.set_player_mana_pool(0, "5WW");
    assert_eq!(cast_profiles(&mut s, exiled), [SpellProfile::Front]);
    cast_profile(&mut s, card, SpellProfile::Front);
    settle(&mut s);
    assert_eq!(
        permanent(&s, permanent_of(&s, card).unwrap()).controller,
        PlayerId(0)
    );
}

// Release notes: hob/adventure #3, #12 (CR 716.3a, 118.9)
#[test]
fn a_sorcery_permission_uses_the_plots_mana_value_and_can_change_its_price() {
    use crate::support::{
        game::{move_to_hand, response_priority_setup},
        inspect::{top_spell, zone_of},
        play::{cast_profile, cast_profiles},
    };
    use managym::state::{
        ability::Actor,
        card::StaticAbility,
        mana::{Mana, ManaCost},
        permission::{PlayScope, StaticPlay},
        predicate::CardPredicate,
        zone::ZoneType,
    };
    let mut s = response_priority_setup(&["Bilbo, Luckwearer", "Omniscience", "Gray Ogre"]);
    s.game_mut().skip_trivial = false;
    let omniscience = s.force_permanent_on_battlefield(0, "Omniscience");
    let source = s.game().permanent_object(omniscience).unwrap();
    let ogres = [0, 1].map(|seat| s.force_permanent_on_battlefield(seat, "Gray Ogre"));
    let bilbo = move_to_hand(&mut s, "Bilbo, Luckwearer");
    // Gandalf, Party Guest is not built. Give the fixture the same type and
    // mana-value restrictions, then vary the ceiling and the payment.
    for (ceiling, cost, pool) in [
        (4, PlayCost::WithoutPayingManaCost, ""),
        (6, PlayCost::WithoutPayingManaCost, ""),
        (6, PlayCost::Mana(ManaCost::parse("{R}")), "R"),
    ] {
        let mut s = s.clone();
        s.game_mut().state[source].statics = vec![StaticAbility::PlayPermission(
            std::sync::Arc::new(StaticPlay::new(
                PlayScope::Zone {
                    zone: ZoneType::Hand,
                    owner: Actor::You,
                },
                PlayTerms {
                    predicate: CardPredicate::instant_or_sorcery(),
                    max_mana_value: Some(ceiling.into()),
                    cost,
                    ..PlayTerms::default()
                },
            )),
        )];
        s.set_player_mana_pool(0, pool);
        if ceiling == 4 {
            assert!(cast_profiles(&mut s, bilbo).is_empty());
            continue;
        }
        assert_eq!(cast_profiles(&mut s, bilbo), [SpellProfile::Adventure]);
        cast_profile(&mut s, bilbo, SpellProfile::Adventure);
        for ogre in ogres {
            assert!(s.choose_target(Target::Permanent(ogre)));
        }
        let spell = top_spell(&s);
        assert_eq!(spell.spent.amounts(), Mana::parse(pool).mana);
        assert_eq!(s.game().state[spell.object].mana_value_with_x(spell.x), 5);
        settle(&mut s);
        assert_eq!(zone_of(&s, bilbo), Some(ZoneType::Exile));
    }
}

// Release notes: hob/adventure #7 (CR 716.3c–d, 704.5e)
#[test]
fn a_copied_concerted_care_disappears_in_exile_without_another_bofur() {
    use crate::support::{
        game::{move_to_hand, response_priority_setup},
        inspect::{now, top_spell, zone_of},
        play::{cast, cast_profile, resolve_top},
    };
    use managym::{
        flow::event::GameEvent,
        state::{game_object::ObjectKind, zone::ZoneType},
    };
    let mut s = response_priority_setup(&["Bofur, Reliable Guardian", "Fork", "Gray Ogre"]);
    s.game_mut().skip_trivial = false;
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = move_to_hand(&mut s, "Bofur, Reliable Guardian");
    cast_profile(&mut s, card, SpellProfile::Adventure);
    assert!(s.choose_target(Target::Permanent(ogre)));
    let adventure = top_spell(&s).object;
    cast(&mut s, "Fork");
    assert!(s.choose_target(Target::StackSpell(adventure)));
    resolve_top(&mut s);
    if s.action_space().kind != ActionSpaceKind::Priority {
        crate::support::play::choose(&mut s, |action| {
            matches!(action, managym::agent::action::Action::Decline { .. })
        });
    }
    let copy = top_spell(&s).object;
    assert_eq!(s.game().state[copy].kind(), ObjectKind::Copy);
    assert_eq!(s.game().state[copy].name, "Concerted Care");
    resolve_top(&mut s);
    assert!(s.game().state.events.iter().any(|event| matches!(
        event,
        GameEvent::CardMoved { departed: Some(departed), from: Some(ZoneType::Stack), to: ZoneType::Exile, .. }
            if *departed == copy
    )), "the resolving copy goes to exile before it ceases to exist");
    assert_eq!(zone_of(&s, copy), None);
    assert_eq!(now(&s, card), adventure);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    s.assert_zone_size(0, ZoneType::Exile, 1);
}

// Release notes: hob/adventure #10 (CR 716.2b, 400.7, 704.5d)
#[test]
fn bofur_copies_keep_the_adventure_only_until_they_change_zones() {
    use crate::support::{
        game::response_priority_setup,
        inspect::{card_of, now, zone_of},
        play::{cast, cast_clone_as, cast_profiles, move_and_settle},
    };
    use managym::state::{game_object::ObjectId, zone::ZoneType};
    let bofur = "Bofur, Reliable Guardian";
    let mut s = response_priority_setup(&[bofur, "Clone", "Croaking Counterpart"]);
    s.game_mut().skip_trivial = false;
    let original = s.force_permanent_on_battlefield(1, bofur);
    s.set_player_mana_pool(0, "4UUG");
    let mut copied_card = s.clone();
    let clone = cast_clone_as(&mut copied_card, original);
    let clone_object = now(&copied_card, clone);
    let adventure = |s: &crate::support::game::Scenario, object: ObjectId| {
        s.game().state[object]
            .front_or_inset(SpellProfile::Adventure)
            .cloned()
    };
    let original_adventure = adventure(&s, card_of(&s, original)).unwrap();
    assert_eq!(
        adventure(&copied_card, clone_object),
        Some(original_adventure.clone())
    );
    cast(&mut s, "Croaking Counterpart");
    assert!(s.choose_target(Target::Permanent(original)));
    settle(&mut s);
    let token = s
        .battlefield_permanents_named(0, bofur)
        .into_iter()
        .map(|id| card_of(&s, id))
        .next()
        .unwrap();
    assert_eq!(adventure(&s, token), Some(original_adventure));
    move_and_settle(&mut s, token, ZoneType::Hand);
    assert_eq!(zone_of(&s, token), None);
    move_and_settle(&mut copied_card, clone, ZoneType::Hand);
    let card = &copied_card.game().state[now(&copied_card, clone)];
    assert_eq!(card.name, "Clone");
    assert!(card.front_or_inset(SpellProfile::Adventure).is_none());
    copied_card.set_player_mana_pool(0, "3U");
    assert_eq!(
        cast_profiles(&mut copied_card, clone),
        [SpellProfile::Front]
    );
}

// Release notes: hob/adventure #11 (CR 201.4f, 716.5)
#[test]
fn hob_adventure_names_use_the_inset_characteristics() {
    use crate::support::{
        game::{move_from_library, response_priority_setup},
        inspect::offered_cards,
        play::{cast, choose_entry_value, resolve_top, target_opponent},
    };
    use managym::{cards::content_pack::default_content_pack, state::zone::ZoneType};

    let mut s =
        response_priority_setup(&["The Rise of Sozin", "Dispossess", "Glamdring, Foe-hammer"]);
    s.game_mut().skip_trivial = false;
    let glamdring = move_from_library(&mut s, 1, "Glamdring, Foe-hammer", ZoneType::Hand);

    let mut unrestricted = s.clone();
    enter_and_settle(&mut unrestricted, "The Rise of Sozin");
    unrestricted.advance_to_active_step(1, StepKind::Main);
    unrestricted.advance_to_active_step(0, StepKind::Main);
    target_opponent(&mut unrestricted);
    resolve_top(&mut unrestricted);
    let mut main_name = unrestricted.clone();
    choose_entry_value(&mut main_name, "Glamdring, Foe-hammer");
    assert!(offered_cards(&main_name).contains(&glamdring));
    for card in hob_adventurers() {
        let inset = card.printed.inset.as_ref().unwrap().characteristics();
        let mut branch = unrestricted.clone();
        choose_entry_value(&mut branch, &inset.name);
        assert!(offered_cards(&branch).is_empty(), "{}", inset.name);
    }

    cast(&mut s, "Dispossess");
    target_opponent(&mut s);
    resolve_top(&mut s);
    let names = default_content_pack().name_candidates();
    let mut pending = vec![s];
    let mut artifacts = std::collections::BTreeSet::new();
    while let Some(s) = pending.pop() {
        let obs = Observation::for_player(s.game(), PlayerId(0));
        for (index, action) in obs.action_space.actions.iter().enumerate() {
            if let Some(name) = action.name_index {
                artifacts.insert(names.get(name).unwrap().name.as_str());
            } else {
                assert!(action.name_group_artifact_only);
                let mut branch = s.clone();
                branch.step_action(index);
                pending.push(branch);
            }
        }
    }
    for card in hob_adventurers() {
        let front = &card.printed;
        let inset = front.inset.as_ref().unwrap().characteristics();
        assert_eq!(
            artifacts.contains(front.name.as_str()),
            front.types.is_artifact()
        );
        assert!(!artifacts.contains(inset.name.as_str()), "{}", inset.name);
    }
}

// Release notes: hob/amass #4 (CR 701.47a, 603.6a)
#[test]
fn fearsome_goblin_pair_enters_a_zero_power_army_before_adding_counters() {
    use crate::support::{game::response_priority_setup, inspect::card_of, play::choose};
    use managym::{agent::action::Action, state::zone::ZoneType};
    let mut s = response_priority_setup(&["Fearsome Goblin Pair", "Mentor of the Meek"]);
    s.force_permanent_on_battlefield(0, "Mentor of the Meek");
    let pair = s.force_permanent_on_battlefield(0, "Fearsome Goblin Pair");
    let object = card_of(&s, pair);
    s.set_player_mana_pool(0, "1");
    s.game_mut().move_object(object, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    let [army] = s.battlefield_permanents_named(0, ARMY)[..] else {
        panic!("the death trigger created one Army");
    };
    let token = &s.game().state[card_of(&s, army)];
    assert_eq!((token.power, token.toughness), (Some(0), Some(0)));
    assert_eq!(s.game().characteristics(army).pt(), (4, 4));
    assert_eq!(army_counters(&s, 0), [4]);
    let before = s.zone_size(0, ZoneType::Hand);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), before + 1);
}

// Release notes: hob/amass #5 (CR 608.2b)
#[test]
fn azog_does_not_amass_when_his_only_target_disappears() {
    use crate::support::{game::response_priority_setup, inspect::card_of};
    use managym::state::zone::ZoneType;
    let mut s = response_priority_setup(&["Azog, Moria's Ruin", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_until_decision(&mut s, "Azog, Moria's Ruin");
    assert!(s.choose_target(Target::Permanent(ogre)));
    let card = card_of(&s, ogre);
    s.game_mut().move_object(card, ZoneType::Hand);
    settle(&mut s);
    for seat in [0, 1] {
        assert!(s.battlefield_permanents_named(seat, ARMY).is_empty());
    }
}

// Release notes: hob/amass #6 (CR 701.47c)
#[test]
fn goblin_plate_mail_attaches_to_the_army_even_when_amass_puts_no_counters() {
    use crate::support::{
        inspect::{card_of, counters_of, permanent},
        play::select_card,
    };
    use managym::state::ability::{Ability, Effect, Program};
    let mail = "Goblin Plate Mail";
    let mut s = five_color_setup(&[mail, "Goblin-town Flunkies", "Taurean Mauler"]);
    enter_and_settle(&mut s, "Goblin-town Flunkies");
    let first = s.battlefield_permanents_named(0, ARMY)[0];
    let printed = crate::support::inspect::library_card(&s, 0, mail);
    // Deliberately use X=0 for the real Mail program. It still has to bind the Army.
    let [Ability::Triggered {
        program: Program::Effects(effects),
        ..
    }] = &mut s.game_mut().state[printed].abilities[..]
    else {
        panic!("printed mail trigger")
    };
    let Effect::Amass { count, .. } = &mut effects[0] else {
        panic!("printed amass")
    };
    *count = 0.into();
    let mauler = s.force_permanent_on_battlefield(0, "Taurean Mauler");
    enter_until_decision(&mut s, mail);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    let chosen = card_of(&s, mauler);
    select_card(&mut s, chosen);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, ARMY), [first]);
    assert_eq!(army_counters(&s, 0), [1]);
    assert_eq!(counters_of(&s, mauler, CounterKind::PlusOnePlusOne), 0);
    assert_eq!(
        permanent(&s, permanent_named(&s, mail)).attached_object(),
        Some(chosen)
    );
}

/// Elvenking's Harper and Key to the Side-Door only stop future blocks:
/// activated after blockers are declared, the creature stays blocked and
/// deals no damage to the player.
#[test]
fn harper_and_key_activated_after_blocks_do_not_unblock() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{attack_with, spend_colorless},
    };
    for source in ["Elvenking's Harper", "Key to the Side-Door"] {
        let mut s = crate::support::game::combat_priority_setup(&[source, "Gray Ogre"]);
        let ability = s.force_permanent_on_battlefield(0, source);
        let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        clear_summoning_sickness(&mut s, attacker);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, attacker);
        pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
        s.declare_block();
        pass_until(&mut s, ActionSpaceKind::Priority);
        assert!(s.game().state.combat.as_ref().unwrap().is_blocked(attacker));

        s.set_player_mana_pool(0, "20WWWWUUUU");
        activate(&mut s, ability, 0);
        assert!(s.choose_target(Target::Permanent(attacker)));
        spend_colorless(&mut s);
        settle(&mut s);
        assert!(s.game().cant_be_blocked(attacker), "{source}");
        assert!(
            s.game().state.combat.as_ref().unwrap().is_blocked(attacker),
            "{source}: still blocked"
        );
        s.advance_to_active_step(0, StepKind::PostcombatMain);
        s.assert_life(1, 20);
    }
}

/// The target of Gollum's enter trigger is optional: with no card to
/// exile, or declining to choose one, each opponent still loses 2 life.
#[test]
fn gollum_the_abandoned_drains_without_choosing_a_target() {
    use crate::support::{
        game::plant_in_graveyard,
        inspect::{now, zone_of},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Gollum the Abandoned"]);
    enter_and_settle(&mut s, "Gollum the Abandoned");
    assert_eq!(s.life(1), 18, "no graveyard card to target");

    let mut s = five_color_setup(&["Gollum the Abandoned", "Lightning Bolt"]);
    let bolt = plant_in_graveyard(&mut s, 1, "Lightning Bolt");
    crate::support::play::enter_until_target(&mut s, "Gollum the Abandoned");
    crate::support::play::choose(&mut s, |a| {
        matches!(a, managym::agent::action::Action::Decline { .. })
    });
    settle(&mut s);
    assert_eq!(s.life(1), 18, "declined the target");
    assert_eq!(zone_of(&s, now(&s, bolt)), Some(ZoneType::Graveyard));
}

/// Bard's Company needs a Human only while it is cast with flash; losing
/// the Human with the spell on the stack doesn't counter it.
#[test]
fn bards_company_cast_with_flash_survives_losing_its_human() {
    use crate::support::{
        game::{force_new_card_in_hand, move_card},
        inspect::{card_of, now, zone_of},
        play::{cast, cast_card, resolve_top, spend_colorless},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&[
        "Bard's Company",
        "Patient Instructor",
        "Gray Ogre",
        "Giant Growth",
    ]);
    let human = s.force_permanent_on_battlefield(0, "Patient Instructor");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let company = force_new_card_in_hand(&mut s, 0, "Bard's Company");
    crate::support::game::pin_top(&mut s, &["Gray Ogre"]);
    cast(&mut s, "Giant Growth");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    cast_card(&mut s, company);
    spend_colorless(&mut s);
    let human_card = card_of(&s, human);
    move_card(&mut s, human_card, ZoneType::Graveyard);
    resolve_top(&mut s);
    discard_named(&mut s, "Gray Ogre");
    settle(&mut s);
    assert_eq!(
        zone_of(&s, now(&s, company)),
        Some(ZoneType::Battlefield),
        "no Human at resolution"
    );
}

/// Thranduil's Company's extra land play is cumulative with other effects
/// that grant one (here Beorn's Till and Tend).
#[test]
fn thranduils_company_land_play_stacks_with_another_extra_land_effect() {
    use crate::support::{
        game::move_from_library,
        play::{cast_profile, choose},
    };
    use managym::{agent::action::Action, state::zone::ZoneType};
    let mut s = five_color_setup(&[
        "Thranduil's Company",
        "Llanowar Elves",
        "Beorn, Reluctant Host",
    ]);
    let company = s.force_permanent_on_battlefield(0, "Thranduil's Company");
    s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let lands: Vec<_> = (0..4)
        .map(|_| move_from_library(&mut s, 0, "Forest", ZoneType::Hand))
        .collect();
    let beorn = move_from_library(&mut s, 0, "Beorn, Reluctant Host", ZoneType::Hand);
    cast_profile(&mut s, beorn, SpellProfile::Adventure);
    settle(&mut s);
    for land in &lands[..3] {
        choose(
            &mut s,
            |a| matches!(a, Action::PlayLand { object, .. } if object == land),
        );
        assert!(s.choose_target(Target::Permanent(company)));
        settle(&mut s);
    }
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::PlayLand { .. })));
}

#[test]
fn large_bear_enters_as_a_five_five_with_reach_trample_and_haste() {
    use crate::support::inspect::keywords;
    let mut s = five_color_setup(&["Large Bear"]);
    enter_and_settle(&mut s, "Large Bear");
    let bear = s.battlefield_permanents_named(0, "Large Bear")[0];
    let keywords = keywords(&s, bear);
    assert!(keywords.has(Keyword::Reach));
    assert!(keywords.has(Keyword::Trample));
    assert!(keywords.has(Keyword::Haste));
    assert_eq!(s.game().characteristics(bear).pt(), (5, 5));
}

#[test]
fn iron_hills_blacksmith_makes_an_axe_that_gives_plus_one_power_when_equipped() {
    use crate::support::inspect::pt_modifications;
    let mut s = five_color_setup(&["Iron Hills Blacksmith"]);
    enter_and_settle(&mut s, "Iron Hills Blacksmith");
    let smith = s.battlefield_permanents_named(0, "Iron Hills Blacksmith")[0];
    assert!(crate::support::inspect::keywords(&s, smith).has(Keyword::DoubleStrike));
    let axes = s.battlefield_permanents_named(0, "Axe");
    assert_eq!(axes.len(), 1);
    assert_eq!(pt_modifications(&s, smith), (0, 0));
    s.set_player_mana_pool(0, "CC");
    activate(&mut s, axes[0], 0);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(smith)));
    }
    settle(&mut s);
    assert_eq!(s.game().characteristics(smith).pt(), (2, 1));
}

#[test]
fn long_lake_nuisance_recruits_on_entry_and_flies() {
    use crate::support::{game::pin_top, inspect::hand};
    let mut s = five_color_setup(&["Long Lake Nuisance", "Gray Ogre"]);
    pin_top(&mut s, &["Gray Ogre"]);
    enter_with_triggers(&mut s, "Long Lake Nuisance");
    discard_named(&mut s, "Gray Ogre");
    settle(&mut s);
    assert!(hand(&s, 0).is_empty());
    assert_eq!(
        s.battlefield_permanents_named(0, "Human Soldier Token")
            .len(),
        1
    );
    let nuisance = s.battlefield_permanents_named(0, "Long Lake Nuisance")[0];
    assert!(crate::support::inspect::keywords(&s, nuisance).has(Keyword::Flying));
}

#[test]
fn down_down_to_goblin_town_discards_a_nonland_then_amasses_then_drains() {
    use crate::support::{game::force_new_card_in_hand, inspect::hand};
    let mut s = five_color_setup(&["Down, Down to Goblin-town", "Gray Ogre", "Plains"]);
    force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    force_new_card_in_hand(&mut s, 1, "Plains");
    enter_and_settle(&mut s, "Down, Down to Goblin-town");
    let saga = s.battlefield_permanents_named(0, "Down, Down to Goblin-town")[0];
    assert_eq!(hand(&s, 1).len(), 1, "the nonland was discarded");
    assert_eq!(s.game().state[hand(&s, 1)[0]].name, "Plains");
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    settle(&mut s);
    assert_eq!(army_counters(&s, 0), vec![1], "chapter II amasses 1");
    for (chapter, expected) in [(3, 1), (4, 2)] {
        let (life0, life1) = (s.life(0), s.life(1));
        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::Main);
        settle(&mut s);
        assert_eq!(
            (s.life(0), s.life(1)),
            (life0 + 1, life1 - 1),
            "chapter {chapter} drains"
        );
        assert_eq!(
            s.game().state.permanents[saga].is_none(),
            expected == 2,
            "sacrificed only after chapter IV"
        );
    }
}
